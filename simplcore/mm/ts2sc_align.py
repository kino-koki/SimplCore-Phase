# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""TS2SC 对齐审计：新架构加进来之后，迁移链路还"接得上"吗.

为什么需要这个：``convert.py`` 的 ``MAPPING_RULES`` 是照着**旧模型**写的
（attention / MLP / adaLN / patch / head）。这一版加了波场核、MoT、共享视觉
FFN 之后，如果没人管，"哪些参数能搬、哪些要解析初始化、哪些只能新训"就会
变成口头约定，迁到最后才发现一半参数没着落。

这里把它变成可跑的审计：遍历学生模型的**每一个参数**，归类并给出理由——

* ``copy``     —— 有教师对应张量，逐位搬（`MAPPING_RULES` 覆盖）
* ``analytic`` —— 波场核专属（``coef`` / ``bases`` / ``amp_logits`` / ``local_conv``
                  / ``feed`` / ``out_scale``）：**没有教师张量**，必须由
                  `decompose.py` 的"探针 → 核 → 波基分解"解析初始化
* ``fresh``    —— 新结构，无教师对应，随机初始化后靠训练
* ``exempt``   —— 归一化的 ``1+weight`` 变体，逐位重参数化的特例，不算缺口
* ``unknown``  —— **不认识 = 缺口**，审计直接报错，不许静默放过

另外提供 ``init_wave_from_teacher``：把教师算子探针成核、分解成波基、写进
学生的波基参数，并用余弦与重构误差验证"装进去了没有"。
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .decompose import decompose_kernel, probe_kernel_1d

__all__ = ["classify_params", "alignment_report", "assert_aligned",
           "init_wave_from_teacher", "ALIGN_CATEGORIES"]

# (类别, 名字子串, 理由)。顺序敏感：先匹配先归。
ALIGN_CATEGORIES: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("exempt", (".norm.weight", "norm_out.weight", "ln_f.weight", "final_norm.weight"),
     "归一化的 1+weight 变体（唯一非逐位槽位）"),
    ("analytic", ("coef", "bases.", "amp_logits", ".local_conv", ".feed",
                  ".out_scale", ".raw_rho", ".raw_theta", ".raw_dir", ".raw_phi"),
     "谱核/波场核的基参数，无教师张量，必须先辨识（频域或响应拟合）再写"),
    ("copy", ("in_proj", "out_proj", ".gate.weight", ".up.weight", ".down.weight",
              ".mod.proj", ".modulation.", "time_embed", "time_mlp",
              "video_head", "audio_head", "patch.proj", "video_patch",
              "image_patch", "text_embed", "lm_head", "final_mod", "tok_emb",
              "img_head", "head.weight", "head.bias"),
     "有教师对应张量，MAPPING_RULES 逐位搬"),
    ("fresh", (".gate_proj", ".cond_mix", ".cmix", "modality_emb", "vis_ffn", "text_pool",
               "image_head", "mod_emb"),
     "新结构/共享模块，无教师对应，随机初始化后训练"),
)

_UNKNOWN = ("unknown", "未归类 —— 迁移链路的缺口，必须显式处理")


def classify_params(model: nn.Module) -> Dict[str, Dict[str, object]]:
    out: Dict[str, Dict[str, object]] = {}
    for name, p in model.named_parameters():
        cat, why = _UNKNOWN
        for c, subs, reason in ALIGN_CATEGORIES:
            if any(s in name for s in subs):
                cat, why = c, reason
                break
        out[name] = {"category": cat, "reason": why, "n": int(p.numel())}
    return out


def alignment_report(model: nn.Module, name: str = "model") -> Dict[str, object]:
    items = classify_params(model)
    total = sum(v["n"] for v in items.values()) or 1
    by_cat: Dict[str, Dict[str, object]] = {}
    for cat in ("copy", "analytic", "fresh", "exempt", "unknown"):
        names = [k for k, v in items.items() if v["category"] == cat]
        n = sum(items[k]["n"] for k in names)
        by_cat[cat] = {"params_m": n / 1e6, "share": n / total,
                       "count": len(names), "names": names}
    return {"name": name, "total_m": total / 1e6, "categories": by_cat,
            "items": items}


def assert_aligned(model: nn.Module, min_copy: float = 0.40,
                   name: str = "model", allow_unknown: Sequence[str] = ()) -> Dict[str, object]:
    rep = alignment_report(model, name)
    unknown = [k for k in rep["categories"]["unknown"]["names"]
               if not any(a in k for a in allow_unknown)]
    if unknown:
        raise ValueError(f"{name}: 未归类参数 {unknown[:5]}（共 {len(unknown)} 个）")
    if rep["categories"]["copy"]["share"] < min_copy:
        raise ValueError(f"{name}: copy 占比 {rep['categories']['copy']['share']:.2f}"
                         f" < {min_copy}（链路可搬的部分太少，迁移成本会失控）")
    return rep


def _fmt(rep: Dict[str, object]) -> str:
    lines = [f"[{rep['name']}] 总参数 {rep['total_m']:.3f}M"]
    for cat, d in rep["categories"].items():
        lines.append(f"  {cat:<9} {d['params_m']:>8.3f}M  {d['share']*100:>6.1f}%  "
                     f"({d['count']} 项)")
    return "\n".join(lines)


@torch.no_grad()
def init_wave_from_teacher(teacher: nn.Module, student: nn.Module,
                          dim: int = 16, length: int = 64,
                          num_taps: int = 4, num_reso: int = 2,
                          freeze_shared_bases: bool = False) -> Dict[str, float]:
    """把教师算子"装"进波场核：探针 → 核 → 分解 → 写参数 → 验证.

    只支持 1D、单基词表（``student.bases`` 独立）。返回余弦与幅度比例，
    用来判断"装得像不像"——像不像由数字说话，不由"我觉得可以"。
    """
    h = probe_kernel_1d(teacher, dim=dim, length=length)
    fit = decompose_kernel(h, num_taps=num_taps, num_reso=num_reso,
                           length=length)

    bases = student.bases
    M = bases.num_bases
    n_tap = int(bases.is_tap.sum())
    if len(fit.taps) > n_tap or len(fit.reso) > M - n_tap:
        raise ValueError(f"分解出 {len(fit.taps)} taps + {len(fit.reso)} reso，"
                         f"超过词表容量（tap 槽 {n_tap} / reso 槽 {M - n_tap}）")

    max_speed = float(bases.max_speed)
    raw_dirs = torch.zeros_like(bases.raw_dir)
    raw_rhos = torch.full_like(bases.raw_rho, float(torch.logit(torch.tensor(0.5))))
    raw_phis = torch.zeros_like(bases.raw_phi)

    for i, (lag, amp) in enumerate(fit.taps):
        raw_dirs[i, 0] = math.atanh(min(0.99, lag / max_speed))
    for j, (speed, rho, amp) in enumerate(fit.reso):
        idx = n_tap + j
        raw_dirs[idx, 0] = math.atanh(min(0.99, speed / max_speed))
        raw_rhos[idx] = float(torch.logit(torch.tensor(min(0.99, max(0.01, rho))))
                              if isinstance(rho, float) else 0.0)
    if not freeze_shared_bases:
        bases.raw_dir.copy_(raw_dirs)
        bases.raw_rho.copy_(raw_rhos)
        bases.raw_phi.copy_(raw_phis)

    # 幅度不用"逐条读分解结果再手摆"，而是**一次性最小二乘**：
    # 把每个基的解析核（tap=延迟冲激，reso=(1-ρ)ρ^n 梳）排成设计矩阵，
    # 对教师核解一组系数 c。这样幅度、符号、相对比例都由数据定，
    # 避免"分解残差 0.9 但装进去 cos 只有 0.6"的自欺。
    with torch.no_grad():
        cols = torch.zeros((length, M), dtype=torch.float32)
        for i in range(M):
            d = float(bases.max_speed) * math.tanh(float(bases.raw_dir[i, 0]))
            d = abs(d)
            if bool(bases.is_tap[i]):
                pos = int(round(d))
                if 0 <= pos < length:
                    cols[pos, i] = 1.0
                continue
            rho = float(torch.sigmoid(bases.raw_rho[i]))
            allpass = bool(bases.is_allpass[i]) if hasattr(bases, "is_allpass") else False
            # 三族解析核（必须与 wave_transfer 里的传递函数一一对应，否则装不准）：
            #   reso:    h[n] = (1-ρ)·ρ^n
            #   allpass: h[0] = -ρ, h[n] = (1-ρ²)·ρ^(n-1)   （能量恰为 1）
            for n in range(length):
                pos = d * n
                lo = int(math.floor(pos))
                if lo >= length:
                    break
                frac = pos - lo
                if allpass:
                    w = -rho if n == 0 else (1.0 - rho ** 2) * (rho ** (n - 1))
                else:
                    w = (1.0 - rho) * (rho ** n)
                cols[lo, i] += w * (1.0 - frac)
                if lo + 1 < length:
                    cols[lo + 1, i] += w * frac
        c = torch.linalg.lstsq(cols, h.unsqueeze(-1)).solution.squeeze(-1)
        mag = c.abs().clamp_min(1e-3)
        total = float(mag.sum())
        student.amp_logits.copy_(torch.log(mag))          # softmax 给出相对比例
        sign_total = torch.sign(c) * total                # 与 softmax 相乘后恰好还原 c
        student.coef.copy_(sign_total.unsqueeze(-1).expand_as(student.coef))

    # 验证：在**频域**比传递函数（波场核本身就是频域算子，比核更本质）。
    # 用复最小二乘定一个实尺度，然后报相对误差与幅度余弦。
    with torch.no_grad():
        H_t = torch.fft.rfft(h, n=length)
        H_s = student.transfer((length,), dtype=torch.float32)[:, 0]
        s_real = float((H_s.real * H_t.real + H_s.imag * H_t.imag).sum()
                       / (H_s.abs() ** 2).sum().clamp_min(1e-8))
        resid = s_real * H_s - H_t
        rel = float(resid.norm() / H_t.norm().clamp_min(1e-8))
        cos = float(torch.nn.functional.cosine_similarity(
            H_s.abs().flatten(), H_t.abs().flatten(), dim=0))
    return {"cos": cos, "rel_err": rel, "scale": s_real,
            "explained": fit.explained, "traveling": fit.traveling_fraction,
            "n_taps": len(fit.taps), "n_reso": len(fit.reso)}


def main() -> None:
    from .dit import ImageDiTConfig, SGCImageDiT, VideoDiTConfig, SGCVideoDiT
    from .mot import MoTConfig, SGCMoT
    from .wavemodel import WaveUnifiedConfig, WaveUnifiedModel

    tiny_v = VideoDiTConfig(hidden=64, depth=2, ffn=192, text_dim=64, cond_dim=32)
    tiny_i = ImageDiTConfig(hidden=64, depth=2, ffn=192, text_dim=64, cond_dim=32)
    tiny_m = MoTConfig(vocab_size=512, dim=64, depth=2, ffn=192,
                              image_channels=8, patch=2)
    tiny_u = WaveUnifiedConfig(vocab=512, dim=64, depth=2, ffn=192, num_bases=6,
                               horizon=32, image_channels=8, video_channels=12)

    for name, m in (("SGCVideoDiT(H3形状)", SGCVideoDiT(tiny_v)),
                    ("SGCImageDiT(U1.6形状)", SGCImageDiT(tiny_i)),
                    ("SGCMoT(原生多模态)", SGCMoT(tiny_m)),
                    ("WaveUnified(视觉波场)", WaveUnifiedModel(tiny_u))):
        print(_fmt(alignment_report(m, name)))
        print()

    from ..core.arch.sgc import SpectralGlobalConv
    teacher = SpectralGlobalConv(16, num_bases=8, local_kernel=4,
                                 norm="rmsnorm")
    from .wave import SharedWaveBases, WaveFieldMixer
    stu = WaveFieldMixer(16, num_bases=8, axes=1,
                         bases=SharedWaveBases(8, 1, max_speed=8.0, tap_ratio=0.75),
                         local_kernel=1, norm="rmsnorm", residual=False)
    r = init_wave_from_teacher(teacher, stu, num_taps=4, num_reso=2)
    print("教师核 → 波基：", {k: round(v, 3) if isinstance(v, float) else v
                              for k, v in r.items()})


if __name__ == "__main__":
    main()
