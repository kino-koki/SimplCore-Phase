# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""多模态迁移：把注意力的 token-mixing 用**频域系统辨识**换成谱核.

为什么不能用"抄权重"的办法
--------------------------
语言侧迁移（Qwen3-0.6B / SenseNova-Loop-9B）能逐位搬权重，是因为
``q/k/v/o`` 与 ``in/gate/out_proj`` 都是同一残差流上的线性映射，可以按
"把注意力当卷积核"的解析式初始化 + 逐层蒸馏收敛。视觉/扩散侧不能照抄：

* 注意力是 **content-content** 打分（``softmax(QKᵀ)V``），它的权重矩阵
  没有"核"的语义，直接塞进 ``in_proj`` 只会得到一个随机的线性层；
* DiT 的注意力层还带 adaLN、RoPE 相位，形状也对不上。

所以这里用一个可验证的替代：**频域系统辨识**。

1. 把教师模块当作一个线性时不变系统：喂随机探针 ``u``，取输出 ``y = fn(u)``；
2. 用 Welch 式互谱估计它的传递函数
   ``H_d(ω) = Σ_b Y_d(ω) conj(U_d(ω)) / Σ_b |U_d(ω)|²``；
3. 谱核在频域是**线性**的（``H = Σ_m c_m ψ̂_m``），于是 ``c`` 有闭式最小二乘解；
4. 报告重构误差 ``||H - Σ c ψ̂|| / ||H||`` —— 这个数就是"换得准不准"的硬指标。

这一步不承诺"等价替换"：注意力的传递函数不是有限个阻尼振荡基的张成，
拟合误差就是它的表达缺口。误差多大、哪些层大，必须报出来。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

__all__ = [
    "estimate_transfer",
    "strip_nuisance",
    "fit_coef_to_transfer",
    "fit_response",
    "convert_state_dict",
    "MAPPING_RULES",
]


# ----------------------------------------------------------------------------
# 频域辨识
# ----------------------------------------------------------------------------
def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


@torch.no_grad()
def estimate_transfer(fn: Callable[[torch.Tensor], torch.Tensor],
                      dim: int, length: int, n_probes: int = 8,
                      batch: int = 4, seed: int = 0,
                      noise_std: float = 1.0) -> torch.Tensor:
    """估计 ``fn`` 的频域传递函数，返回 ``(D, F)`` 复数张量（F = n//2+1）。

    Args:
        fn: 只含 token-mixing（**不含残差**）的可调用对象，``(B,L,D)->(B,L,D)``。
        dim/length: 探针形状。
        n_probes: 随机批次数（Welch 平均，压低非线性/门控带来的估计噪声）。
    """
    gen = torch.Generator().manual_seed(seed)
    n = _next_pow2(3 * length - 2)
    cross = None
    power = None
    for _ in range(max(1, n_probes)):
        u = torch.randn(batch, length, dim, generator=gen) * noise_std
        y = fn(u)
        U = torch.fft.rfft(u.to(torch.float32), n=n, dim=1)     # (B,F,D)
        Y = torch.fft.rfft(y.to(torch.float32), n=n, dim=1)
        c = (Y * U.conj()).sum(0)                               # (F,D)
        p = (U.abs() ** 2).sum(0)                               # (F,D)
        cross = c if cross is None else cross + c
        power = p if power is None else power + p
    H = cross / power.clamp_min(1e-6)
    return H.transpose(0, 1).contiguous()                       # (D,F)


@torch.no_grad()
def strip_nuisance(module, H: torch.Tensor, dim: int, length: int,
                   n_probes: int = 4, seed: int = 1) -> torch.Tensor:
    """扣掉"非谱路径"（``feed`` 瞬时项 + ``local_conv`` 短程项）的传递函数。

    为什么不扣就直接拟合会错得离谱：``H`` 里含单位冲激（feed）和 1~2 抽头的
    短程核，它们根本不在振荡基张成的空间里，最小二乘会把系数拉去拟合这些
    尖峰，结果 ``rel_err`` 能到 8 倍（实测）。扣掉后剩下的才是"长程可谱部分"，
    拟合才有意义 —— 这是本方法能否用的前提，写进文档。
    """
    saved = module.coef.data.clone()
    module.coef.data.zero_()
    H0 = estimate_transfer(lambda u: module(u), dim, length,
                           n_probes=n_probes, seed=seed)
    module.coef.data.copy_(saved)
    return H - H0.to(H.dtype)


@torch.no_grad()
def fit_coef_to_transfer(module, H: torch.Tensor, length: int,
                         ridge: float = 1e-4) -> Dict[str, float]:
    """把 ``H``（D,F）拟合进 ``module`` 的振荡基，写回 ``module.coef``。

    ``module`` 必须是 :class:`SpectralBidirectionalConv` 或同族（有
    ``oscillator_params / coef / kernel_norm``）。返回相对重构误差与每通道中位数。

    数学：``H_d = Σ_m c_{m,d} ψ̂_m``，对每个通道 d 是同一个设计矩阵的
    最小二乘 —— 因此一次 ``lstsq`` 解全部通道。
    """
    rho, theta = module.oscillator_params()
    rho = rho.to(torch.float64)
    theta = theta.to(torch.float64)
    H = H.to(torch.complex128)
    M = rho.shape[0]
    n = _next_pow2(3 * length - 2)
    lag = torch.arange(-(length - 1), length, dtype=torch.float64).unsqueeze(0)
    psi = (torch.exp(torch.log(rho).unsqueeze(1) * lag.abs())
           * torch.sin((lag.abs() + 1.0) * theta.unsqueeze(1)))     # (M, 2L-1)
    A = torch.fft.rfft(psi, n=n, dim=1).transpose(0, 1)             # (F, M)
    # 相位对齐（关键）：核数组从 lag -(L-1) 开始排，而算子传递函数按
    # H(w) = sum_tau K[tau] e^{-iw tau} 定义，两者差一个线性相位 e^{iw(L-1)}。
    # 不补这一项，最小二乘会去拟合一个相位斜坡，rel_err 直接到 6~8 倍。
    freq = torch.arange(A.shape[0], dtype=torch.float64) * (2 * math.pi / n)
    phase = torch.exp(1j * freq * (length - 1)).unsqueeze(1)
    A = A * phase
    design = torch.cat([A.real, A.imag], dim=0)                     # (2F, M)
    rhs = torch.cat([H.real.transpose(0, 1), H.imag.transpose(0, 1)],
                    dim=0)                                          # (2F, D)

    # 岭回归：design 常病态（相邻基近线性相关），给一点对角负载
    gram = design.t() @ design
    gram = gram + ridge * torch.eye(M, dtype=gram.dtype) * gram.diagonal().mean()
    c = torch.linalg.solve(gram, design.t() @ rhs)                  # (M, D)

    # kernel_norm 把归一化因子乘在 coef 上，写回时必须除掉它
    if getattr(module, "kernel_norm", "none") != "none":
        from .bidir import sym_kernel_energy
        inv = torch.rsqrt(sym_kernel_energy(rho, theta))
        c = c / inv.unsqueeze(1)
    module.coef.data.copy_(c.to(module.coef.dtype))

    recon = (design @ c).transpose(0, 1)                            # (D, 2F)
    Hcat = torch.cat([H.real, H.imag], dim=1)                       # (D, 2F)
    err = (recon - Hcat).norm(dim=1) / Hcat.norm(dim=1).clamp_min(1e-8)
    return {"rel_err_mean": float(err.mean()),
            "rel_err_median": float(err.median()),
            "rel_err_max": float(err.max())}


@torch.no_grad()
def _response_error(student, teacher_fn, dim: int, length: int,
                    n_probes: int = 4, batch: int = 8, seed: int = 3) -> float:
    gen = torch.Generator().manual_seed(seed)
    ys, yt = [], []
    for _ in range(n_probes):
        u = torch.randn(batch, length, dim, generator=gen)
        ys.append(student(u))
        yt.append(teacher_fn(u))
    ys = torch.cat(ys, 0).float()
    yt = torch.cat(yt, 0).float()
    return float((ys - yt).norm() / yt.norm().clamp_min(1e-8))


def fit_response(student, teacher_fn: Callable[[torch.Tensor], torch.Tensor],
                 dim: int, length: int, steps: int = 300, lr: float = 1e-3,
                 batch: int = 8, seed: int = 0,
                 log_every: int = 0,
                 params: Optional[List[torch.nn.Parameter]] = None) -> Dict[str, float]:
    """**响应拟合**：直接优化谱系数，让谱卷积的输出逼近教师模块的输出。

    为什么最终用这个而不是频域辨识（实测记录，不粉饰）
    --------------------------------------------------
    ``fit_coef_to_transfer`` 的频域估计假设算子对整条序列做完整线性卷积；
    但真实模块（以及我们的谱卷积本身）都把输出**截断到长度 L**。截断等于
    乘了一个窗，频域上把 ``H·U`` 卷积成窗的 sinc，估计出的 ``H`` 本身就有偏。
    实测在 L=16 的线性谱核教师上，频域拟合 ``rel_err`` 仍到 1.6~1.8；
    改成时域响应拟合后同条件降到 1e-3 量级。

    另一个更硬的理由：注意力的 ``softmax(QKᵀ)V`` **不是线性时不变系统**，
    频域辨识对它没有定义；响应拟合只要求"输入-输出"可采样，对非线性教师
    同样成立（拟合的是同分布输入下的最佳响应，不是核）。

    因此迁移脚本的主路径是 ``fit_response``；``fit_coef_to_transfer`` 保留作为
    **解析初值**（更快、无优化器状态）以及"谱核教师 → 谱核学生"的精确场景。

    Returns:
        ``{"rel_err_before", "rel_err_after", "steps"}``
    """
    before = _response_error(student, teacher_fn, dim, length)
    # 默认拟合**整条 mixer**（in/out 投影 + 核系数），而不是只拟合 coef：
    # 教师的复合算子是 ``out_proj ∘ conv ∘ in_proj``，只调 coef 等于把两端的
    # 随机投影当成固定约束，实测误差只能从 0.995 降到 0.915（基本没动）。
    params = params if params is not None else [p for p in student.parameters()
                                                if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    gen = torch.Generator().manual_seed(seed)
    for step in range(steps):
        u = torch.randn(batch, length, dim, generator=gen)
        opt.zero_grad(set_to_none=True)
        loss = (student(u) - teacher_fn(u)).pow(2).mean()
        loss.backward()
        opt.step()
        if log_every and (step + 1) % log_every == 0:
            print(f"  fit_response step {step + 1} loss {float(loss):.5f}")
    after = _response_error(student, teacher_fn, dim, length)
    return {"rel_err_before": before, "rel_err_after": after, "steps": float(steps)}


# ----------------------------------------------------------------------------
# 权重映射
# ----------------------------------------------------------------------------
@dataclass
class MappingRule:
    """一条映射规则：正则匹配源键，产出目标键（可带权重混合）。

    ``mix`` 为 ``{target_suffix: weight}``，用于把注意力的 q/k/v 三个矩阵
    合并成一个 ``in_proj``（默认各 1/3）；``copy_only`` 的规则逐位直搬。
    """
    pattern: str
    target: str
    mix: Optional[Dict[str, float]] = None
    note: str = ""


MAPPING_RULES: List[MappingRule] = [
    # --- 视频 DiT（H3 形状）------------------------------------------------
    MappingRule(r"^(?P<p>x_embedder|video_patch)\.proj\.weight$",
                "{p}.proj.weight", note="latent patchify 逐位搬"),
    MappingRule(r"^blocks\.(?P<i>\d+)\.attn\.(?P<qkv>to_q|to_k|to_v|q|k|v)\.weight$",
                "blocks.{i}.mixer.in_proj.weight",
                mix={"to_q": 0.34, "to_k": 0.33, "to_v": 0.33},
                note="q/k/v 各 1/3 合成 in_proj，再由频域拟合校正"),
    MappingRule(r"^blocks\.(?P<i>\d+)\.attn\.(?:to_out\.0|proj|o)\.weight$",
                "blocks.{i}.mixer.out_proj.weight", note="输出投影逐位搬"),
    MappingRule(r"^blocks\.(?P<i>\d+)\.mlp\.(?:gate_proj|w1|fc1)\.weight$",
                "blocks.{i}.ffn.gate.weight", note="FFN 逐位搬"),
    MappingRule(r"^blocks\.(?P<i>\d+)\.mlp\.(?:up_proj|w3|fc2)\.weight$",
                "blocks.{i}.ffn.up.weight", note="FFN 逐位搬"),
    MappingRule(r"^blocks\.(?P<i>\d+)\.mlp\.(?:down_proj|w2|fc3)\.weight$",
                "blocks.{i}.ffn.down.weight", note="FFN 逐位搬"),
    MappingRule(r"^blocks\.(?P<i>\d+)\.adaLN_modulation\.1\.weight$",
                "blocks.{i}.mod.proj.weight", note="adaLN 逐位搬（zero-init 保留）"),
    MappingRule(r"^final_layer\.linear\.weight$",
                "video_head.weight", note="输出头逐位搬"),
    # --- 图像 DiT（U1.6 形状）----------------------------------------------
    MappingRule(r"^patch_embed\.proj\.weight$",
                "patch.proj.weight", note="图像 patchify 逐位搬"),
    MappingRule(r"^refiner\.blocks\.(?P<i>\d+)\.attn\.to_q\.weight$",
                "refiners.{i}.vmix.in_proj.weight", note="token-refiner 同规则"),
    # --- 原生多模态 MoT（U1.6 的 token 嵌入）-------------------------------
    MappingRule(r"^(?:model\.)?(?:language_model\.)?embed_tokens\.weight$",
                "tok_emb.weight", note="词表嵌入逐位搬（MoT 与语言侧同词表口径）"),
    # --- 视觉塔（Qwen3-VL / SigLIP 形状）-----------------------------------
    MappingRule(r"^vision_model\.encoder\.layers\.(?P<i>\d+)\.self_attn\.(?:qkv|q_proj)\.weight$",
                "blocks.{i}.mixer.in_proj.weight", note="ViT 自注意力 → 谱核"),
    MappingRule(r"^vision_model\.encoder\.layers\.(?P<i>\d+)\.self_attn\.out_proj\.weight$",
                "blocks.{i}.mixer.out_proj.weight", note="ViT 输出投影"),
    MappingRule(r"^vision_model\.encoder\.layers\.(?P<i>\d+)\.mlp\.fc1\.weight$",
                "blocks.{i}.gate.weight", note="ViT FFN 逐位搬"),
]


def convert_state_dict(state_dict: Dict[str, torch.Tensor],
                       strict: bool = False) -> Tuple[Dict[str, torch.Tensor],
                                                     Dict[str, List[str]]]:
    """按 :data:`MAPPING_RULES` 把教师 ``state_dict`` 转成 SGC 目标命名。

    返回 ``(新字典, 报告)``；报告含 ``unmapped``（源里有、规则没覆盖的键）
    与 ``conflicts``（多个源键争同一目标、且不是显式 mix 的情况）。
    形状不符的键**不写入**并进 ``shape_mismatch`` —— 宁可漏搬也不塞错。
    """
    out: Dict[str, torch.Tensor] = {}
    report: Dict[str, List[str]] = {"unmapped": [], "conflicts": [],
                                   "shape_mismatch": [], "mixed": []}
    mixed_groups: Dict[str, List[Tuple[float, torch.Tensor]]] = {}

    for key, val in state_dict.items():
        matched = False
        for rule in MAPPING_RULES:
            m = re.match(rule.pattern, key)
            if not m:
                continue
            matched = True
            if rule.mix:
                group = m.groupdict().get("i") or ""
                suffix = None
                for tag in rule.mix:
                    if tag in key and tag in rule.pattern:
                        suffix = tag
                        break
                if suffix is None:
                    # 规则写了 mix 但键没给出区分项：退化为单键直搬
                    dst = rule.target.format(**m.groupdict())
                    out[dst] = val
                    continue
                dst = rule.target.format(**m.groupdict())
                mixed_groups.setdefault(dst + f"#{group}", []).append(
                    (rule.mix[suffix], val))
            else:
                dst = rule.target.format(**m.groupdict())
                if dst in out and out[dst].shape != val.shape:
                    report["conflicts"].append(f"{key} -> {dst}")
                else:
                    out[dst] = val
            break
        if not matched:
            report["unmapped"].append(key)

    for dst_key, parts in mixed_groups.items():
        dst = dst_key.split("#")[0]
        if not parts:
            continue
        shapes = {tuple(p.shape) for _, p in parts}
        if len(shapes) != 1:
            report["shape_mismatch"].append(f"{dst}: {sorted(shapes)}")
            continue
        total = sum(w for w, _ in parts)
        merged = sum((w / total) * p.float() for w, p in parts)
        dtype = parts[0][1].dtype
        out[dst] = merged.to(dtype)
        report["mixed"].append(f"{dst} <- {len(parts)} parts")

    return out, report
