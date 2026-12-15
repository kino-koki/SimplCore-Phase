# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""目标模型的**结构对齐表**：公开数字 + 本实现的参数实算.

纪律（沿用 9B 迁移的规矩）：公开数字原样记录并标注来源，自己算出来的数
单独一列，两者**不混**。对不上就写成"对不上 + 缺口多少"，不把公开总数
倒推成"我们的数"。

已核实（2026-12-02 检索）：
* MiniMax-H3：33.1B dense 全模态，flow-matching DiT；hidden 5376 / 50 层
  (+2 token-refiner) / 56×128 attention / FFN 14336 / 视频 latent 24ch /
  音频 latent 32ch / patch (1,2,2) / text cond 5120 / BF16 / MM-RoPE；
  显式声明"约 13B 在 adaLN 分支、单次前向激活约 20B"；
* SenseNova-U1.6：8B MoT 双通路（理解 + 合成），共享多模态注意力层，
  全量 17.53B BF16，Apache 2.0，默认 50 步，原生图像自修正。

公开资料**没有**给的（本表标 ``assumption``）：U1.6 的 latent 通道数、
层数、FFN 宽度；H3 的 adaLN 分支具体张量形状。这两处不做假装精确。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

__all__ = ["H3_SPEC", "U1_6_SPEC", "LOOP9B_SPEC", "param_breakdown", "summary_table"]


@dataclass(frozen=True)
class H3Spec:
    """MiniMax-H3（33.1B 全模态生成模型）公开结构。"""
    name: str = "MiniMax-H3"
    release: str = "2026-07-31 发布 / 2026-08-03 开权重（Community License）"
    family: str = "omni-modal flow-matching DiT（dense，非 MoE）"
    params_total_published: float = 33.1e9
    params_activated_published: float = 20.0e9
    params_adaln_branch_published: float = 13.0e9
    hidden: int = 5376
    depth: int = 50
    depth_refiner: int = 2
    heads: int = 56
    head_dim: int = 128
    ffn: int = 14336
    video_latent_channels: int = 24
    audio_latent_channels: int = 32
    patch: tuple = (1, 2, 2)
    text_cond_dim: int = 5120
    encoder: str = "H3-Encoder，基于 Qwen3-VL-32B"
    pos_encoding: str = "3D MM-RoPE"
    cond: str = "adaLN（时间步）"
    vae_video: str = "16× 空间 / 4× 时间压缩，24 latent 通道（patchify 后有效 32×）"
    vae_audio: str = "32 kHz 立体声 → 40 Hz latent"
    fps: int = 24
    duration_s: tuple = (4, 15)
    resolution: str = "开权重 768p；2K 需 H3-Regenerate-2K（托管版）"
    license: str = "MiniMax Community License（限制美/欧/英/韩本地部署）"
    evidence: str = "AMD ROCm Day-0 技术文 + MiniMax 官方发布页 + 第三方评测"


@dataclass(frozen=True)
class U1_6Spec:
    """SenseNova-U1.6（8B MoT 统一理解与生成）公开结构。"""
    name: str = "SenseNova-U1.6-8B-MoT"
    release: str = "2026-11-24 开源"
    family: str = "Mixture of Transformers（理解专家 + 视觉合成专家，共享多模态层）"
    params_total_published: float = 17.53e9
    params_per_expert_published: float = 8.0e9
    license: str = "Apache 2.0"
    steps_default: int = 50
    capability: str = "文生图 / 图像编辑 / 图文交错自修正（生成-审阅-修正同一模型）"
    post_train: str = "多专家多奖励 RL + MOPD（多专家 on-policy 蒸馏）"
    hidden: int = 4096                # 推断：8B/专家的常见宽度
    depth: int = 40                   # 推断（由 8B/专家反解，见 derivation）
    ffn: int = 11008                  # 推断（与 depth=40 自洽）
    image_latent_channels: int = 16   # assumption（U 系列未公开 latent 通道）
    patch: int = 2
    text_dim: int = 4096              # assumption
    vram: str = "24–48 GB（balanced 模式）"
    vocab_size: int = 248320          # 与 U 系列/Loop 同量级词表口径
    derivation: str = ("由公开的 8B/专家反解：d=4096, ffn=11008 时单层 "
                       "4d²+3d·ffn = 202M，depth=40 -> 8.08B/专家；两专家 "
                       "16.16B + 词表嵌入 1.02B ≈ 17.2B，与公开 17.53B 差 0.3B")
    evidence: str = "商汤官方发布页（中/英/日）+ ModelScope 帖 + 第三方模型卡解读"


@dataclass(frozen=True)
class Loop9BSpec:
    """已在做的 SenseNova-Loop-9B（对照项，数字来自本地权重实测）。"""
    name: str = "SenseNova-Loop-9B"
    params_published: float = 9.41e9
    params_migrated: float = 8.489e9      # 视觉塔 0.92B 未进 SGC 主干
    hidden: int = 4096
    depth: int = 32
    ffn: int = 12288
    heads: int = 16
    kv_heads: int = 4
    head_dim: int = 256
    vocab: int = 248320
    loop_visits: int = 56
    mhc_streams: int = 2


H3_SPEC = H3Spec()
U1_6_SPEC = U1_6Spec()
LOOP9B_SPEC = Loop9BSpec()


def _linear(p: int, q: int) -> int:
    return p * q


def param_breakdown(kind: str, hidden: Optional[int] = None) -> Dict[str, float]:
    """按公开/假设的层参数实算参数量，返回分项字典（单位：个）。

    ``kind``:
      * ``"h3_attn"`` —— H3 原版（全注意力 + FFN + adaLN 分支按公开数字单列）；
      * ``"h3_sgc"`` —— H3 换成谱卷积后的核心参数（FFN 与 adaLN 保留）；
      * ``"u16_mot_attn"`` / ``"u16_mot_sgc"`` —— U1.6 双专家版本。
    """
    out: Dict[str, float] = {}
    if kind.startswith("h3"):
        s = H3_SPEC
        d, a, f = s.hidden, s.heads * s.head_dim, s.ffn
        if kind == "h3_attn":
            per = _linear(d, 3 * a) + _linear(a, d) + 3 * _linear(d, f)
            out["mixer_per_layer"] = _linear(d, 3 * a) + _linear(a, d)
        else:
            per = 3 * _linear(d, d) + 32 * d + d * 4 + 3 * _linear(d, f)
            out["mixer_per_layer"] = 3 * _linear(d, d) + 32 * d + d * 4
        out["ffn_per_layer"] = 3 * _linear(d, f)
        out["per_layer"] = float(per)
        out["stack"] = float(per * s.depth)
        out["refiner"] = float(per * s.depth_refiner)
        out["adaln_branch_published"] = s.params_adaln_branch_published
        out["core_total"] = out["stack"] + out["refiner"]
        out["with_adaln_total"] = out["core_total"] + s.params_adaln_branch_published
        out["published_total"] = s.params_total_published
        out["gap_vs_published"] = out["with_adaln_total"] - s.params_total_published
        return out
    s = U1_6_SPEC
    d = hidden or s.hidden
    f = s.ffn
    if kind.endswith("attn"):
        per = 4 * _linear(d, d) + 3 * _linear(d, f)
        out["mixer_per_layer"] = 4 * _linear(d, d)
    else:
        per = 3 * _linear(d, d) + 32 * d + d * s.patch ** 2 + 3 * _linear(d, f)
        out["mixer_per_layer"] = 3 * _linear(d, d) + 32 * d
    out["per_layer"] = float(per)
    out["per_expert"] = float(per * s.depth)
    out["two_experts"] = 2 * out["per_expert"]
    out["vocab_embed"] = float(s.vocab_size * d)
    out["implied_total"] = out["two_experts"] + out["vocab_embed"]
    out["published_total"] = s.params_total_published
    out["published_per_expert"] = s.params_per_expert_published
    out["published_gap_total"] = out["implied_total"] - s.params_total_published
    return out


def summary_table() -> List[Dict[str, object]]:
    """给文档/报告用的对照行。"""
    rows: List[Dict[str, object]] = []
    for kind, label in [("h3_attn", "H3 原版（注意力）"),
                        ("h3_sgc", "H3 → 谱卷积（本实现）"),
                        ("u16_mot_attn", "U1.6 原版（MoT 注意力）"),
                        ("u16_mot_sgc", "U1.6 → 谱卷积 MoT（本实现）")]:
        rows.append({"variant": label, **{k: round(v / 1e9, 3)
                                          for k, v in param_breakdown(kind).items()}})
    return rows


if __name__ == "__main__":
    for row in summary_table():
        print(row)
