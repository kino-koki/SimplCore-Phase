# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""身份微调的**成本与约束**：让"写进权重"变成可执行的配置，而不是口号.

三件事：

1. :func:`sft_cost` —— 不同微调范围的可训练参数量、优化器显存、检查点体积。
   9B 全参微调在单卡上是算不过来的（Adam 状态就要 100GB+），必须挑范围。
2. :func:`consistency_kl` —— 同一事实、不同句式的两份前向，next-token 分布
   要一致。这是把"事实"从表层 n-gram 压到表征里的关键约束：只做 CE 时模型
   完全可以记住字面；加上一致性约束后，两种说法的内部状态被拉到一起，
   换句式时才不会崩。
3. :func:`scope_guard` —— 微调范围的硬约束。文本主干必须仍是 SGC；身份
   训练**不允许**动波场/视觉塔（那会把上一轮的视觉对齐成果搅乱）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = ["ScopeCost", "sft_cost", "consistency_kl", "scope_guard", "SCOPES"]


@dataclass
class ScopeCost:
    scope: str
    trainable: int
    total: int
    optimizer_GB: float
    ckpt_GB: float          # 只存可训练参数 + 头
    note: str = ""

    @property
    def ratio(self) -> float:
        return self.trainable / max(1, self.total)

    def as_dict(self) -> Dict[str, object]:
        return {"scope": self.scope, "trainable": self.trainable,
                "total": self.total, "ratio": round(self.ratio, 4),
                "optimizer_GB": round(self.optimizer_GB, 2),
                "ckpt_GB": round(self.ckpt_GB, 2), "note": self.note}


# 微调范围：名字 → (说明, 估算函数)
SCOPES = ("embed_lmhead", "last_k", "lora", "full")


def sft_cost(total_params: float, vocab: int = 248320, hidden: int = 4096,
             layers: int = 32, scope: str = "embed_lmhead", k: int = 4,
             lora_rank: int = 16, lora_targets: int = 4, with_embed: bool = True,
             adam_bytes: float = 8.0, weight_bytes: float = 2.0) -> ScopeCost:
    """按范围算微调成本（保守估计：Adam bf16 混合精度 8 字节/可训练参数）.

    ``vocab`` 默认 248320 —— 这是从真权重头读出来的词表大小（不是猜 152k），
    词表侧微调的成本因此比"常识估算"高一倍多：embed+lm_head = 2.03B 参数.
    

    ``lora_targets``：每层挂 LoRA 的线性层数（q/k/v/o 视作 4）。
    """
    embed = int(vocab * hidden) if with_embed else 0
    if scope == "embed_lmhead":
        trainable = int(embed * 2) if with_embed else 0  # 输入嵌入 + 输出头
        note = "只动词表侧：最省，适合把身份词绑到固定 token 路径"
    elif scope == "last_k":
        per_layer = 12 * hidden * hidden              # 粗估：SGC 核 + FFN + 投影
        trainable = int(embed * 2 + k * per_layer)
        note = f"词表 + 最后 {k} 层：兼顾表达力与显存"
    elif scope == "lora":
        per = layers * lora_targets * 2 * lora_rank * hidden
        trainable = int(per + (embed if with_embed else 0))
        note = f"LoRA r={lora_rank} × {lora_targets} 层/层：显存最友好，可多轮叠加"
    elif scope == "full":
        trainable = int(total_params)
        note = "全参：单卡不可行（优化器状态约 8× 参数量）"
    else:
        raise ValueError(f"unknown scope {scope!r} (choose from {SCOPES})")
    return ScopeCost(scope=scope, trainable=trainable, total=int(total_params),
                     optimizer_GB=trainable * adam_bytes / 1e9,
                     ckpt_GB=trainable * weight_bytes / 1e9, note=note)


def consistency_kl(logits_a, logits_b, mask=None, temperature: float = 1.0):
    """两组前向的对称 KL（同事实、不同说法）.

    调用方负责把"同一事实的两种说法"喂进同一个模型；这里只算分布距离。
    返回标量张量，可直接按 ``loss = ce + λ * kl`` 加进总损失。
    """
    import torch
    import torch.nn.functional as F
    ta = (logits_a / temperature).log_softmax(-1)
    tb = (logits_b / temperature).log_softmax(-1)
    pa, pb = ta.exp(), tb.exp()
    kl = (pa * (ta - tb)).sum(-1) + (pb * (tb - ta)).sum(-1)
    if mask is not None:
        kl = kl * mask
        return kl.sum() / mask.sum().clamp_min(1.0)
    return kl.mean()


def scope_guard(scope: str, touch_vision: bool = False,
                touch_text_mixer: bool = False) -> List[str]:
    """返回违规项（空列表=合规）。这两条是硬约束，不是建议。"""
    bad: List[str] = []
    if scope not in SCOPES:
        bad.append(f"unknown scope {scope!r}")
    if touch_vision:
        bad.append("identity SFT must not touch the wave/vision tower")
    if touch_text_mixer:
        bad.append("text backbone must stay SGC; do not swap the mixer")
    return bad


def plan(corpus_tokens: int, epochs: int = 3, batch_tokens: int = 8192,
         total_params: float = 8.489e9, scope: str = "lora",
         tokens_per_s: float = 1800.0) -> Dict[str, object]:
    """把语料量换算成训练步数与墙钟时间（按给定吞吐估，不吹）。"""
    steps = math.ceil(corpus_tokens * epochs / max(1, batch_tokens))
    seconds = corpus_tokens * epochs / max(1e-6, tokens_per_s)
    cost = sft_cost(total_params, scope=scope)
    return {"corpus_tokens": corpus_tokens, "epochs": epochs, "steps": steps,
            "estimated_hours": round(seconds / 3600, 2), **cost.as_dict()}
