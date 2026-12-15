# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""条件调制（adaLN）与跨模态条件通路 —— SGC 原生替代 cross-attention.

DiT 家族（MiniMax-H3、SenseNova-U1.6）用两种注意力：

1. **self-attention**：latent 内部 token 互看 → SimplCore 用双向谱卷积替换；
2. **cross-attention**：latent 去查文本编码器（H3 的 text cond 5120 维；
   U1.6 的图文交错条件）。

第 2 条不能直接"换成卷积"，但也不需要 QKV 打分。SGC 的注入通道有两条，
都已实现并写清语义：

* :class:`AdaLNModulation` —— 逐样本仿射（shift/scale/gate），条件向量
  ``c`` 经 ``SiLU + Linear`` 变成 ``6*D``，zero-init 使模块起步等于恒等。
  这是 DiT 的标准做法，保留原模型行为，**迁移时逐位搬权重**；
* :class:`SpectralCondMixer` —— 任务级核读出偏移：``c`` 经低秩映射成
  ``Δcoef (M, D)``，直接加在振荡基读出系数上，等价于"条件改变了卷积核本身"。
  它是 cross-attention 的 SGC 原生对应物：跨模态信息进入**核**，不进打分。

诚实边界：``Δcoef`` 是**批共享**的（一个 prompt / 一个时间步桶一份），
不做逐样本核；逐样本语义由 adaLN 承担。若强行逐样本物化核，内存是
``B × (2L-1) × D``，2K 视频网格直接爆，故明确不做。
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "TimestepEmbedding",
    "CondPool",
    "AdaLNModulation",
    "SpectralCondMixer",
]


class TimestepEmbedding(nn.Module):
    """扩散时间步 → 条件向量：sinusoidal 编码 + 2 层 MLP（SiLU）。"""

    def __init__(self, cond_dim: int = 512, freq_dim: int = 256,
                 max_period: float = 10000.0) -> None:
        super().__init__()
        self.freq_dim = int(freq_dim)
        self.max_period = float(max_period)
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, cond_dim, bias=True),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim, bias=True),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: (B,) 的连续时间（flow matching 用 [0,1]）→ (B, cond_dim)。"""
        half = self.freq_dim // 2
        device = t.device
        freqs = torch.exp(-math.log(self.max_period) *
                          torch.arange(half, device=device, dtype=torch.float32) / half)
        args = t.float().reshape(-1, 1) * freqs.reshape(1, -1) * (2 * math.pi)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)   # (B, freq_dim)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class CondPool(nn.Module):
    """把文本/参考图条件 token 池化成一句条件向量，**不用注意力**。

    ``(B, S, cond_in) -> (B, cond_out)``：局部 1D 卷积（k=3）→ mean+max 池化 →
    MLP。用卷积而不是池化直连，是为了让相邻 token 的局部搭配（"红色"+"跑车"）
    在池化前先混合一次；这是 cross-attention 之外最省的"读条件"方式。
    """

    def __init__(self, cond_in: int, cond_out: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(cond_in, cond_out, kernel_size=3, padding=1)
        self.proj = nn.Sequential(
            nn.Linear(2 * cond_out, cond_out, bias=True),
            nn.SiLU(),
            nn.Linear(cond_out, cond_out, bias=True),
        )

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        if cond.dim() == 2:
            cond = cond.unsqueeze(1)
        h = F.silu(self.conv(cond.transpose(1, 2)).transpose(1, 2))     # (B,S,C)
        pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
        return self.proj(pooled)


class AdaLNModulation(nn.Module):
    """adaLN-zero：``c -> (shift, scale, gate) × 2``，zero-init 起步恒等。

    返回 6 个 ``(B, D)`` 张量，顺序与 DiT 惯例一致：
    ``shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp``。

    zero-init 的意义（保持与 H3 / U1.6 一致）：初始化时 ``gate=0``，整个块
    输出为 0，残差流从恒等开始，深层堆叠不会一上来就把信号放爆。
    """

    def __init__(self, dim: int, cond_dim: int, chunks: int = 6) -> None:
        super().__init__()
        self.chunks = int(chunks)
        self.dim = int(dim)
        self.act = nn.SiLU()
        self.proj = nn.Linear(cond_dim, chunks * dim, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, cond: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        dtype = self.proj.weight.dtype
        h = self.proj(self.act(cond.to(dtype)))
        return tuple(h.chunk(self.chunks, dim=-1))


class SpectralCondMixer(nn.Module):
    """条件 → 核读出偏移 ``Δcoef (M, D)``（cross-attention 的 SGC 原生替代）。

    ``c (B, cond_dim) -> Δcoef (M, D)``，zero-init（起步等于纯无条件核）。
    低秩瓶颈 ``rank`` 是刻意的：条件只允许改"哪些振荡基被强调"，
    不允许逐通道重写整个核 —— 后者在 9B 规模上等于把 text encoder 塞进卷积，
    参数和泛化都会失控。
    """

    def __init__(self, num_bases: int, dim: int, cond_dim: int,
                 rank: int = 16) -> None:
        super().__init__()
        self.num_bases = int(num_bases)
        self.dim = int(dim)
        self.down = nn.Linear(cond_dim, rank, bias=False)
        self.up = nn.Linear(rank, num_bases * dim, bias=False)
        nn.init.zeros_(self.up.weight)
        nn.init.normal_(self.down.weight, std=0.02)

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        """返回批共享的 ``(M, D)``（对 batch 取平均，语义是"这一批的条件"）。"""
        h = self.up(self.down(cond.float()))
        return h.mean(dim=0).reshape(self.num_bases, self.dim)
