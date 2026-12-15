# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""多模态块：adaLN 调制的「谱卷积 + SwiGLU」双残差块.

与语言侧 :class:`simplcore.core.model.model.SimplCoreBlock` 的差别只有两处：

1. token 混合器是**双向**谱卷积（扩散/视觉无因果约束，见 ``bidir.py``）；
2. 每个子层前插入 adaLN 调制（时间步 / 文本条件的注入通道），
   并且残差用 ``gate`` 缩放（adaLN-zero 起步为 0，深层堆叠稳定）。

结构（与 DiT 的 ``x = x + gate_msa * attn(adaln(x))`` 一一对应）::

    x = x + gate_msa * mixer( norm(x) * (1 + scale_msa) + shift_msa )
    x = x + gate_mlp * ffn  ( norm(x) * (1 + scale_mlp) + shift_mlp )

注意 ``scale`` 是乘在**归一化之后**的：RMSNorm 会把输入尺度抹掉，先调制再归一
等于没调制 —— 这是把 DiT 的 adaLN 接到 RMSNorm 主干上最容易踩的坑。
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.arch.sgc import make_norm
from .bidir import SpectralBidirectionalConv, SpectralConv3D

__all__ = ["MMSwiGLU", "SGCMMBlock", "build_mm_stack"]


def _gate(g):
    """残差门形状归一：``(B,D) -> (B,1,D)``，标量原样。"""
    if isinstance(g, torch.Tensor) and g.dim() == 2:
        return g.unsqueeze(1)
    return g


class MMSwiGLU(nn.Module):
    """带可选 adaLN 调制的 SwiGLU（无内部残差，残差由块负责）。"""

    def __init__(self, dim: int, hidden: int, norm: str = "rmsnorm",
                 eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = make_norm(norm, dim, eps=eps)
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor,
                mod: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        h = self.norm(x)
        if mod is not None:
            shift, scale = mod
            h = h * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return self.down(F.silu(self.gate(h)) * self.up(h))


class SGCMMBlock(nn.Module):
    """双向谱卷积块（图像 / 视频 / 视觉塔通用）。

    Args:
        dim: 宽度。
        ffn_hidden: FFN 中间维（H3 = 14336，U1.6 视觉专家按 8B 配置）。
        cond_dim: adaLN 条件维（None 表示无调制，纯编码器用）。
        num_bases / decay_max / local_kernel: 谱核超参。
        mode: "1d"（序列，图像 latent 拉平后也可用）或 "3d"（视频时空网格）。
        cross_cond: 是否启用 ``SpectralCondMixer``（核读出偏移，任务级条件）。
    """

    def __init__(
        self,
        dim: int,
        ffn_hidden: int,
        cond_dim: Optional[int] = None,
        num_bases: int = 32,
        decay_max: float = 4096.0,
        local_kernel: int = 4,
        norm: str = "rmsnorm",
        eps: float = 1e-6,
        mode: str = "1d",
        cross_cond: bool = False,
    ) -> None:
        super().__init__()
        from .modulation import AdaLNModulation, SpectralCondMixer
        self.mode = mode
        if mode == "3d":
            self.mixer = SpectralConv3D(dim, num_bases=num_bases,
                                        decay_max=(decay_max,) * 3,
                                        local_kernel=local_kernel, norm=norm, eps=eps)
        else:
            self.mixer = SpectralBidirectionalConv(
                dim, num_bases=num_bases, decay_max=decay_max,
                local_kernel=local_kernel, norm=norm, eps=eps, residual=False)
        self.ffn = MMSwiGLU(dim, ffn_hidden, norm=norm, eps=eps)
        self.modulation = AdaLNModulation(dim, cond_dim) if cond_dim else None
        self.cond_mix = (SpectralCondMixer(num_bases, dim, cond_dim)
                         if (cross_cond and cond_dim) else None)
        self.cross_cond = bool(cross_cond and cond_dim)
        # 无调制时（纯编码器）残差门为 1
        self._unit = 1.0

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None,
                grid: Optional[Tuple[int, int, int]] = None) -> torch.Tensor:
        if self.modulation is not None:
            if cond is None:
                raise ValueError("block has adaLN modulation but cond is None")
            s1, c1, g1, s2, c2, g2 = self.modulation(cond)
            mod1, mod2 = (s1, c1), (s2, c2)
        else:
            mod1 = mod2 = None
            g1 = g2 = self._unit

        coef_delta = self.cond_mix(cond) if self.cond_mix is not None else None
        if self.mode == "3d":
            if grid is None:
                raise ValueError("3d block needs grid=(T,H,W)")
            mixed = self.mixer(x, grid)
        else:
            mixed = self.mixer(x, coef_delta=coef_delta, mod=mod1)
        x = x + _gate(g1) * mixed
        h = self.ffn(x, mod=mod2)
        return x + _gate(g2) * h


def build_mm_stack(dim: int, depth: int, ffn_hidden: int,
                   cond_dim: Optional[int], **kw) -> nn.ModuleList:
    return nn.ModuleList([SGCMMBlock(dim, ffn_hidden, cond_dim, **kw)
                          for _ in range(depth)])
