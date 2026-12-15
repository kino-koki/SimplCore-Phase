# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""SGC 视觉编码器 —— 替换 ViT 塔里的自注意力（迁移用）。

被替换的对象有两类，形状不同但处理方式一致：

* SenseNova-Loop-9B 的视觉塔（27 层 ViT，约 0.92B，此前**没有**迁进 SGC 主干）；
* MiniMax-H3 的 ``H3-Encoder``（基于 Qwen3-VL-32B 的多模态文本编码器，
  出 5120 维条件）。

一块一块换，不动的部分逐位保留：patch embed（Conv2d）、LayerNorm、FFN、
最终投影、以及所有非 token-mixing 的 norm/bias。换掉的只有
``attn.qkv / attn.proj`` —— 它们被 :class:`SpectralConv3D`（T=1 退化为 2D）
接管，参数用 ``convert.estimate_and_fit`` 的频域辨识初始化。

为什么图像 patch 网格不用 MM-RoPE：SGC 的相位在核里，网格形状只影响
各轴核的长度，换分辨率不需要重算位置插值。
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from ..core.arch.sgc import make_norm
from .bidir import SpectralConv3D
from .patchify import VisionPatchEmbed

__all__ = ["SGCVisionEncoder", "SGCVisionConfig"]


class SGCVisionConfig:
    """默认值贴近 Qwen3-VL 的 ViT（dim 1024 / 24 层 / patch 16 / ffn 4096）。"""

    def __init__(self, dim: int = 1024, depth: int = 24, ffn: int = 4096,
                 patch: int = 16, in_channels: int = 3,
                 num_bases: int = 32, local_kernel: int = 3,
                 norm: str = "rmsnorm", eps: float = 1e-6,
                 out_dim: Optional[int] = None) -> None:
        self.dim = dim
        self.depth = depth
        self.ffn = ffn
        self.patch = patch
        self.in_channels = in_channels
        self.num_bases = num_bases
        self.local_kernel = local_kernel
        self.norm = norm
        self.eps = eps
        self.out_dim = out_dim


class _VBlock(nn.Module):
    def __init__(self, cfg: SGCVisionConfig) -> None:
        super().__init__()
        self.mixer = SpectralConv3D(cfg.dim, num_bases=cfg.num_bases,
                                    decay_max=(64.0, 64.0, 64.0),
                                    local_kernel=cfg.local_kernel,
                                    norm=cfg.norm, eps=cfg.eps, residual=False)
        self.norm2 = make_norm(cfg.norm, cfg.dim, cfg.eps)
        self.gate = nn.Linear(cfg.dim, cfg.ffn, bias=False)
        self.up = nn.Linear(cfg.dim, cfg.ffn, bias=False)
        self.down = nn.Linear(cfg.ffn, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor, grid: Tuple[int, int, int]) -> torch.Tensor:
        x = x + self.mixer(x, grid)
        h = self.norm2(x)
        return x + self.down(torch.nn.functional.silu(self.gate(h)) * self.up(h))


class SGCVisionEncoder(nn.Module):
    """``pixels (B,3,H,W) -> features (B, P, dim|out_dim)``，全谱卷积。"""

    def __init__(self, cfg: SGCVisionConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.patch_embed = VisionPatchEmbed(cfg.in_channels, cfg.dim, cfg.patch)
        self.blocks = nn.ModuleList([_VBlock(cfg) for _ in range(cfg.depth)])
        self.norm = make_norm(cfg.norm, cfg.dim, cfg.eps)
        self.proj = (nn.Linear(cfg.dim, cfg.out_dim, bias=False)
                     if cfg.out_dim else nn.Identity())

    def forward(self, pixels: torch.Tensor, keep_grid: bool = False):
        x, (H, W) = self.patch_embed(pixels)
        # T=1 的 3D 谱卷积 = 2D（时间轴长度 1，核退化，不浪费算力）
        grid = (1, H, W)
        for blk in self.blocks:
            x = blk(x, grid)
        x = self.norm(x)
        out = self.proj(x)
        return (out, (H, W)) if keep_grid else out
