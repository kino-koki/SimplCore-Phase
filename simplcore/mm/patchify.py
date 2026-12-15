# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""多模态 patchify / unpatchify：把像素或 latent 变成谱卷积能处理的 token 网格.

三套接口分别对齐两个目标模型的真实 latent 规格（数值见 ``specs.py``）：

* :class:`VideoPatchify` —— MiniMax-H3：视频 latent ``24`` 通道，patch ``(1,2,2)``，
  时间维 ``4×`` 压缩；输出 token 网格 ``(T', H', W')`` 交给
  :class:`simplcore.mm.bidir.SpectralConv3D`；
* :class:`AudioPatchify` —— H3：音频 latent ``32`` 通道、40 Hz latent 帧率，
  用 ``k=2, stride=2`` 折半后与视频 token 拼进同一条序列（H3 正是"音视频
  latent 展平成一条长序列一起去噪"）；
* :class:`ImagePatchify` —— SenseNova-U1.6 / 视觉塔：图像 latent 或像素
  patch 化，``k=2`` 或 ``k=16``。

所有 patchify 都是**无位置表**的：位置由谱核与网格索引表达（与 SGC 一致），
因此改变分辨率不需要插值位置嵌入 —— 这一点对 2K 直出（H3-Regenerate-2K）
和任意宽高比是结构性收益。
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

__all__ = [
    "VideoPatchify",
    "AudioPatchify",
    "ImagePatchify",
    "VisionPatchEmbed",
]


class VideoPatchify(nn.Module):
    """视频 latent ``(B, C, T, H, W)`` → tokens ``(B, N, dim)`` + grid。

    Args:
        in_channels: latent 通道数（H3 = 24）。
        dim: 输出宽度。
        patch: ``(pt, ph, pw)``，H3 为 ``(1, 2, 2)``。
    """

    def __init__(self, in_channels: int, dim: int,
                 patch: Tuple[int, int, int] = (1, 2, 2)) -> None:
        super().__init__()
        self.patch = tuple(int(p) for p in patch)
        self.in_channels = int(in_channels)
        self.proj = nn.Conv3d(in_channels, dim, kernel_size=self.patch,
                              stride=self.patch, bias=True)
        self.out_dim = int(dim)
        self.patch_volume = self.patch[0] * self.patch[1] * self.patch[2]

    def forward(self, latent: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
        if latent.dim() != 5:
            raise ValueError(f"expect (B,C,T,H,W), got {tuple(latent.shape)}")
        h = self.proj(latent)                       # (B, dim, T', H', W')
        B, D, T, H, W = h.shape
        tokens = h.reshape(B, D, T * H * W).transpose(1, 2).contiguous()
        return tokens, (T, H, W)

    def unpatchify(self, tokens: torch.Tensor, grid: Tuple[int, int, int]) -> torch.Tensor:
        """tokens ``(B, N, C*pt*ph*pw)`` → latent ``(B, C, T, H, W)``。"""
        T, H, W = grid
        B, N, _ = tokens.shape
        if N != T * H * W:
            raise ValueError(f"{N} tokens != grid {grid}")
        pt, ph, pw = self.patch
        h = tokens.reshape(B, T, H, W, self.in_channels, pt, ph, pw)
        h = h.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        return h.reshape(B, self.in_channels, T * pt, H * ph, W * pw)


class AudioPatchify(nn.Module):
    """音频 latent ``(B, C, Ta)`` → tokens ``(B, Ta/stride, dim)``。"""

    def __init__(self, in_channels: int = 32, dim: int = 512,
                 kernel_size: int = 2, stride: int = 2) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.proj = nn.Conv1d(in_channels, dim, kernel_size=kernel_size,
                              stride=stride, bias=True)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        if latent.dim() != 3:
            raise ValueError(f"expect (B,C,Ta), got {tuple(latent.shape)}")
        return self.proj(latent).transpose(1, 2).contiguous()

    def unpatchify(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens ``(B, N, C*k)`` → latent ``(B, C, N*k)``（k=stride，无重叠，直接重排）。

        用重排而不是 ``conv_transpose1d``：``Conv1d(k=stride, stride=stride)`` 是
        无重叠分块，逆变换就是维度拆分重排，转置卷积只会把这一步写复杂。
        """
        B, N, CK = tokens.shape
        if CK % self.in_channels != 0:
            raise ValueError(f"{CK} cannot be split into {self.in_channels} channels")
        k = CK // self.in_channels
        h = tokens.reshape(B, N, k, self.in_channels).permute(0, 3, 1, 2)
        return h.reshape(B, self.in_channels, N * k)


class ImagePatchify(nn.Module):
    """图像 ``(B, C, H, W)`` → tokens ``(B, (H/p)(W/p), dim)``。"""

    def __init__(self, in_channels: int, dim: int, patch: int = 2) -> None:
        super().__init__()
        self.patch = int(patch)
        self.in_channels = int(in_channels)
        self.proj = nn.Conv2d(in_channels, dim, kernel_size=patch, stride=patch)

    def forward(self, latent: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        if latent.dim() != 4:
            raise ValueError(f"expect (B,C,H,W), got {tuple(latent.shape)}")
        h = self.proj(latent)                       # (B, dim, H', W')
        B, D, H, W = h.shape
        return h.reshape(B, D, H * W).transpose(1, 2).contiguous(), (H, W)

    def unpatchify(self, tokens: torch.Tensor, grid: Tuple[int, int]) -> torch.Tensor:
        H, W = grid
        B = tokens.shape[0]
        h = tokens.reshape(B, H, W, self.in_channels, self.patch, self.patch)
        h = h.permute(0, 3, 1, 4, 2, 5).contiguous()
        return h.reshape(B, self.in_channels, H * self.patch, W * self.patch)


class VisionPatchEmbed(ImagePatchify):
    """ViT 塔的 patch embed：patch 化 + LayerNorm（与 Qwen3-VL / SigLIP 同构）。

    Qwen3-VL 用 ``patch=16``、两层 MLP 投影；这里保留同一形状约定，
    便于把它的 ``patch_embed.proj`` 权重逐位搬进来（只换后面的 token mixer）。
    """

    def __init__(self, in_channels: int = 3, dim: int = 1024, patch: int = 16) -> None:
        super().__init__(in_channels, dim, patch)
        self.norm = nn.LayerNorm(dim)

    def forward(self, latent: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        tokens, grid = super().forward(latent)
        return self.norm(tokens), grid
