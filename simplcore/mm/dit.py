# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""SGC 原生 DiT：视频（MiniMax-H3 形状）与图像（SenseNova-U1.6 形状）.

两个模型在原版里都是 **flow-matching 扩散 transformer**，token 混合靠全注意力
（H3 甚至要 8 路序列并行才跑得动 2K/15s）。这里把 token 混合整体换成谱卷积：

===============  ==================================  ==================================
部件              原版（H3 / U1.6）                    本实现（SGC 原生）
===============  ==================================  ==================================
latent 内混合      3D 全注意力（H3）/ 2D 全注意力        3D / 2D 可分离谱卷积（轴分解）
时间步条件         adaLN（6 路 shift/scale/gate）        adaLN —— **逐位保留**
文本条件           cross-attention（cond 5120）          CondPool + adaLN + 核读出偏移
音视频对齐         single-stream 自注意力交替           单流 FFN 通道混合 + 共享 adaLN
位置               MM-RoPE（3D）                         无位置表，相位由各轴核表达
===============  ==================================  ==================================

"单流"的具体落法（这点必须写清，否则会被误读成"音视频各跑各的"）：
每个块里视频 token 走 3D 谱卷积、音频 token 走 1D 双向谱卷积，**然后拼成
一条序列过同一个 FFN**。跨模态信息经由 FFN 的通道混合与共享 adaLN 传递，
而不是经由注意力打分矩阵 —— 这正是替代方案能省掉 O(N²) 的原因。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.arch.sgc import make_norm
from .bidir import SpectralBidirectionalConv, SpectralConv3D
from .modulation import AdaLNModulation, CondPool, SpectralCondMixer, TimestepEmbedding
from .patchify import AudioPatchify, ImagePatchify, VideoPatchify

__all__ = ["VideoDiTConfig", "SGCVideoDiT", "ImageDiTConfig", "SGCImageDiT"]


# ----------------------------------------------------------------------------
# 视频
# ----------------------------------------------------------------------------
@dataclass
class VideoDiTConfig:
    """默认值 = MiniMax-H3 公开结构（``specs.H3`` 里逐项标注来源）。"""
    hidden: int = 5376
    depth: int = 50
    ffn: int = 14336
    video_channels: int = 24
    audio_channels: int = 32
    patch: Tuple[int, int, int] = (1, 2, 2)
    audio_patch: int = 2
    text_dim: int = 5120
    cond_dim: int = 1024
    num_bases: int = 32
    local_kernel: int = 4
    norm: str = "rmsnorm"
    eps: float = 1e-6
    depth_refiner: int = 2        # H3 的 2 层 token-refiner


class _AVBlock(nn.Module):
    """音视频单流块：双路谱卷积 + 共享 FFN + 共享 adaLN。"""

    def __init__(self, cfg: VideoDiTConfig) -> None:
        super().__init__()
        self.vmix = SpectralConv3D(cfg.hidden, num_bases=cfg.num_bases,
                                   decay_max=(64.0, 64.0, 64.0),
                                   local_kernel=3, norm=cfg.norm, eps=cfg.eps,
                                   residual=False)
        self.amix = SpectralBidirectionalConv(cfg.hidden, num_bases=cfg.num_bases,
                                              decay_max=64.0,
                                              local_kernel=cfg.local_kernel,
                                              norm=cfg.norm, eps=cfg.eps,
                                              residual=False)
        self.ffn = _FFN(cfg.hidden, cfg.ffn, cfg.norm, cfg.eps)
        self.mod = AdaLNModulation(cfg.hidden, cfg.cond_dim)
        self.cmix = SpectralCondMixer(cfg.num_bases, cfg.hidden, cfg.cond_dim)

    def forward(self, v: torch.Tensor, a: torch.Tensor, cond: torch.Tensor,
                grid: Tuple[int, int, int]) -> Tuple[torch.Tensor, torch.Tensor]:
        s1, c1, g1, s2, c2, g2 = self.mod(cond)
        cd = self.cmix(cond)
        v = v + g1.unsqueeze(1) * self.vmix(v, grid, mod=(s1, c1))
        a = a + g1.unsqueeze(1) * self.amix(a, coef_delta=cd, mod=(s1, c1))
        cat = self.ffn(torch.cat([v, a], dim=1), mod=(s2, c2))
        nv = v.shape[1]
        v = v + g2.unsqueeze(1) * cat[:, :nv]
        a = a + g2.unsqueeze(1) * cat[:, nv:]
        return v, a


class _FFN(nn.Module):
    def __init__(self, dim: int, hidden: int, norm: str, eps: float) -> None:
        super().__init__()
        self.norm = make_norm(norm, dim, eps=eps)
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x, mod) -> torch.Tensor:
        h = self.norm(x)
        if mod is not None:
            shift, scale = mod
            h = h * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return self.down(F.silu(self.gate(h)) * self.up(h))


class SGCVideoDiT(nn.Module):
    """H3 形状的音视频流匹配 DiT，token 混合全部是谱卷积。"""

    def __init__(self, cfg: VideoDiTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.video_patch = VideoPatchify(cfg.video_channels, cfg.hidden, cfg.patch)
        self.audio_patch = AudioPatchify(cfg.audio_channels, cfg.hidden,
                                         cfg.audio_patch, cfg.audio_patch)
        self.time_embed = TimestepEmbedding(cfg.cond_dim)
        self.text_pool = CondPool(cfg.text_dim, cfg.cond_dim)
        self.blocks = nn.ModuleList([_AVBlock(cfg) for _ in range(cfg.depth)])
        self.refiners = nn.ModuleList([_AVBlock(cfg) for _ in range(cfg.depth_refiner)])
        self.final_mod = AdaLNModulation(cfg.hidden, cfg.cond_dim)
        self.video_head = nn.Linear(cfg.hidden, cfg.video_channels *
                                    cfg.patch[0] * cfg.patch[1] * cfg.patch[2], bias=True)
        self.audio_head = nn.Linear(cfg.hidden, cfg.audio_channels * cfg.audio_patch,
                                    bias=True)
        self.norm_out = make_norm(cfg.norm, cfg.hidden, cfg.eps)

    def _cond(self, t: torch.Tensor, text: Optional[torch.Tensor]) -> torch.Tensor:
        c = self.time_embed(t)
        if text is not None:
            c = c + self.text_pool(text.to(c.dtype))
        return c

    def forward(self, video: torch.Tensor, audio: torch.Tensor, t: torch.Tensor,
                text: Optional[torch.Tensor] = None,
                return_latents: bool = False):
        """video (B,24,T,H,W)、audio (B,32,Ta)、t (B,) → 速度场 (视频, 音频)。"""
        B = video.shape[0]
        cond = self._cond(t, text)
        v, grid = self.video_patch(video)
        a = self.audio_patch(audio)
        for blk in list(self.blocks) + list(self.refiners):
            v, a = blk(v, a, cond, grid)
        s, c, g, _, _, _ = self.final_mod(cond)
        v = self.norm_out(v)
        v = v * (1.0 + c.unsqueeze(1)) + s.unsqueeze(1)
        a = a * (1.0 + c.unsqueeze(1)) + s.unsqueeze(1)
        v_out = self.video_head(v)
        a_out = self.audio_head(a)
        if return_latents:
            return v_out, a_out, (v, a, grid)
        v_lat = self.video_patch.unpatchify(v_out, grid)
        a_lat = self.audio_patch.unpatchify(a_out)
        return v_lat, a_lat


# ----------------------------------------------------------------------------
# 图像（U1.6 形状）
# ----------------------------------------------------------------------------
@dataclass
class ImageDiTConfig:
    """默认值 = SenseNova-U1.6 的视觉合成专家形状（8B 级、MoT 双专家之一）。"""
    hidden: int = 4096
    depth: int = 40          # 由 8B/专家反解（见 specs.U1_6Spec.derivation）
    ffn: int = 11008
    image_channels: int = 16
    patch: int = 2
    text_dim: int = 4096
    cond_dim: int = 1024
    num_bases: int = 32
    local_kernel: int = 4
    norm: str = "rmsnorm"
    eps: float = 1e-6
    ref_tokens: int = 0     # >0 时支持"上一稿图像"作为自修正条件


class SGCImageDiT(nn.Module):
    """U1.6 图像分支：文本/参考图条件 → 速度场；支持原生自修正的第二轮.

    自修正（U1.6 的核心新能力）在本实现里就是**同一组权重跑第二遍**：
    第一遍 ``ref=None`` 出首稿；第二遍把首稿 latent patch 化后**拼进序列**
    （``ref_tokens>0``），条件同时带上原 prompt。没有额外"审图网络"，
    与原版"生成-审阅-修正同一模型"的设计一致。
    """

    def __init__(self, cfg: ImageDiTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.patch = ImagePatchify(cfg.image_channels, cfg.hidden, cfg.patch)
        self.time_embed = TimestepEmbedding(cfg.cond_dim)
        self.text_pool = CondPool(cfg.text_dim, cfg.cond_dim)
        from .blocks import SGCMMBlock
        self.blocks = nn.ModuleList([
            SGCMMBlock(cfg.hidden, cfg.ffn, cond_dim=cfg.cond_dim,
                       num_bases=cfg.num_bases, local_kernel=cfg.local_kernel,
                       norm=cfg.norm, eps=cfg.eps, cross_cond=True)
            for _ in range(cfg.depth)])
        self.final_mod = AdaLNModulation(cfg.hidden, cfg.cond_dim)
        self.norm_out = make_norm(cfg.norm, cfg.hidden, cfg.eps)
        self.head = nn.Linear(cfg.hidden, cfg.image_channels * cfg.patch * cfg.patch)

    def forward(self, latent: torch.Tensor, t: torch.Tensor,
                text: torch.Tensor, ref: Optional[torch.Tensor] = None):
        """latent (B,16,H,W)；ref 为上一稿 latent（同形状，自修正用）。"""
        cond = self.time_embed(t) + self.text_pool(text.to(self.time_embed.mlp[0].weight.dtype))
        x, grid = self.patch(latent)
        if ref is not None:
            r, _ = self.patch(ref)
            x = torch.cat([x, r], dim=1)
        for blk in self.blocks:
            x = blk(x, cond=cond)
        s, c, g, _, _, _ = self.final_mod(cond)
        x = self.norm_out(x) * (1.0 + c.unsqueeze(1)) + s.unsqueeze(1)
        n = grid[0] * grid[1]
        out = self.head(x[:, :n])
        return self.patch.unpatchify(out, grid)
