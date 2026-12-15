# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""让 SenseNova-Loop **原生看视频**：照 LLaVA-OneVision-2-8B-Instruct 的分工重画，
但把每一处注意力换成谱卷积。

参照的那台机器怎么做的（这是设计依据，不是装饰）：

* 视觉塔是 SigLIP-so400m：``dim 1152 / 27 层 / patch 14 / ffn 4304``，
  384² 图 → ``27×27 = 729`` 个 token；
* 图像走"任意分辨率"（切片 + 全局），**视频走另一条更省 token 的路**：抽帧、
  每帧空间池化到约 196 token，再交给语言模型；
* 视觉与语言之间只有一个**两层 MLP**（Linear→GELU→Linear）做投影，
  LLaVA 系列一贯如此——投影层轻，重活留给 LLM。

我们保留这个分工，换掉两处：

1. 视觉塔里的 ViT 自注意力 → :class:`simplcore.mm.encoder.SGCVisionEncoder`
   （SpectralConv3D，T=1 退化为 2D）；
2. 帧与帧之间**没有**注意力可用（原版靠 LLM 的因果注意力跨帧看），所以我们补一个
   :class:`TemporalSGCFusion`：在池化后的 ``(T,14,14)`` 网格上做轴分解谱卷积，
   让"第 3 帧的车"和"第 5 帧的车"在进 LLM 之前就已经对得上。

代价与边界（写清楚，免得被当成"免费"）：

* 轴分解表达不了联合的时空斜向依赖（对角线运动），靠堆层 + FFN 间接补；
* 时间融合在**池化后**的网格上做，是为了把 FLOPs 压到可训范围；代价是细粒度
  运动信息会损失一部分；
* 这台机器的"看"是 8B 级的看：能答"视频里发生了什么、谁先动、大概几步"，
  不承诺读秒级动作细节。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.arch.sgc import make_norm
from .bidir import SpectralConv3D
from .encoder import SGCVisionConfig, SGCVisionEncoder

__all__ = ["VideoVLMConfig", "TemporalSGCFusion", "LoopVideoVLM",
           "LoopVisionAdapter", "VIDEO_TOKEN", "IMAGE_TOKEN"]


VIDEO_TOKEN = "<|video|>"
IMAGE_TOKEN = "<|image|>"


@dataclass
class VideoVLMConfig:
    # 视觉塔：对齐 SigLIP-so400m（LLaVA-OneVision 的塔）
    vision_dim: int = 1152
    vision_depth: int = 27
    vision_ffn: int = 4304
    patch: int = 14
    image_size: int = 384
    # 语言模型侧：SenseNova-Loop-9B 的 4096
    llm_dim: int = 4096
    # 视频：抽帧 + 每帧 2×2 池化（729 → 196，接近 OneVision 的视频 token 预算）
    frames: int = 8
    pool: int = 2
    temporal_depth: int = 2
    num_bases: int = 32
    norm: str = "rmsnorm"
    eps: float = 1e-6

    @property
    def grid(self) -> int:
        return self.image_size // self.patch

    @property
    def tokens_per_frame(self) -> int:
        g = self.grid // self.pool
        return g * g

    def __post_init__(self) -> None:
        # 384 / 14 = 27.4，SigLIP 实际就是 27 个 patch（末尾不足一格丢给 padding）。
        # 这里取 floor，和 conv stride 的行为一致：384² → 27×27 = 729 token。
        if self.image_size // self.patch < 2:
            raise ValueError("image_size 相对 patch 太小")


class TemporalSGCFusion(nn.Module):
    """池化网格上的时间融合：``(B, T·h·w, D)`` + grid ``(T,h,w)``，纯谱卷积。"""

    def __init__(self, dim: int, depth: int = 2, num_bases: int = 32,
                 norm: str = "rmsnorm", eps: float = 1e-6) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            SpectralConv3D(dim, num_bases=num_bases,
                           decay_max=(32.0, 8.0, 8.0),   # 时间轴允许更长的核
                           local_kernel=3, norm=norm, eps=eps, residual=True)
            for _ in range(depth)])

    def forward(self, x: torch.Tensor, grid: Tuple[int, int, int]) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x, grid)
        return x


class LoopVideoVLM(nn.Module):
    """返回可直接拼进 Loop 的视觉 embedding；不含语言模型本体。"""

    def __init__(self, cfg: VideoVLMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tower = SGCVisionEncoder(SGCVisionConfig(
            dim=cfg.vision_dim, depth=cfg.vision_depth, ffn=cfg.vision_ffn,
            patch=cfg.patch, num_bases=cfg.num_bases, norm=cfg.norm, eps=cfg.eps))
        self.temporal = TemporalSGCFusion(cfg.vision_dim, cfg.temporal_depth,
                                          cfg.num_bases, cfg.norm, cfg.eps)
        self.pre = make_norm(cfg.norm, cfg.vision_dim, cfg.eps)
        # 两层 MLP 投影，与 LLaVA 一致
        self.proj1 = nn.Linear(cfg.vision_dim, cfg.llm_dim, bias=True)
        self.act = nn.GELU()
        self.proj2 = nn.Linear(cfg.llm_dim, cfg.llm_dim, bias=True)

    # ---------------------------------------------------------------- 前向
    def _per_frame(self, pixels: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """pixels (N,3,H,W) → (N,P,dim), (h,w)."""
        return self.tower(pixels, keep_grid=True)

    def forward_video(self, frames: torch.Tensor) -> Dict[str, torch.Tensor]:
        """frames ``(B,T,3,H,W)`` → ``{"embeds": (B,T·P,llm_dim), "grid": ...}``."""
        B, T, C, H, W = frames.shape
        cfg = self.cfg
        feats, (gh, gw) = self._per_frame(frames.reshape(B * T, C, H, W))
        P = feats.shape[1]
        x = feats.reshape(B * T, gh, gw, -1).permute(0, 3, 1, 2)   # (B*T,d,gh,gw)
        if cfg.pool > 1:
            x = F.avg_pool2d(x, cfg.pool, cfg.pool)
        h2, w2 = x.shape[-2], x.shape[-1]
        x = x.reshape(B, T, cfg.vision_dim, h2 * w2).permute(0, 1, 3, 2)
        x = x.reshape(B, T * h2 * w2, cfg.vision_dim)
        x = self.temporal(x, (T, h2, w2))
        x = self.pre(x)
        emb = self.proj2(self.act(self.proj1(x)))
        return {"embeds": emb, "grid": (T, h2, w2), "tokens_per_frame": h2 * w2}

    def forward_image(self, pixels: torch.Tensor) -> Dict[str, torch.Tensor]:
        """单图 ``(B,3,H,W)`` → 不池化，保留 729 token（图像要细）."""
        feats, (gh, gw) = self._per_frame(pixels)
        x = self.pre(feats)
        return {"embeds": self.proj2(self.act(self.proj1(x))),
                "grid": (1, gh, gw), "tokens_per_frame": gh * gw}

    def forward(self, frames: torch.Tensor) -> Dict[str, torch.Tensor]:
        if frames.dim() == 5:
            return self.forward_video(frames)
        if frames.dim() == 4:
            return self.forward_image(frames)
        raise ValueError(f"expect (B,T,3,H,W) or (B,3,H,W), got {tuple(frames.shape)}")


class LoopVisionAdapter:
    """把视觉 embedding 拼进 Loop 的 ``inputs_embeds``，并维持 dtype/尺度一致."""

    def __init__(self, embed_std: Optional[float] = None) -> None:
        self.embed_std = embed_std

    def splice(self, inputs_embeds: torch.Tensor, vision: torch.Tensor,
               placeholder: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs_embeds: ``(B, L, D)``，占位处先填任意值
            vision: ``(B, Nv, D)``
            placeholder: ``(B, L)`` bool，True 的位置要被视觉 token 依次替换
        """
        B, L, D = inputs_embeds.shape
        if vision.shape[0] != B or vision.shape[2] != D:
            raise ValueError(f"shape mismatch: embeds {tuple(inputs_embeds.shape)} "
                             f"vs vision {tuple(vision.shape)}")
        counts = placeholder.sum(dim=1)
        if int(counts.min()) != int(counts.max()):
            raise ValueError(f"每行占位数量必须一致，得到 {counts.tolist()}")
        if int(counts[0]) != vision.shape[1]:
            raise ValueError(f"占位 {int(counts[0])} 个，视觉 token {vision.shape[1]} 个")
        out = inputs_embeds.clone()
        v = vision.to(dtype=out.dtype, device=out.device)
        if self.embed_std:
            scale = self.embed_std / (v.float().std().item() + 1e-6)
            v = (v * min(max(scale, 0.5), 2.0)).to(v.dtype)
        for b in range(B):
            idx = placeholder[b].nonzero(as_tuple=True)[0]
            out[b, idx] = v[b]
        return out


def cost_report(cfg: VideoVLMConfig) -> Dict[str, object]:
    """参数量与 token 预算：给 5 小时迁移计划用，数字是算出来的不是估的."""
    with torch.device("meta"):        # 只数参数，不占内存（本机 3.9 GB 装不下 0.5B 实体）
        vlm = LoopVideoVLM(cfg)
    n = sum(p.numel() for p in vlm.parameters())
    g = cfg.grid
    return {
        "vision_params": n,
        "vision_params_b": round(n / 1e9, 3),
        "tokens_image": g * g,
        "tokens_per_frame": cfg.tokens_per_frame,
        "tokens_video_8f": cfg.tokens_per_frame * cfg.frames,
        "llm_dim": cfg.llm_dim,
        "note": "视觉塔 1152/27 对齐 SigLIP-so400m；投影两层 MLP；时间融合 2 层",
    }
