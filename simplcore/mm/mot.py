# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""SGC 原生多模态文本模型（MoT 的谱卷积版）—— 对齐 SenseNova-U1.6 的设计.

U1.6 的公开结构是 **Mixture of Transformers**：一个 8B 理解通路 + 一个 8B
视觉合成专家，共享多模态层（"share multimodal attention layers without
colliding in capacity"），总权重 17.53B，Apache 2.0。

谱卷积版保持这个分工，但把"共享的注意力层"换成"共享的层深度 + 分离的容量"：

* **文本/理解段**：因果谱卷积（``SpectralGlobalConv``），自回归合法；
* **视觉/生成段**：段内双向谱卷积（``SegmentBidirectionalConv``），
  图像 token 之间互看，但**硬隔离**不跨回文本段（不偷看未来 token）；
* **两个专家各自一套 FFN**（容量不打架），层数、维度、条件通路共享。

这样"理解"和"生成"仍然是一个模型、一条残差流、一次前向；区别只在
每段 token 用哪条 mixer —— 与 MoT 的"按模态分专家"同构，没有引入注意力。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.arch.sgc import SpectralGlobalConv, make_norm
from .bidir import SegmentBidirectionalConv
from .patchify import ImagePatchify

__all__ = ["MoTConfig", "SGCMoT"]


@dataclass
class MoTConfig:
    vocab_size: int = 248320      # 与 SenseNova-Loop-9B 同一词表口径
    dim: int = 4096
    depth: int = 40          # 与 U1.6 的 8B/专家反解一致
    ffn: int = 11008
    image_channels: int = 16
    patch: int = 2
    num_bases: int = 32
    local_kernel: int = 4
    norm: str = "rmsnorm"
    eps: float = 1e-6
    tie: bool = False


class _Expert(nn.Module):
    """一个专家的 FFN（无内部残差，残差由块负责）。"""

    def __init__(self, dim: int, hidden: int, norm: str, eps: float) -> None:
        super().__init__()
        self.norm = make_norm(norm, dim, eps=eps)
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return self.down(F.silu(self.gate(h)) * self.up(h))


class _MoTBlock(nn.Module):
    """理解专家（因果）+ 合成专家（段内双向），残差流共享。"""

    def __init__(self, cfg: MoTConfig) -> None:
        super().__init__()
        self.text_mix = SpectralGlobalConv(
            cfg.dim, num_bases=cfg.num_bases, decay_max=4096.0,
            local_kernel=cfg.local_kernel, norm=cfg.norm, eps=cfg.eps)
        self.vis_mix = SegmentBidirectionalConv(
            cfg.dim, num_bases=cfg.num_bases, decay_max=4096.0,
            local_kernel=cfg.local_kernel, norm=cfg.norm, eps=cfg.eps)
        self.text_ffn = _Expert(cfg.dim, cfg.ffn, cfg.norm, cfg.eps)
        self.vis_ffn = _Expert(cfg.dim, cfg.ffn, cfg.norm, cfg.eps)

    def forward(self, x: torch.Tensor,
                text_segs: Sequence[Tuple[int, int]],
                vis_segs: Sequence[Tuple[int, int]]) -> torch.Tensor:
        y = x.clone()
        for a, b in text_segs:
            y[:, a:b] = self.text_mix(x[:, a:b])
        for a, b in vis_segs:
            y[:, a:b] = self.vis_mix(x[:, a:b])
        out = y.clone()
        for a, b in text_segs:
            out[:, a:b] = y[:, a:b] + self.text_ffn(y[:, a:b])
        for a, b in vis_segs:
            out[:, a:b] = y[:, a:b] + self.vis_ffn(y[:, a:b])
        return out


class SGCMoT(nn.Module):
    """单流 ``[文本 token ‖ 图像 latent token]``，一次前向同时给 logits 与速度场。"""

    def __init__(self, cfg: MoTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        # 模态标记嵌入：告诉残差流"这段是图不是字"（无位置表，只有模态表）
        self.modality_emb = nn.Parameter(torch.zeros(2, cfg.dim))
        self.image_patch = ImagePatchify(cfg.image_channels, cfg.dim, cfg.patch)
        self.blocks = nn.ModuleList([_MoTBlock(cfg) for _ in range(cfg.depth)])
        self.ln_f = make_norm(cfg.norm, cfg.dim, cfg.eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.img_head = nn.Linear(cfg.dim, cfg.image_channels * cfg.patch * cfg.patch)
        if cfg.tie:
            self.lm_head.weight = self.tok_emb.weight

    def forward(self, input_ids: torch.Tensor,
                image: Optional[torch.Tensor] = None):
        """input_ids (B, Lt)；image 为**加噪后**的 latent (B,16,H,W)（生成目标）."""
        x = self.tok_emb(input_ids) + self.modality_emb[0]
        Lt = x.shape[1]
        text_segs = [(0, Lt)]
        grid = None
        if image is not None:
            img_tok, grid = self.image_patch(image)
            img_tok = img_tok + self.modality_emb[1]
            x = torch.cat([x, img_tok], dim=1)
            vis_segs = [(Lt, x.shape[1])]
        else:
            vis_segs = []
        for blk in self.blocks:
            x = blk(x, text_segs, vis_segs)
        h = self.ln_f(x)
        logits = self.lm_head(h[:, :Lt])
        velocity = None
        if image is not None:
            n = grid[0] * grid[1]
            velocity = self.image_patch.unpatchify(self.img_head(h[:, Lt:Lt + n]), grid)
        return logits, velocity
