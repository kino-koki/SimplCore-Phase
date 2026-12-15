# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""SGC 视觉塔（视频版）：逐帧 patch → 双向谱卷积块 → 投到大模型隐层.

和图像版 (`simplcore.mm.encoder.SGCVisionEncoder`) 的差别
---------------------------------------------------------
1. **块内注意力也换成谱卷积**，所以整塔没有 softmax；
2. **跨帧只留 O(1) 状态**：每块保留最近 `taps` 个 token 的 r 维投影，
   新帧首 token 能"看"到上一帧尾部——这就是"原生实时看动态视频"的实现方式，
   显存不随视频长度增长；
3. 输出经 `proj`（1024→hidden）对齐到语言主干，token 数 = 帧数 × 每帧 patch 数。

诚实边界：跨帧记忆只有 `taps` 个 token（默认 16），相当于 0.3 秒左右的
运动连续性；更长的时序依赖靠主干侧的低秩 FIR 承担。这不是"无限上下文视觉"。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bidir import SpectralConv3D


class SGCBlock(nn.Module):
    """pre-norm → 双向谱卷积（替代 attention）→ pre-norm → MLP."""

    def __init__(self, dim: int, kern: torch.Tensor, proj: torch.Tensor, taps: int,
                 mlp: Dict[str, torch.Tensor] | None = None):
        super().__init__()
        self.taps = int(taps)
        self.register_buffer("proj_k", proj.float())          # (D, r)
        self.register_buffer("kern", kern.float())            # (L, r, D)
        self.register_buffer("ln1_w", torch.ones(dim))
        self.register_buffer("ln1_b", torch.zeros(dim))
        self.register_buffer("ln2_w", torch.ones(dim))
        self.register_buffer("ln2_b", torch.zeros(dim))
        if mlp:
            self.register_buffer("fc1_w", mlp["fc1_w"].float())
            self.register_buffer("fc1_b", mlp["fc1_b"].float())
            self.register_buffer("fc2_w", mlp["fc2_w"].float())
            self.register_buffer("fc2_b", mlp["fc2_b"].float())
        else:
            self.mlp = None

    def _mix(self, x: torch.Tensor, hist: torch.Tensor | None):
        """x: (N, D) → 返回 (N, D) 与更新后的 (L, r) 历史."""
        xp = x.float() @ self.proj_k
        if hist is not None:
            xp = torch.cat([hist, xp], dim=0)                 # 拼接跨帧历史
        n = x.shape[0]
        feats = torch.stack([F.pad(xp, (0, 0, lag, 0))[:xp.shape[0]]
                             for lag in range(self.taps)], dim=1)     # (N+?, L, r)
        feats = feats[-n:]
        y = torch.einsum("nlr,lrd->nd", feats, self.kern)
        return y.to(x.dtype), xp[-self.taps:]

    def forward(self, x: torch.Tensor, state: List | None = None):
        hist = state[0] if state else None
        h, new_hist = self._mix(F.layer_norm(x.float(), x.shape[-1:], self.ln1_w, self.ln1_b), hist)
        x = x + h
        if hasattr(self, "fc1_w"):
            h2 = F.gelu(x.float() @ self.fc1_w.T + self.fc1_b)
            h2 = h2 @ self.fc2_w.T + self.fc2_b
            x = x + h2.to(x.dtype)
        return x, [new_hist]


class SGCVideoTower(nn.Module):
    """整塔：patch_embed(conv) → 位置编码 → N 块 → norm → proj."""

    def __init__(self, dim: int = 1024, depth: int = 24, patch: int = 16,
                 out_dim: int = 7168, taps: int = 16, max_patches: int = 1024):
        super().__init__()
        self.dim, self.patch, self.taps = dim, patch, taps
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.pos = nn.Parameter(torch.zeros(1, max_patches, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList()
        self.norm_w = nn.Parameter(torch.ones(dim))
        self.norm_b = nn.Parameter(torch.zeros(dim))
        self.proj = nn.Linear(dim, out_dim, bias=False)
        self.depth = depth

    def set_blocks(self, blocks: List[SGCBlock]):
        self.blocks = nn.ModuleList(blocks)
        self.depth = len(blocks)

    def forward(self, frames: torch.Tensor, state: List | None = None):
        """frames: (T, 3, H, W) uint8/float → (T*P, out_dim) 与 新状态.

        **逐帧走**（不是把 T 帧拼成一条长序列），这样"整段喂"与"逐帧流式喂"
        结果逐位相同——实时看视频靠的就是这条一致性。
        """
        if frames.dim() == 4 and frames.shape[1] != 3 and frames.shape[-1] == 3:
            frames = frames.permute(0, 3, 1, 2)
        x = frames.float() / 255.0 if frames.dtype == torch.uint8 else frames.float()
        nframe = x.shape[0]
        st = list(state) if state else [None] * len(self.blocks)
        outs = []
        for t in range(nframe):
            outs.append(self._frame(x[t: t + 1], st))
        return torch.cat(outs, dim=0), st

    def _frame(self, frame: torch.Tensor, st: List) -> torch.Tensor:
        x = self.patch_embed(frame)                           # (1, D, h, w)
        d = x.shape[1]
        x = x.flatten(2).transpose(1, 2).reshape(-1, d)        # (P, D)
        n, mp = x.shape[0], self.pos.shape[1]
        x = x + self.pos.reshape(-1, d).repeat((n + mp - 1) // mp, 1)[:n]
        for i, blk in enumerate(self.blocks):
            x, st[i] = blk(x, st[i])
        x = F.layer_norm(x, x.shape[-1:], self.norm_w, self.norm_b)
        return self.proj(x)


def save_tower(path, tower: SGCVideoTower, meta: Dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"sd": tower.state_dict(), "meta": meta}, path)


def load_tower(path, map_location="cpu") -> tuple[SGCVideoTower, Dict]:
    blob = torch.load(path, map_location=map_location, weights_only=False)
    sd, meta = blob["sd"], blob["meta"]
    t = SGCVideoTower(dim=meta["dim"], depth=meta["depth"], patch=meta["patch"],
                      taps=meta["taps"], out_dim=meta["out_dim"],
                      max_patches=sd["pos"].shape[1])
    # 块必须按 sd 里的下标重建，否则 strict=False 会静默丢掉整塔的谱核
    idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("blocks.")})
    blocks = []
    for i in idx:
        mlp = None
        if f"blocks.{i}.fc1_w" in sd:
            mlp = {"fc1_w": sd[f"blocks.{i}.fc1_w"], "fc1_b": sd[f"blocks.{i}.fc1_b"],
                   "fc2_w": sd[f"blocks.{i}.fc2_w"], "fc2_b": sd[f"blocks.{i}.fc2_b"]}
        blocks.append(SGCBlock(meta["dim"], sd[f"blocks.{i}.kern"], sd[f"blocks.{i}.proj_k"],
                               meta["taps"], mlp=mlp))
    t.set_blocks(blocks)
    missing = t.load_state_dict(sd, strict=False)
    miss = [k for k in missing.missing_keys if "blocks" not in k]
    if miss:
        raise RuntimeError(f"视觉塔权重不齐：缺 {miss[:5]}")
    t.eval()
    return t, meta


__all__ = ["SGCBlock", "SGCVideoTower", "save_tower", "load_tower"]
