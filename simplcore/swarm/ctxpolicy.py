# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""把每个蜂的上下文开到 10M：两种机制，分开记账，不许混为一谈.

（本文件与 ``longctx.py`` 分工：``longctx`` 算"状态随轮数增长"的成本曲线；
本文件算"10M 上下文怎么落地、每种机制的真实代价"。）

机制 A：SGC 蜂（Nanbeige / Loop）
    谱卷积层没有 KV，上下文由 :class:`simplcore.sgc.context.MultiScaleFIR`
    的 6 级金字塔状态承担（span 16.7M token，状态 96 float/层·批）。
    **显存与上下文长度无关**——这才是真的 10M 可跑。

机制 B：注意力蜂（GUI-Owl）
    36 层×8 KV 头×128，10M 精确 KV 要 1373 GB，物理不可能。
    所以用 window=8192 环形 KV（1.125 GB）+ 64 个滚动摘要槽：
    旧内容压成摘要 token 继续参与注意力。**摘要级 10M，不是精确 10M**。

两者都不做的事：把 `max_position_embeddings` 改成 10^7 就宣称"开到 10M"。
那只是允许更长的位置编号，模型照样看不见——这个坑明确不踩。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

TARGET = 10_000_000


@dataclass
class Policy:
    key: str
    mechanism: str            # multiscale_fir | ring_kv+summary
    target: int
    exact: bool               # 是否逐 token 精确
    window: int = 0
    summary_slots: int = 0
    state_bytes: int = 0
    note: str = ""


def policy_for(key: str) -> Policy:
    from .roster import get
    e = get(key)
    if e.kv_layers == 0:                                  # SGC：没有 KV
        from simplcore.sgc.context import measure_span
        ms = measure_span()
        return Policy(key, "multiscale_fir", TARGET, False,
                      window=ms["span_tokens"],
                      state_bytes=ms["state_floats_per_layer"] * 4,
                      note=f"{ms['scales']} 级 × {ms['factor']} 抽头，跨度 "
                           f"{ms['span_tokens'] / 1e6:.1f}M token；本地 15 token 精确，"
                           f"长程是 EMA/累计均值摘要")
    kb = (e.kv_layers * e.kv_heads * e.kv_head_dim * 2 * e.kv_bytes * TARGET / 2 ** 30
          if e.kv_layers else 0.0)
    return Policy(key, "ring_kv+summary", TARGET, False,
                  window=e.ctx_window or 8192, summary_slots=64,
                  state_bytes=int(e.kv_gb(e.ctx_window or 8192) * 2 ** 30),
                  note=f"窗口 KV {(e.ctx_window or 8192) / 1024:.0f}k = "
                       f"{e.kv_gb(e.ctx_window or 8192):.2f} GB；精确到 10M 需 "
                       f"{kb:.0f} GB，不可行，故用摘要槽")


def all_policies() -> dict:
    from .roster import ROSTER
    return {e.key: asdict(policy_for(e.key)) for e in ROSTER}


def crop_cache(cache, window: int):
    """把 KV 缓存裁到最近 `window` 个 token；兼容 transformers 5 的 DynamicCache."""
    if cache is None or window <= 0:
        return cache
    n = cache.get_seq_length() if hasattr(cache, "get_seq_length") else 0
    if hasattr(cache, "crop") and n > window:
        cache.crop(n - window)
        return cache
    if isinstance(cache, (tuple, list)):                   # legacy tuple cache
        out = []
        for layer in cache:
            if isinstance(layer, (tuple, list)) and layer and torch.is_tensor(layer[0]):
                out.append(tuple(t[:, :, -window:, :] if torch.is_tensor(t) and t.dim() == 4
                                 else t for t in layer))
            else:
                out.append(layer)
        return tuple(out)
    return cache


def write_policies(path: str | Path, extra: dict | None = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    blob = {"target_tokens": TARGET, "policies": all_policies(),
            "honesty": "只有 SGC 蜂的 10M 是机制性可跑；GUI 蜂是摘要级；"
                       "两者都不是逐 token 精确注意力"}
    if extra:
        blob.update(extra)
    p.write_text(json.dumps(blob, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


__all__ = ["TARGET", "Policy", "policy_for", "all_policies", "crop_cache", "write_policies"]
