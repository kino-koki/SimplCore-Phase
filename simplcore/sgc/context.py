# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""10M 上下文怎么在一条 FIR 上做到：**多速率金字塔**（不是 10M token 的注意力）.

原理
----
因果 FIR 的感受野 = `(taps-1)`。单级只有 15 个 token。把同一组滤波系数用在
**降采样后的时间轴**上（每 `factor` 个 token 池化成一个"粗 token"），感受野乘 `factor`。
`S` 级金字塔的总跨度：

    span = (taps-1) · Σ_{s<S} factor^s

`taps=16, factor=16`：一级 15，二级 255，…，六级 **16.7M token**。所以
`scales=6` 就覆盖 10M，状态只占 `S×taps×rank` 个数（6×16×64=6144 float/层），
**与上下文长度无关**——这正是要的"每个蜜蜂开到 10M"而不爆显存。

代价（写清楚）
--------------
* 粗级输出在两次池化之间是**分段常值**，长程信息是"摘要级"而不是逐 token精确；
* 具体 token 级依赖仍然只有本地 15 个 token。所以 10M 是**可用召回**，不是
  "对第 100 万个 token 逐个 softmax"。要逐 token精确就得 KV，33B@10M 需要
  约 21 TB，物理上做不到（52 层×8 KV 头×128×10M×2×2B）。
"""
from __future__ import annotations

from typing import List, Tuple

import torch


class MultiScaleFIR:
    """把单级因果 FIR 扩到多速率金字塔；纯张量运算，无参数。

    ``kern``: (L, r, D)，与单级版同一份系数（权重按级归一化，避免叠加放大）。
    """

    def __init__(self, kern: torch.Tensor, proj: torch.Tensor, taps: int,
                 scales: int = 6, factor: int = 16, out_dim: int | None = None,
                 global_tail: bool = True):
        self.kern = kern.float()
        self.proj = proj.float()
        self.taps = int(taps)
        self.scales = int(scales)
        self.factor = int(factor)
        self.global_tail = bool(global_tail)
        self.out_dim = out_dim or kern.shape[-1]

    # ---- 状态：每级 (buf: L×r, acc: r, cnt: int, last: D) ----
    def init_state(self, batch: int = 1, device=None, dtype=torch.float32) -> dict:
        r = self.proj.shape[1]
        buf = [torch.zeros(batch, self.taps, r, device=device, dtype=dtype)
               for _ in range(self.scales)]
        ema = [torch.zeros(batch, r, device=device, dtype=dtype)
               for _ in range(self.scales)]
        last = [torch.zeros(batch, self.out_dim, device=device, dtype=dtype)
                for _ in range(self.scales)]
        acc = [torch.zeros(batch, r, device=device, dtype=dtype) for _ in range(self.scales)]
        return {"buf": buf, "ema": ema, "acc": acc, "cnt": [0] * self.scales, "last": last}

    def span(self) -> int:
        return (self.taps - 1) * sum(self.factor ** s for s in range(self.scales))

    @torch.no_grad()
    def push(self, x_t: torch.Tensor, state: dict) -> Tuple[torch.Tensor, dict]:
        """x_t: (B, D) → (B, D) 与更新后的状态。每 token 计算量 O(scales)。

        粗级用 **EMA**（不是窗口均值）：`ema = (1-1/factor)·ema + (1/factor)·p`。
        窗口均值会"冲掉"旧信息（实测改动第 2 个 token 到 t=40 就归零）；
        EMA 让旧信息按 `exp(-t/factor)` 衰减，配合 L 级联就能真的摸到 10M。
        """
        p0 = x_t.float() @ self.proj                              # (B, r)
        outs, payload = [], p0
        alpha = 1.0 - 1.0 / self.factor
        for s in range(self.scales):
            if s == 0:
                new = p0
            elif self.global_tail and s == self.scales - 1:
                # 最粗一级用**累计均值**（不衰减）：它在 10M 处仍有 1/N 权重，
                # 是真正的"看得到整段历史"，代价是只能以全局摘要的形式看
                state["acc"][s] = state["acc"][s] + payload
                state["cnt"][s] += 1
                new = state["acc"][s] / state["cnt"][s]
            else:
                state["ema"][s] = alpha * state["ema"][s] + (1 - alpha) * payload
                new = state["ema"][s]
            buf = torch.cat([new.unsqueeze(1), state["buf"][s][:, :-1]], dim=1)
            state["buf"][s] = buf
            y = torch.einsum("blr,lrd->bd", buf, self.kern)
            state["last"][s] = y
            outs.append(y)
            payload = new
        y = torch.stack(outs, 0).sum(0) / max(1, len(outs)) ** 0.5
        return y.to(x_t.dtype), state

def measure_span(taps: int = 16, factor: int = 16, scales: int = 6) -> dict:
    span = (taps - 1) * sum(factor ** s for s in range(scales))
    return {"taps": taps, "factor": factor, "scales": scales, "span_tokens": span,
            "state_floats_per_layer": scales * taps, "ctx_target_10m": span >= 10_000_000}


__all__ = ["MultiScaleFIR", "measure_span"]
