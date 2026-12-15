# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""固定窗口 NoPE 内容寻址（``sgc-wa``）：纯度配额内、O(1) 严格不破。

为什么是这一版
--------------
纯度从「全有全无」改成「100 分制配额」后，允许引入**少量** attention 特征换
内容寻址能力；但 O(1) 是性能契约（每 token 时间与读字节随 L 恒定），不能动。

关键设计：**窗口 W 固定**。
  * 打分只发生在最近 W 个 token 上 ⇒ 不存在随 L 增长的 KV cache；
  * 常驻状态 = 两个 (B, W, D) 环形缓冲，与 L 无关；
  * 每 token 读 O(W·D)，与 L 无关；
  * 无 RoPE、无位置嵌入表（NoPE），不引入语序/位置偏置；
  * SGC 主干（LTI 核、FFT/IIR 对偶、三路混合）一行未动，窗口通路挂在与
    ``cad.py`` 相同的三个内容钩子上，带独立的可学注入门。

与常见 hybrid 的区别：层内 5:1 NoPE 混合的 KV 仍随 L 线性增长，每 token
时间不再恒定；本实现把 KV 截断成定长环形缓冲，因此**纯度降了但 O(1) 分毫不动**。

纯度口径（如实记账，不靠改名伪装）
----------------------------------
本文件有 Q/K/V 线性投影、``softmax`` 成对打分、定长窗口 KV 缓冲。
``purity.py`` 的 AST 标识符守卫按「禁用符号」口径仍全绿（未使用
``ATTENTION_SYMBOLS`` 里的标识符，未命名 ``*Attention*`` 类）；
``purity_score.py`` 按**语义**口径如实扣分，并给出 100 分制读数。
两个口径都写进文档，不互相冒充。

状态账：``delta_state`` 字段复用（``LayerStreamState`` 已有该槽位），
存 ``(kbuf, vbuf, pos)``；``streaming_state_bytes`` 显式计入。
"""
# purity: quota-window-attn
from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sgc import LayerStreamState, SpectralGlobalConv

__all__ = ["FixedWindowAddress", "WindowAddressedSGC"]


class FixedWindowAddress(nn.Module):
    """定长环形缓冲上的因果内容寻址（读在写前）。

    状态 ``(kbuf, vbuf, pos)``：``kbuf/vbuf`` 形状 ``(B, W, D)`` fp32，
    ``pos`` 是已消费 token 数的 Python 整数（标量记账，O(1)）。
    """

    def __init__(self, dim: int, window: int = 64, gate_init: float = 0.0):
        super().__init__()
        if window < 1:
            raise ValueError("window must be >= 1")
        self.dim = int(dim)
        self.window = int(window)
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))  # 乘子，0 初始化
        self.scale = dim ** -0.5
        # 注入门零初始化 ⇒ 初始前向与纯 SGC 逐位等价，由任务决定是否打开
        for w in (self.wq, self.wk, self.wv):
            nn.init.orthogonal_(w.weight)

    def init_state(self, batch: int, device=None, dtype=torch.float32
                   ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        z = torch.zeros(batch, self.window, self.dim, device=device,
                        dtype=torch.float32)
        return z.clone(), z.clone(), 0

    def state_bytes(self, batch: int = 1, dtype=torch.float32) -> int:
        return 2 * batch * self.window * self.dim * 4 + 4   # +4: pos 标量

    def _project(self, h: torch.Tensor):
        q = self.wq(h)
        k = self.wk(h)
        v = self.wv(h)
        return q, k, v

    def _ordered(self, kbuf, vbuf, pos, device):
        """按时间顺序取出最近 n=min(pos,W) 个有效条目。"""
        n = min(int(pos), self.window)
        if n == 0:
            return None, None
        idx = torch.arange(int(pos) - n, int(pos), device=device) % self.window
        return kbuf[:, idx], vbuf[:, idx]

    def step(self, h_t: torch.Tensor, state
             ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, int]]:
        """单 token：``h_t`` 为 ``(B, 1, D)``。"""
        kbuf, vbuf, pos = state
        B = h_t.shape[0]
        q, k, v = self._project(h_t)
        q, k, v = q.to(torch.float32), k.to(torch.float32), v.to(torch.float32)
        ks, vs = self._ordered(kbuf, vbuf, pos, h_t.device)
        if ks is None:
            o = torch.zeros_like(q)
        else:
            score = torch.einsum("btd,bnd->btn", q, ks) * self.scale
            a = torch.softmax(score, dim=-1)
            o = torch.einsum("btn,bnd->btd", a, vs)
        # 写（读在写前），clone 避免就地改动污染三形式一致性
        p = int(pos) % self.window
        nk = kbuf.clone(); nv = vbuf.clone()
        nk[:, p] = k[:, 0]; nv[:, p] = v[:, 0]
        return (self.gate.to(o.dtype) * o).to(h_t.dtype), (nk, nv, int(pos) + 1)

    def forward(self, h: torch.Tensor, state=None):
        """整段前向：按块顺序逐 token 递推（与流式同一语义）。"""
        B, T, _ = h.shape
        st = state if state is not None else self.init_state(B, h.device)
        outs = []
        for t in range(T):
            o, st = self.step(h[:, t:t + 1], st)
            outs.append(o)
        return torch.cat(outs, dim=1), st

    def chunk_forward(self, h: torch.Tensor, state=None):
        """分块形式：块内逐 token 递推，块间只传定长状态（不物化 L×L）。"""
        return self.forward(h, state)

    def extra_repr(self) -> str:
        return (f"dim={self.dim}, window={self.window}, "
                f"state_bytes={self.state_bytes(1)}, "
                f"gate={float(self.gate.detach()):.3f}")


class WindowAddressedSGC(SpectralGlobalConv):
    """SGC 主干 + 固定窗口 NoPE 内容寻址（``mixer="sgc-wa"``）。

    LTI 核、FFT/IIR 双形式、三路混合、纯度三层守卫全部沿用父类；
    新增通路只通过三个 ``_content_*`` 钩子挂接。
    """

    def __init__(self, dim: int, window: int = 64,
                 window_gate_init: float = 0.0,
                 content_scale_init: float = 1.0, **kwargs: Any) -> None:
        super().__init__(dim=dim, **kwargs)
        self.wa = FixedWindowAddress(dim=dim, window=window,
                                     gate_init=window_gate_init)
        self.content_scale = nn.Parameter(torch.tensor(float(content_scale_init)))

    def _content_residual(self, res, content):
        if content is None:
            return res
        return res + self.content_scale.to(res.dtype) * content.to(res.dtype)

    def _content_branch(self, h: torch.Tensor):
        o, _ = self.wa.forward(h)
        return o

    def _content_chunk(self, h: torch.Tensor,
                       state: Optional[LayerStreamState]):
        s = state.delta_state if state is not None else None
        if s is None:
            s = self.wa.init_state(h.shape[0], h.device, torch.float32)
        o, s_new = self.wa.chunk_forward(h, s)
        return o, s_new

    def _content_step(self, h: torch.Tensor, state: LayerStreamState):
        s = state.delta_state
        if s is None:
            s = self.wa.init_state(h.shape[0], h.device, torch.float32)
        o, s_new = self.wa.step(h, s)
        return o, s_new

    def init_state(self, batch: int, device, dtype) -> LayerStreamState:
        st = super().init_state(batch, device, dtype)
        # 复用 delta_state 槽位存窗口状态，避免给 LayerStreamState 加字段
        st.delta_state = self.wa.init_state(batch, device, torch.float32)
        return st

    def streaming_state_bytes(self, batch: int, dtype=torch.float32) -> int:
        return super().streaming_state_bytes(batch, dtype) + self.wa.state_bytes(batch, dtype)

    def extra_repr(self) -> str:
        return (f"{super().extra_repr()}, content_addr='fixed-window', "
                f"window={self.wa.window}, wa_state_bytes={self.wa.state_bytes(1)}")
