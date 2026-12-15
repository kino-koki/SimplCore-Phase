# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""Delta 规则内容寻址记忆（``sgc-d`` 的第四通路）。

为什么需要它（把缺陷讲清楚）
----------------------------
SGC 的长程通路是**时不变**谱核 ``K[τ,d] = Σ_m coef·ρ^τ sin((τ+1)θ)``，
逐 token 门控只能把输入逐元素缩放。它能做"按内容调幅"，但**做不了
"按内容取址"**：给定 ``h_t`` 想取出历史上某个 key 对应的 value，需要
``(q_t·k_s)`` 这种**成对打分**，而时不变卷积的核与输入无关，结构上
没有这个自由度（``docs/RETRIEVAL_BOUND.md`` 的 SNR 下界同源）。

已有的 ``sgc-bind``（硬 FIFO 槽）证明"加一条绑定通路"能修 MQAR，
但它是**定容哈希表**：槽数 S 写死、写入位置由 ``t mod S`` 决定，
既不能按内容擦除旧绑定，也不能在 S 之外继续扩容。

Delta 规则把"绑定"做成**矩阵状态 + 按内容的写入修正**：

    S_t = S_{t-1} + k_t  w_t^T,        w_t = β_t (v_t − S_{t-1}^T k_t)

``w_t`` 是"这次写入要修正的残差"——先读出当前 key 的记忆，再只写
差值。等价形式 ``S_t = S_{t-1}(I − β_t k_t k_t^T) + β_t v_t k_t^T``
是**带遗忘的 Hebbian 写入**：同一个 key 再写一次会覆盖旧值，而不是
像纯累加（线性注意力）那样把它们叠成"一碗汤"。这就是 DeltaNet
（arXiv:2406.06484）的核心，也是 Mamba-2/线性注意力族里**唯一在
MQAR 上能追平 attention** 的写入规则。

本模块只做"记忆"，长程/局部通路仍由 SGC 承担——所以它不是一个
新架构，而是给 SGC 补上它结构上缺的那一条通路。读写都在**归一化
残差流** ``h`` 上（bsgc 的探针结论：绑在门控投影 ``u`` 上会因稀疏
初始化把寻址分数压成均匀分布，梯度消失）。

三条形式的严格等价（本模块的正确性契约）
------------------------------------------
1. **分块并行**（训练）：块内 ``C×C`` 单位下三角求解
   ``W = (I + tril(diag(β) K Kᵀ, −1))^{-1} diag(β) (V − K S₀)``，
   块间 ``S₁ = S₀ + Kᵀ W``，输出 ``O = Q S₀ + tril(Q Kᵀ, −1) W``。
   ``O(L·C·d²)``，没有 Python 逐步循环。
2. **逐 token 流式**（推理）：``o = Sᵀ q``、``w = β(v − Sᵀ k)``、
   ``S ← S + k wᵀ``，状态 ``d×d``/头，**与序列长度无关**。
3. **读在写前**：两种形式都只聚合 ``s < t`` 的写入（严格下三角），
   所以查询 token 自己的写入不会污染它自己的读出——这是 MQAR 上
   "查询词元恰好是前缀里的某个 key"时能取到干净 value 的前提。
   （DeltaNet 原文用读写同位置，读出会被 ``(1−β)`` 稀释；本实现
   显式选择读在写前，并在测试里锁死与朴素递推逐位一致。）
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


class DeltaMemory(nn.Module):
    """矩阵状态 delta 规则联想记忆（单头组，内部按 ``heads`` 分块）。

    Args:
        dim: 通道宽度 D。
        heads: 头数 H（``D % H == 0``）；每个头独立一个 ``d×d`` 状态，
            ``d = D/H``。
        chunk: 分块并行的块长 C（训练路径）。
        gate_init: 注入门的 logit 初值；输出按 ``sigmoid(gate)`` 加进
            残差流。默认 0（0.5），与 bsgc 的"立即可用"口径一致。
        identity_init: 读/写/查询投影用单位阵初始化（+ 小噪声）。
            让 key 与 query 在初始化时**自同构**（``k_t·q_t ≈ 1``），
            MQAR 从第 0 步就有可用梯度；纯 ``N(0, 0.02)`` 初始化在
            小模型上会停在 chance（bsgc 的证伪记录）。
    """

    def __init__(self, dim: int, heads: int = 8, chunk: int = 64,
                 gate_init: float = 0.0, identity_init: bool = True,
                 shift: int = 0, eps: float = 1e-6) -> None:
        super().__init__()
        if dim <= 0 or heads <= 0 or dim % heads:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        if chunk < 1:
            raise ValueError(f"chunk must be >= 1, got {chunk}")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.chunk = chunk
        self.shift = int(shift)
        if self.shift < 0 or self.shift > 8:
            raise ValueError(f"shift must be in [0, 8], got {shift}")
        self.eps = eps

        self.key_w = nn.Linear(dim, dim, bias=False)
        self.val_w = nn.Linear(dim, dim, bias=False)
        self.qry_w = nn.Linear(dim, dim, bias=False)
        self.beta_w = nn.Linear(dim, heads, bias=False)
        # 记忆强度：标量，sigmoid 后乘在读出上。
        self.mem_gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.identity_init = bool(identity_init)
        self._init_weights(identity_init)

    def reinit_identity(self) -> None:
        """重放相对恒等的初始化（模型级 ''apply(init)'' 之后必须调用）。

        ``SimplCoreModel.__init__`` 会 ``self.apply(self._init_weights)`` 把
        所有 ``nn.Linear`` 重置成 ``N(0, init_std)``——这个泛化初值对本模块是
        错的：key/query/value 不再是同一个自同构映射后，``q·k`` 对**同一个
        token** 也只有 ~0.02 的余弦，读出退化成近似零向量，训练只能停在
        "上下文里出现过哪几个 value"（ln G）。实测该 bug 会让 delta_only
        层在 MQAR-4 上停在 loss≈1.46，而恒等初始化下同结构 300 步就到 1.000。
        """
        self._init_weights(self.identity_init)

    def _init_weights(self, identity_init: bool) -> None:
        for lin in (self.key_w, self.val_w, self.qry_w):
            if identity_init:
                with torch.no_grad():
                    lin.weight.copy_(torch.eye(self.dim))
                    lin.weight.add_(torch.randn_like(lin.weight) * 0.02)
            else:
                nn.init.normal_(lin.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.beta_w.weight)

    # -- helpers -------------------------------------------------------------
    @property
    def gate(self) -> torch.Tensor:
        return torch.sigmoid(self.mem_gate)

    def init_state(self, batch: int, device=None, dtype=torch.float32):
        """常驻状态。``shift == 0`` 时是矩阵 ``(B,H,d,d)``；否则是二元组
        ``(矩阵, 移位缓冲 (B, shift, D))``——缓冲只保存最近 ``shift`` 个
        token 的归一化残差，字节数与 L 无关。"""
        S = torch.zeros(batch, self.heads, self.head_dim, self.head_dim,
                        device=device, dtype=dtype)
        if self.shift == 0:
            return S
        buf = torch.zeros(batch, self.shift, self.dim, device=device,
                          dtype=dtype)
        return (S, buf)

    def _split_state(self, state, batch: int, device, dtype):
        if self.shift == 0:
            return (state, None) if not isinstance(state, tuple) else state
        if isinstance(state, tuple):
            return state
        return state, torch.zeros(batch, self.shift, self.dim,
                                  device=device, dtype=dtype)

    def state_bytes(self, batch: int, dtype=torch.float32) -> int:
        itemsize = torch.empty(0, dtype=dtype).element_size()
        n = batch * self.heads * self.head_dim * self.head_dim * itemsize
        n += batch * self.shift * self.dim * itemsize
        return n

    def _project(self, h: torch.Tensor, carry: Optional[torch.Tensor] = None):
        """投影到 (k, q, v, β)，形状均按 ``(B, H, T, d)`` 排好。

        ``shift > 0`` 时 **key 取自上一 token 的 h**（value/query 仍取当前）：
        MQAR 的 ``[k_i, v_i]`` 相邻配对里，value 位置的 h 同时含 value 与
        经局部卷积漏过来的 key，直接用它当 key 会把两条信息搅在一起。
        把 key 通道显式移位一格，等价于给 k/v 各加一条宽度 ``shift+1``
        的因果短卷积（Mamba-2 的做法），写进状态的 key 就是**纯 key token**
        的表示，查询词元与它同源 → 内积能对上。
        """
        B, T, _ = h.shape
        H, d = self.heads, self.head_dim
        if self.shift > 0:
            if carry is None:
                carry = torch.zeros(B, self.shift, self.dim, device=h.device,
                                    dtype=h.dtype)
            h_key = torch.cat([carry.to(h.dtype), h[:, :-self.shift]], dim=1)
        else:
            h_key = h
        k = _l2norm(self.key_w(h_key), self.eps).view(B, T, H, d).transpose(1, 2)
        q = _l2norm(self.qry_w(h), self.eps).view(B, T, H, d).transpose(1, 2)
        v = self.val_w(h).view(B, T, H, d).transpose(1, 2)
        beta = torch.sigmoid(self.beta_w(h)).transpose(1, 2).unsqueeze(-1)
        return k, q, v, beta

    @staticmethod
    def _unit_lower_solve(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """解 ``(I + tril(A, −1)) X = B``（单位下三角，逐位置批量）。"""
        return torch.linalg.solve_triangular(a, b, upper=False,
                                            unitriangular=True)

    # -- 1) chunk form -------------------------------------------------------
    def chunk_forward(self, h: torch.Tensor, state: Optional[torch.Tensor] = None
                      ) -> Tuple[torch.Tensor, torch.Tensor]:
        """块内并行：``h`` 为一个块 ``(B, C, D)``，返回 ``(o, S_new)``。"""
        B, C, _ = h.shape
        rd = torch.float32
        S, carry = self._split_state(
            state if state is not None else self.init_state(B, h.device, rd),
            B, h.device, rd)
        S = S.to(rd)
        carry = carry.to(rd) if carry is not None else None
        k, q, v, beta = self._project(h, carry)
        k, q, v, beta = k.to(rd), q.to(rd), v.to(rd), beta.to(rd)

        kk = k @ k.transpose(-1, -2)                       # (B,H,C,C)
        strict = torch.tril(torch.ones(C, C, dtype=torch.bool,
                                       device=h.device), -1)
        a = torch.eye(C, dtype=rd, device=h.device).expand(B, self.heads, C, C)
        a = a + strict * (beta * kk)                       # 单位下三角
        r = v - k @ S                                      # (B,H,C,d)
        w = self._unit_lower_solve(a, beta * r)            # (B,H,C,d)

        qk = q @ k.transpose(-1, -2)
        o = q @ S + (strict * qk) @ w                      # 读在写前：严格下三角
        S_new = S + k.transpose(-1, -2) @ w                # (B,H,d,d)
        o = o.transpose(1, 2).reshape(B, C, self.dim)
        if self.shift == 0:
            return o, S_new
        return o, (S_new, h[:, -self.shift:].to(rd))

    def forward(self, h: torch.Tensor,
                state: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """整段前向：按 ``chunk`` 顺序处理，块间传递状态。"""
        B, L, _ = h.shape
        S = (state if state is not None
             else self.init_state(B, h.device, torch.float32))
        outs = []
        C = self.chunk
        for start in range(0, L, C):
            o, S = self.chunk_forward(h[:, start:start + C], S)
            outs.append(o)
        return torch.cat(outs, dim=1), S

    # -- 2) streaming form ---------------------------------------------------
    def step(self, h_t: torch.Tensor, state: torch.Tensor
             ) -> Tuple[torch.Tensor, torch.Tensor]:
        """单 token：``h_t`` 为 ``(B, 1, D)``，状态 ``(B,H,d,d)``。"""
        S, carry = self._split_state(state, h_t.shape[0], h_t.device,
                                     torch.float32)
        rd = S.dtype
        k, q, v, beta = self._project(h_t, carry)
        k, q, v, beta = k[:, :, 0].to(rd), q[:, :, 0].to(rd), v[:, :, 0].to(rd), beta[:, :, 0].to(rd)
        o = torch.einsum("bhd,bhde->bhe", q, S)           # 读在写前
        s = torch.einsum("bhd,bhde->bhe", k, S)
        w = beta * (v - s)
        S_new = S + k.unsqueeze(-1) * w.unsqueeze(-2)
        o = o.reshape(S.shape[0], 1, self.dim)
        if self.shift == 0:
            return o, S_new
        new_carry = torch.cat([carry[:, 1:], h_t], dim=1).to(rd)
        return o, (S_new, new_carry)

    def extra_repr(self) -> str:
        return (f"dim={self.dim}, heads={self.heads}, chunk={self.chunk}, "
                f"gate={float(self.gate):.3f}, shift={self.shift}")
