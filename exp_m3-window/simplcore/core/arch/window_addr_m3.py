# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""窗口寻址层融入 Mamba-3 三个**理念**的独立实现（``sgc-wa-m3`` / variant=m3）。

声明：只借鉴理念，不复制任何第三方代码
----------------------------------------
本文件不 import ``mamba_ssm`` / ``transformers`` / 任何第三方 SSM 实现，
不复用其参数化、函数名或类结构；三段机制全部在本仓库的定长窗口寻址
框架内**独立重新推导与实现**（依赖仅 torch + ``window_addr.py``）。
理念出处与映射（写在注释里，不写进代码依赖）：

1. **指数-梯形离散化的「作用在输入上的宽度 2 隐式卷积」**
   Mamba-3 的 ``h_t = α h + β B_{t-1}x_{t-1} + γ B_t x_t`` 展开后等价于
   对 SSM 输入做宽度 2 卷积；λ_t=1/2 是经典梯形，且不强制 1/2 实证更好。
   我们的独立实现：``u_t = (1−λ_t)·h_{t−1} + λ_t·h_t``，λ_t 由当前输入学出
   （零初始化权重 + bias 初值 ⇒ λ≈1/2 起步），**只作用在窗口通路的 q/k/v
   投影输入上**，SGC 的 LTI 核一行未动。与之前 Stage 3 的 ``TrapInput``
   不同：这里 λ 是可学且参与内容寻址写入，不是喂给时不变核。

2. **复值状态 / 数据依赖相位（等价数据依赖 RoPE，但不依赖位置索引）**
   Mamba-3 把累计旋转搬到 B/C 投影上而非写进状态转移；关键结论是
   「输入依赖相位」而非静态固定角旋转。
   我们的独立实现：累计角 ``θ_t = Σ_{i≤t} δ_i``（δ 由输入学出的标量），
   对 **q/k 投影**逐 2D 平面旋转 ``R(θ_t·ω_c)``；窗口缓冲存的是写入时
   旋转后的 k_j，读出 q_t 用当前 θ_t 旋转 ⇒ 打分里自带数据依赖的
   **相对相位 θ_t−θ_j**，不含位置索引、无 rotary 表、无位置嵌入（NoPE）。
   累计角是状态里一个标量，与 L 无关。这修正了 Stage 2 的错误：
   那时把相位喂给了时不变核，方差极大且被换种子证伪；这里相位只参与
   内容寻址的投影，不碰状态转移。

3. **MIMO / rank-R（状态尺寸不变、解码算术强度提升）**
   Mamba-3 把外积写入换成 rank-R 矩阵乘，状态与延迟基本不变，
   解码 FLOPs 最多 4×。
   我们的独立实现：窗口聚合结果 ``agg`` 经 R 个可学通道掩码做 R 次
   D 维加权读出，权重由当前输入的小投影给出；**窗口缓冲仍是
   (B,W,D)，不随 R 增长**，每 token 计算量 ×R 且与 L 无关。

不变量与配额
------------
* O(1)：状态 = 两个 (B,W,D) 环形缓冲 + h_prev(B,1,D) + pos/θ 两个标量，
  每 token 读 O(W·D + R·D)，**与 L 无关**；不改 SGC 主状态。
* 纯度：沿用 ``sgc-wa`` 同一配额（Q/K/V 投影、softmax 成对打分、定长窗口
  KV ⇒ 74/100 ≥ 67）。无 RoPE / 位置表 / 随 L 增长的 cache ⇒ **不新增扣分**。
* 初始注入门为 0 ⇒ 前向与纯 SGC 逐位相等；三形式（整段 / chunk / step）
  同一算子；严格因果。
"""
# purity: quota-window-attn
from __future__ import annotations

import math
from typing import Any, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sgc import LayerStreamState
from .window_addr import FixedWindowAddress, WindowAddressedSGC

__all__ = ["TrapezoidPhaseMIMOWindow", "M3WindowAddressedSGC"]


def _rot2d(z: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    """逐 (D/2) 个 2D 平面旋转；phase 形状 (B,T,D/2)。"""
    B, T, D = z.shape
    x = z.reshape(B, T, D // 2, 2)
    a, b = x[..., 0], x[..., 1]
    c, s = torch.cos(phase), torch.sin(phase)
    return torch.stack([a * c - b * s, a * s + b * c], dim=-1).reshape(B, T, D)


class TrapezoidPhaseMIMOWindow(FixedWindowAddress):
    """梯形两点 + 数据依赖相位 + rank-R 读出的定长窗口寻址。

    状态 ``(kbuf, vbuf, pos, h_prev, theta)``：后两项分别是上一 token 的
    隐状态（宽度 2 卷积所需）与累计相位角（标量），全部与 L 无关。
    """

    def __init__(self, dim: int, window: int = 64, gate_init: float = 0.0,
                 rank: int = 4, lambda_bias: float = 0.0):
        super().__init__(dim=dim, window=window, gate_init=gate_init)
        self.rank = int(rank)
        # 理念 1：数据依赖梯形端点（λ 初值 σ(0)=0.5 经典梯形，可学）
        self.lam_w = nn.Linear(dim, 1, bias=True)
        nn.init.zeros_(self.lam_w.weight)
        nn.init.constant_(self.lam_w.bias, float(lambda_bias))
        # 理念 2：数据依赖累计相位（δ 标量；固定通道频率，不学、无位置索引）
        self.theta_w = nn.Linear(dim, 1, bias=False)
        nn.init.zeros_(self.theta_w.weight)
        self.register_buffer("omega",
                             torch.arange(1, dim // 2 + 1, dtype=torch.float32)
                             * (2 * math.pi / (dim // 2)))
        # 理念 3：rank-R 读出（状态不变，每 token 计算 ×R）
        self.mimo_w = nn.Linear(dim, self.rank, bias=False)
        nn.init.zeros_(self.mimo_w.weight)
        self.mimo_mask = nn.Parameter(torch.randn(self.rank, dim) * 0.02)

    def init_state(self, batch: int, device=None, dtype=torch.float32
                   ) -> Tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor]:
        z = torch.zeros(batch, self.window, self.dim, device=device, dtype=torch.float32)
        hp = torch.zeros(batch, 1, self.dim, device=device, dtype=torch.float32)
        th = torch.zeros(batch, 1, device=device, dtype=torch.float32)
        return z.clone(), z.clone(), 0, hp, th

    def state_bytes(self, batch: int = 1, dtype=torch.float32) -> int:
        # kbuf+vbuf+pos（父类）+ h_prev + theta（两个与 L 无关的常数项）
        return (super().state_bytes(batch, dtype)
                + batch * self.dim * 4 + 4)

    def step(self, h_t: torch.Tensor, state
             ) -> Tuple[torch.Tensor, Tuple]:
        kbuf, vbuf, pos, h_prev, theta = state
        # 理念 1
        lam = torch.sigmoid(self.lam_w(h_t))
        u = (1 - lam) * h_prev + lam * h_t
        # 理念 2：累计角只加到 q/k 投影，不写进任何状态转移
        theta_new = theta + self.theta_w(h_t).squeeze(-1)
        phase = theta_new.unsqueeze(-1) * self.omega[None, None, :]
        q, k, v = self.wq(u), self.wk(u), self.wv(u)
        q = _rot2d(q.to(torch.float32), phase)
        k = _rot2d(k.to(torch.float32), phase)
        v = v.to(torch.float32)
        ks, vs = self._ordered(kbuf, vbuf, pos, h_t.device)
        if ks is None:
            agg = torch.zeros_like(q)
        else:
            score = torch.einsum("btd,bnd->btn", q, ks) * self.scale
            a = torch.softmax(score, dim=-1)
            agg = torch.einsum("btn,bnd->btd", a, vs)
        # 理念 3：R 次 D 维加权读出（缓冲仍是 (B,W,D)）
        c = torch.softmax(self.mimo_w(u), dim=-1).to(agg.dtype)   # (B,1,R)
        proj = agg.unsqueeze(-2) * self.mimo_mask[None, None].to(agg.dtype)
        o = (c.unsqueeze(-1) * proj).sum(-2)
        # 写（读在写前），环形缓冲定长
        p = int(pos) % self.window
        nk, nv = kbuf.clone(), vbuf.clone()
        nk[:, p] = k[:, 0]; nv[:, p] = v[:, 0]
        new_state = (nk, nv, int(pos) + 1, u.detach(), theta_new.detach())
        return (self.gate.to(o.dtype) * o).to(h_t.dtype), new_state

    def forward(self, h: torch.Tensor, state=None):
        """整段前向：逐 token 递推（与 chunk / step 同一语义）。"""
        B, T, _ = h.shape
        st = state if state is not None else self.init_state(B, h.device)
        outs = []
        for t in range(T):
            o, st = self.step(h[:, t:t + 1], st)
            outs.append(o)
        return torch.cat(outs, dim=1), st

    chunk_forward = forward

    def extra_repr(self) -> str:
        return (f"dim={self.dim}, window={self.window}, rank={self.rank}, "
                f"state_bytes={self.state_bytes(1)}, "
                f"gate={float(self.gate.detach()):.3f}")


class M3WindowAddressedSGC(WindowAddressedSGC):
    """``variant="m3"``：把窗口寻址层换成三理念独立实现，其余不变。"""

    def __init__(self, dim: int, window: int = 64,
                 window_gate_init: float = 0.0,
                 window_rank: int = 4,
                 content_scale_init: float = 1.0, **kwargs: Any) -> None:
        super().__init__(dim=dim, window=window,
                         window_gate_init=window_gate_init,
                         content_scale_init=content_scale_init, **kwargs)
        self.wa = TrapezoidPhaseMIMOWindow(
            dim=dim, window=window, gate_init=window_gate_init, rank=window_rank)
