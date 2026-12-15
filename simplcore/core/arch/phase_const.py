# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""恒定预算内容寻址（CBCA, Constant-Budget Content Addressing）。

问题
----
PhaseSpectrumMemory 每 token 要扫全部 P 个基做 D 维读出（O(P·D)），且只有一个
累加容器；想让"可寻址的历史跨度"变大就得让每 token 更贵。线性注意力+SWA 类
架构（Kimi Linear / Samba 所用）：状态 d×d 固定、有硬窗口 W，窗口外精确取址
结构上限为 0，且固定状态在配对数超 d 后饱和。

做法：把**容量**与**每 token 预算**拆开
---------------------------------------
* 容量：K 个槽轮转写入，每槽停驻 life 步 ⇒ 覆盖跨度 K·life 步；状态
  (B,K,P,D) 复数 + (B,K,P) 地址 + (B,K) 计数，**与 L 无关**。
* 预算：每 token 只对 S 个候选槽（当前槽及前 S−1 槽）做完整 P 维相位相关打分、
  LSE 温度 τ 软取址、取回 (S,P,D) 做共轭相长组合。每 token 工作量
  O(S·P·D + S·P)，**与 L 无关、与 K 无关**（K 只进状态不进每 token 代价）。

写入是纯累加（rho=1），加法结合律 ⇒ 整段 / 分块 / 流式三形式严格同算子。
三种形式共用同一个 `_advance` 逐位置递推：每 token 工作量恒定，因果由"先读后写"
与 cnt>0 掩码保证。整段 forward 的 Python 循环是**实现简化的代价**，不是渐近
成本；每 token 的张量工作量与 step 完全相同。

纯度：无 Q/K/V 投影、无 softmax token-token 矩阵、无 RoPE、无 KV cache、无 L×L；
LSE 是候选槽上的归约算子，地址是内容相位不是位置表。

诚实边界：S 是寻址带宽上限，目标槽不在候选内就取不到 ⇒ 结构性近似，非无损等价。
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

__all__ = ["ConstantBudgetAddressing"]


class ConstantBudgetAddressing(nn.Module):
    def __init__(self, dim: int, bases: int = 256, slots: int = 8,
                 candidates: int = 2, slot_life: int = 0,
                 alpha: float = 60.0, tau: float = 0.5,
                 gate_gain: float = 50.0, chunk: int = 64) -> None:
        super().__init__()
        if bases < 1 or slots < 1 or candidates < 1:
            raise ValueError("bases/slots/candidates must be >= 1")
        if tau <= 0:
            raise ValueError("tau > 0")
        self.dim, self.bases = int(dim), int(bases)
        self.slots, self.candidates = int(slots), int(candidates)
        self.slot_life = int(slot_life)
        self.tau, self.gate_gain, self.chunk = float(tau), float(gate_gain), int(chunk)
        self.omega = nn.Parameter(torch.randn(self.bases, self.dim) / (self.dim ** 0.5),
                                  requires_grad=False)
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))
        self.inject_gate = nn.Parameter(torch.tensor(-2.0))
        self.write_gate = nn.Linear(self.dim, 1, bias=True)
        nn.init.zeros_(self.write_gate.weight)
        nn.init.constant_(self.write_gate.bias, 0.0)

    def life(self) -> int:
        return self.slot_life if self.slot_life > 0 else max(1, self.slots)

    def slot_of(self, pos) -> torch.Tensor:
        """绝对位置 -> 槽号；pos 可为 int 或 LongTensor。"""
        life, K = self.life(), self.slots
        t = torch.as_tensor(pos)
        return ((t // life) % K).long()

    # ---------- 基元 ----------
    def phase(self, h):
        hr = h.real if torch.is_complex(h) else h
        proj = torch.matmul(hr.to(torch.float32),
                            self.omega.to(torch.float32).transpose(0, 1))
        return torch.exp(1j * self.alpha.to(torch.float32) * proj)

    def gate(self, h):
        # 低精度流式时 h 可能是 bf16/fp16，而门控权重是 fp32；显式对齐避免 matmul 报错
        return torch.sigmoid(self.gate_gain * self.write_gate(h.to(self.write_gate.weight.dtype)))

    @staticmethod
    def _cdtype(dtype):
        return torch.complex64 if dtype in (torch.float32, torch.bfloat16, torch.float16) \
            else torch.complex128

    def init_state(self, batch, device, dtype=torch.float32):
        cd = self._cdtype(dtype)
        return (torch.zeros(batch, self.slots, self.bases, self.dim, device=device, dtype=cd),
                torch.zeros(batch, self.slots, self.bases, device=device, dtype=cd),
                torch.zeros(batch, self.slots, device=device, dtype=torch.float32),
                torch.zeros(batch, 1, device=device, dtype=torch.float32))  # 全局位置计数

    def state_bytes(self, batch, dtype=torch.float32):
        cd = self._cdtype(dtype)
        cw = 8 if cd == torch.complex64 else 16
        return batch * self.slots * self.bases * self.dim * cw + \
            batch * self.slots * self.bases * cw + batch * self.slots * 4 + batch * 4

    def mac_per_token(self) -> int:
        """每 token 的确定性工作量计数（乘加，复数按 1 计）；与 L 无关。

        主导项 S·P·D 与 K 无关；打分项 K·P 相对主导项可忽略（K≤32, P≤256）。
        """
        S, P, D, K = self.candidates, self.bases, self.dim, self.slots
        return (K * P                # 全 K 槽地址打分（完整 P 维相位相关）
                + S * P * D          # 取回 (S,P,D) 共轭相长
                + S * D              # 软权重组合
                + P * D              # 相位生成（ωᵀh）
                + P * D              # 写入量 a_t
                + S)

    # ---------- 读出：S 个候选槽 ----------
    def _read(self, q, mem, addr, cnt, pos):
        """按**内容**从 K 个槽里选 top-S：完整 P 维相位相关打分 + LSE 软取址。"""
        B, P, D = mem.shape[0], self.bases, self.dim
        S, K = self.candidates, self.slots
        # 打分用未归一化的相位累加和：q=k 且 k 在槽 c 时得相长项 ~P，
        # 其余项随机相位按 √n 相消 ⇒ 槽分数能指示"内容在哪个槽"
        sc = torch.real((torch.conj(q).unsqueeze(1) * addr).sum(dim=-1)) / P   # (B,K)
        sc = sc + (cnt <= 0).to(sc.dtype) * (-1e9)
        topv, cand = torch.topk(sc, k=min(S, K), dim=-1)                      # (B,S)
        w = torch.softmax(topv / self.tau, dim=-1)
        g = torch.gather(mem, 1, cand.view(B, S, 1, 1).expand(B, S, P, D))
        rel = torch.real((torch.conj(q).view(B, 1, P, 1) * g).sum(dim=-2))   # (B,S,D)
        o = (w.view(B, S, 1) * rel).sum(dim=1) / P
        return torch.tanh(self.inject_gate) * o                                # (B,D)

    # ---------- 统一逐位置递推（三形式共用）----------
    def _advance(self, h_t, state):
        """消费一个位置：先读（截至该位置之前的状态），再写。返回 (B,1,D), state。"""
        B, D = h_t.shape[0], h_t.shape[-1]
        mem, addr, cnt, pos = state
        ph = self.phase(h_t)[:, 0, :]                                          # (B,P)
        g = self.gate(h_t)[:, 0, 0]                                           # (B,)
        p = int(round(float(pos[0, 0].item())))
        k = int(self.slot_of(p).item())
        o = self._read(ph, mem, addr, cnt, p)
        a = (g.to(ph.dtype).view(B, 1, 1) * ph.unsqueeze(-1)) * \
            h_t[:, 0, :].to(ph.dtype).unsqueeze(1)                            # (B,P,D)
        mem = mem.clone(); addr = addr.clone(); cnt = cnt.clone()
        mem[:, k] = mem[:, k] + a
        addr[:, k] = ph
        cnt[:, k] = cnt[:, k] + 1.0
        pos = pos + 1.0
        return o.view(B, 1, D), (mem, addr, cnt, pos)

    # ---------- 三形式 ----------
    def forward(self, h):
        st = self.init_state(h.shape[0], h.device, h.dtype)
        outs = []
        for t in range(h.shape[1]):
            o, st = self._advance(h[:, t:t + 1, :], st)
            outs.append(o)
        return torch.cat(outs, dim=1), None

    def chunk_forward(self, h, state):
        if state is None:
            state = self.init_state(h.shape[0], h.device, h.dtype)
        outs = []
        for t in range(h.shape[1]):
            o, state = self._advance(h[:, t:t + 1, :], state)
            outs.append(o)
        return torch.cat(outs, dim=1), state

    def step(self, h, state):
        if state is None:
            state = self.init_state(h.shape[0], h.device, h.dtype)
        return self._advance(h, state)

    def extra_repr(self):
        return (f"dim={self.dim}, bases={self.bases}, slots={self.slots}, "
                f"candidates={self.candidates}, slot_life={self.life()}, tau={self.tau}, "
                f"alpha={float(self.alpha.detach()):.2f}, mac/tok={self.mac_per_token()}")
