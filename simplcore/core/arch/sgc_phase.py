# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""``sgc-phase``：SGC + 相位谱内容寻址（Phase-Spectrum SGC）。

定位（一句话）
--------------
仍然是 SGC 的四条通路（长程谱卷积 / 局部因果卷积 / 瞬时项 / **内容寻址**），
前三条逐位不变；第四条把主干里 **M 个阻尼振荡基的频率维** 从「时间核」
改作「内容地址谱」，并用**核带宽 α** 控制近邻抑制。

为什么这是主干内部杠杆，不是旁路
--------------------------------
``docs/RETRIEVAL_BOUND.md`` 的固定状态 SNR 界把有效状态维锁在 ``O(d)``：

    SNR ≈ sqrt(d / (L − 1))

本通路的有效状态维是 ``O(P·D)``（P = 地址谱基数量，主干超参），状态
``(B, P, D)`` 复数、**与 L 无关**，没有冷存、没有页表、没有寻址器、没有索引
维护、没有时间掩码、没有全库 softmax 打分。写入与读出都是主干内的张量算子：

    ph_t  = exp(i · α · ωᵀ h_t)                  (B,P) 复数，ω 为主干权重
    g_t   = σ(gain · (W_g h_t + b))              主干内容门控，决定谁写入
    z_t   = ρ · z_{t−1} + g_t · ph_t ⊗ h_t       (B,P,D) 复数，O(1) 流式状态
    o_t   = Re( Σ_p conj(ph_t)_p · z_t_p ) / P    (B,D) 固定维线性读出

``q = k_j`` 时相位共轭相长；其它 key 的相位在 P 个基上近似正交相消（随机
傅里叶特征）。α 是主干权重，等效核带宽 ``exp(−α²‖Δk‖²/2)``；相比线性点积核
``k·k'``，它对**近邻干扰**的抑制强得多，且干扰项按 ``√N`` 相消而不是像
softmax 分母那样按 ``N`` 线性累积。

三种形式严格等价（与 SGC 的 FFT/IIR 对偶同构）
----------------------------------------------
* 整段 ``forward``：按 chunk 扫描，激活 ``O(chunk·P·D)``，不物化 L×L；
* 分块 ``chunk_forward``：块内 cumsum 扫描，块间只传 ``(B,P,D)`` 状态；
* 流式 ``step``：单 token 递推，O(1) 状态、O(1) 计算、严格因果。

ρ=1 是无阻尼极限（λ 对数等距取极大 decay_max 的端点）；ρ<1 时块内用
``ρ^{−s}`` 加权 cumsum，s 只取块内相对位置，数值稳定。

纯度：无 Q/K/V 投影、无 softmax 相似度矩阵、无 RoPE、无 KV 缓存、无位置表。
``ph`` 是随机傅里叶特征式的**内容相位编码**，不是 token↔token 注意力打分；
读出经过固定维线性映射，不构造 L×L 分数矩阵。

诚实边界：本通路只改变主干的内容寻址读出结构，不宣称语言建模质量或
「通用模型能力超过 transformer」（README §9）。有效状态维有限，负载超过
``O(P·D)`` 后仍饱和；扩大 P 可把饱和点推后，代价是常数级状态与计算。
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

import torch
import torch.nn as nn

from .sgc import LayerStreamState, SpectralGlobalConv

__all__ = ["PhaseSpectrumMemory", "PhaseBoundSGC"]


class PhaseSpectrumMemory(nn.Module):
    """相位谱内容寻址记忆：整段 / 分块 / 流式 三形式同一算子。

    Args:
        dim: 通道宽度 D。
        bases: 地址谱基数量 P（有效状态维 P·D）。
        alpha: 相位核带宽（主干权重；越大越抑制近邻干扰）。
        rho: 地址谱组的衰减率，默认 1.0（无阻尼极限）。
        gate_gain: 内容门控锐度（标量参数，同 SGC 的 gain 口径）。
        chunk: 整段/分块扫描的块长，激活 O(chunk·P·D)。
        learn_omega: ``omega`` 是否参与训练（False = 固定随机傅里叶特征）。
        omega_ortho_aux: 是否提供地址正交化辅助损失（训练侧显式取用）。
    """

    def __init__(self, dim: int, bases: int = 256, alpha: float = 60.0,
                 rho: float = 1.0, gate_gain: float = 50.0,
                 chunk: int = 64, learn_omega: bool = False,
                 omega_ortho_aux: bool = False,
                 gate_init: float = -2.0) -> None:
        super().__init__()
        if bases < 1 or chunk < 1:
            raise ValueError("bases and chunk must be >= 1")
        if not 0.0 < rho <= 1.0:
            raise ValueError("rho must be in (0, 1]")
        self.dim, self.bases, self.chunk = int(dim), int(bases), int(chunk)
        self.rho, self.gate_gain = float(rho), float(gate_gain)
        # ω：固定随机频率（P,D）/√D；可切为可训练参数做地址正交化
        omega = torch.randn(self.bases, self.dim) / (self.dim ** 0.5)
        self.omega = nn.Parameter(omega, requires_grad=bool(learn_omega))
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))
        #: 内容读出的**可学注入门**（logit）。初始为负是刻意的：相位谱读出
        #: 是随机傅里叶特征的加权和，未训练时 std 约为主干三路混合的 10 倍，
        #: 直接加进去会淹没 SGC 的 long/local/inst 通路（实测小语料 LM 劣化
        #: 0.77 nats）。给一个从小值起步的门，让模型自己决定启用多少。
        self.inject_gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.write_gate = nn.Linear(self.dim, 1, bias=True)
        nn.init.zeros_(self.write_gate.weight)
        nn.init.constant_(self.write_gate.bias, 0.0)
        self.omega_ortho_aux = bool(omega_ortho_aux)

    # -- 主干内部算子 ---------------------------------------------------------
    def phase(self, h: torch.Tensor) -> torch.Tensor:
        """(B,*,D) -> (B,*,P) 复数内容相位；无成对打分。

        相位累计固定在 fp32：α·ωᵀh 是指数里的量，bf16/fp16 的 7~10 bit
        尾数会把近邻 key 的相位差抹平，直接毁掉核带宽带来的干扰抑制。
        主干 I/O 仍是计算精度（读出后 cast 回去），只有这一处中间量升精度，
        与 ``sgc.py`` 的 ``recurrent_dtype`` 同一处理口径。
        """
        hr = h.real if torch.is_complex(h) else h
        proj = torch.matmul(hr.to(torch.float32),
                            self.omega.to(torch.float32).transpose(0, 1))
        return torch.exp(1j * self.alpha.to(torch.float32) * proj)

    def gate(self, h: torch.Tensor) -> torch.Tensor:
        """(B,*,D) -> (B,*,1) 内容门控；σ 的锐度是主干标量参数。"""
        return torch.sigmoid(self.gate_gain * self.write_gate(h))

    @staticmethod
    def _decay(rho: float, n: int, device, dtype) -> torch.Tensor:
        return torch.pow(torch.tensor(rho, device=device, dtype=dtype),
                         torch.arange(n, device=device, dtype=dtype))

    def readout(self, ph: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """共轭相长读出；(B,*,P,D) -> (B,*,D)，固定维线性映射。"""
        return torch.real((torch.conj(ph).unsqueeze(-1) * z).sum(dim=-2)) / self.bases

    @staticmethod
    def _state_cdtype(dtype) -> torch.dtype:
        """低精度计算时状态仍是 complex64（与 fp32 相位累计一致），不升 complex128。"""
        return (torch.complex64 if dtype in (torch.float32, torch.bfloat16, torch.float16)
                else torch.complex128)

    def init_state(self, batch: int, device, dtype=torch.float32) -> torch.Tensor:
        """(B,P,D) 复数常驻状态，与序列长度无关。"""
        return torch.zeros(batch, self.bases, self.dim, device=device,
                           dtype=self._state_cdtype(dtype))

    def state_bytes(self, batch: int, dtype=torch.float32) -> int:
        cd = self._state_cdtype(dtype)
        return batch * self.bases * self.dim * (8 if cd == torch.complex64 else 16)

    # -- 形式 1：整段（分块扫描，不物化 L×L）---------------------------------
    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, None]:
        out = []
        L = h.shape[1]
        s = self.init_state(h.shape[0], h.device, h.dtype)
        for c0 in range(0, L, self.chunk):
            o, s = self.chunk_forward(h[:, c0:c0 + self.chunk], s)
            out.append(o)
        return torch.cat(out, dim=1), None

    # -- 形式 2：分块（块内 cumsum，块间传状态）------------------------------
    def chunk_forward(self, h: torch.Tensor, state: torch.Tensor
                      ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, C, D = h.shape
        ph = self.phase(h)                                   # (B,C,P) complex
        g = self.gate(h)                                     # (B,C,1)
        hc = h.to(ph.dtype)
        a = (g.to(ph.dtype)).unsqueeze(2) * ph.unsqueeze(3) * hc.unsqueeze(2)  # (B,C,P,D)
        rd = h.real.dtype if torch.is_complex(h) else h.dtype
        if self.rho == 1.0:
            z = state.unsqueeze(1) + torch.cumsum(a, dim=1)
        else:
            r = self._decay(self.rho, C, h.device, torch.float32).to(ph.dtype)  # ρ^s，fp32 累计
            inv = (1.0 / r).to(ph.dtype)
            z = (torch.cumsum(a * inv.view(1, C, 1, 1), dim=1) * r.view(1, C, 1, 1)
                 + state.unsqueeze(1) * (self.rho * r).view(1, C, 1, 1))
        o = self.readout(ph, z)                              # (B,C,D)
        return o.to(rd), z[:, -1]

    # -- 形式 3：流式（O(1)）-------------------------------------------------
    def step(self, h: torch.Tensor, state: torch.Tensor
             ) -> Tuple[torch.Tensor, torch.Tensor]:
        """h: (B,1,D)；返回 (B,1,D) 读出与 (B,P,D) 新状态。"""
        B, one, D = h.shape
        assert one == 1, "step() consumes exactly one position"
        ph = self.phase(h)[:, 0, :]                          # (B,P)
        g = self.gate(h)[:, 0, :]                            # (B,1)
        hc = h[:, 0, :].to(ph.dtype)
        a = g.to(ph.dtype).unsqueeze(1) * ph.unsqueeze(2) * hc.unsqueeze(1)
        z = self.rho * state + a
        o = self.readout(ph.unsqueeze(1), z.unsqueeze(1))   # (B,1,D)
        rd = h.real.dtype if torch.is_complex(h) else h.dtype
        return o.to(rd), z

    def ortho_aux_loss(self, h: torch.Tensor) -> Optional[torch.Tensor]:
        """地址正交化辅助损失（训练侧显式取用，主路径不自动加）。"""
        if not self.omega_ortho_aux:
            return None
        ph = self.phase(h)                                   # (B,C,P)
        gram = torch.matmul(ph, torch.conj(ph).transpose(-1, -2)) / self.bases
        eye = torch.eye(gram.shape[-1], device=h.device, dtype=gram.dtype)
        return (torch.abs(gram - eye) ** 2).mean()

    def extra_repr(self) -> str:
        return (f"dim={self.dim}, bases={self.bases}, alpha={float(self.alpha.detach()):.2f}, "
                f"rho={self.rho}, gate_gain={self.gate_gain}, chunk={self.chunk}, "
                f"learn_omega={self.omega.requires_grad}")


class PhaseBoundSGC(SpectralGlobalConv):
    """SGC + 相位谱内容寻址（``mixer="sgc-phase"``）。

    前三条通路（FFT 长程 / 深度局部卷积 / 瞬时项）与 :class:`SpectralGlobalConv`
    逐位一致；只覆盖内容寻址通路的三个钩子（与 ``sgc-d`` 同构）。
    """

    def __init__(self, dim: int, phase_bases: int = 256,
                 phase_alpha: float = 60.0, phase_rho: float = 1.0,
                 phase_gate_gain: float = 50.0, phase_chunk: int = 64,
                 phase_learn_omega: bool = False,
                 phase_omega_ortho_aux: bool = False,
                 base_scale_init: float = 0.1,
                 content_scale_init: float = 1.0,
                 content_mode: str = "out_proj",
                 gate_init: float = -2.0,
                 phase_only: bool = False,
                 content_norm: bool = False,
                 channel_gate: bool = False, **kwargs: Any) -> None:
        super().__init__(dim=dim, **kwargs)
        if content_mode not in ("out_proj", "residual", "off"):
            raise ValueError("content_mode must be 'out_proj' | 'residual' | 'off'")
        #: 内容读出如何进残差流：
        #:  ``off``——完全不参与输出也不计算，用于语言建模等不需要按内容取址的
        #:   任务：前向与纯 SGC 逐位等价、训练耗时回到纯 SGC 档位，同时保留
        #:   ``mixer=sgc-phase`` 的状态/接口一致性（切换只改一个配置字段）。
        #:  ``out_proj``（默认）——只经 ``out_proj`` 读出，被其 0.02 初始化压住，
        #:   需要真的有用才会被学出来；对语言建模友好，不注入未训练的随机响应。
        #:  ``residual``——cad.py 式自带残差尺度直加，绕过 out_proj 的 1/50 压制，
        #:   对 MQAR / 近邻干扰这类按内容取址任务有利，但会损害 LM 训练初期。
        self.content_mode = content_mode
        self.phase_only = bool(phase_only)
        #: 内容读出幅度归一化（默认关，关时逐位保持旧行为）。开启后把读出
        #: 逐 (B,pos) 的 RMS 对齐到隐状态 h 的 RMS，消除「未训练读出 std 是
        #: 主干三路 10 倍」的幅度失配；这样注入门不必取极小负值才能不淹没
        #: 主干，梯度也能真正进入相位谱通路。归一化是逐位置的确定性函数，
        #: 不引入跨时间依赖，整段 / 分块 / 流式三形式仍然一致。
        self.content_norm = bool(content_norm)
        #: 零初始化逐通道注入门（默认关）。与标量 sigmoid(inject_gate) 不同，
        #: 线性门在零点的梯度是 d(g·o)/dg = o ≠ 0，而 sigmoid(-8) 的梯度约
        #: 3e-4、200 步内根本学不动。零初始化让初始前向严格等价于纯 SGC，
        #: 同时给内容通路一条有梯度的学习路径（LoRA 式零门）。
        self.channel_gate = (nn.Parameter(torch.zeros(dim))
                             if channel_gate else None)
        self.phase = PhaseSpectrumMemory(
            dim=dim, bases=phase_bases, alpha=phase_alpha, rho=phase_rho,
            gate_gain=phase_gate_gain, chunk=phase_chunk,
            learn_omega=phase_learn_omega,
            omega_ortho_aux=phase_omega_ortho_aux,
            gate_init=gate_init)
        self.base_scale = nn.Parameter(torch.tensor(float(base_scale_init)))
        self.content_scale = nn.Parameter(torch.tensor(float(content_scale_init)))

    def _scale_base(self, y: torch.Tensor) -> torch.Tensor:
        if self.phase_only:
            return y * 0.0
        if self.content_mode == "off":
            return y                      # off 档三路混合不缩放，与纯 SGC 逐位一致
        return y * self.base_scale.to(y.dtype)

    def _content_residual(self, res: torch.Tensor,
                          content: Optional[torch.Tensor]) -> torch.Tensor:
        if content is None or self.content_mode != "residual":
            return res                      # out_proj 模式：内容只读出一次，不直加残差
        return res + self.content_scale.to(res.dtype) * content.to(res.dtype)

    # -- 三种形式（钩子）------------------------------------------------------
    def _inj(self) -> torch.Tensor:
        return torch.sigmoid(self.phase.inject_gate)

    def _post_content(self, o: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """注入门 + 可选幅度归一化；三种形式共用，保证逐位一致。"""
        if self.content_norm:
            hr = h.real if torch.is_complex(h) else h
            target = torch.sqrt(hr.pow(2).mean(dim=-1, keepdim=True))
            current = torch.sqrt(o.pow(2).mean(dim=-1, keepdim=True)) + 1e-6
            o = o * (target / current).to(o.dtype)
        if self.channel_gate is not None:
            o = o * self.channel_gate.to(o.dtype).view(*([1] * (o.dim() - 1)), -1)
        return (self._inj().to(h.dtype) * o).to(h.dtype)

    def _content_branch(self, h: torch.Tensor) -> Optional[torch.Tensor]:
        if self.content_mode == "off":
            return None
        o, _ = self.phase.forward(h)
        return self._post_content(o, h)

    def _content_chunk(self, h: torch.Tensor,
                       state: Optional[LayerStreamState]
                       ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        s = state.delta_state if state is not None else None
        if self.content_mode == "off":
            return None, s
        if s is None:
            s = self.phase.init_state(h.shape[0], h.device, h.dtype)
        o, s_new = self.phase.chunk_forward(h, s)
        return self._post_content(o, h), s_new

    def _content_step(self, h: torch.Tensor, state: LayerStreamState
                      ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        s = state.delta_state
        if self.content_mode == "off":
            return None, s
        if s is None:
            s = self.phase.init_state(h.shape[0], h.device, h.dtype)
        o, s_new = self.phase.step(h, s)
        return self._post_content(o, h), s_new

    # -- 状态 ----------------------------------------------------------------
    def init_state(self, batch: int, device, dtype) -> LayerStreamState:
        st = super().init_state(batch, device, dtype)
        st.delta_state = self.phase.init_state(batch, device, torch.float32)
        return st

    def streaming_state_bytes(self, batch: int, dtype=torch.float32) -> int:
        return super().streaming_state_bytes(batch, dtype) + self.phase.state_bytes(batch, torch.float32)

    def phase_aux_loss(self, h: torch.Tensor) -> Optional[torch.Tensor]:
        return self.phase.ortho_aux_loss(h)

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, content_addr='phase-spectrum', {self.phase.extra_repr()}"
