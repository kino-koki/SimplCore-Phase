# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""``sgc-d``：SGC + delta 规则内容寻址（SGC-CA）。

定位（一句话）
--------------
它仍然是 SGC 的四条通路（长程谱卷积 / 局部因果卷积 / 瞬时项 / **内容寻址**），
前三条不变；第四条把 ``docs/RETRIEVAL_BOUND.md`` 里"容量够、读出结构是瓶颈"
的那一步补上：矩阵状态 + 按内容的残差写入（delta 规则），读写都在归一化
残差流 ``h`` 上。

为什么这条通路能补上"取址"
--------------------------
SGC 的三条通路都是 ``y_t = Σ_τ ψ(τ) u_{t-τ}`` 形式：核与输入无关，逐 token
门控只改幅度。要做 ``o_t = value of the key that matches q_t``，必须有
``(q_t·k_s)`` 的成对打分。delta 记忆把它压进一个 ``d×d`` 矩阵状态：

    o_t = S_{t-1}ᵀ q_t,        w_t = β_t (v_t − S_{t-1}ᵀ k_t),
    S_t = S_{t-1} + k_t w_tᵀ

读出是"按内容寻址"的（q 与历史 key 的内积决定取哪条），写入是**残差式**
的（只写"当前记忆还没覆盖的部分"），所以同一个 key 重写会覆盖而不是
叠加。这是 DeltaNet 的算子（arXiv:2406.06484），本仓库把它接在 SGC 上，
不引入任何 token↔token 成对打分、不引入 KV 缓存、状态与 L 无关。

与 ``sgc-bind`` 的区别
----------------------
``sgc-bind`` 是定容 FIFO 槽：写位置是 ``t mod S``，槽满即覆盖，容量 S 写死；
它是"哈希表"，能证明绑定能力存在，但不能当通用记忆用。
``sgc-d`` 是**内容写址**（写哪个槽由 β 与残差决定，没有槽号），
状态 ``H·d²`` 固定、可学、可训练到任意规模（DeltaNet 已在 1.3B/100B token
上验证过），这是它作为"通用模型组件"与 bsgc 的本质差别。
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

import torch
import torch.nn as nn

from .delta import DeltaMemory
from .sgc import LayerStreamState, SpectralGlobalConv, recurrent_dtype


class ContentAddressedSGC(SpectralGlobalConv):
    """SGC + delta 规则联想记忆（``mixer="sgc-d"``）。

    Args:
        dim: 通道宽度。
        delta_heads: delta 记忆的头数（``dim % heads == 0``）。
        delta_chunk: 训练路径的分块长度。
        delta_gate_init: 记忆注入门 logit 初值。
        其余参数透传 :class:`SpectralGlobalConv`。
    """

    def __init__(self, dim: int, delta_heads: int = 8,
                 delta_chunk: int = 64, delta_gate_init: float = 0.0,
                 delta_shift: int = 0, base_scale_init: float = 0.1,
                 content_scale_init: float = 1.0,
                 delta_only: bool = False, **kwargs: Any) -> None:
        super().__init__(dim=dim, **kwargs)
        # delta_only=True：本层只留内容寻址通路（长程/局部/瞬时三路乘 0）。
        # 用于"绑定层"和"SGC 层"交错排布，也用于隔离实验——证明 MQAR 上的
        # ln G 捷径确实来自三路混合提供的 bag-of-tokens。
        self.delta_only = bool(delta_only)
        self.delta = DeltaMemory(dim=dim, heads=delta_heads,
                                 chunk=delta_chunk,
                                 gate_init=delta_gate_init,
                                 shift=delta_shift)
        # 三路混合（长程/局部/瞬时）的初始幅度。0.1 起步 = 先学绑定，后学长程。
        self.base_scale = nn.Parameter(torch.tensor(float(base_scale_init)))
        # 内容通路自带的残差读出尺度（1.0 = 与残差同量级，不被 out_proj 的
        # 0.02 初始化压掉 50×）。
        self.content_scale = nn.Parameter(torch.tensor(float(content_scale_init)))

    def _scale_base(self, y: torch.Tensor) -> torch.Tensor:
        if self.delta_only:
            return y * 0.0
        return y * self.base_scale.to(y.dtype)

    def _content_residual(self, res: torch.Tensor,
                          content: Optional[torch.Tensor]) -> torch.Tensor:
        if content is None:
            return res
        return res + self.content_scale.to(res.dtype) * content.to(res.dtype)

    # -- 三条形式的读出 ------------------------------------------------------
    def _content_branch(self, h: torch.Tensor) -> Optional[torch.Tensor]:
        o, _ = self.delta.forward(h)
        return (self.delta.gate.to(o.dtype) * o).to(h.dtype)

    def _content_chunk(self, h: torch.Tensor,
                       state: Optional[LayerStreamState]
                       ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        s = state.delta_state if state is not None else None
        if s is None:
            s = self.delta.init_state(h.shape[0], h.device, torch.float32)
        o, s_new = self.delta.chunk_forward(h, s)
        return (self.delta.gate.to(o.dtype) * o).to(h.dtype), s_new

    def _content_step(self, h: torch.Tensor, state: LayerStreamState
                      ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        s = state.delta_state
        if s is None:
            s = self.delta.init_state(h.shape[0], h.device, torch.float32)
        o, s_new = self.delta.step(h, s)
        return (self.delta.gate.to(o.dtype) * o).to(h.dtype), s_new

    # -- 状态 ----------------------------------------------------------------
    def init_state(self, batch: int, device, dtype) -> LayerStreamState:
        st = super().init_state(batch, device, dtype)
        st.delta_state = self.delta.init_state(batch, device, torch.float32)
        return st

    def streaming_state_bytes(self, batch: int, dtype=torch.float32) -> int:
        n = super().streaming_state_bytes(batch, dtype)
        n += self.delta.state_bytes(batch, dtype)
        return n

    def extra_repr(self) -> str:
        base = super().extra_repr()
        return (f"{base}, content_addr='delta', shift={self.delta.shift}, "
                f"delta_heads={self.delta.heads}, "
                f"delta_chunk={self.delta.chunk}, "
                f"mem_gate={float(self.delta.gate.detach()):.3f}")
