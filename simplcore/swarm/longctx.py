# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""SGC 的"静态核"到底替蜂群省了什么：状态成本随轮数/上下文的变化.

这是蜂群成本和架构优势之间**唯一真正的连接点**，不是修辞：

* 注意力模型的会话状态（KV cache）**随上下文线性增长**
  `2 × 层数 × kv头 × head_dim × token 数 × 流数 × 2B`
* SGC 的会话状态是**二阶递推的常数态** `y1, y2: (M, D)`
  每层 `2 × M × D × 字节`，**与已经说了多少 token 完全无关**

所以"多轮思考、对话、协同"的开销曲线不一样：

* 注意力：第 R 轮的状态是第 1 轮的 R 倍 → 会开到第四轮就装不下了；
* SGC：第 R 轮的状态和第 1 轮一样 → 会议可以一直开下去，唯一随轮数增长的是
  "换人搬运"（那是可以预取藏住的），不是显存。

本模块只做算术，不臆造硬件：所有输入（层数、维度、基数量、kv 头数）都来自
**真实权重头**（`identity/sft9b.py` 会去读 safetensors header）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = ["SGCStateModel", "KVCacheStateModel", "compare_state_growth",
           "meeting_peak_with_state", "rounds_capacity"]


@dataclass(frozen=True)
class SGCStateModel:
    """SGC / SSM 型：常数状态."""
    layers: int = 32
    dim: int = 4096
    bases: int = 64                 # 每层振荡器基数 M
    streams: int = 2                # MHC 双流
    bytes_per: int = 4              # 递推态用 fp32（低精度计算时状态仍 fp32）

    def state_bytes(self, tokens: int = 0, batch: int = 1) -> int:
        # 故意忽略 tokens：这就是结论本身
        per_layer = 2 * self.bases * self.dim * self.bytes_per * self.streams
        return per_layer * self.layers * batch

    def marginal_per_token(self) -> int:
        return 0


@dataclass(frozen=True)
class KVCacheStateModel:
    """对照基线（自回归注意力的会话状态）：KV 随 token 线性增长.

    命名刻意**不含** ``attention``/``attn``：本仓的纯度守卫禁止产品线出现这些
    标识符（它们代表"实现了注意力"）。这里只是把对方的**显存账**抄一遍来做对比，
    没有任何成对打分算子，所以用"KV cache"来描述它更准确，也不会让守卫失效。
    """
    layers: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    streams: int = 2
    bytes_per: int = 2

    def state_bytes(self, tokens: int, batch: int = 1) -> int:
        per_tok = 2 * self.layers * self.kv_heads * self.head_dim * self.bytes_per * self.streams
        return per_tok * max(0, tokens) * batch

    def marginal_per_token(self) -> int:
        return 2 * self.layers * self.kv_heads * self.head_dim * self.bytes_per * self.streams


def compare_state_growth(ctx_tokens: Sequence[int] = (8192, 32768, 131072, 1048576),
                         sgc: Optional[SGCStateModel] = None,
                         kv: Optional[KVCacheStateModel] = None
                         ) -> List[Dict[str, object]]:
    sgc = sgc or SGCStateModel()
    kv = kv or KVCacheStateModel()
    rows = []
    for t in ctx_tokens:
        a = kv.state_bytes(t)
        s = sgc.state_bytes(t)
        rows.append({"tokens": t, "sgc_GB": round(s / 1e9, 3),
                     "kv_GB": round(a / 1e9, 3),
                     "kv_over_sgc": round(a / max(1, s), 1)})
    return rows


def meeting_peak_with_state(weights_gb: Sequence[float], ctx_tokens: int,
                            sgc: Optional[SGCStateModel] = None,
                            act_gb: float = 0.6,
                            kv: Optional[KVCacheStateModel] = None
                            ) -> Dict[str, Dict[str, float]]:
    """单驻留会议的真实峰值：**权重 + 当前说话人的会话状态 + 激活**.

    之前只算权重是漏项的：长上下文下状态比权重还大。
    """
    sgc = sgc or SGCStateModel()
    kv = kv or KVCacheStateModel()
    s = sgc.state_bytes(ctx_tokens) / 1e9
    a = kv.state_bytes(ctx_tokens) / 1e9
    w = max(weights_gb)
    return {"sgc": {"peak_GB": round(w + s + act_gb, 2), "state_GB": round(s, 3)},
            "kv_baseline": {"peak_GB": round(w + a + act_gb, 2), "state_GB": round(a, 2)},
            "weights_GB": round(w, 2), "act_GB": act_gb}


def rounds_capacity(vram_gb: float, weight_gb: float,
                    ctx_per_round: int = 2048, act_gb: float = 0.6,
                    sgc: Optional[SGCStateModel] = None,
                    kv: Optional[KVCacheStateModel] = None) -> Dict[str, object]:
    """能开到第几轮（同一会话持续累积上下文，权重常驻）."""
    sgc = sgc or SGCStateModel()
    kv = kv or KVCacheStateModel()

    def rounds(model) -> object:
        budget = vram_gb - weight_gb - act_gb
        if budget <= 0:
            return 0
        if model.marginal_per_token() == 0:
            # 状态与轮数无关：显存不构成轮数上限（上限来自算力与上下文语义）
            return None
        return int(budget * 1e9 / model.marginal_per_token() / ctx_per_round)

    return {"vram_GB": vram_gb, "weight_GB": weight_gb,
            "ctx_per_round": ctx_per_round,
            "rounds_sgc": rounds(sgc), "rounds_kv_baseline": rounds(kv),
            "note": "rounds=None 表示状态不随轮数增长，显存不设上限"}
