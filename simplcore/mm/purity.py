# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""纯度审计：确认多模态模型里**没有任何注意力残留**.

判据不是"类名叫 SGC"，而是扫真实的子模块与参数名（``report9b.py`` 用的是
同一套口径，两处保持一致）：

* 子模块类名命中 ``MultiheadAttention / Attention / SelfAttention / CrossAttention``；
* 参数名含 ``q_proj / k_proj / v_proj / o_proj / qkv / to_q / to_k / to_v / to_out``；
* 参数名含 ``attn``（在 mm 包里 attn 只应出现在注释里，不应出现参数）。

负控测试（``test_purity_detects_attention``）用一个真的 ``MultiheadAttention``
去撞审计器，确保它不是"永远返回纯"的空检查。
"""
from __future__ import annotations

from typing import Dict, List

import torch.nn as nn

__all__ = ["audit_purity", "ATTENTION_CLASS_HINTS", "ATTENTION_PARAM_HINTS"]

ATTENTION_CLASS_HINTS = ("multiheadattention", "attention", "selfattention",
                         "crossattention", "flashattention")
ATTENTION_PARAM_HINTS = ("q_proj", "k_proj", "v_proj", "o_proj", "qkv",
                         "to_q", "to_k", "to_v", "to_out", "attn.")


def audit_purity(module: nn.Module) -> Dict[str, object]:
    """返回 ``{"pure": bool, "violations": [...], "n_params": int}``。"""
    violations: List[str] = []
    for name, sub in module.named_modules():
        cls = type(sub).__name__.lower()
        if any(h in cls for h in ATTENTION_CLASS_HINTS):
            violations.append(f"module {name or '<root>'}: class {type(sub).__name__}")
    for pname, _ in module.named_parameters():
        low = pname.lower()
        if any(h in low for h in ATTENTION_PARAM_HINTS):
            violations.append(f"param {pname}")
    n_params = sum(p.numel() for p in module.parameters())
    return {"pure": not violations, "violations": violations, "n_params": n_params}
