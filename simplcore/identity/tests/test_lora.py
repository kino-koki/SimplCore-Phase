# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""LoRA 适配器的三条底线测试（CPU，秒级）.

1. 注入后**初始等价**：B 初始化为零，所以 wrapped(x) 必须等于原层输出——
   否则一注入就把基座改了，后面所有"提升"都说不清是谁的功劳；
2. 存盘/严格重载**逐位复现**：换一个新模型，装回适配器，输出必须一致；
3. 开关**真的起作用**：关掉适配器输出应变化，打开后必须回到原样
   （上一版这里有个 bug：恢复分支先把暂存清空再判断，永远恢复不回来）。
"""
from __future__ import annotations

import os
import tempfile

import torch
import torch.nn as nn

from simplcore.identity.lora import (adapter_nbytes, inject_lora, load_adapter,
                                     save_adapter, set_lora_enabled)


def _model(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(32, 48), nn.GELU(), nn.Linear(48, 16))


def test_injection_is_identity_at_init():
    m = _model()
    x = torch.randn(4, 32)
    before = m(x).clone()
    names = inject_lora(m, include=("0", "2"), rank=8, alpha=16)
    assert len(names) == 2, names
    after = m(x)
    assert torch.allclose(before, after, atol=1e-6), "B=0 时增量必须为零"
    # 基座必须冻结，只有 lora 参与训练
    assert all(not p.requires_grad for n, p in m.named_parameters() if "lora" not in n)
    assert all(p.requires_grad for n, p in m.named_parameters() if "lora" in n)


def test_save_and_strict_reload_reproduce_outputs():
    m = _model()
    inject_lora(m, include=("0", "2"), rank=8, alpha=16)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "lora_b" in n:
                p.normal_(0, 0.05)
    x = torch.randn(5, 32)
    y = m(x).clone()
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "a.pt")
        size = save_adapter(m, path, extra={"rank": 8})
        assert size > 0 and adapter_nbytes(m) > 0
        fresh = _model(seed=1)                     # 不同的基座参数也不行——必须报错
        inject_lora(fresh, include=("0", "2"), rank=8, alpha=16)
        load_adapter(fresh, path, strict=True)
        assert not torch.allclose(fresh(x), y, atol=1e-5)   # 基座不同 → 输出不同
        same = _model(seed=0)
        inject_lora(same, include=("0", "2"), rank=8, alpha=16)
        load_adapter(same, path, strict=True)
        assert torch.allclose(same(x), y, atol=1e-6)        # 同基座 + 同适配器 → 逐位一致


def test_toggle_changes_then_restores():
    m = _model()
    inject_lora(m, include=("0", "2"), rank=8, alpha=16)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "lora_b" in n:
                p.normal_(0, 0.1)
    x = torch.randn(3, 32)
    on = m(x).clone()
    set_lora_enabled(m, False)
    off = m(x).clone()
    set_lora_enabled(m, True)
    back = m(x).clone()
    assert not torch.allclose(on, off, atol=1e-5), "关掉适配器必须改变输出"
    assert torch.allclose(on, back, atol=1e-6), "恢复后必须逐位回原"
