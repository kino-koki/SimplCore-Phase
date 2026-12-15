# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""测试用的 config 构造器（**不是预设表**）。

仓库已删除 ``SIMPLCORE_PRESETS``：模型规模只由 ``configs/*.yaml`` 决定。
测试里需要"某个宽度深度"时，用这里的显式字段拼出来，而不是按键名查表——
按键名查表会让测试在"预设被改"时静默漂移，这正是要拆掉的东西。
"""
from __future__ import annotations

from ..model.config import SimplCoreConfig

#: 流水线/流式/数值一致性测试的最小形状。
_TINY = dict(vocab_size=1024, dim=128, num_layers=2, num_bases=16,
             decay_max=256, local_kernel=4, num_heads=4)


def model(**kw) -> SimplCoreConfig:
    """按显式字段构造 config；未给字段取 tiny 夹具的值。"""
    base = dict(_TINY)
    base.update(kw)
    return SimplCoreConfig.from_dict(base)


#: 30M 级（12288 词表 / d512 / 10 层 / ffn 2.0）
W30 = dict(vocab_size=12288, dim=512, num_layers=10, num_bases=32,
           decay_max=4096, local_kernel=4, num_heads=8, ffn_ratio=2.0)
#: 1B 级（32000 词表 / d2048 / 15 层 / ffn 4.0）
W1B = dict(vocab_size=32000, dim=2048, num_layers=15, num_bases=128,
           decay_max=16384, local_kernel=4, num_heads=16, ffn_ratio=4.0)
#: 2B 级（32000 词表 / d2048 / 31 层）
W2B = dict(vocab_size=32000, dim=2048, num_layers=31, num_bases=128,
           decay_max=4_000_000, local_kernel=4, num_heads=16, ffn_ratio=4.0,
           sgc_init_mode="logfreq", sgc_rho_param="logspace")
