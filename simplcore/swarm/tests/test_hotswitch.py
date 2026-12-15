# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""热切换（适配器模式）与换人成本的回归测试.

盯四件事：
1. 换人的字节数不能回到"整模型"——适配器模式必须是 adapter+state；
2. 适配器模式下 host 只需要装几十 MB，不能要求 90GB 页缓存；
3. 全量模式下本机（3.9GB RAM）必须自报 page_cache_feasible=False，不许乐观；
4. LoRA 目标只落在 text 塔，视觉塔一个不许碰。
"""
from __future__ import annotations

import os
import tempfile

from simplcore.identity.sft9b import read_headers
from simplcore.swarm.hotswitch import (adapter_tensors, make_adapter_files,
                                       measure_read, switch_plan)
from simplcore.swarm.meeting import Meeting, Turn
from simplcore.swarm.pool import ModelCard

# Configurable home root (hygiene); checkpoint sub-paths are appended
# explicitly.  Set SIMPLCORE_WEIGHTS_ROOT to restore any historical
# absolute location; the default reproduces the original layout with
# no absolute literal.
_WEIGHTS_ROOT = os.environ.get('SIMPLCORE_WEIGHTS_ROOT') or str(
    os.path.expanduser('~'))

CKPT = _WEIGHTS_ROOT + "/sn9b/weights"


def _cards():
    return [ModelCard("loop-9b", 9.41, int(18.832e9)),
            ModelCard("qwen-27b", 27.0, int(54.0e9)),
            ModelCard("wemm-video", 9.0, int(18.0e9))]


def test_adapter_switch_moves_far_less_than_weights():
    cards = _cards()
    m = Meeting(cards, adapter_bytes=23_070_000, state_bytes=134_200_000,
                host_GBps=0.23, decode_tokens_per_s=40.0)
    turns = [Turn(c.name, "", 512) for c in cards] * 2
    rep = m.run(turns)
    # 适配器 + 状态 157MB，H2D 64GB/s 下 6 次合计 ≈ 15ms，绝不是 2838ms
    assert rep.device_copy_ms < 100, rep.device_copy_ms
    assert rep.exposed_ms == 0.0
    assert m.switch_bytes("loop-9b") == 23_070_000 + 134_200_000


def test_adapter_mode_host_requirement_is_small():
    req = Meeting(_cards(), adapter_bytes=23_070_000, state_bytes=134_200_000).requirements()
    assert req["switch_mode"] == "adapter"
    assert req["host_adapter_GB"] < 0.1
    assert req["page_cache_feasible"] is True
    assert req["vram_GB"] > 54.0            # 主干仍要占卡，不许假装不要


def test_full_weight_mode_is_honest_about_ram():
    req = Meeting(_cards()).requirements()
    assert req["switch_mode"] == "full-weight"
    assert req["models_GB"] > 90.0
    assert req["page_cache_feasible"] is False   # 本机 3.9GB，装不下就说不装不下


def test_switch_plan_bytes_ratio():
    plan = switch_plan(23_070_000, 134_200_000, int(18.832e9), disk_gbps=0.23)
    assert plan["bytes_ratio"] > 100
    assert plan["speedup_vs_full"] > 100
    # 冷读时间必须落在"秒级"这一档，不能报告成毫秒（那是热读）
    assert plan["switch_ms"] > 100


def test_lora_targets_avoid_visual_tower():
    if not os.path.isdir(CKPT):
        return
    headers = read_headers(CKPT)
    targets = adapter_tensors(headers, rank=16)
    assert targets, "no LoRA target found"
    assert all("visual" not in n for n, *_ in targets)
    params = sum(r * i + o * r for _n, o, i, r in targets)
    assert 10_000_000 < params < 13_000_000, params


def test_adapter_file_size_matches_real_shapes():
    if not os.path.isdir(CKPT):
        return
    headers = read_headers(CKPT)
    targets = adapter_tensors(headers, rank=16)[:4]
    with tempfile.TemporaryDirectory() as td:
        paths = make_adapter_files(targets, out_dir=td, names=("t",))
        size = os.path.getsize(paths["t"])
    expect = sum((r * i + o * r) * 2 for _n, o, i, r in targets)
    assert size == expect, (size, expect)
