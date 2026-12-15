# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""驻留池守护测试：峰值必须小于并发、换人次数可数、状态按 GQA 算、mmap 可测."""
from __future__ import annotations

import os
import tempfile

from simplcore.swarm.pool import (ModelCard, layer_stream_plan, plan_meeting,
                                  plan_pool, prefetch_plan, transfer_ms,
                                  MmapPool, measure_mmap_bandwidth)


def _cards():
    return [ModelCard("a-9b", 9.0, int(18e9), n_layers=32, hidden=4096),
            ModelCard("b-27b", 27.0, int(54e9), n_layers=64, hidden=5120),
            ModelCard("c-9b", 9.0, int(18e9), n_layers=32, hidden=4096)]


def test_single_residency_peak_is_max_not_sum():
    seq = plan_pool(_cards())
    assert seq.peak_bytes() < seq.naive_peak_bytes()
    assert seq.peak_bytes() >= 54e9           # 至少得装得下最大的那个
    assert seq.peak_bytes() < 60e9            # 不能偷偷变成三份和


def test_int8_roughly_halves_peak():
    bf16 = plan_pool(_cards()).peak_bytes()
    int8 = plan_pool(_cards(), dtype="int8").peak_bytes()
    assert 0.4 < int8 / bf16 < 0.6


def test_meeting_swap_count_matches_speaker_changes():
    hp = plan_meeting(_cards(), ["a-9b", "b-27b", "a-9b"], rounds=1)
    assert hp.swaps == 3                      # a→b→a，三次装入
    hp2 = plan_meeting(_cards(), ["a-9b", "a-9b", "a-9b"], rounds=1)
    assert hp2.swaps == 1                     # 同一个人连着说不换


def test_shared_shards_reduce_swap_bytes():
    shared = [ModelCard("a", 9.0, int(18e9), shared_shards=("embed", "lm_head")),
              ModelCard("b", 9.0, int(18e9), shared_shards=("embed", "lm_head"))]
    plain = [ModelCard("a", 9.0, int(18e9)), ModelCard("b", 9.0, int(18e9))]
    s1 = plan_meeting(shared, ["a", "b"], rounds=1).swap_bytes
    s2 = plan_meeting(plain, ["a", "b"], rounds=1).swap_bytes
    assert s1 < s2


def test_state_bytes_use_gqa_not_hidden():
    c = ModelCard("x", 9.0, int(18e9), n_layers=32, hidden=4096,
                  n_heads=32, n_kv_heads=8)
    st = c.state_bytes(131072)
    # 2(K,V) * 32 层 * (4096*8/32) * 2 流 * 2 字节 * 131072 ≈ 34.4GB
    assert 3.0e10 < st < 3.8e10, st


def test_layer_stream_decision_is_honest():
    big = ModelCard("b-27b", 27.0, int(54e9), n_layers=64, hidden=5120)
    small = layer_stream_plan(big, vram_gb=24.0)
    assert small["stream_GB_per_token"] > 0
    assert small["tok_per_s"] < 5            # 层流式一定慢，不能包装成"免费"
    full = layer_stream_plan(big, vram_gb=80.0)
    assert full["stream_GB_per_token"] == 0.0 and full["tok_per_s"] is None


def test_prefetch_lead_scales_with_weight_size():
    a = prefetch_plan(int(9e9), decode_tokens_per_s=40.0)
    b = prefetch_plan(int(54e9), decode_tokens_per_s=40.0)
    assert 0 < a["lead_tokens"] < b["lead_tokens"]
    assert transfer_ms(int(54e9)) > transfer_ms(int(9e9))


def test_mmap_hot_read_is_not_slower_than_cold():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "shard.bin")
        with open(p, "wb") as f:
            f.write(os.urandom(8 << 20))
        out = measure_mmap_bandwidth({"m": [p]}, 4 << 20)
        assert out["cold_GBps"] > 0 and out["hot_GBps"] > 0
        assert out["hot_ms"] <= out["cold_ms"] * 1.5   # 允许抖动，但不能倒挂一倍


def test_mmap_pool_load_and_evict_are_idempotent():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "s.bin")
        with open(p, "wb") as f:
            f.write(b"\x01" * (1 << 20))
        pool = MmapPool({"m": [p]})
        ms, n = pool.load("m")
        assert n == 1 << 20 and ms >= 0
        pool.load("m")
        pool.evict("m")
        pool.evict("m")                      # 重复卸载不能抛
        pool.close()


def test_meeting_never_coresides_and_prefetches_first():
    from simplcore.swarm.meeting import Meeting, Turn
    cards = [ModelCard("a", 9.0, int(18e9)), ModelCard("b", 27.0, int(54e9)),
             ModelCard("c", 9.0, int(18e9))]
    m = Meeting(cards, call=lambda n, p, t: "ok", decode_tokens_per_s=40.0)
    turns = [Turn(s, "q", 512) for s in ("a", "b", "c")] * 2
    r = m.run(turns)
    assert r.resident_peak == 1                  # 任何时刻只有一份
    assert r.switches == 6
    ops = [e["op"] for e in r.events]
    # 每次 activate 之前必须有一次 prefetch
    for i, op in enumerate(ops):
        if op == "activate":
            assert "prefetch" in ops[:i]
    assert r.exposed_ms <= r.device_copy_ms
    assert r.hidden_ratio >= 0.0


def test_meeting_switch_cost_is_not_hidden_when_turn_is_short():
    """发言只有几十 token 时，预取来不及，暴露时间必须如实变长."""
    from simplcore.swarm.meeting import Meeting, Turn
    cards = [ModelCard("a", 9.0, int(18e9)), ModelCard("b", 27.0, int(54e9))]
    short = Meeting(cards, decode_tokens_per_s=40.0).run(
        [Turn("a", "q", 16), Turn("b", "q", 16)])
    long = Meeting(cards, decode_tokens_per_s=40.0).run(
        [Turn("a", "q", 512), Turn("b", "q", 512)])
    assert short.exposed_ms > long.exposed_ms


def test_meeting_reports_prerequisite_ram_and_exposes_slow_host():
    """host 装不下权重时，暴露时间必须变成百秒级——不许继续报 0ms."""
    from simplcore.swarm.meeting import Meeting, Turn
    cards = [ModelCard("a", 9.0, int(18e9)), ModelCard("b", 27.0, int(54e9))]
    fast = Meeting(cards, host_GBps=12.0).run([Turn("a", "", 512), Turn("b", "", 512)])
    slow = Meeting(cards, host_GBps=0.2).run([Turn("a", "", 512), Turn("b", "", 512)])
    assert fast.exposed_ms < 1.0
    assert slow.exposed_ms > 60000            # 磁盘带宽下就是几十上百秒
    req = Meeting(cards).requirements()
    assert req["models_GB"] > 70 and "page_cache_feasible" in req


def test_sgc_state_is_flat_in_context_length():
    from simplcore.swarm.pool import ModelCard
    sgc = ModelCard("s", 9.0, int(18e9), state="sgc", bases=64)
    kv = ModelCard("k", 9.0, int(18e9), state="kv")
    assert sgc.state_bytes(8192) == sgc.state_bytes(1048576)
    assert kv.state_bytes(1048576) > 100 * kv.state_bytes(8192)
