# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""登记表的守护测试：模态不许缺、显存账不许算错、上下文不许虚报.

2026-12-04 第 4 次改口：主脑换成 Nanbeige4.3-33B（SGC，稠密 52 层全换谱卷积），
旁边是 Loop-9B（v9b 干净版，快脑/说话）与 GUI-Owl-1.5-4B-Instruct（手）。
"""
from simplcore.swarm.residency import Resident, kv_gb, plan, swap_seconds
from simplcore.swarm.roster import (BUDGET_GB, MODALITIES, PARKED, REQUIRED,
                                    ROSTER, check_coverage, get, hot_set,
                                    required_modalities)


def test_required_modalities_all_present():
    c = check_coverage()
    assert c["ok"], c["missing"]
    assert set(REQUIRED) == {"text-reasoning", "computer-use", "video-understanding"}
    for m, keys in required_modalities().items():
        assert keys, m


def test_three_bee_composition():
    keys = {e.key for e in ROSTER}
    assert keys == {"nanbeige-33b", "loop-9b", "gui-owl-1.5-4b"}, sorted(keys)
    assert "qwen4-35b-a3b" not in keys                 # 上一版方案已作废


def test_each_bee_has_ten_million_context():
    """用户本轮硬要求：每个蜂的上下文都开到 10M —— 表里必须一致，不许有的写 512k."""
    for e in ROSTER:
        assert e.ctx == 10_000_000, (e.key, e.ctx)


def test_sgc_bees_have_no_kv_after_migration():
    """52 层全换谱卷积后没有 KV：kv_layers=0 才是迁移后的真实状态."""
    for k in ("nanbeige-33b", "loop-9b"):
        e = get(k)
        assert e.kv_layers == 0, k
        assert e.kv_gb(10_000_000) == 0.0


def test_gui_keeps_attention_and_a_window():
    """GUI 保留注意力：10M 精确 KV 不可行（实测 1373 GB），只能窗口+摘要."""
    e = get("gui-owl-1.5-4b")
    assert e.kv_layers == 36 and e.ctx_window == 8192
    assert 1.0 < e.kv_gb(10_000_000) < 2.0


def test_dense_33b_in_fp8_fits_with_hands():
    """bf16 66.3 GB 装不下 → FP8 34 GB；34 + 18 + 8.9 = 60.9 ≤ 64."""
    nb, lp, gu = get("nanbeige-33b"), get("loop-9b"), get("gui-owl-1.5-4b")
    assert nb.gb() < nb.params_b * 1.2, nb.gb()        # FP8 约 1 字节/参
    assert sum(e.gb() for e in (nb, lp, gu)) <= BUDGET_GB


def test_hot_set_is_brain_plus_fast_bee():
    assert hot_set() == ["nanbeige-33b", "loop-9b"]


def test_gui_can_swap_in_without_killing_anyone():
    cur = [Resident("nanbeige-33b", 34.0, 0, True), Resident("loop-9b", 18.0, 0, True)]
    p = plan(cur, "gui-owl-1.5-4b")
    assert p.ok, p.summary()                           # 34+18+8.9=60.9，装得下
    assert p.peak_gb <= BUDGET_GB


def test_brain_alone_fits():
    p = plan([], "nanbeige-33b")
    assert p.ok, p.summary()
    assert p.swap_s > 5                                # 34 GB 从盘读回，秒级


def test_impossible_budget_refuses():
    p = plan([], "nanbeige-33b", budget_gb=20.0)
    assert not p.ok and p.short_gb > 0 and not p.load


def test_swap_and_kv_monotonic():
    assert swap_seconds(34.0) > swap_seconds(8.9) > 0
    assert kv_gb(33.0, 8192) < kv_gb(33.0, 32768)


def test_parked_still_archived():
    for k in ("qwen4-35b-a3b", "sensenova-loop-9b", "qwen3.8-27b", "aescode-8b"):
        assert any(e.key == k for e in PARKED), k    # qwen4 方案进档，不删
    for e in PARKED:
        assert e.weights_gb > 0 and e.note, e.key


def test_every_expert_accounted():
    for e in ROSTER + PARKED:
        assert e.status in ("measured", "converted", "planned"), e.key
        assert e.modality in MODALITIES, (e.key, e.modality)
        assert e.gb() > 0 and e.license, e.key
