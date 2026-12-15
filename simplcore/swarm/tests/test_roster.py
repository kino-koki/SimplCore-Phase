# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""旧版（Qwen4 单大脑）的守护测试 —— 已于 2026-12-04 第 4 次改口后作废。

保留文件是为了历史可查（替换不许删档），但**不再运行**：新的守护测试见
``test_nb43.py``。这里的断言写死了 qwen4-35b-a3b，跑起来会直接 KeyError。
"""
import warnings

import pytest

warnings.warn("test_roster.py 是 Qwen4 版历史用例，已由 test_nb43.py 取代", DeprecationWarning)

# 本文件是历史用例（写死 qwen4-35b-a3b，roster 已换主脑），按设计不参与执行。
# 早先只写了 `__skip__ = True` —— pytest 不认这个属性，于是 5 条断言在 main 上
# 一直是红的（"已作废的用例持续报错"会让真实回归淹没在噪声里）。这里用模块级
# skip 让它真的跳过：仍然收集、仍然 import、仍然可读，只是不判红。
pytest.skip("Qwen4 版历史用例已作废（见 test_nb43.py）", allow_module_level=True)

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


def test_single_brain_composition():
    """用户 2026-12-04 终版：一个大脑 + 一只手，双大脑方案作废."""
    keys = {e.key for e in ROSTER}
    assert keys == {"qwen4-35b-a3b", "gui-owl-1.5-4b"}, sorted(keys)
    assert not {"sensenova-loop-9b", "qwen3.8-27b"} & keys


def test_double_brain_is_parked_not_deleted():
    parked = {e.key for e in PARKED}
    for k in ("sensenova-loop-9b", "qwen3.8-27b", "aescode-8b", "sophon-realtime-4b",
              "daisyrose-27b", "minimax-h3-sgc", "wan22-a14b", "z-image-turbo"):
        assert k in parked, k
    for e in PARKED:
        assert e.weights_gb > 0 and e.note, e.key


def test_video_generation_no_longer_required():
    assert "video-generation" not in REQUIRED
    assert "image-generation" not in REQUIRED
    assert not [e for e in ROSTER if e.modality in ("video-generation", "image-generation")]


def test_every_expert_is_accounted():
    for e in ROSTER + PARKED:
        assert e.status in ("measured", "converted", "planned"), e.key
        assert e.modality in MODALITIES, (e.key, e.modality)
        assert e.gb() > 0, e.key
        assert e.license, e.key


def test_brain_alone_nearly_fills_the_card():
    """60.2 GB 的 FP8 大脑 + 8.9 GB 的手 = 69.1 GB > 64，所以手必须换入."""
    brain = get("qwen4-35b-a3b")
    hand = get("gui-owl-1.5-4b")
    assert brain.gb() <= BUDGET_GB - 2, brain.gb()      # 大脑自己要留 ~4 GB 给激活
    assert brain.gb() + hand.gb() > BUDGET_GB


def test_hot_set_is_only_the_brain():
    assert hot_set() == ["qwen4-35b-a3b"]


def test_swap_in_gui_does_not_pretend_to_fit():
    """大脑太大，踢无可踢：装 GUI 时必须明说"放不下"，而不是偷偷 OOM."""
    cur = [Resident("qwen4-35b-a3b", 60.2, 1, True)]
    p = plan(cur, "gui-owl-1.5-4b")
    assert not p.ok and p.short_gb > 0, p.summary()


def test_brain_can_be_planned_alone():
    p = plan([], "qwen4-35b-a3b")
    assert p.ok, p.summary()
    assert p.peak_gb <= BUDGET_GB
    assert p.swap_s > 10          # 60 GB 从盘读回来，至少十几秒


def test_impossible_request_refuses_instead_of_oom():
    p = plan([], "qwen4-35b-a3b", budget_gb=20.0)
    assert not p.ok and p.short_gb > 0 and not p.load


def test_kv_is_small_because_only_10_layers_have_kv():
    """只有 10 层全注意力有 KV（2 个 KV 头 × 256），8k 上下文只有百兆级."""
    per_tok_kb = 10 * 2 * 256 * 2 * 2 / 1024          # layers/kvheads/head_dim/k&v/bytes
    assert per_tok_kb < 30
    assert kv_gb(34.1, 1024) < kv_gb(34.1, 8192)


def test_swap_and_kv_monotonic():
    assert swap_seconds(60.2) > swap_seconds(8.9) > 0
