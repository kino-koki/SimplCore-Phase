# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""路由评测守护测试：准确率地板、红线为零、中文不再被白送分、长上下文能兜住."""
from __future__ import annotations

from simplcore.moa.registry import swarm_registry
from simplcore.moa.router import RoutingPolicy, extract_needs
from simplcore.moa.router_eval import (EVAL_SET, audit_capabilities,
                                       calibration_curve, evaluate, veto_report)


def test_accuracy_floor_and_no_black_hole():
    r = evaluate()
    assert r.accuracy >= 0.9, r.as_dict()
    assert r.accept_rate >= 0.98
    assert r.n == len(EVAL_SET)


def test_no_multimodal_veto_and_no_ctx_truncation():
    assert veto_report()["violations"] == 0
    assert evaluate().ctx_truncations == []


def test_chinese_reasoning_is_not_subsidised_to_general():
    """回归用例：'zh' 曾是加分数，导致中文推理题一律派给 27B。"""
    reg = swarm_registry()
    d = RoutingPolicy(cost_lambda=0.35).route(
        extract_needs("请一步步推导并比较这两个方案的成本差异，给出依据"), reg)
    assert d.primary.name == "sensenova-loop-9b", d.describe()


def test_language_gate_rejects_model_without_chinese():
    from simplcore.moa.registry import ExpertRegistry, ExpertSpec
    reg = (ExpertRegistry()
           .add(ExpertSpec("zh-good", "reasoning", capabilities={"reasoning": 0.9, "zh": 0.9}))
           .add(ExpertSpec("zh-blind", "reasoning", capabilities={"reasoning": 0.95, "zh": 0.1})))
    d = RoutingPolicy().route(extract_needs("帮我写一段中文文案"), reg)
    assert d.primary.name == "zh-good", d.describe()


def test_beyond_comfort_falls_back_instead_of_none():
    """超过舒适区不能返回 None（上游会整段重跑），要落到最长上下文那一个."""
    d = RoutingPolicy().route(extract_needs("长文档总结"), swarm_registry(),
                              token_estimate=200000)
    assert d.primary is not None and d.primary.name == "sensenova-loop-9b"


def test_calibration_trades_coverage_for_accuracy():
    rows = {r["tau"]: r for r in calibration_curve()}
    assert rows[0.0]["coverage"] == 1.0
    assert rows[0.35]["accuracy"] >= rows[0.0]["accuracy"]
    assert rows[0.35]["coverage"] < rows[0.0]["coverage"]


def test_capability_audit_lists_undeclared_slots():
    """能力分要跟着代码走：视觉塔接上 Loop 之后，它不该再被记"缺 video"。"""
    rows = {r["expert"]: r for r in audit_capabilities()}
    loop = rows["sensenova-loop-9b"]
    assert "video" not in loop["missing"], loop["missing"]
    assert loop["max_ctx"] >= 262144
    assert rows["overall-8b"]["max_ctx"] > 0
    assert "qwen3.8-27b" not in rows
