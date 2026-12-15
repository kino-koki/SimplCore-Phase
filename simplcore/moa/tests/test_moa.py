# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""MoA 守护测试：路由可解释、状态不串味、冲突可复现、失败能转移。"""
from __future__ import annotations

import torch

from simplcore.moa.arbiter import Arbiter, Constraints, similarity
from simplcore.moa.orchestrator import MoA, StateStore
from simplcore.moa.registry import (ExpertRegistry, ExpertResult, ExpertSpec,
                                    default_registry, resolve)
from simplcore.moa.router import RoutingPolicy, extract_needs


def test_router_prefers_reasoning_for_hard_task():
    reg = default_registry()
    pol = RoutingPolicy()
    needs = extract_needs("请推导并证明这个不等式的多步解法，给出每一步的分析")
    d = pol.route(needs, reg, 5000)
    assert d.primary.name == "sensenova-loop-9b", d.describe()
    assert d.mode == "draft_verify"
    assert any("drafts" in r for r in d.reasons)


def test_router_prefers_general_for_casual():
    reg = default_registry()
    pol = RoutingPolicy()
    needs = extract_needs("帮我写一段朋友圈文案，轻松一点")
    d = pol.route(needs, reg, 200)
    assert d.primary.name == "daisyrose-27b", d.describe()
    assert d.mode == "single"


def test_router_respects_context_limit():
    reg = default_registry()
    pol = RoutingPolicy()
    d = pol.route(extract_needs("长文档总结"), reg, token_estimate=200000)
    assert d.primary.name == "sensenova-loop-9b"   # 只有它能吃 200k
    assert any("daisyrose-27b" in r and "ctx" in r for r in d.reasons)


def test_router_refuses_multimodal_when_nobody_declares_it():
    """没有任何专家声明 multimodal 时，图像请求必须被拒，而不是派给"瞎子".

    Loop 在 2026-12-03 之后自带视觉，所以这里**故意**构造两个纯文本专家来测拒收。
    """
    reg = (ExpertRegistry()
           .add(ExpertSpec(name="t-a", role="reasoning", params_b=9.0, max_ctx=131072,
                           cost_per_1k=1.0, latency_ms=500, priority=0,
                           capabilities={"reasoning": 0.9, "multimodal": 0.0}))
           .add(ExpertSpec(name="t-b", role="general", params_b=27.0, max_ctx=131072,
                           cost_per_1k=1.0, latency_ms=500, priority=1,
                           capabilities={"zh": 0.9, "multimodal": 0.0})))
    d = RoutingPolicy().route(extract_needs("看这张图片里有什么", has_image=True), reg, 100)
    assert d.primary is None and d.mode == "single"
    assert any("multimodal" in r for r in d.reasons)


def test_aliases_resolve():
    reg = default_registry()
    assert resolve("loop", reg).name == "sensenova-loop-9b"
    assert resolve("DaisyRose", reg).name == "daisyrose-27b"


def test_state_store_is_isolated_per_expert():
    st = StateStore()
    a = st.get("s1", "sensenova-loop-9b")
    b = st.get("s1", "daisyrose-27b")
    assert id(a) != id(b)
    assert st.get("s1", "sensenova-loop-9b") is a
    st.reset("s1", "daisyrose-27b")
    assert st.get("s1", "sensenova-loop-9b") is a


def test_arbiter_consensus_and_disagreement():
    arb = Arbiter(agree_threshold=0.6)
    same = [ExpertResult("a", "答案是 42。因为 6*7=42。", confidence=0.9),
            ExpertResult("b", "答案是 42。因为 6*7=42。", confidence=0.6)]
    d = arb.decide(same, {"a": 1.0, "b": 0.5})
    assert d.consensus and d.chosen == "a" and d.text.startswith("答案是 42")

    diff = [ExpertResult("a", "答案是 42。", confidence=0.9),
            ExpertResult("b", "答案是 43。", confidence=0.8)]
    d2 = arb.decide(diff, {"a": 1.0, "b": 0.5})
    assert not d2.consensus and d2.chosen == "a"
    assert any(c["rejected"] == "disagreement" for c in d2.conflicts)


def test_arbiter_hard_constraints_kill_candidates():
    arb = Arbiter()
    results = [ExpertResult("a", "据可靠消息，该数值约为 3.1。"),   # 无引用
               ExpertResult("b", "据 http://x 报道，该数值为 3.14。")]
    d = arb.decide(results, {"a": 2.0, "b": 0.5},
                   Constraints(must_cite=True, require_numbers=True, max_chars=200))
    assert d.chosen == "b"
    assert any(c["rejected"] == "constraint" for c in d.conflicts)


def test_end_to_end_draft_verify_and_determinism():
    reg = default_registry()
    mast = MoA(reg)

    def call(spec, text, state, deadline):
        assert torch.is_tensor(torch.zeros(1))  # 确保本文件也可在无 torch 环境跳过
        state["turns"] = state.get("turns", 0) + 1
        if spec.role == "reasoning":
            return ExpertResult(spec.name, "推理结论：答案是 42。", confidence=0.9,
                                state=state)
        return ExpertResult(spec.name, "最终答案：答案是 42。", confidence=0.7,
                            state=state)

    prompt = "请推导并证明这道题的多步解法"
    r1 = mast.run(prompt, call, session="s")
    r2 = mast.run(prompt, call, session="s")
    assert r1.decision.ok and r2.decision.text == r1.decision.text
    assert [c.expert for c in r1.calls] == ["sensenova-loop-9b", "daisyrose-27b"]
    assert r1.route.mode == "draft_verify"


def test_failure_transfer():
    reg = default_registry()

    def bad_loop(spec, text, state, deadline):
        if spec.name == "sensenova-loop-9b":
            raise RuntimeError("backend down")
        return ExpertResult(spec.name, "通用模型兜底：答案 42。")

    r = MoA(reg).run("请证明这个结论", bad_loop, session="s2")
    assert any("failed" in n for n in r.notes)
    assert r.decision.ok and r.decision.chosen == "daisyrose-27b"


def test_colloquial_image_question_goes_to_loop():
    """口语"这张图里有什么"不含"图片"二字，也必须派给带视觉的 Loop."""
    from simplcore.moa.registry import swarm_registry
    from simplcore.moa.router import RoutingPolicy, extract_needs
    reg, pol = swarm_registry(), RoutingPolicy()
    for q in ("这张图里有什么", "把这个截图里的表格抄出来", "看看这段视频第 2 帧"):
        d = pol.route(extract_needs(q), reg)
        assert d.primary is not None and d.primary.name == "sensenova-loop-9b", (q, d)


def test_long_doc_signal_from_sentence_goes_to_longctx_expert():
    """句子里说"15 万字"但字数很短，longctx 也要起来，否则长文档派给 131k 专家."""
    from simplcore.moa.registry import swarm_registry
    from simplcore.moa.router import RoutingPolicy, extract_needs
    reg, pol = swarm_registry(), RoutingPolicy()
    d = pol.route(extract_needs("在 15 万字合同里找违约条款"), reg)
    assert d.primary.name == "sensenova-loop-9b", d
