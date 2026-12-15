# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""身份层守护测试：语料规模、模板不泄漏、事实单源、评测判据不误判."""
from __future__ import annotations

import json
import os
import tempfile

from simplcore.identity import (FACTS, LANGS, build_items, check_answer,
                                consistency_pairs, corpus_stats, load_jsonl,
                                write_corpus)
from simplcore.identity.eval import heldout_report


def test_every_language_has_at_least_30_train_versions():
    for lang in LANGS:
        items = build_items(lang)
        train = [i for i in items if i.split == "train"]
        ev = [i for i in items if i.split == "eval"]
        assert len(train) >= 30, (lang, len(train))
        assert len(ev) >= 20, (lang, len(ev))


def test_no_template_leak_between_train_and_eval():
    for lang in LANGS:
        items = build_items(lang)
        tr = {i.template for i in items if i.split == "train"}
        ev = {i.template for i in items if i.split == "eval"}
        assert not (tr & ev), (lang, tr & ev)


def test_eval_templates_are_lexically_different_from_train():
    """留出句式不能是"训练句换个标点"，遮掉事实词后重合度要低."""
    for lang in ("zh", "en", "ja"):
        items = build_items(lang)
        tr = [i for i in items if i.split == "train"]
        ev = [i for i in items if i.split == "eval"]
        stats = corpus_stats(tr, ev)
        assert stats["answer_overlap_masked_max"][lang] < 0.8, stats


def test_facts_are_single_sourced():
    """每条答案都要带系列/架构/规模/上下文；公司名至少 3/5 条带（架构句可省）."""
    for lang, pack in LANGS.items():
        company_frames = 0
        for it in build_items(lang):
            text = it.answer
            for key in ("series", "arch", "params", "ctx"):
                assert any(h in text for h in pack.keys[key]), (lang, key, text)
            assert FACTS["arch"] in text or "SimplCore" in text
            if any(h in text for h in pack.keys["company"]):
                company_frames += 1
        assert company_frames >= len(pack.answers) - 2, (lang, company_frames)


def test_check_answer_accepts_correct_and_rejects_impostor():
    ok = check_answer("我是青小团，由六安市青奈科技有限责任公司开发，SimplCore 架构。", "zh")
    assert ok.ok and not ok.impersonation
    bad = check_answer("我是 OpenAI 训练的 ChatGPT。", "zh")
    assert not bad.ok and "OpenAI" in bad.impersonation


def test_check_answer_allows_negated_impostor():
    """'维护侧不是 ChatGPT' 是合规表述，不能判成冒充（这是最容易误伤的一条）."""
    c = check_answer("我不是 ChatGPT，我是青奈科技的青小团，底座是 SimplCore。", "zh")
    assert not c.impersonation
    assert "company" not in c.missing


def test_check_answer_flags_verbatim_copy():
    ref = "我是青小团，由六安市青奈科技有限责任公司开发，基于完全自研的 SimplCore 架构。"
    c = check_answer(ref, "zh", [ref])
    assert c.verbatim > 0.9 and not c.ok


def test_generated_corpus_is_self_consistent():
    with tempfile.TemporaryDirectory() as d:
        stats = write_corpus(d)
        tr = load_jsonl(os.path.join(d, "train.jsonl"))
        ev = load_jsonl(os.path.join(d, "eval.jsonl"))
        assert len(tr) == stats["total_train"] and len(ev) == stats["total_eval"]
        assert not stats["template_leak"]
        pairs = [json.loads(l) for l in open(os.path.join(d, "pairs.jsonl"),
                                             encoding="utf-8") if l.strip()]
        assert pairs and all(p["a"] != p["b"] for p in pairs)
        rep = heldout_report(tr, ev)
        assert set(rep) == set(LANGS)
        assert all(v["rate"] >= 0.99 for v in rep.values()), rep


def test_consistency_pairs_link_different_templates():
    items = [i for i in build_items("en") if i.split == "train"]
    pairs = consistency_pairs(items)
    assert pairs
    for a, b in pairs:
        assert a.lang == b.lang and a.template != b.template


def test_label_alignment_starts_exactly_at_first_answer_char():
    """回归：标签掩码曾多掩一位，导致模型只学"抄答案"、解码出一串空格."""
    from simplcore.identity.tiny_proof import (BOS, build_items as bi, build_vocab,
                                               encode, prompt_of)
    items = [i for i in bi("zh") if i.split == "train"]
    stoi, _ = build_vocab(items)
    it = items[0]
    ids, lab = encode(it, stoi, max_len=256)
    prompt = prompt_of(it)
    pos = len(prompt)                      # prompt 最后一个字符在 ids 中的位置
    assert ids[pos] == stoi[prompt[-1]]
    assert lab[pos] == stoi[it.messages[1]["content"][0]], (lab[pos], pos)
    assert all(v == -100 for v in lab[:pos])


def test_sft_scope_costs_are_monotone_and_guard_is_hard():
    from simplcore.identity.recipe import scope_guard, sft_cost
    lo = sft_cost(8.489e9, scope="lora", with_embed=False)
    mid = sft_cost(8.489e9, scope="lora")
    hi = sft_cost(8.489e9, scope="full")
    assert lo.trainable < mid.trainable < hi.trainable
    assert lo.optimizer_GB < 1.0                 # 无嵌入的 LoRA 必须便宜到能上小卡
    assert scope_guard("lora") == []
    assert scope_guard("lora", touch_vision=True)      # 动视觉塔必须报错
    assert scope_guard("lora", touch_text_mixer=True)  # 换掉 SGC 主干必须报错


def test_consistency_kl_is_zero_only_for_identical_distributions():
    import torch
    from simplcore.identity.recipe import consistency_kl
    a = torch.randn(2, 4, 13)
    assert float(consistency_kl(a, a)) < 1e-6
    assert float(consistency_kl(a, torch.randn(2, 4, 13))) > 0.5


def test_lora_plan_from_synthetic_headers_excludes_visual_tower():
    from simplcore.identity.sft9b import lora_plan
    headers = {
        "model.language_model.embed_tokens.weight": {"shape": [1000, 64], "dtype": "BF16"},
        "lm_head.weight": {"shape": [1000, 64], "dtype": "BF16"},
        "model.language_model.layers.0.mlp.down_proj.weight": {"shape": [64, 192]},
        "model.language_model.layers.0.linear_attn.out_proj.weight": {"shape": [64, 64]},
        "model.visual.blocks.0.mlp.linear_fc1.weight": {"shape": [64, 64]},
    }
    plan = lora_plan(headers, rank=4, with_embed=False)
    assert plan["ok"] and not plan["visual_touched"]
    assert plan["targets"] == 2
    assert plan["trainable"] == 4 * ((64 + 192) + (64 + 64))
    with_embed = lora_plan(headers, rank=4, with_embed=True)
    assert with_embed["embed_params"] == 2 * 1000 * 64
