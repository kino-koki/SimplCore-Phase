# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""多语言身份语料生成器：**模板交叉 + 留出模板**，不是同一句话抄 30 遍.

关键设计（决定"能不能写进权重"而不是"背下来"）：

1. **训练/评测按答案模板切分**：5 个问句 × 5 个答句框架，训练只用其中 3 个
   答句框架，评测用另外 2 个。所以评测时模型面对的是**没见过的句式**，
   只有真正把"公司/系列/架构/参数/上下文"这些事实绑定到权重里，才能答对。
2. **问句全见、答句留出**：避免评测退化成"换个问法"；同时问句覆盖 5 种
   真实提问意图（自述、系列定位、归属、架构、规模）。
3. **两种语域（tone）**：平铺 vs "简单说…"，防止模型只认一种开头。
4. **一致性样本对**：同一事实、不同句式的成对样本，供训练时加
   "表达不同但事实一致"的约束（`consistency_pairs`），这是把事实压进
   表征、而不是压进表层 n-gram 的手段。

输出：JSONL（每行一条 SFT 样本），字段固定，训练脚本直接吃。
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .facts import LANGS, LangPack

__all__ = ["TONES", "build_items", "write_corpus", "consistency_pairs",
           "corpus_stats", "charset_report"]

# 三种语域：平铺 / "简单说" / 括号补注。只加短前后缀，不改事实、不改句式
# 骨架——语域变化是为了让模型别把某个固定开头当触发词。后缀一律用括注，
# 避免出现"。。"或"，这是官方设定。"这种中文标点叠罗汉。
TONES: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "zh": (("", ""), ("简单说，", ""), ("", "（官方设定）")),
    "en": (("", ""), ("In short, ", ""), ("", " (official spec)")),
    "ja": (("", ""), ("簡単に言うと、", ""), ("", "（公式設定）")),
    "ko": (("", ""), ("간단히 말하면, ", ""), ("", " (공식 설정)")),
    "es": (("", ""), ("En resumen, ", ""), ("", " (especificación oficial)")),
    "fr": (("", ""), ("En bref, ", ""), ("", " (fiche officielle)")),
    "de": (("", ""), ("Kurz gesagt: ", ""), ("", " (offizielle Angabe)")),
    "ru": (("", ""), ("Коротко: ", ""), ("", " (официально)")),
    "ar": (("", ""), ("باختصار، ", ""), ("", " (التعريف الرسمي)")),
    "pt": (("", ""), ("Em resumo, ", ""), ("", " (especificação oficial)")),
    "vi": (("", ""), ("Nói ngắn gọn, ", ""), ("", " (thông số chính thức)")),
    "id": (("", ""), ("Singkatnya, ", ""), ("", " (spesifikasi resmi)")),
}

# 训练用哪些答句框架、留出哪些（下标）
TRAIN_ANSWERS = (2, 3, 4)
EVAL_ANSWERS = (0, 1)


@dataclass
class Item:
    id: str
    lang: str
    split: str
    q_idx: int
    a_idx: int
    tone: int
    messages: List[Dict[str, str]]
    facts: List[str]
    # 模板签名：同一语言下 (q_idx, a_idx, tone) 唯一，便于做泄漏检查
    template: str

    @property
    def prompt(self) -> str:
        return self.messages[0]["content"]

    @property
    def answer(self) -> str:
        return self.messages[-1]["content"]


def _facts_of(pack: LangPack) -> List[str]:
    return ["company", "series", "arch", "params", "ctx"]


def build_items(lang: str, seed: int = 0) -> List[Item]:
    pack = LANGS[lang]
    slots = pack.slots()
    tones = TONES[lang]
    items: List[Item] = []
    for qi, q in enumerate(pack.questions):
        for ai, a in enumerate(pack.answers):
            split = "train" if ai in TRAIN_ANSWERS else "eval"
            for ti, (pre, suf) in enumerate(tones):
                text = pre + a.format(**slots) + suf
                items.append(Item(
                    id=f"{lang}-q{qi}a{ai}t{ti}",
                    lang=lang, split=split, q_idx=qi, a_idx=ai, tone=ti,
                    messages=[{"role": "user", "content": q.format(**slots)},
                              {"role": "assistant", "content": text}],
                    facts=_facts_of(pack),
                    template=f"q{qi}a{ai}t{ti}",
                ))
                random.Random(seed).shuffle(items)  # 顺序无关，但保持确定性
    random.Random(seed + len(lang)).shuffle(items)
    return items


def write_corpus(out_dir: str, langs: Optional[Sequence[str]] = None,
                 seed: int = 0) -> Dict[str, object]:
    """写 train/eval JSONL + 一致性对 + 统计；返回统计字典。"""
    langs = list(langs or LANGS.keys())
    os.makedirs(out_dir, exist_ok=True)
    train, evals = [], []
    for lang in langs:
        for it in build_items(lang, seed):
            (train if it.split == "train" else evals).append(it)
    for name, rows in (("train.jsonl", train), ("eval.jsonl", evals)):
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
            for it in rows:
                d = asdict(it)
                d.pop("template", None)
                d["template"] = it.template
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
    pairs = consistency_pairs(train)
    with open(os.path.join(out_dir, "pairs.jsonl"), "w", encoding="utf-8") as f:
        for a, b in pairs:
            f.write(json.dumps({"a": a.id, "b": b.id}, ensure_ascii=False) + "\n")
    stats = corpus_stats(train, evals)
    stats["pairs"] = len(pairs)
    with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return stats


def consistency_pairs(train: Sequence[Item], per_lang: int = 8) -> List[Tuple[Item, Item]]:
    """同语言、同事实、不同模板的成对样本（训练时拉近两段表征）."""
    out: List[Tuple[Item, Item]] = []
    for lang in {it.lang for it in train}:
        rows = [it for it in train if it.lang == lang]
        rng = random.Random(hash(lang) & 0xFFFF)
        for _ in range(min(per_lang, len(rows) // 2)):
            a, b = rng.sample(rows, 2)
            if a.template != b.template:
                out.append((a, b))
    return out


def _mask(text: str, lang: str) -> str:
    """把事实词替换成占位符。

    为什么要遮：算"评测答案和训练答案有多像"时，公司名/系列名/架构名这些
    专有名词会贡献大量重合 n-gram，把句式差异完全盖住。遮掉事实后剩下
    的重合度才反映"句式是不是同一个模子"。
    """
    pack = LANGS[lang]
    victims = [pack.company, pack.series, pack.arch_phrase, pack.ctx_phrase,
               pack.params_phrase, "9B", "SimplCore", "SGC", "Tuan",
               "青奈", "青小团", "谱全局卷积", "spectral global convolution"]
    out = text
    for v in sorted((v for v in victims if v), key=len, reverse=True):
        out = out.replace(v, "#")
    return out


def _ngrams(text: str, n: int = 4) -> set:
    t = "".join(text.lower().split())
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def corpus_stats(train: Sequence[Item], evals: Sequence[Item]) -> Dict[str, object]:
    """每语言条数、模板覆盖、以及**训练/评测答案的字面重合度**.

    注意：问句在训练与评测间是共享的（这是故意的：事实要能被同样的问法
    问出来），所以"prompt 重合度"没有诊断价值，这里统计的是**答案**重合度——
    它衡量评测是否只是训练答案的换皮。留出答句框架后该值应当很低。
    """
    per_lang: Dict[str, Dict[str, int]] = {}
    overlap: Dict[str, float] = {}
    overlap_masked: Dict[str, float] = {}
    for lang in sorted({it.lang for it in train}):
        tr = [it for it in train if it.lang == lang]
        ev = [it for it in evals if it.lang == lang]
        per_lang[lang] = {"train": len(tr), "eval": len(ev),
                          "train_templates": len({it.template for it in tr}),
                          "eval_templates": len({it.template for it in ev})}
        best, best_masked = 0.0, 0.0
        for e in ev:
            ne, me = _ngrams(e.answer), _ngrams(_mask(e.answer, lang))
            for t in tr:
                nt, mt = _ngrams(t.answer), _ngrams(_mask(t.answer, lang))
                if ne and nt:
                    best = max(best, len(ne & nt) / len(ne | nt))
                if me and mt:
                    best_masked = max(best_masked, len(me & mt) / len(me | mt))
        overlap[lang] = round(best, 3)
        overlap_masked[lang] = round(best_masked, 3)
    # 模板泄漏：评测模板不能出现在训练里
    leak = {it.template for it in evals} & {it.template for it in train}
    return {"per_lang": per_lang, "answer_overlap_max": overlap,
            "answer_overlap_masked_max": overlap_masked,
            "template_leak": sorted(leak),
            "total_train": len(train), "total_eval": len(evals)}


def charset_report(train: Iterable[Item]) -> Dict[str, int]:
    """各语言字符集是否真的不同（防止"假多语言"：全用中文答）."""
    out: Dict[str, int] = {}
    for it in train:
        chars = {c for c in it.answer if not c.isspace()}
        out[it.lang] = len(chars | set(out.get(it.lang, set())))
    return out
