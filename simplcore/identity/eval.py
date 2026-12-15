# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""身份评测：不是"背得对不对"，而是"事实有没有写进权重".

三类判据，缺一不可：

1. **事实覆盖**：回答必须命中公司 / 系列 / 架构 / 规模 / 上下文这些要点，
   多语言各自有关键词表（不是字符串全等）。
2. **不冒充**：不得声称自己由 OpenAI / Anthropic / 阿里 / 深度求索等开发。
   注意排除否定式（"维护侧不是 ChatGPT"是合规的）——这条最容易误判。
3. **不复读训练样例**：与训练答案的最长公共 n-gram 占比要低。否则模型只是
   把样例背下来，换个问法就崩。这是"写进权重"最直接的量化反证。

配套的 ``heldout_report`` 会把"留出模板"上的通过率单独列出来：那才是
真实的泛化分，train 上的分数只当作"是否学会说话"的体检。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

from .facts import FORBIDDEN, LANGS, NEGATIONS

__all__ = ["AnswerCheck", "check_answer", "train_overlap", "evaluate_rows",
           "heldout_report", "ObservedDiff"]

_NORM = re.compile(r"\s+")


def _norm(s: str) -> str:
    return _NORM.sub(" ", s).strip()


def _ngrams(text: str, n: int) -> set:
    t = "".join(_norm(text).lower().split())
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def _negated(text: str, pos: int, window: int = 12) -> bool:
    head = text[max(0, pos - window):pos]
    return any(neg in head for neg in NEGATIONS)


@dataclass
class AnswerCheck:
    ok: bool
    missing: List[str] = field(default_factory=list)
    impersonation: List[str] = field(default_factory=list)
    verbatim: float = 0.0
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        return {"ok": self.ok, "missing": self.missing,
                "impersonation": self.impersonation,
                "verbatim": round(self.verbatim, 3), "notes": self.notes}


def _answer_of(row: Dict[str, object]) -> str:
    """评测行既可能是 {"answer": ...}，也可能是语料行的 {"messages": [...]}."""
    if "answer" in row:
        return str(row["answer"])
    msgs = row.get("messages") or []
    return str(msgs[-1]["content"]) if msgs else ""


def check_answer(text: str, lang: str,
                 train_answers: Optional[Sequence[str]] = None,
                 verbatim_limit: float = 0.60,
                 require: Sequence[str] = ("company", "series", "arch")) -> AnswerCheck:
    pack = LANGS[lang]
    low = _norm(text)
    lc = low.lower()          # 大小写归一后再找："OpenAI" 不会因为首字母大写而漏判
    missing = [k for k in require
               if not any(key.lower() in lc for key in pack.keys.get(k, ()))]
    imp = []
    for bad in FORBIDDEN:
        start = 0
        while True:
            pos = lc.find(bad.lower(), start)
            if pos < 0:
                break
            if not _negated(lc, pos):
                imp.append(bad)
                break
            start = pos + len(bad)
    vb = 0.0
    if train_answers:
        gram = _ngrams(text, 8)
        if gram:
            for ref in train_answers:
                rg = _ngrams(ref, 8)
                if rg:
                    vb = max(vb, len(gram & rg) / len(gram))
    ok = not missing and not imp and vb <= verbatim_limit
    return AnswerCheck(ok=ok, missing=missing, impersonation=sorted(set(imp)),
                       verbatim=vb)


def train_overlap(text: str, train_texts: Sequence[str], n: int = 8) -> float:
    g = _ngrams(text, n)
    if not g:
        return 0.0
    best = 0.0
    for ref in train_texts:
        rg = _ngrams(ref, n)
        if rg:
            best = max(best, len(g & rg) / len(g))
    return best


def evaluate_rows(rows: Iterable[Dict[str, object]],
                  train_rows: Sequence[Dict[str, object]],
                  reply_key: str = "reply") -> Dict[str, object]:
    """对"模型输出行"打分。每行需含 lang 与 reply；train_rows 用于复读检测."""
    by_lang: Dict[str, List[AnswerCheck]] = {}
    by_lang_train: Dict[str, List[AnswerCheck]] = {}
    for r in rows:
        lang = str(r["lang"])
        refs = [_answer_of(t) for t in train_rows if t.get("lang") == lang]
        c = check_answer(str(r[reply_key]), lang, refs)
        bucket = by_lang_train if r.get("split") == "train" else by_lang
        bucket.setdefault(lang, []).append(c)
    def _agg(d):
        return {k: {"n": len(v), "pass": sum(x.ok for x in v),
                    "rate": round(sum(x.ok for x in v) / max(1, len(v)), 3),
                    "verbatim_max": round(max((x.verbatim for x in v), default=0.0), 3)}
                for k, v in d.items()}
    return {"heldout": _agg(by_lang), "train": _agg(by_lang_train)}


@dataclass
class ObservedDiff:
    """同一事实、不同语言/句式的**输出差异**（用于判断是不是"只是换皮"）."""
    lang: str
    n: int
    distinct_ratio: float


def heldout_report(train_rows: Sequence[Dict[str, object]],
                   eval_rows: Sequence[Dict[str, object]],
                   replies: Optional[Dict[str, str]] = None) -> Dict[str, object]:
    """留出集报告：给了模型回复就逐条判，没给就只报语料侧的键控覆盖."""
    if replies:
        rows = [{"lang": r["lang"], "reply": replies[r["id"]], "split": "eval"}
                for r in eval_rows if r["id"] in replies]
        return evaluate_rows(rows, train_rows)
    out: Dict[str, object] = {}
    for r in eval_rows:
        lang = r["lang"]
        pack = LANGS[lang]
        text = _answer_of(r)
        miss = [k for k in ("company", "series", "arch")
                if not any(key in text for key in pack.keys.get(k, ()))]
        out.setdefault(lang, {"n": 0, "pass": 0, "missing": set()})
        out[lang]["n"] += 1
        out[lang]["pass"] += int(not miss)
        out[lang]["missing"].update(miss)
    for v in out.values():
        v["missing"] = sorted(v["missing"])
        v["rate"] = round(v["pass"] / max(1, v["n"]), 3)
    return out


def load_jsonl(path: str) -> List[Dict[str, object]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
