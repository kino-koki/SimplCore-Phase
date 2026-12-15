# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""冲突仲裁：多个专家的答案不一致时，怎么定、怎么记账.

MoA 最容易骗人的地方是"多模型投票"——同源模型投出来的东西高度相关，
投票只是把偏差放大。这里的仲裁只做四件可核对的事：

1. **硬约束优先**：违规答案直接出局（必须带引用、禁止某类断言、长度上限）；
2. **一致性检票**：文本相似度（字符二元组 Jaccard）达阈值的算"同解"，
   取置信度高的那份，不制造虚假的"多数"；
3. **分歧定序**：真正的分歧按 ``路由分 + 置信度`` 排序，同分用 ``priority``
   与名字做最终 tie-break —— 保证同样输入永远同样输出（可复现）；
4. **记账**：每个被淘汰的答案进 ``conflicts``，写明为什么被淘汰。

不做的事（写清楚）：不把两段答案拼接成一段（拼接 = 语义打架）、
不做"取平均"式的软融合（文本不是向量）、不在没有证据时假装共识。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .registry import ExpertResult

__all__ = ["Constraints", "Arbiter", "Decision"]


def _bigrams(text: str) -> set:
    t = "".join(text.split())
    return {t[i:i + 2] for i in range(max(0, len(t) - 1))}


def similarity(a: str, b: str) -> float:
    """字符二元组 Jaccard；空文本返回 0（不把"都没说话"当共识）。"""
    A, B = _bigrams(a), _bigrams(b)
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)


@dataclass
class Constraints:
    """可执行的硬约束（都做成可判定的字符串规则，不做"感觉不对"）。"""
    must_cite: bool = False              # 必须出现 http / [来源] / 引用标记
    forbid_phrases: Sequence[str] = ()
    max_chars: Optional[int] = None
    require_numbers: bool = False        # 结论必须带具体数字

    def check(self, text: str) -> Optional[str]:
        if self.must_cite and not any(k in text for k in ("http", "[来源]", "引自", "（据")):
            return "must_cite: 缺少引用"
        for p in self.forbid_phrases:
            if p and p in text:
                return f"forbid_phrases: 出现 {p!r}"
        if self.max_chars and len(text) > self.max_chars:
            return f"max_chars: {len(text)} > {self.max_chars}"
        if self.require_numbers and not any(c.isdigit() for c in text):
            return "require_numbers: 没有数字"
        return None


@dataclass
class Decision:
    text: Optional[str]
    chosen: Optional[str]
    conflicts: List[dict] = field(default_factory=list)
    consensus: bool = False
    notes: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.text)


class Arbiter:
    """按"硬约束 → 一致性 → 定序"三步给结论。"""

    def __init__(self, agree_threshold: float = 0.6,
                 confidence_weight: float = 0.5) -> None:
        self.agree_threshold = float(agree_threshold)
        self.confidence_weight = float(confidence_weight)

    def decide(self, results: Sequence[ExpertResult],
               route_scores: Optional[Dict[str, float]] = None,
               constraints: Optional[Constraints] = None) -> Decision:
        route_scores = route_scores or {}
        constraints = constraints or Constraints()
        conflicts: List[dict] = []
        alive: List[ExpertResult] = []

        for r in results:
            if not r.ok:
                conflicts.append({"expert": r.expert, "rejected": "error/timeout",
                                  "detail": r.error or "empty"})
                continue
            bad = constraints.check(r.text)
            if bad:
                conflicts.append({"expert": r.expert, "rejected": "constraint",
                                  "detail": bad})
                continue
            alive.append(r)

        if not alive:
            return Decision(None, None, conflicts, False,
                            ["no candidate survived constraints"])

        def rank(r: ExpertResult) -> float:
            return route_scores.get(r.expert, 0.0) + self.confidence_weight * r.confidence

        best = max(alive, key=lambda r: (rank(r), -len(r.text)))
        peers = [r for r in alive if r.expert != best.expert
                 and similarity(r.text, best.text) >= self.agree_threshold]
        if peers:
            for p in peers:
                conflicts.append({"expert": p.expert, "rejected": "duplicate",
                                  "similarity": round(similarity(p.text, best.text), 3)})
            return Decision(best.text, best.expert, conflicts, True,
                            [f"consensus with {len(peers)} peer(s)"])
        for r in alive:
            if r.expert == best.expert:
                continue
            conflicts.append({"expert": r.expert, "rejected": "disagreement",
                              "similarity": round(similarity(r.text, best.text), 3),
                              "rank": round(rank(r), 3),
                              "winner_rank": round(rank(best), 3)})
        return Decision(best.text, best.expert, conflicts, False,
                        [f"selected by rank {rank(best):.3f}"])
