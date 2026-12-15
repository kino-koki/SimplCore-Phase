# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""MoA 编排：路由 → 调用（各自隔离状态）→ 仲裁 → 记账.

"解决冲突"落在这三处具体机制上，不是口号：

* **状态隔离**：每个专家一份独立流式状态（SGC 的 O(1) 状态不共享），
  避免一个专家的记忆污染另一个 —— 这是 SimplCore 特有的冲突源：
  两家模型都靠"常驻状态"续上下文，共用就会串味；
* **预算/超时**：总预算按调用数切分，超时的专家记为失败并退出仲裁，
  不阻塞另一个；没有"等它想完"的无限等待；
* **答案仲裁**：见 ``arbiter.py``（硬约束 → 一致性 → 定序）。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

from .arbiter import Arbiter, Constraints, Decision
from .registry import ExpertRegistry, ExpertResult, ExpertSpec
from .router import RouteDecision, RoutingPolicy, extract_needs

__all__ = ["StateStore", "MoAReport", "MoA", "ExpertCall"]

ExpertCall = Callable[[ExpertSpec, str, object, float], ExpertResult]


class StateStore:
    """``(session, expert) -> state`` 的状态表；同一个键永远拿到同一个对象。

    第二个专家**不可能**拿到第一个专家的状态对象：``get`` 在键不存在时新建，
    键含专家名。测试里用 ``id()`` 断言两两互不相等。
    """

    def __init__(self) -> None:
        self._states: Dict[tuple, object] = {}

    def get(self, session: str, expert: str, factory: Optional[Callable[[], object]] = None):
        key = (session, expert)
        if key not in self._states:
            self._states[key] = factory() if factory else {"expert": expert, "turns": 0}
        return self._states[key]

    def reset(self, session: str, expert: Optional[str] = None) -> None:
        keys = [k for k in self._states if k[0] == session
                and (expert is None or k[1] == expert)]
        for k in keys:
            self._states.pop(k, None)


@dataclass
class MoAReport:
    route: RouteDecision
    calls: List[ExpertResult]
    decision: Decision
    elapsed_ms: float
    notes: List[str] = field(default_factory=list)

    @property
    def text(self) -> Optional[str]:
        return self.decision.text

    def summary(self) -> str:
        return (f"{self.route.describe()} | calls={[c.expert for c in self.calls]} "
                f"| chosen={self.decision.chosen} consensus={self.decision.consensus} "
                f"conflicts={len(self.decision.conflicts)} {self.elapsed_ms:.0f}ms")


class MoA:
    """多专家编排器（不绑定具体推理后端，``call`` 由调用方注入）。"""

    def __init__(self, registry: ExpertRegistry, policy: Optional[RoutingPolicy] = None,
                 arbiter: Optional[Arbiter] = None,
                 state_store: Optional[StateStore] = None) -> None:
        self.registry = registry
        self.policy = policy or RoutingPolicy()
        self.arbiter = arbiter or Arbiter()
        self.states = state_store or StateStore()

    def run(self, prompt: str, call: ExpertCall, session: str = "default",
            has_image: bool = False, has_video: bool = False,
            token_estimate: int = 0, constraints: Optional[Constraints] = None,
            budget_ms: float = 8000.0,
            verify_prompt: Optional[Callable[[str, str], str]] = None) -> MoAReport:
        t0 = time.perf_counter()
        needs = extract_needs(prompt, has_image=has_image, has_video=has_video,
                              token_estimate=token_estimate)
        route = self.policy.route(needs, self.registry, token_estimate)
        notes: List[str] = []
        calls: List[ExpertResult] = []
        if route.primary is None:
            return MoAReport(route, calls,
                             Decision(None, None, [], False, ["no routable expert"]),
                             0.0, notes)

        # 预算切分：单专家拿全部；出稿+复核各拿一半
        parts = 2 if route.mode == "draft_verify" else 1
        per_call = budget_ms / parts

        def invoke(spec: ExpertSpec, text: str) -> Optional[ExpertResult]:
            state = self.states.get(session, spec.name)
            try:
                r = call(spec, text, state, per_call)
                if not isinstance(r, ExpertResult):
                    r = ExpertResult(expert=spec.name, text=str(r))
            except Exception as exc:                      # 后端异常不吞，记成失败
                r = ExpertResult(expert=spec.name, text="", error=f"{type(exc).__name__}: {exc}")
            calls.append(r)
            if not r.ok:
                notes.append(f"{spec.name} failed: {r.error}")
            return r

        primary_result = invoke(route.primary, prompt)
        if route.mode == "draft_verify" and route.secondary is not None and primary_result and primary_result.ok:
            draft = primary_result.text
            vprompt = (verify_prompt(draft, prompt) if verify_prompt else
                       f"下面是一份草稿，请只做事实核对与表达修正，不要换观点，"
                       f"输出最终答案。\n\n[原问题]\n{prompt}\n\n[草稿]\n{draft}")
            invoke(route.secondary, vprompt)
        elif primary_result is None or not primary_result.ok:
            # 失败转移：主专家失败（无论 single 还是 draft_verify）都从次优开始试，
            # 最多再试一个；不无限重试，也不把"复核者"当成主专家用。
            fallback = [self.registry.get(n) for n in route.scores
                        if n != route.primary.name]
            fallback.sort(key=lambda s: (-route.scores.get(s.name, 0.0), s.priority))
            if fallback:
                notes.append(f"fallback to {fallback[0].name}")
                invoke(fallback[0], prompt)

        decision = self.arbiter.decide(calls, route.scores, constraints)
        return MoAReport(route, calls, decision,
                         (time.perf_counter() - t0) * 1000.0, notes)
