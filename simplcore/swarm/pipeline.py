# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""任务图 + 交棒流水线：默认"一个人干完交给下一个人"，开会最多 3 人.

三个必须由代码而不是约定保证的东西：

* **无环**：``validate()`` 直接拒；
* **输入可达**：节点的输入必须由上游产出或是外部种子，否则 run 时判 blocked，
  而不是让模型"自己编一个输入"；
* **失败只转一次**：``fallback`` 只允许一次交接（A 干不了交给更专业的 B），
  防止"转来转去"变成无限循环——这是多模型协作最常见的死法。

开会（2~3 个 owner）的语义：各自独立出稿 → 各自过门 → 选一份，
**不拼接、不软融合**。选不出来的理由要记下来，不能"挑一个看起来顺眼的"。
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .contracts import Artifact, Node, make_artifact
from .blackboard import Blackboard

__all__ = ["Executor", "NodeRun", "RunReport", "TaskGraph", "Relay"]

# executor(owner, intent, inputs, node) -> {slot: path}
Executor = Callable[[str, str, Dict[str, Artifact], Node], Dict[str, str]]


@dataclass
class Candidate:
    owner: str
    artifacts: Dict[str, Artifact] = field(default_factory=dict)
    gates: Dict[str, List[object]] = field(default_factory=dict)   # slot -> [GateResult]
    error: Optional[str] = None
    elapsed_ms: float = 0.0

    @property
    def passed(self) -> bool:
        if self.error or not self.artifacts:
            return False
        return all(g.passed for gs in self.gates.values() for g in gs)


@dataclass
class NodeRun:
    nid: str
    status: str                     # ok / gate_failed / blocked / overrun
    chosen: Optional[str] = None
    candidates: List[Candidate] = field(default_factory=list)
    handoffs: List[Tuple[str, str, str]] = field(default_factory=list)  # (from, to, reason)
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok"


@dataclass
class RunReport:
    runs: List[NodeRun] = field(default_factory=list)
    elapsed_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return all(r.ok for r in self.runs)

    @property
    def failures(self) -> List[NodeRun]:
        return [r for r in self.runs if not r.ok]

    def summary(self) -> str:
        lines = [f"run {'OK' if self.ok else 'FAILED'} in {self.elapsed_ms/1000:.1f}s"]
        for r in self.runs:
            tag = r.status if r.ok else f"!! {r.status}"
            extra = f" <- {r.chosen}" if r.chosen else ""
            ho = "".join(f"\n     handoff {a}->{b}: {why}" for a, b, why in r.handoffs)
            lines.append(f"  [{tag}] {r.nid}{extra} {r.note}{ho}")
        return "\n".join(lines)


class TaskGraph:
    def __init__(self, blackboard: Blackboard, seeds: Optional[Sequence[str]] = None,
                 registry=None) -> None:
        self.bb = blackboard
        self.nodes: Dict[str, Node] = {}
        self.order: List[str] = []
        self.seeds = set(seeds or [])
        self.registry = registry          # moa.ExpertRegistry，用于开会排序（可选）

    # -- 构造 ----------------------------------------------------------------
    def add(self, node: Node) -> "TaskGraph":
        if node.nid in self.nodes:
            raise ValueError(f"duplicate node {node.nid!r}")
        if node.outputs and len({s for s, _ in node.outputs}) != len(node.outputs):
            raise ValueError(f"node {node.nid!r}: duplicate output slots")
        self.nodes[node.nid] = node
        self.order.append(node.nid)
        return self

    def node(self, nid: str, owner: str, intent: str,
             inputs: Sequence[str] = (), outputs: Sequence[Tuple[str, str]] = (),
             gates: Sequence = (), budget_ms: int = 0,
             fallback: Optional[str] = None) -> "TaskGraph":
        return self.add(Node(nid=nid, owners=(owner,) if isinstance(owner, str) else tuple(owner),
                             intent=intent, inputs=tuple(inputs),
                             outputs=tuple(outputs), gates=list(gates),
                             budget_ms=budget_ms, fallback=fallback))

    # -- 校验 ----------------------------------------------------------------
    def validate(self) -> None:
        produced: Dict[str, str] = {s: "<seed>" for s in self.seeds}
        for nid in self._topo():
            node = self.nodes[nid]
            for slot in node.inputs:
                if slot not in produced:
                    raise ValueError(f"node {nid!r} needs {slot!r} which nobody produces "
                                     f"(known: {sorted(produced)})")
            for slot in node.slots:
                if slot in produced:
                    raise ValueError(f"slot {slot!r} produced twice ({produced[slot]} and {nid})")
                produced[slot] = nid
            if len(node.owners) > 3:
                raise ValueError(f"node {nid!r}: {len(node.owners)} owners > 3")

    def _topo(self) -> List[str]:
        """按依赖关系拓扑排序；同层按声明顺序，保证可复现。"""
        state: Dict[str, int] = {}      # 0 未访问 1 在栈 2 完成
        out: List[str] = []

        def visit(nid: str, stack: Tuple[str, ...]) -> None:
            st = state.get(nid, 0)
            if st == 2:
                return
            if st == 1:
                raise ValueError(f"cycle: {' -> '.join(stack + (nid,))}")
            state[nid] = 1
            node = self.nodes[nid]
            producers = {p for p in self.order if p != nid}
            for slot in node.inputs:
                for p in producers:
                    if slot in self.nodes[p].slots:
                        visit(p, stack + (nid,))
                        break
            state[nid] = 2
            out.append(nid)

        for nid in self.order:
            visit(nid, ())
        return out

    # -- 执行 ----------------------------------------------------------------
    def _run_node(self, node: Node, executor: Executor,
                  bb: Blackboard) -> NodeRun:
        inputs = {}
        for slot in node.inputs:
            art = bb.latest(slot)
            if art is None:
                return NodeRun(node.nid, "blocked", note=f"missing input {slot!r}")
            inputs[slot] = art

        def attempt(owner: str) -> Candidate:
            t0 = time.time()
            try:
                paths = executor(owner, node.intent, inputs, node)
            except Exception as e:
                return Candidate(owner, error=f"{type(e).__name__}: {e}",
                                 elapsed_ms=(time.time() - t0) * 1000)
            el = (time.time() - t0) * 1000
            arts, gates = {}, {}
            try:
                for slot, kind in node.outputs:
                    if slot not in paths:
                        raise KeyError(f"owner {owner!r} did not produce {slot!r}")
                    art = make_artifact(slot, kind, paths[slot], producer=owner,
                                        meta={"node": node.nid})
                    arts[slot] = art
                    gates[slot] = [g.check(art) for g in node.gates]
            except Exception as e:
                return Candidate(owner, error=f"{type(e).__name__}: {e}", elapsed_ms=el)
            return Candidate(owner, arts, gates, elapsed_ms=el)

        cands = [attempt(o) for o in node.owners]
        if node.budget_ms and cands[0].elapsed_ms > node.budget_ms:
            return NodeRun(node.nid, "overrun", candidates=cands,
                           note=f"{cands[0].elapsed_ms:.0f}ms > budget {node.budget_ms}ms")

        passed = [c for c in cands if c.passed]
        chosen: Optional[Candidate] = None
        if passed:
            if len(passed) == 1:
                chosen = passed[0]
            else:
                # 开会：多个都过门时按注册表 priority（越小越专业/越先）定序，
                # 不凭"看起来更顺眼"。
                def rank(c: Candidate) -> int:
                    if self.registry is None:
                        return node.owners.index(c.owner)
                    try:
                        return self.registry.get(c.owner).priority
                    except Exception:
                        return 99
                chosen = sorted(passed, key=rank)[0]

        run = NodeRun(node.nid, "ok", candidates=cands)
        if chosen is None:
            run.status = "gate_failed"
            reasons = []
            for c in cands:
                if c.error:
                    reasons.append(f"{c.owner}: {c.error}")
                else:
                    bad = [f"{s}:{g.name}({g.reason})"
                           for s, gs in c.gates.items() for g in gs if not g.passed]
                    reasons.append(f"{c.owner}: {bad}")
            run.note = " | ".join(reasons)[:400]
            if node.fallback:
                fb = attempt(node.fallback)
                run.candidates.append(fb)
                run.handoffs.append((node.owners[0], node.fallback, "gates failed"))
                if fb.passed:
                    chosen = fb
                    run.status = "ok"
                    run.note = f"handoff to {node.fallback} after {node.owners[0]} failed"
                else:
                    run.note += f" | fallback {node.fallback} also failed"
            if chosen is None:
                return run

        run.chosen = chosen.owner
        for art in chosen.artifacts.values():
            bb.put(art)
        return run

    def run(self, executor: Executor, max_nodes: Optional[int] = None) -> RunReport:
        self.validate()
        t0 = time.time()
        rep = RunReport()
        for nid in self._topo():
            if max_nodes is not None and len(rep.runs) >= max_nodes:
                break
            try:
                rep.runs.append(self._run_node(self.nodes[nid], executor, self.bb))
            except Exception as e:                       # 编排自身异常不得静默
                rep.runs.append(NodeRun(nid, "gate_failed", note=f"orchestrator: {e}"))
                break
        rep.elapsed_ms = (time.time() - t0) * 1000
        return rep


class Relay:
    """线性交棒：A 出稿 → 门 → 交给 B 改写/加工 → 门 → …，一次只一个人动手。

    这是默认形态（用户定的"多数情况一个模型干完交给下一个更专业的模型"）。
    """

    def __init__(self, bb: Blackboard, registry=None) -> None:
        self.graph = TaskGraph(bb, registry=registry)
        self.stages: List[str] = []
        self._prev: List[str] = []

    def stage(self, nid: str, owner, intent: str, out: str, kind: str,
              gates: Sequence = (), budget_ms: int = 0,
              fallback: Optional[str] = None,
              inputs: Sequence[str] = ()) -> "Relay":
        deps = tuple(inputs) if inputs else tuple(self._prev)
        self.graph.node(nid, owner, intent, inputs=deps,
                        outputs=[(out, kind)], gates=gates,
                        budget_ms=budget_ms, fallback=fallback)
        self.stages.append(nid)
        self._prev = [out]
        return self

    def seed(self, slot: str, kind: str, path: str) -> "Relay":
        self.graph.bb.adopt(slot, kind, path)
        self.graph.seeds.add(slot)
        return self

    def run(self, executor: Executor) -> RunReport:
        return self.graph.run(executor)
