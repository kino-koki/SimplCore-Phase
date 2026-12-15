# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""候选 C：确定性工作流归纳与门控注入（AWM 的降级版）。

定位
----
把**多条成功的多步轨迹**压成可复用的「条件 → 动作骨架」，后续同类任务命中
时把连续骨架段合并成一次宏调用，从而减少执行步数。对应
``docs/RSI自进化记忆升级调研.md`` 候选 C 与 AWM（arXiv:2409.07429）。

与 AWM 的差别（必须说清）：AWM 用 LLM 从轨迹里归纳工作流并做语义检索；
本模块用**固定确定性规则**（连续公共子序列计数 + 字典序 tie-break），
门控是族名精确匹配，不做语义嵌入、不调用任何模型、不用自评分。

硬约束
------
* 纯标准库，零 torch / 零注意力 / 零 LLM / 零代码自修改；
* **workflow 只存动作骨架，绝不存具体值**（字段名、界面 id、样本 token）。
  具体值一律走 ``L2Ledger`` 的 key→value 冷存按需查；这是 AWM 论文里
  「工作流泛化随分布差距衰减」的缓解手段，也是本模块的失效模式防线；
* 归纳规则、最小 support、门控优先级全部由人预注册且固定，运行时不改；
* 版本化 / 机器可读 diff / 原子回滚 / 既有实验–既有实验 治理全部复用 ``L2Ledger``。

**这不是 RSI、不是自发自进化**：归纳器是确定性模板匹配，不是学出来的
归纳偏置，更不改归纳器本身；被数据改变的只是冷存内容，不是改进规则。

加载方式（与 l2_ledger 同）
--------------------------
父包 ``simplcore.core.__init__`` 的兼容别名层依赖 torch。无 torch 环境用
文件级加载（记得注册 ``sys.modules``，dataclass 解析注解需要）：::

    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("workflow", PATH)
    m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m
    spec.loader.exec_module(m)
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "Step", "Trajectory", "Workflow", "WorkflowInductor", "WorkflowStore",
    "run_task", "ABSTAIN", "L2Ledger", "L2Config", "Query",
    "FAMILY_SKELETONS", "SHARED_PREFIX",
]

# ---------------------------------------------------------------------------
# 按兄弟文件加载 l2_ledger，避免父包 __init__ 的 torch 依赖
# ---------------------------------------------------------------------------
def _load_l2():
    name = "simplcore_memory_l2_ledger"
    if name in sys.modules:
        return sys.modules[name]
    p = Path(__file__).with_name("l2_ledger.py")
    spec = importlib.util.spec_from_file_location(name, str(p))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


_L2 = _load_l2()
L2Ledger, L2Config, Query = _L2.L2Ledger, _L2.L2Config, _L2.Query
ABSTAIN = _L2.ABSTAIN

# ---------------------------------------------------------------------------
# 多步任务骨架（人工预注册；仅用于合成验收，不是真实任务定义）
# ---------------------------------------------------------------------------
FAMILY_SKELETONS: Dict[str, Tuple[str, ...]] = {
    "form":     ("open", "auth", "validate", "fill",   "submit", "confirm"),
    "checkout": ("open", "auth", "validate", "cart",   "pay",    "confirm"),
    "search":   ("open", "auth", "validate", "query",  "filter", "confirm"),
}
SHARED_PREFIX: Tuple[str, ...] = ("open", "auth", "validate")
"""三族共享的连续前缀；跨任务族迁移时靠它回退。"""

_VALUE_TOKEN = re.compile(r"\b(?:f|v|val|field|tok)[_-]?\w*\d+\b", re.I)
"""识别「具体值 token」；工作流骨架里出现即判为值泄漏。"""


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Step:
    action: str
    """动作名（骨架 token），不含具体值。"""
    value_key: str
    """具体值在冷存里的 key；执行时按需查，绝不写进 workflow。"""


@dataclass(frozen=True)
class Trajectory:
    family: str
    task_id: str
    steps: Tuple[Step, ...]
    success: bool = True

    def actions(self) -> Tuple[str, ...]:
        return tuple(s.action for s in self.steps)


@dataclass(frozen=True)
class Workflow:
    family: str
    scope: str                              # "family" | "shared"
    skeleton: Tuple[str, ...]
    support: int
    expected_steps: int
    checksum: str = ""
    provenance: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["skeleton"] = list(self.skeleton)
        return d

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Workflow":
        return Workflow(family=d["family"], scope=d["scope"],
                        skeleton=tuple(d["skeleton"]), support=int(d["support"]),
                        expected_steps=int(d["expected_steps"]),
                        checksum=d.get("checksum", ""),
                        provenance=dict(d.get("provenance", {})))

    def contains_value_leak(self) -> bool:
        """结构防线：骨架任何一段命中具体值 token 模式即为泄漏。"""
        return any(_VALUE_TOKEN.search(a) for a in self.skeleton)

    def key(self) -> str:
        return f"wf:{self.scope}:{self.family}"


# ---------------------------------------------------------------------------
# 归纳器：确定性连续公共子序列计数
# ---------------------------------------------------------------------------
class WorkflowInductor:
    """从成功轨迹归纳工作流。规则固定，不接受运行时注入新规则。

    ``min_support`` 由调用方预注册（默认 3）。归纳结果按
    「长度降序 → support 降序 → 骨架字典序」确定性排序，保证同输入逐位一致。
    """

    def __init__(self, min_support: int = 3) -> None:
        if min_support < 2:
            raise ValueError("min_support 必须 >= 2（长度 1 不构成工作流）")
        self.min_support = int(min_support)
        self.last_report: Dict[str, Any] = {}

    @staticmethod
    def _subseqs(actions: Sequence[str], min_len: int = 2) -> Iterable[Tuple[str, ...]]:
        n = len(actions)
        for i in range(n):
            for j in range(i + min_len, n + 1):
                yield tuple(actions[i:j])

    def induct(self, trajectories: Sequence[Trajectory]) -> List[Workflow]:
        """产出「每族族内 workflow」+「跨族共享前缀 workflow」。

        族内取该族 support 最高的最长连续子序列；共享 workflow 取全部成功
        轨迹里 support 最高、且同时出现在 ≥2 个族的最长连续子序列。
        """
        ok = [t for t in trajectories if t.success]
        if not ok:
            raise ValueError("没有成功轨迹可归纳（拒绝凭空造工作流）")

        by_family: Dict[str, List[Tuple[str, ...]]] = {}
        for t in ok:
            by_family.setdefault(t.family, []).append(t.actions())

        out: List[Workflow] = []
        family_detail: Dict[str, Any] = {}

        # --- 族内 ---
        for fam in sorted(by_family):
            counter: Dict[Tuple[str, ...], int] = {}
            for acts in by_family[fam]:
                for sub in set(self._subseqs(acts)):
                    counter[sub] = counter.get(sub, 0) + 1
            eligible = [(sub, n) for sub, n in counter.items()
                        if n >= self.min_support and not any(_VALUE_TOKEN.search(a) for a in sub)]
            if not eligible:
                family_detail[fam] = {"workflows": 0, "reason": "无 support>=min_support 的骨架"}
                continue
            # 最长优先 → support 优先 → 字典序，完全确定性
            eligible.sort(key=lambda x: (-len(x[0]), -x[1], x[0]))
            sub, n = eligible[0]
            wf = Workflow(family=fam, scope="family", skeleton=sub, support=n,
                          expected_steps=len(sub), checksum=_sha({"fam": fam, "sub": sub, "n": n}),
                          provenance={"rule": "deterministic_contiguous_subseq",
                                      "min_support": self.min_support,
                                      "n_trajectories": len(by_family[fam]),
                                      "external": True})
            out.append(wf)
            family_detail[fam] = {"workflows": 1, "skeleton": list(sub),
                                  "support": n, "n_trajectories": len(by_family[fam])}

        # --- 跨族共享 ---
        fam_counter: Dict[Tuple[str, ...], set] = {}
        for fam, seqs in by_family.items():
            seen = set()
            for acts in seqs:
                for sub in self._subseqs(acts):
                    seen.add(sub)
            for sub in seen:
                fam_counter.setdefault(sub, set()).add(fam)
        shared = [(sub, fams) for sub, fams in fam_counter.items()
                  if len(fams) >= 2 and not any(_VALUE_TOKEN.search(a) for a in sub)]
        if shared:
            shared.sort(key=lambda x: (-len(x[0]), -len(x[1]), x[0]))
            sub, fams = shared[0]
            n = sum(1 for acts in (a for seqs in by_family.values() for a in seqs)
                    if _contains(acts, sub))
            out.append(Workflow(family="*", scope="shared", skeleton=sub, support=n,
                                expected_steps=len(sub), checksum=_sha({"shared": sub, "n": n}),
                                provenance={"rule": "deterministic_contiguous_subseq",
                                            "min_support": self.min_support,
                                            "families": sorted(fams), "external": True}))

        self.last_report = {"n_success": len(ok), "by_family": family_detail,
                            "n_workflows": len(out), "min_support": self.min_support,
                            "workflows": [w.to_dict() for w in out]}
        return out


def _contains(actions: Sequence[str], sub: Sequence[str]) -> bool:
    n, m = len(actions), len(sub)
    return any(tuple(actions[i:i + m]) == tuple(sub) for i in range(n - m + 1))


def _locate(actions: Sequence[str], sub: Sequence[str]) -> int:
    """返回连续段起始下标；找不到返回 -1。"""
    n, m = len(actions), len(sub)
    for i in range(n - m + 1):
        if tuple(actions[i:i + m]) == tuple(sub):
            return i
    return -1


# ---------------------------------------------------------------------------
# 门控注入存储：L2Ledger 作版本化账本，查找在本类内确定性完成
# ---------------------------------------------------------------------------
class WorkflowStore:
    """安装 / 门控查找工作流。族内精确优先，未命中回退共享前缀。

    门控是「唯一候选」契约（与弃答一致）：同族同 scope 有多条且骨架不同
    时一律 ABSTAIN，绝不任意挑一条。
    """

    def __init__(self, ledger: Optional[L2Ledger] = None) -> None:
        self.ledger = ledger or L2Ledger(L2Config(capacity=4096, tau=0.7))
        self._by_key: Dict[str, Workflow] = {}
        self._lookup_log: List[Dict[str, Any]] = []

    def install(self, wf: Workflow) -> bool:
        if wf.contains_value_leak():
            # 治理：值泄漏的工作流拒绝入存（退化对照只在验收里旁路构造）
            raise ValueError("workflow 骨架含具体值 token，拒绝安装（G2/失效模式防线）")
        self._by_key[wf.key()] = wf
        return self.ledger.observe(
            wf.key(), json.dumps(wf.to_dict(), sort_keys=True), kind="workflow",
            success=True, provenance={"family": wf.family, "scope": wf.scope,
                                      "support": wf.support, "external": True},
            verified=True, external_checksum=wf.checksum or _sha(wf.to_dict()))

    def install_all(self, workflows: Sequence[Workflow]) -> int:
        return sum(int(self.install(w)) for w in workflows)

    def lookup(self, family: str) -> Any:
        fam_hits = [w for k, w in sorted(self._by_key.items())
                    if w.scope == "family" and w.family == family]
        shared = [w for k, w in sorted(self._by_key.items())
                  if w.scope == "shared"]
        # 唯一候选契约：族内多于一条不同骨架 → 弃答
        if len({w.skeleton for w in fam_hits}) > 1 or len({w.skeleton for w in shared}) > 1:
            rec = {"family": family, "decision": "ABSTAIN", "reason": "ambiguous"}
            self._lookup_log.append(rec)
            return ABSTAIN
        chosen = fam_hits[0] if fam_hits else (shared[0] if shared else None)
        rec = {"family": family,
               "decision": "INJECT" if chosen else "ABSTAIN",
               "scope": chosen.scope if chosen else None,
               "skeleton": list(chosen.skeleton) if chosen else None}
        self._lookup_log.append(rec)
        return chosen if chosen else ABSTAIN

    def rollback(self) -> Dict[str, Any]:
        d = self.ledger.rollback()
        # 账本回滚后重建内存索引，保证与冷存一致
        self._by_key = {}
        for k, e in self.ledger._store.items():
            if e.kind == "workflow":
                self._by_key[k] = Workflow.from_dict(json.loads(e.value))
        return d

    def fingerprint(self) -> str:
        return self.ledger.fingerprint()

    @property
    def audit_log(self) -> List[Dict[str, Any]]:
        return self.ledger.audit_log

    @property
    def lookup_log(self) -> List[Dict[str, Any]]:
        return list(self._lookup_log)


# ---------------------------------------------------------------------------
# 三臂执行器（合成多步任务环境）
# ---------------------------------------------------------------------------
def run_task(arm: str, traj: Trajectory, store: WorkflowStore,
             value_ledger: L2Ledger, *, leaked_skeleton: Optional[Tuple[str, ...]] = None
             ) -> Dict[str, Any]:
    """在合成环境里跑一条任务，返回步数与成功标志。

    * ``none``：逐步执行，每步一次调用；
    * ``single``：单步经验臂，仍逐步（经验缓存不压缩调用次数）；
    * ``workflow``：命中后把连续骨架段合并为一次宏调用，
      步数 = ``len(actions) - len(skeleton) + 1``；具体值按精确 key
      从冷存 ``fetch()`` 按需查，不经过模糊门控。

    ``leaked_skeleton`` 只用于**退化对照**：模拟「工作流里混进了具体值」，
    换值分布下匹配必然失败，用来证明「值走冷存」这条约束不是空话。

    诚实边界：步数压缩是合成环境规则定义的，不是真实任务收益。
    """
    if arm not in ("none", "single", "workflow"):
        raise ValueError("arm 必须是 none / single / workflow")
    actions = traj.actions()
    n_steps = len(actions)
    # 具体值可用性：按**精确 key** 从外部冷存取（门控与取值分离）。
    # 值不走 workflow，也不经过模糊门控；缺一个即失败。
    values_ok = all(value_ledger.fetch(s.value_key) is not ABSTAIN
                    for s in traj.steps)

    if arm in ("none", "single"):
        return {"arm": arm, "steps": n_steps, "success": bool(values_ok),
                "injected": False, "scope": None}

    wf = store.lookup(traj.family)
    if wf is ABSTAIN:
        return {"arm": arm, "steps": n_steps, "success": bool(values_ok),
                "injected": False, "scope": None}
    skeleton = tuple(leaked_skeleton) if leaked_skeleton is not None else wf.skeleton
    pos = _locate(actions, skeleton)
    if pos < 0:
        # 门控误命中 / 值泄漏导致骨架对不上 → 不压缩且判失败
        return {"arm": arm, "steps": n_steps, "success": False,
                "injected": True, "scope": wf.scope, "reason": "skeleton_mismatch"}
    compressed = n_steps - len(skeleton) + 1
    return {"arm": arm, "steps": compressed, "success": bool(values_ok),
            "injected": True, "scope": wf.scope, "compressed_from": n_steps}
