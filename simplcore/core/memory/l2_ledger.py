# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""L2 经验账本 —— 可证伪、可回放、可回滚的经验持久化与门控自适应。

定位（诚实边界，务必先读）
--------------------------
这是**系统层旁路**，不是主干、不是学习器、更不是递归自改进：

* 纯标准库，零 torch、零梯度、零注意力、零代码自修改；
* 主干输出在本模块里用一个**确定性纯函数的 digest** 表示（见
  :func:`backbone_digest`）。零贡献不变量在这条纯函数上 100% 可本地验收；
  它**不等于** "LM 主干 logits 逐位一致"，后者须在目标机用 torch oracle 验；
* 冷存为空 / 门控未触发 / 通道关闭时，注入恒为 ``EMPTY_INJECTION``，
  ``backbone_digest`` 与通道开关无关 —— 这是可回滚性的来源；
* 本模块**永不**修改自身更新律、探针集或门控代码；任何"选优"只能在
  人工预注册的候选集内进行（见 :meth:`L2Ledger.select_candidate`）。

既有实验 修复记录（2026-12-08）：``diff()`` 曾靠「按指纹反查 _versions」还原行
数据，而 ``observe()`` 的前后指纹都尚未入档，反查得到空集 → 把新增误报成
删除；既有实验 的 既有实验 验收只检查 diff 有 5 个字段、未检查内容，构成语义假胜。
现改由调用方传真实行快照。``recall()`` 亦补上「最高分 + 字典序」确定性
选择，避免同分候选的 matched_key 随插入序漂移。

它对应 2023–2026 记忆类工作中**不改权重、可确定性验收**的那一层：
MemGPT 式主存/辅存分页、AWM 式工作流门控注入、Reflexion/ExpeL 式经验缓冲、
回放+重要性保护抗遗忘。它提升的是 L2 记忆质量，不是 RSI。

治理硬规则（见 docs/L2_MEMORY_UPGRADE.md）
-----------------------------------------
既有实验 探针集 / 弃答审计集 / 回滚点置于写入路径之外，只读；
既有实验 重要性只来自外部可验证量（校验和、契约断言、重放成功），**禁止**用
   主干输出熵或任何自评分当重要性；
既有实验 每次变更产出机器可读 diff + 变更前后探针全集对比，无法产出即拒绝；
既有实验 连续两轮 held-out 退化自动回滚并告警；
既有实验 对外文档禁止用「自进化 / 自我改进 / RSI」肯定式描述本模块
   （否定/限定语境如「不是 RSI」允许）。

既有实验 注：治理①的受控 L3 例外只作用于 ``l3_improver.py`` 的改进器策略对象，
**不改变本模块任何规则**；本模块仍是 L2 守界态的默认实现。详见
``docs/L3_RISK_AND_ROLLBACK_CONTRACT.md``。

用法（两种加载方式，按环境选）
------------------------------
有 torch 的目标机上按包导入::

    from simplcore.core.memory.l2_ledger import L2Ledger, L2Config, Query

父包 ``simplcore.core.__init__`` 的兼容别名层会 import torch；纯标准库环境
（无 GPU / 无 torch 的 CI、离线审计机）请用文件级独立加载，绕过包 __init__::

    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("l2_ledger", PATH)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m        # dataclass 解析注解要求模块已注册
    spec.loader.exec_module(m)

本模块自身**零 torch 依赖**，上述差异只来自父包的既有别名层，不是本模块引入。

    led = L2Ledger(L2Config(tau=0.7))
    led.observe("k1", "v1", provenance={"task": "demo"}, verified=True)
    value, diag = led.recall(Query(text="k1"))
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "ABSTAIN", "EMPTY_INJECTION", "L2Config", "Query", "Experience",
    "L2Ledger", "backbone_digest", "answer", "tau_grid",
]

ABSTAIN = -1
"""弃答契约：无请求 / 无候选 / 多义 / 低于阈值，一律返回 -1（R41 口径）。"""

EMPTY_INJECTION = hashlib.sha256(b"simplcore:l2:empty-injection").hexdigest()
"""零贡献注入的常量指纹；冷存空或弃答时必须逐位等于此值。"""

_WRITE_POLICIES = ("all", "success_only", "success_plus_lesson")
_EVICTIONS = ("lru", "importance")


def _sha(obj: Any) -> str:
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def tau_grid() -> Tuple[float, ...]:
    """人工预注册的阈值网格；选择算法本身从不被修改（候选 A）。"""
    return tuple(round(0.5 + 0.1 * i, 2) for i in range(5))  # 0.5 .. 0.9


@dataclass(frozen=True)
class L2Config:
    """配置全部由人预注册；运行时不自我修改。"""

    tau: float = 0.7
    write_policy: str = "success_only"
    eviction: str = "importance"
    capacity: int = 256
    novel_quota: float = 0.10
    """新条目保底配额：驱逐时保护最近 10% 条目，防重要性分数自我强化饿死新经验。"""
    drift_factor: float = 2.0
    """滚动窗口误触发率超过基线该倍数即回退到冻结 tau。"""
    max_versions: int = 64

    def __post_init__(self) -> None:
        if self.write_policy not in _WRITE_POLICIES:
            raise ValueError(f"write_policy 必须是 {_WRITE_POLICIES}")
        if self.eviction not in _EVICTIONS:
            raise ValueError(f"eviction 必须是 {_EVICTIONS}")
        if not 0.0 < self.tau <= 1.0:
            raise ValueError("tau 必须在 (0, 1]")
        if self.capacity < 1:
            raise ValueError("capacity 必须 >= 1")
        if not 0.0 <= self.novel_quota < 1.0:
            raise ValueError("novel_quota 必须在 [0, 1)")


@dataclass(frozen=True)
class Query:
    """一条查询。``true_key`` 只用于离线审计/校准，运行时不参与决策。"""

    text: str
    true_key: Optional[str] = None
    should_abstain: bool = False
    family: str = "default"

    def tokens(self) -> frozenset:
        return frozenset(self.text.lower().replace("_", " ").split())


@dataclass
class Experience:
    """冷存条目。importance 只由外部可验证量累积，禁止自评分。"""

    key: str
    value: str
    kind: str = "fact"                     # fact / lesson / workflow / policy
    provenance: Dict[str, Any] = field(default_factory=dict)
    verified: bool = False                 # 外部判据：校验和 / 契约断言 / 重放成功
    checksum: str = ""
    hit_count: int = 0
    created_step: int = 0
    last_hit_step: int = 0

    def importance(self) -> int:
        """重要性 = 历史被命中次数 × 外部确证；未确证条目恒为 0（既有实验）。"""
        return self.hit_count if self.verified else 0


def backbone_digest(query: Query) -> str:
    """确定性主干纯函数。仅表示「主干与记忆通道解耦」，不是 LM logits。"""
    return hashlib.sha256(("simplcore:backbone:" + query.text).encode("utf-8")).hexdigest()


def answer(query: Query, ledger: "L2Ledger", enabled: bool = True) -> Dict[str, str]:
    """系统层旁路合成；``backbone`` 恒与 ``enabled`` 无关。"""
    bd = backbone_digest(query)
    inj = EMPTY_INJECTION
    if enabled:
        value, _ = ledger.recall(query)
        if value is not ABSTAIN:
            inj = hashlib.sha256(str(value).encode("utf-8")).hexdigest()
    return {"backbone": bd, "injection": inj}


class L2Ledger:
    """版本化冷存 + 先验闸门 + 弃答审计 + 回放 + 原子回滚。"""

    def __init__(self, config: Optional[L2Config] = None) -> None:
        self.config = config or L2Config()
        self._store: Dict[str, Experience] = {}
        self._versions: List[Dict[str, Any]] = []
        self._audit_log: List[Dict[str, Any]] = []
        self._step = 0
        self._frozen_tau: Optional[float] = None
        self._baseline_false_rate: Optional[float] = None
        self._heldout_strikes = 0
        self._selected_candidate: Optional[str] = None
        self._snapshot("genesis")

    # ------------------------------------------------------------------
    # 指纹 / 版本 / 回滚（既有实验、既有实验）
    # ------------------------------------------------------------------
    def _rows(self) -> List[Tuple]:
        """当前冷存的结构化行快照（tuple，按 key 排序）。

        与 ``_parse_fingerprint`` 输出同格式，专供 ``diff`` 使用。**不要**
        用指纹反查来做 diff：``observe()`` 里的 ``before``/``after`` 指纹
        都还没写进 ``_versions``，反查会得到空集，把「新增」误报成「删除」
        （既有实验 实证修复前的真实行为）。
        """
        return sorted(
            (e.key, e.value, e.kind, e.checksum, e.verified, e.hit_count, e.created_step)
            for e in self._store.values()
        )

    def fingerprint(self) -> str:
        """冷存 + 配置的逐位指纹；回滚后必须与此前完全一致。"""
        rows = self._rows()
        return _sha({"rows": rows, "config": asdict(self.config)})

    def diff(self, before: str, after: str,
             before_rows: Optional[Sequence[Tuple]] = None,
             after_rows: Optional[Sequence[Tuple]] = None) -> Dict[str, Any]:
        """机器可读变更报告：added / removed / changed + 指纹。

        调用方应传**变更前/后真实的行快照**；仅在未传时才回退到按指纹反查
        历史版本（兼容旧调用）。指纹本身只是相等性凭据，不能反推行数据。
        """
        bsrc = before_rows if before_rows is not None else self._parse_fingerprint(before)
        asrc = after_rows if after_rows is not None else self._parse_fingerprint(after)
        b = {r[0]: tuple(r) for r in bsrc}
        a = {r[0]: tuple(r) for r in asrc}
        added = sorted(set(a) - set(b))
        removed = sorted(set(b) - set(a))
        changed = sorted(k for k in set(a) & set(b) if a[k] != b[k])
        return {"added": added, "removed": removed, "changed": changed,
                "before": before, "after": after}

    def _parse_fingerprint(self, fp: str) -> List[Tuple]:
        # 指纹只用于 diff 的可读化；行数据从 snapshot 取，避免反推哈希。
        snap = next((v for v in reversed(self._versions) if v["fingerprint"] == fp), None)
        if snap is None:
            return []
        return [tuple(r) for r in snap["rows"]]

    def _snapshot(self, reason: str) -> Dict[str, Any]:
        rows = sorted(
            [e.key, e.value, e.kind, e.checksum, e.verified, e.hit_count, e.created_step]
            for e in self._store.values()
        )
        snap = {"index": len(self._versions), "reason": reason, "step": self._step,
                "rows": rows, "config": asdict(self.config),
                "fingerprint": "", "tau": self.config.tau,
                "frozen_tau": self._frozen_tau}
        snap["fingerprint"] = _sha({"rows": rows, "config": snap["config"]})
        self._versions.append(snap)
        if len(self._versions) > self.config.max_versions:
            self._versions.pop(0)
        return snap

    def snapshot(self) -> Dict[str, Any]:
        return self._snapshot("manual")

    def rollback(self, index: Optional[int] = None) -> Dict[str, Any]:
        """原子回滚到指定版本（默认上一版本）；返回机器可读 diff。"""
        before = self.fingerprint()
        before_rows = self._rows()
        target = self._versions[-2] if index is None else next(
            (v for v in self._versions if v["index"] == index), None)
        if target is None or len(self._versions) < 2:
            raise RuntimeError("没有可回滚的版本")
        rows = target["rows"]
        self._store = {
            r[0]: Experience(key=r[0], value=r[1], kind=r[2], checksum=r[3],
                             verified=r[4], hit_count=r[5], created_step=r[6])
            for r in rows
        }
        cfg = L2Config(**{k: v for k, v in target["config"].items()
                          if k in L2Config.__dataclass_fields__})
        self.config = cfg
        self._frozen_tau = target["frozen_tau"]
        self._audit_log.append({"event": "rollback", "from": before,
                                "to": self.fingerprint(), "target_index": target["index"]})
        return self.diff(before, self.fingerprint(), before_rows, self._rows())

    # ------------------------------------------------------------------
    # 写入 / 淘汰（候选 B）
    # ------------------------------------------------------------------
    def observe(self, key: str, value: str, *,
                kind: str = "fact", success: bool = True,
                provenance: Optional[Dict[str, Any]] = None,
                verified: bool = False, external_checksum: str = "") -> bool:
        """一次经验写入。返回是否真的入存（策略可能拒写）。

        ``verified`` / ``external_checksum`` 必须来自**外部可验证量**（既有实验）；
        本方法绝不接受模型自评置信度。
        """
        self._step += 1
        pol = self.config.write_policy
        if pol == "success_only" and not success:
            return False
        if pol == "success_plus_lesson" and not (success or kind == "lesson"):
            return False
        if kind not in ("fact", "lesson", "workflow", "policy"):
            raise ValueError("kind 必须是 fact / lesson / workflow / policy")

        prov = dict(provenance or {})
        checksum = external_checksum or _sha({"key": key, "value": value, "prov": prov})
        before = self.fingerprint()
        before_rows = self._rows()
        self._store[key] = Experience(
            key=key, value=value, kind=kind, provenance=prov,
            verified=bool(verified), checksum=checksum, created_step=self._step)
        self._enforce_capacity()
        after = self.fingerprint()
        after_rows = self._rows()
        self._audit_log.append({
            "event": "observe", "key": key, "kind": kind, "verified": bool(verified),
            "step": self._step,
            "diff": self.diff(before, after, before_rows, after_rows),
        })
        self._snapshot("observe:" + key)
        return True

    def bulk_load(self, entries: Sequence[Tuple[str, str]], *,
                  kind: str = "fact", verified: bool = True,
                  external_checksum_prefix: str = "") -> Dict[str, Any]:
        """批量装载经验：一次指纹 / 一次 diff / 一次快照，语义等价于逐条 observe。

        逐条 ``observe()`` 每条都要算全库指纹 + 全库行快照 + 一次版本快照，
        灌 1 万条冷存会退化成 O(n²)（既有实验 候选 C 验收首版实测跑不完）。
        批量装载把这三件事各做一次；既有实验 仍产出**一条**覆盖全部新增的机器
        可读 diff，不降低可审计性。

        只供离线灌库 / 回放预热；运行时经验仍应走 ``observe()``。
        """
        before = self.fingerprint()
        before_rows = self._rows()
        n = 0
        for key, value in entries:
            self._step += 1
            checksum = (external_checksum_prefix + key) if external_checksum_prefix \
                else _sha({"key": key, "value": value, "bulk": True})
            self._store[key] = Experience(
                key=key, value=value, kind=kind, provenance={"bulk": True, "external": True},
                verified=bool(verified), checksum=checksum, created_step=self._step)
            n += 1
        self._enforce_capacity()
        d = self.diff(before, self.fingerprint(), before_rows, self._rows())
        self._audit_log.append({"event": "bulk_load", "n": n, "diff": d})
        self._snapshot("bulk_load")
        return {"n": n, "diff": d, "size": self.size}

    def _enforce_capacity(self) -> None:
        if len(self._store) <= self.config.capacity:
            return
        keep = int(self.config.capacity * self.config.novel_quota)
        recent = sorted(self._store.values(), key=lambda e: e.created_step, reverse=True)[:keep]
        protected = {e.key for e in recent}
        candidates = [e for e in self._store.values() if e.key not in protected]
        if self.config.eviction == "lru":
            candidates.sort(key=lambda e: (e.last_hit_step, e.created_step))
        else:
            candidates.sort(key=lambda e: (e.importance(), e.last_hit_step, e.created_step))
        n_remove = len(self._store) - self.config.capacity
        for e in candidates[:n_remove]:
            self._store.pop(e.key, None)

    # ------------------------------------------------------------------
    # 检索 / 先验闸门 / 弃答审计（候选 A）
    # ------------------------------------------------------------------
    @staticmethod
    def _score(query: Query, key: str) -> float:
        qt = query.tokens()
        kt = frozenset(key.lower().replace("_", " ").split())
        if not qt or not kt:
            return 0.0
        return len(qt & kt) / len(qt | kt)

    def fetch(self, key: str) -> Any:
        """按**精确 key** 取 value，不经过模糊门控。

        门控（该不该注入）与取值（按 key 拿具体值）是两件事：工作流执行时
        已知确切的 field key，若误用 :meth:`recall` 的 Jaccard 模糊匹配，
        高度相似的值 token 会产生多个候选 → ``ABSTAIN``，把"值明明在库里"
        误判成取不到（既有实验 候选 C 验收首版踩过，导致成功率全 0 的假胜）。

        只有外部确证（``verified``）的条目可取；未确证一律 ``ABSTAIN``，
        与 既有实验「重要性/可用性只来自外部可验证量」一致。
        """
        e = self._store.get(key)
        if e is None or not e.verified:
            return ABSTAIN
        return e.value

    def recall(self, query: Query, tau: Optional[float] = None) -> Tuple[Any, Dict[str, Any]]:
        """返回 ``(value, diag)``；无请求 / 无候选 / 多义 / 低于阈值 → ABSTAIN。

        与 既有实验 弃答契约一致：只在「候选 value 集合恰好一个」时返回，
        因此凡返回非 ABSTAIN，答案必来自唯一匹配的已注册 key。
        """
        t = self.config.tau if tau is None else tau
        scored = [(self._score(query, k), k, e) for k, e in self._store.items()]
        best = max((s for s, _, _ in scored), default=0.0)
        hits = [(s, k, e) for s, k, e in scored if s >= t]
        # 确定性选择：最高分优先，同分按 key 字典序。此前直接取 hits[0]，
        # 结果依赖 dict 插入顺序；回滚重建 store 后 matched_key 可能漂移。
        hits.sort(key=lambda x: (-x[0], x[1]))
        distinct_values = {e.value for _, _, e in hits}
        diag = {"tau": t, "best_score": best, "n_candidates": len(hits),
                "n_distinct_values": len(distinct_values), "decision": ""}

        if not hits or len(distinct_values) != 1:
            diag["decision"] = "ABSTAIN"
            return ABSTAIN, diag
        _, key, exp = hits[0]
        exp.hit_count += 1
        exp.last_hit_step = self._step
        diag["decision"] = "ANSWER"
        diag["matched_key"] = key
        return exp.value, diag

    def abstain_audit(self, queries: Sequence[Query],
                      tau: Optional[float] = None) -> Dict[str, float]:
        """离线审计：误触发率 / 应弃答而答出率 / 命中率。

        对应候选 A 的判据：误触发 ≤1%、应弃答而答出 ≤0.5%。
        """
        n = len(queries)
        should_abstain = [q for q in queries if q.should_abstain]
        should_answer = [q for q in queries if not q.should_abstain]
        false_trigger = sum(
            1 for q in should_abstain
            if self.recall(q, tau=tau)[0] is not ABSTAIN)
        leaked = sum(
            1 for q in should_abstain
            if self.recall(q, tau=tau)[0] is not ABSTAIN)
        hit = sum(
            1 for q in should_answer
            if self.recall(q, tau=tau)[0] is not ABSTAIN)
        out = {
            "n": n, "n_should_abstain": len(should_abstain),
            "false_trigger_rate": false_trigger / max(1, len(should_abstain)),
            "should_abstain_but_answered_rate": leaked / max(1, len(should_abstain)),
            "hit_rate": hit / max(1, len(should_answer)),
        }
        return out

    def calibrate_tau(self, queries: Sequence[Query]) -> Dict[str, Any]:
        """在人工预注册网格上标定 tau，冻结为 v1（候选 A）。

        选择算法本身固定、不被修改；这是标准超参标定，不是自改进。
        """
        grid = tau_grid()
        rows = []
        for t in grid:
            a = self.abstain_audit(queries, tau=t)
            ok = a["false_trigger_rate"] <= 0.01 and a["should_abstain_but_answered_rate"] <= 0.005
            rows.append({"tau": t, **a, "eligible": ok})
        eligible = [r for r in rows if r["eligible"]]
        chosen = max(eligible, key=lambda r: r["hit_rate"]) if eligible else None
        if chosen is not None:
            self.config = L2Config(**{**asdict(self.config), "tau": chosen["tau"]})
            self._frozen_tau = chosen["tau"]
            self._baseline_false_rate = chosen["false_trigger_rate"]
            self._snapshot("tau_frozen_v1")
        return {"grid": [r["tau"] for r in rows], "rows": rows,
                "chosen_tau": chosen["tau"] if chosen else None,
                "frozen": chosen is not None}

    def drift_check(self, window_false_rate: float) -> Dict[str, Any]:
        """滚动窗口误触发率超 2× 基线 → 回退冻结 tau 并告警（候选 A 失效模式）。"""
        base = self._baseline_false_rate
        if base is None or self._frozen_tau is None:
            return {"alarm": False, "reason": "tau 未冻结，无基线"}
        alarm = window_false_rate > self.config.drift_factor * max(base, 1e-6)
        action = "none"
        if alarm and self.config.tau != self._frozen_tau:
            cfg = asdict(self.config); cfg["tau"] = self._frozen_tau
            self.config = L2Config(**cfg)
            action = "revert_to_frozen_tau"
        rec = {"alarm": alarm, "window_rate": window_false_rate,
               "baseline_rate": base, "action": action}
        self._audit_log.append({"event": "drift_check", **rec})
        return rec

    # ------------------------------------------------------------------
    # 回放 / 抗遗忘（候选 B 验收）
    # ------------------------------------------------------------------
    def replay(self, probes: Sequence[Query], tau: Optional[float] = None) -> float:
        """探针集正确率；写入大量新经验后不得下降 > 2 个百分点。

        语义按弃答契约区分（首版把 ABSTAIN 一律记 0 分，对
        ``should_abstain=True`` 的对抗探针恰好记反了）：
          * 应命中的探针：返回非 ABSTAIN 才算正确；
          * 应弃答的探针：返回 ABSTAIN 才算正确。
        """
        if not probes:
            return 1.0
        ok = 0
        for q in probes:
            value, _ = self.recall(q, tau=tau)
            if q.should_abstain:
                ok += int(value is ABSTAIN)
            else:
                ok += int(value is not ABSTAIN)
        return ok / len(probes)

    # ------------------------------------------------------------------
    # 失败 → 教训（候选 D，模板化、禁用自评）
    # ------------------------------------------------------------------
    _LESSON_TEMPLATES = {
        "bad_key": "当 key 前缀 {prefix} 且校验和不匹配时，先校验 value 版本再注入",
        "stale_value": "当命中条目 last_hit_step 早于 {step} 时，强制走弃答并复核",
        "false_trigger": "当查询仅部分匹配且候选 value 不唯一时，一律 ABSTAIN",
        "corrupt_store": "当冷存指纹与快照不一致时，回滚到上一版本并重放探针集",
    }

    def template_lesson(self, fault_kind: str, **fields: Any) -> Optional[str]:
        """由**外部判据识别的故障**生成教训；模板固定、不含任何自评分。

        返回生成的 value；未知故障类型返回 None（绝不现场编造新模板）。
        """
        tpl = self._LESSON_TEMPLATES.get(fault_kind)
        if tpl is None:
            return None
        try:
            text = tpl.format(**fields)
        except KeyError:
            return None
        key = "lesson:" + _sha({"kind": fault_kind, "text": text})[:16]
        self.observe(key, text, kind="lesson", success=False,
                     provenance={"fault_kind": fault_kind, "external": True},
                     verified=True, external_checksum=_sha({"lesson": text}))
        return key

    def has_lesson(self, fault_kind: str) -> bool:
        """外部判据：是否持有一条针对该故障类型、且已外部确证的教训。

        用于候选 D 的「同故障复现率」验收；只查 provenance，不做任何自评。
        """
        return any(e.kind == "lesson" and e.verified
                   and e.provenance.get("fault_kind") == fault_kind
                   for e in self._store.values())

    # ------------------------------------------------------------------
    # 候选 E：预注册候选集上的后代命中率选择（不是自改进）
    # ------------------------------------------------------------------
    def select_candidate(self, candidates: Sequence[Dict[str, Any]],
                         probe_factory: Any,
                         train_seeds: Sequence[int],
                         heldout_families: Sequence[str]) -> Dict[str, Any]:
        """在**人工预注册**的配置候选里，用后续 3 轮探针命中率选优。

        这是 HGM「元生产力」思想的降维迁移：选的是配置，不是改进器；
        bandit、候选集、评价集三者全部由人固定。任何 held-out 退化即回滚。
        """
        if not candidates:
            raise ValueError("候选集为空；禁止运行时生成新候选（治理 G1）")
        results = []
        for cand in candidates:
            cfg = L2Config(**{**asdict(self.config), **cand["config"]})
            sub = L2Ledger(cfg)
            for q in probe_factory("train", None):
                sub.observe(q.true_key or q.text, "v:" + q.text,
                            verified=True, external_checksum=_sha({"q": q.text}))
            scores = []
            for seed in train_seeds:
                qs = probe_factory("future", seed)
                scores.append(sub.replay(qs, tau=cfg.tau))
            cmp_score = sum(scores[-3:]) / max(1, len(scores[-3:]))
            held = {fam: sub.replay(probe_factory("heldout", fam), tau=cfg.tau)
                    for fam in heldout_families}
            results.append({"name": cand["name"], "cmp_score": cmp_score,
                            "scores": scores, "heldout": held,
                            "config": cand["config"]})
        default = next((r for r in results if r["name"] == "default"), None)
        if default is None:
            raise ValueError("候选集必须包含人工固定的 default 配置")
        winners = [r for r in results
                   if all(r["heldout"][f] >= default["heldout"][f] - 1e-9
                          for f in heldout_families)]
        chosen = max(winners, key=lambda r: r["cmp_score"]) if winners else default
        self._selected_candidate = chosen["name"]
        applied = False
        if chosen["name"] != "default":
            before = self.fingerprint()
            before_rows = self._rows()
            self.config = L2Config(**{**asdict(self.config), **chosen["config"]})
            self._snapshot("candidate:" + chosen["name"])
            self._audit_log.append({"event": "select_candidate",
                                    "chosen": chosen["name"],
                                    "diff": self.diff(before, self.fingerprint(),
                                                      before_rows, self._rows())})
            applied = True
        return {"candidates": results, "chosen": chosen["name"],
                "applied": applied, "default": "default",
                "note": "选择算法、候选集、评价集均由人固定；这不是改进器被改进"}

    def heldout_guard(self, family_scores, default_score: float) -> Dict[str, Any]:
        """既有实验：连续两轮 held-out 退化自动回滚并告警。

        每次调用代表**一轮**观察，传当轮分数（float）。为兼容旧调用也接受
        序列（取最后一个元素）——但语义始终是「累计连续退化轮数」，而非
        「一次传入的历史列表长度」（首版把两者混在一起，导致单轮调用永不告警）。
        """
        cur = float(family_scores[-1]) if isinstance(family_scores, (list, tuple))             else float(family_scores)
        degraded = cur < default_score - 1e-9
        self._heldout_strikes = self._heldout_strikes + 1 if degraded else 0
        if self._heldout_strikes >= 2:
            snap_before = len(self._versions)
            self.rollback()
            return {"alarm": True, "rollback": True,
                    "versions_before": snap_before, "versions_after": len(self._versions)}
        return {"alarm": degraded, "rollback": False, "strikes": self._heldout_strikes}

    # ------------------------------------------------------------------
    # 观测
    # ------------------------------------------------------------------
    @property
    def size(self) -> int:
        return len(self._store)

    @property
    def step(self) -> int:
        return self._step

    @property
    def audit_log(self) -> List[Dict[str, Any]]:
        return copy.deepcopy(self._audit_log)

    @property
    def versions(self) -> List[Dict[str, Any]]:
        return copy.deepcopy(self._versions)

    def stats(self) -> Dict[str, Any]:
        return {"size": self.size, "step": self._step,
                "tau": self.config.tau, "frozen_tau": self._frozen_tau,
                "write_policy": self.config.write_policy,
                "eviction": self.config.eviction,
                "n_versions": len(self._versions),
                "n_audit_events": len(self._audit_log),
                "fingerprint": self.fingerprint(),
                "selected_candidate": self._selected_candidate}
