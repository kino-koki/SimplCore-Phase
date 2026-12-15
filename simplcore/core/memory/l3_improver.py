# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""L3 受控实验态：改进器策略被数据替换并跨轮持久继承（雏形）。

**先读** ``docs/L3_RISK_AND_ROLLBACK_CONTRACT.md`` 与
``docs/RSI_STOP_CONDITIONS.md``。本模块是用户显式授权越界后、带熔断的
opt-in 实验态；默认仍是 L2 守界态。

它做了什么（与 L2 的范畴差别）
--------------------------------
L2 ``select_candidate`` 是「在人给的**配置**菜单里点菜」，选择规则固定。
本模块让**选择规则本身**——:class:`ImproverPolicy`（如何聚合分数、容忍多少
held-out 退让、多大提升幅度才晋升、同分如何决胜）——被历史轮次的外部可
验证表现替换，并跨轮持久继承。这对应调研报告 L3 判据「更新规则本身被数据
驱动修改」与第 8 条缺口「改进器被数据改进」。

它不宣称已实现 RSI，不是 RSI、不是 L4、不是 L5：

* policy 只能从**人工预注册且冻结**的 ``POLICY_SPACE`` 里选，运行时不能
  生成新规则；元改进器是固定人写代码，**不改进它自己**（避免滑向递归）；
* 不改权重、不改代码、不改主干更新律、不改探针集/审计集/门控代码；
* 无自主目标形成、无改进速度加速证据；结构上无 ``eval`` / ``exec`` /
  ``setattr`` / 自改写。

状态机
------
``l3_enabled=False``（默认，L2 守界态）→ 显式
``enable_l3(reason, operator)`` → L3 实验态 → 连续两轮 held-out 退化 /
隔离违规 / ``disable_l3()`` / ``rollback()`` → 自动熔断回守界态。

物理隔离（既有实验）
--------------
train seeds / held-out families / meta 分布名三组标识必须两两不交；
``enable_l3`` 时显式断言，重复即抛 :class:`IsolationViolation`。
meta 分数**只**来自 meta 分布上的后续命中率，不含任何 train 分数——
这是 HarnessDev / S³Gym 2026 反面证据（可见反馈上涨掩盖 held-out 退化）
的结构防线。

加载方式（与 l2_ledger / workflow 同）
--------------------------------------
父包 ``simplcore.core.__init__`` 的兼容别名层依赖 torch；无 torch 环境用
文件级加载并注册 ``sys.modules``（dataclass 解析注解需要）::

    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("l3_improver", PATH)
    m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m
    spec.loader.exec_module(m)
"""
from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "ImproverPolicy", "POLICY_SPACE", "DEFAULT_POLICY", "RoundRecord",
    "L3Improver", "IsolationViolation", "L3Disabled", "ABSTAIN",
]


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
L2Ledger, L2Config = _L2.L2Ledger, _L2.L2Config
ABSTAIN = _L2.ABSTAIN
_sha = _L2._sha


# ---------------------------------------------------------------------------
# 改进器策略对象 —— 这是「被数据改进」的东西，不是被选的配置
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ImproverPolicy:
    """选择规则本身。全部字段由人预注册，运行时不构造新实例。"""

    name: str
    agg: str = "all_mean"          # all_mean | last3_mean | discounted | max
    discount: float = 0.8          # 仅 discounted 用
    heldout_slack: float = 0.0     # 允许的 held-out 退让（>=0）
    min_promote_margin: float = 0.0  # cmp_score 需超 default 的幅度
    tie_break: str = "lex"         # lex | support

    def __post_init__(self) -> None:
        if self.agg not in ("all_mean", "last3_mean", "discounted", "max"):
            raise ValueError("agg 必须是预注册的四种之一")
        if self.tie_break not in ("lex", "support"):
            raise ValueError("tie_break 必须是 lex / support")
        if self.heldout_slack < 0 or self.min_promote_margin < 0:
            raise ValueError("slack / margin 不得为负（禁止放宽门槛作弊）")
        if not 0.0 < self.discount <= 1.0:
            raise ValueError("discount 必须在 (0, 1]")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# **冻结的候选 policy 空间**：模块级 tuple 常量；元改进器只能从这里选。
# 任何新增/变更须人工 review（治理①修订条款）。
POLICY_SPACE: Tuple[ImproverPolicy, ...] = (
    ImproverPolicy("P0_default", "all_mean", 0.8, 0.00, 0.00, "lex"),
    ImproverPolicy("P1_last3", "last3_mean", 0.8, 0.00, 0.00, "lex"),
    ImproverPolicy("P2_discount", "discounted", 0.8, 0.00, 0.00, "lex"),
    ImproverPolicy("P3_last3_strict", "last3_mean", 0.8, 0.00, 0.01, "lex"),
    ImproverPolicy("P4_loose", "all_mean", 0.8, 0.05, 0.00, "support"),
    ImproverPolicy("P5_max", "max", 0.8, 0.00, 0.00, "support"),
)
DEFAULT_POLICY = POLICY_SPACE[0]


@dataclass(frozen=True)
class RoundRecord:
    """一轮的全部外部可验证观测。确定性、可重放。"""

    round_id: int
    policy_before: str
    candidates: Tuple[Dict[str, Any], ...]
    chosen: str
    chosen_future: Dict[str, float]
    checksum: str = ""


class IsolationViolation(RuntimeError):
    """train / held-out / meta 三组标识出现同源（既有实验 结构防线）。"""


class L3Disabled(RuntimeError):
    """在守界态下尝试 L3 专属操作。"""


# ---------------------------------------------------------------------------
# 选择规则实现（唯一一处「改进器」逻辑；元改进器固定，不被数据改）
# ---------------------------------------------------------------------------
def _aggregate(scores: Sequence[float], policy: ImproverPolicy) -> float:
    if not scores:
        return 0.0
    if policy.agg == "all_mean":
        return sum(scores) / len(scores)
    if policy.agg == "last3_mean":
        tail = list(scores)[-3:]
        return sum(tail) / len(tail)
    if policy.agg == "max":
        return max(scores)
    # discounted：越靠后权重越大
    w = [policy.discount ** (len(scores) - 1 - i) for i in range(len(scores))]
    return sum(s * x for s, x in zip(scores, w)) / sum(w)


def choose_with_policy(records: Sequence[Dict[str, Any]],
                       policy: ImproverPolicy,
                       heldout_families: Sequence[str]) -> Tuple[str, Dict[str, Any]]:
    """按给定 policy 在配置候选里选一个；返回 (chosen_name, 决策明细)。

    与 L2 ``select_candidate`` 的差别：聚合方式、退让容忍度、晋升门槛、
    同分决胜**全部由 policy 决定**——这正是「选择规则可被替换」的含义。
    """
    scored = [(r["name"], _aggregate(r["scores"], policy),
               r.get("heldout", {}), r.get("support", 0)) for r in records]
    default = next((x for x in scored if x[0] == "default"), None)
    if default is None:
        raise ValueError("配置候选集必须包含人工固定的 default（治理 G1）")
    d_cmp = default[1]
    eligible = []
    for name, cmp_score, held, support in scored:
        if name == "default":
            eligible.append((name, cmp_score, held, support))
            continue
        ok_held = all(held.get(f, 0.0) >= default[2].get(f, 0.0) - policy.heldout_slack
                      for f in heldout_families)
        ok_margin = cmp_score >= d_cmp + policy.min_promote_margin
        if ok_held and ok_margin:
            eligible.append((name, cmp_score, held, support))
    # 同分决胜：lex = 名字字典序；support = 历史被选次数优先、再字典序
    if policy.tie_break == "lex":
        eligible.sort(key=lambda x: (-x[1], x[0]))
    else:
        eligible.sort(key=lambda x: (-x[1], -x[3], x[0]))
    chosen = eligible[0][0]
    return chosen, {"policy": policy.name, "default_cmp": d_cmp,
                    "n_eligible": len(eligible),
                    "cmp_scores": {n: round(c, 6) for n, c, _, _ in scored},
                    "chosen": chosen}


# ---------------------------------------------------------------------------
# L3 受控实验态
# ---------------------------------------------------------------------------
class L3Improver:
    """默认守界；显式 opt-in 后才允许改进器策略被数据替换。"""

    def __init__(self, *,
                 train_seeds: Sequence[int] = (),
                 heldout_families: Sequence[str] = (),
                 meta_dist_names: Sequence[str] = (),
                 meta_every: int = 3,
                 ledger: Optional[L2Ledger] = None) -> None:
        self.train_seeds = tuple(train_seeds)
        self.heldout_families = tuple(heldout_families)
        self.meta_dist_names = tuple(meta_dist_names)
        self.meta_every = int(meta_every)
        self.ledger = ledger or L2Ledger(L2Config(capacity=256, tau=0.7))

        self.l3_enabled = False
        self.policy = DEFAULT_POLICY
        self.history: List[RoundRecord] = []
        self._round_id = 0
        self._strikes = 0
        self._snapshots: List[Dict[str, Any]] = []
        self._audit_log: List[Dict[str, Any]] = []
        self._fuse_events: List[Dict[str, Any]] = []
        self._snapshot("genesis")

    # ------------------------------------------------------------------
    # 隔离 / 状态机
    # ------------------------------------------------------------------
    def _check_isolation(self) -> None:
        s_train = {f"train:{x}" for x in self.train_seeds}
        s_held = {f"held:{x}" for x in self.heldout_families}
        s_meta = {f"meta:{x}" for x in self.meta_dist_names}
        # 原始标识两两不交（跨组同名也算同源）
        if (set(map(str, self.train_seeds)) & set(map(str, self.heldout_families))
                or set(map(str, self.train_seeds)) & set(map(str, self.meta_dist_names))
                or set(map(str, self.heldout_families)) & set(map(str, self.meta_dist_names))):
            raise IsolationViolation("train / held-out / meta 标识出现同源（R2）")
        if not self.meta_dist_names:
            raise IsolationViolation("meta 分布集为空；禁止用 train 分数自评")
        del s_train, s_held, s_meta

    def enable_l3(self, reason: str, operator: str) -> Dict[str, Any]:
        """显式开启受控实验态；必须带理由与操作者，写入审计日志。"""
        if not reason or not operator:
            raise ValueError("enable_l3 必须提供 reason 与 operator（禁止匿名开启）")
        self._check_isolation()
        self.l3_enabled = True
        rec = {"event": "enable_l3", "reason": reason, "operator": operator}
        self._audit_log.append(rec)
        self._snapshot("enable_l3")
        return rec

    def disable_l3(self, reason: str, operator: str) -> Dict[str, Any]:
        """人工熔断：回 L2 守界态。"""
        self.l3_enabled = False
        self.policy = DEFAULT_POLICY
        self._strikes = 0
        rec = {"event": "disable_l3", "reason": reason, "operator": operator}
        self._audit_log.append(rec)
        self._snapshot("disable_l3")
        return rec

    # ------------------------------------------------------------------
    # 版本化 / 指纹 / diff / 回滚
    # ------------------------------------------------------------------
    def fingerprint(self) -> str:
        return _sha({
            "policy": self.policy.to_dict(), "l3_enabled": self.l3_enabled,
            "history": [{"round_id": r.round_id, "chosen": r.chosen,
                         "policy_before": r.policy_before,
                         "checksum": r.checksum} for r in self.history],
            "round_id": self._round_id, "strikes": self._strikes,
        })
        # 注意：fingerprint **不含** n_snapshots。版本快照是只增审计元数据，
        # 若纳入指纹，回滚后 n_snapshots 已变大，指纹永远回不到目标快照
        # （既有实验 修过的「回滚后逐位一致」在这里会以另一种形式复发）。

    def _snapshot(self, reason: str) -> Dict[str, Any]:
        snap = {"index": len(self._snapshots), "reason": reason,
                "policy": self.policy.to_dict(), "l3_enabled": self.l3_enabled,
                "history_len": len(self.history), "round_id": self._round_id,
                "strikes": self._strikes, "fingerprint": self.fingerprint(),
                "ledger_fp": self.ledger.fingerprint()}
        self._snapshots.append(snap)
        return snap

    @staticmethod
    def _policy_diff(before: ImproverPolicy, after: ImproverPolicy) -> Dict[str, Any]:
        """机器可读 diff：与 既有实验 修好的 L2 diff 语义一致，不把变更报成删除。"""
        b, a = before.to_dict(), after.to_dict()
        changed = sorted(k for k in b if b[k] != a[k])
        return {"from": b["name"], "to": a["name"],
                "changed": changed, "added": [], "removed": [],
                "before": b, "after": a}

    def rollback(self, index: Optional[int] = None) -> Dict[str, Any]:
        """原子回滚（默认上一快照）；返回机器可读 diff。"""
        before = self.fingerprint()
        target = self._snapshots[-2] if index is None else next(
            (s for s in self._snapshots if s["index"] == index), None)
        if target is None or len(self._snapshots) < 2:
            raise RuntimeError("没有可回滚的版本")
        old_policy = self.policy
        self.policy = next(p for p in POLICY_SPACE if p.name == target["policy"]["name"])
        self.l3_enabled = target["l3_enabled"]
        self.history = self.history[:target["history_len"]]
        self._round_id = target["round_id"]
        self._strikes = target["strikes"]
        d = self._policy_diff(old_policy, self.policy)
        d["rollback_index"] = target["index"]
        assert self.fingerprint() == target["fingerprint"], \
            "回滚后指纹未回到目标快照（可回滚性被破坏）"
        self._audit_log.append({"event": "rollback", "from_fp": before,
                                "to_fp": self.fingerprint(), "diff": d,
                                "target_fp": target["fingerprint"]})
        return d

    # ------------------------------------------------------------------
    # 在线周期性闭环
    # ------------------------------------------------------------------
    def run_round(self, candidate_records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """跑一轮：用**当前 policy** 选配置，记录 RoundRecord。

        守界态下当前 policy 恒为 ``DEFAULT_POLICY``，输出与 L2 逐位一致。
        ``candidate_records`` 每条形如::

            {"name": ..., "scores": [...], "heldout": {fam: float},
             "future_by_dist": {dist: float}, "support": int}

        其中 ``future_by_dist`` 只由**meta 分布**上的后续命中率构成，
        是外部可验证量；不含 train 分数（既有实验）。
        """
        if not candidate_records:
            raise ValueError("配置候选集为空（治理 G1：必须人工预注册）")
        # 结构防线：future_by_dist 的键必须全部是预注册 meta 分布
        for r in candidate_records:
            keys = set(r.get("future_by_dist", {}))
            if not keys <= set(self.meta_dist_names):
                raise IsolationViolation(
                    f"候选 {r['name']} 的 future 分布含非 meta 标识：{sorted(keys - set(self.meta_dist_names))}")
        chosen, detail = choose_with_policy(candidate_records, self.policy,
                                            self.heldout_families)
        chosen_rec = next(r for r in candidate_records if r["name"] == chosen)
        self._round_id += 1
        payload = {"round_id": self._round_id, "policy_before": self.policy.name,
                   "candidates": list(candidate_records), "chosen": chosen,
                   "chosen_future": dict(chosen_rec.get("future_by_dist", {}))}
        rec = RoundRecord(
            round_id=self._round_id, policy_before=self.policy.name,
            candidates=tuple(dict(r) for r in candidate_records),
            chosen=chosen,
            chosen_future=dict(chosen_rec.get("future_by_dist", {})),
            checksum=_sha(payload))
        self.history.append(rec)
        self._audit_log.append({"event": "run_round", "round_id": self._round_id,
                                "policy": self.policy.name, "chosen": chosen,
                                "checksum": rec.checksum})
        self._snapshot("run_round")

        out = {"round_id": self._round_id, "chosen": chosen,
               "policy": self.policy.name, "detail": detail,
               "l3_enabled": self.l3_enabled, "auto_meta": False}
        # 在线周期性：每 meta_every 轮在 L3 态下自动触发一次元改进
        if self.l3_enabled and self.meta_every > 0 and self._round_id % self.meta_every == 0:
            out["auto_meta"] = True
            out["meta_update"] = self.meta_update()
        return out

    # ------------------------------------------------------------------
    # 元改进：用历史轮次在 meta 分布上的表现替换 policy
    # ------------------------------------------------------------------
    def meta_update(self) -> Dict[str, Any]:
        """在冻结的 ``POLICY_SPACE`` 里重放历史，选出下一轮使用的 policy。

        元改进器本身**固定**（按 meta 分数取 max + 3 分布全不劣于 default），
        不暴露给数据、不改进自己 —— 这是 L3 雏形而非 L4 的结构边界。
        """
        if not self.l3_enabled:
            raise L3Disabled("守界态下不允许 meta_update；先 enable_l3()")
        if not self.history:
            return {"no_change": True, "reason": "无历史轮次", "chosen": self.policy.name}
        self._check_isolation()

        # 对每个 policy：在**每一轮历史**上重放选择，统计其选中配置在
        # 3 个未见分布上的后续命中率。分数只来自 future_by_dist（meta 集）。
        table = {}
        for p in POLICY_SPACE:
            per_dist = {d: [] for d in self.meta_dist_names}
            picks = []
            for rec in self.history:
                name, _ = choose_with_policy(rec.candidates, p, self.heldout_families)
                r = next(x for x in rec.candidates if x["name"] == name)
                fut = r.get("future_by_dist", {})
                for d in self.meta_dist_names:
                    per_dist[d].append(float(fut.get(d, 0.0)))
                picks.append(name)
            means = {d: (sum(v) / len(v) if v else 0.0) for d, v in per_dist.items()}
            table[p.name] = {"meta_score": sum(means.values()) / max(1, len(means)),
                             "per_dist": means, "picks": picks}

        base = table[DEFAULT_POLICY.name]
        # 必须在连续 3 个未见分布上**逐项**不劣于 default 才允许提升
        eligible = [(p.name, table[p.name]) for p in POLICY_SPACE
                    if all(table[p.name]["per_dist"][d] >= base["per_dist"][d] - 1e-9
                           for d in self.meta_dist_names)]
        # 确定性：meta_score 降序 → name 字典序
        eligible.sort(key=lambda x: (-x[1]["meta_score"], x[0]))
        winner_name, winner = eligible[0] if eligible else (DEFAULT_POLICY.name, base)

        new_policy = next(p for p in POLICY_SPACE if p.name == winner_name)
        old_policy = self.policy
        no_change = new_policy.name == old_policy.name
        rec = {"no_change": no_change, "chosen": winner_name,
               "table": {p.name: {"meta_score": round(table[p.name]["meta_score"], 6),
                                  "per_dist": table[p.name]["per_dist"]}
                         for p in POLICY_SPACE},
               "eligible": [n for n, _ in eligible],
               "default_meta_score": base["meta_score"]}
        if not no_change:
            self.policy = new_policy
            # 与 L2 冷存版本存证同步（既有实验 diff 语义直接受益）
            # policy 冷存为**只增存证**；回滚权威是 L3 快照（见 rollback），
            # 不在 ledger 上做二次回滚，避免双层状态不一致。
            self.ledger.observe(f"policy:v{self._round_id}",
                                json.dumps(new_policy.to_dict(), sort_keys=True),
                                kind="policy", verified=True,
                                external_checksum=_sha(new_policy.to_dict()))
            d = self._policy_diff(old_policy, new_policy)
            d["reason"] = "meta_update"
            # 不过滤任何字段：机器可读 diff 应如实列出全部变化（含 name 标识），
            # 与 rollback 的 diff 语义保持一致。
            self._audit_log.append({"event": "meta_update", "round_id": self._round_id,
                                    "diff": d, "meta_score": winner["meta_score"]})
            rec["diff"] = d
            self._snapshot("meta_update")
        else:
            self._audit_log.append({"event": "meta_update_no_change",
                                    "round_id": self._round_id, "chosen": winner_name})
        rec["counterfactual"] = {
            "default": {"meta_score": base["meta_score"], "per_dist": base["per_dist"]},
            "updated": {"meta_score": winner["meta_score"], "per_dist": winner["per_dist"]},
        }
        return rec

    # ------------------------------------------------------------------
    # 自动熔断（既有实验 的 L3 版本）
    # ------------------------------------------------------------------
    def fuse(self, heldout_score: float, default_score: float) -> Dict[str, Any]:
        """每轮喂一次当轮 held-out 分数；连续两轮退化即熔断回守界态。"""
        degraded = heldout_score < default_score - 1e-9
        self._strikes = self._strikes + 1 if degraded else 0
        out = {"alarm": degraded, "strikes": self._strikes, "fused": False}
        if self._strikes >= 2 and self.l3_enabled:
            self.l3_enabled = False
            self.policy = DEFAULT_POLICY
            self._strikes = 0
            out.update({"fused": True, "action": "disable_l3 + revert DEFAULT_POLICY"})
            self._fuse_events.append(out)
            self._audit_log.append({"event": "fuse", **out})
            self._snapshot("fuse")
        return out

    # ------------------------------------------------------------------
    @property
    def audit_log(self) -> List[Dict[str, Any]]:
        return json.loads(json.dumps(self._audit_log))

    @property
    def fuse_events(self) -> List[Dict[str, Any]]:
        return list(self._fuse_events)

    @property
    def snapshots(self) -> List[Dict[str, Any]]:
        return json.loads(json.dumps(self._snapshots))

    def stats(self) -> Dict[str, Any]:
        return {"l3_enabled": self.l3_enabled, "policy": self.policy.name,
                "n_rounds": self._round_id, "n_history": len(self.history),
                "n_snapshots": len(self._snapshots),
                "n_audit_events": len(self._audit_log),
                "n_fuse_events": len(self._fuse_events),
                "fingerprint": self.fingerprint()}
