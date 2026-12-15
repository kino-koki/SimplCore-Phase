# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""RSI-like 有界二阶自进化：改进机制本身成为可写状态（受控实验态）。

与前面几轮的差别（本模块唯一新意）
----------------------------------
* 既有实验 ``l3_improver.py``：经验 → 改 ``policy``（选配置的规则），
  **元改进器固定**；
* 既有实验 ``endogenous_probe.py``：证据改内生，但换的是配置，实测无收益；
* **本模块**：经验 → 改 ``meta_rule``（**决定怎么选 policy 的元规则**）
  → 替换后的元规则被下一轮真实读取并产生新的 ``policy``
  → 新 policy 又产生新经验。这是「持久改变影响后续改进机制」的
  **有界二阶闭环**，即用户给的「与 RSI 定义类似的自进化能力」分支。

「怎么选元规则」仍是固定人写规则（不递归、不改进自己），
``META_SPACE`` / ``CONFIG_SPACE`` 都是冻结的人预注册空间，
因此**不是严格 RSI、不是 L4/L5、无递归加速**。

零借壳：证据全部来自 既有实验 自研主干的独立重算（三实现逐位、严格因果、
主干状态非零拍数），不读任何上游权重、文档、manifest 或人手填的分数。
纯标准库、零 torch / 零 eval / 零代码自改。

加载方式同 l2_ledger / endogenous_probe（父包 ``__init__`` 依赖 torch）::

    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("rsi_like", PATH)
    m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m
    spec.loader.exec_module(m)
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

__all__ = [
    "MetaRule", "META_SPACE", "META_LOCKED", "DEFAULT_FAMILIES",
    "RSILikeImprover", "FamilySignal", "family_signal",
    "export_rsi_state", "restore_rsi_state", "StateTamper",
    "IsolationViolation", "RSILikeDisabled",
]


def _load_endogenous():
    name = "simplcore_memory_endogenous_probe"
    if name in sys.modules:
        return sys.modules[name]
    p = Path(__file__).with_name("endogenous_probe.py")
    spec = importlib.util.spec_from_file_location(name, str(p))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


E = _load_endogenous()
P = E.P
CONFIG_SPACE = E.CONFIG_SPACE
DEFAULT_CFG = E.DEFAULT_CFG


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


class StateTamper(RuntimeError):
    """导出状态被篡改 / 含未知元规则或配置名 / 含不允许字段。"""


class IsolationViolation(RuntimeError):
    """train / held / meta 三组标识同源，或族内容不满足隔离。"""


class RSILikeDisabled(RuntimeError):
    """守界态下尝试 RSI-like 专属操作。"""


# ---------------------------------------------------------------------------
# 冻结的元规则空间（人工预注册；运行时不构造新规则）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MetaRule:
    """**改进机制本身**：决定「怎么根据历史信号选 policy」的规则。

    ``selector`` 是人的编号，语义由下面固定分支实现，
    **不是可执行代码字符串**（契约 Q1）。
    """

    name: str
    selector: str

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "selector": self.selector}


META_SPACE: Tuple[MetaRule, ...] = (
    MetaRule("M0_locked", "locked"),
    MetaRule("M1_replay_max", "replay_max"),
    MetaRule("M2_nontrivial_max", "nontrivial_max"),
    MetaRule("M3_recency", "recency"),
    MetaRule("M4_rotate", "rotate"),
)
META_LOCKED = META_SPACE[0]
_SELECTORS = tuple(m.selector for m in META_SPACE)

# 三组**结构性判别探针**（固定合成，非真实任务）。
# 偏好来自代数结构：单抽头核可被 x_t = -rho*S_{t-1} 精确抵消而归零，
# 多抽头核不能；不同 rho / 抽头数在不同族上产生不同「状态非零拍数」。
# train 偏好 K2、held 偏好 K2/K3、meta（未见）偏好 K3 —— 单分布过拟合
# 会在未见族上被压下去（契约 Q4）。全部可由第三方独立重算。
DEFAULT_FAMILIES: Dict[str, Tuple[Tuple[int, ...], ...]] = {
    "train": ((1, -3, 0, 0, 0, 0), (1, -3, 1, -3, 0, 0), (2, -6, 0, 0, 1, 0)),
    "held":  ((1, -3, 3, -3, 3, -3), (2, -6, 6, -6, 6, -6), (1, -3, 3, -3, 0, 0)),
    "meta":  ((1, -5, 0, 0, 0, 0), (3, -9, 3, -9, 0, 0), (1, -3, 0, 1, -3, 0)),
}


# ---------------------------------------------------------------------------
# 内生信号：全部来自 既有实验 自研主干的独立重算，零自评分
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FamilySignal:
    family: str
    cfg_name: str
    n_sequences: int
    replay_ok: int          # 三实现逐位一致条数（外部可验证）
    causal_ok: int          # 未来扰动不影响过去条数（外部可验证）
    nontrivial: int         # 主干状态 S≠0 的拍数（可独立重算的结构量）
    checksum: str = ""

    @property
    def verified(self) -> int:
        """治理 既有实验：重要性只来自外部可验证断言命中数。"""
        return self.replay_ok + self.causal_ok

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _third_impl(x: Sequence[int], cfg) -> List[int]:
    """第三实现：本模块自己写的朴素展开，与 既有实验 两套循环结构不同。"""
    out, S, hist = [], 0, []
    for xt in x:
        hist.append(int(xt) % P)
        acc = (cfg.rho * S) % P
        for k, ck in enumerate(cfg.coeffs):
            if k < len(hist):
                acc = (acc + ck * hist[-1 - k]) % P
        S = acc
        out.append((cfg.readout_w * S + cfg.readout_b) % P)
    return out


def family_signal(cfg, family: str,
                  sequences: Sequence[Sequence[int]]) -> FamilySignal:
    """从**本仓主干**跑出三类量；签名里没有 score/confidence/weight。"""
    core = E.FrozenSpectralCore(cfg)
    rep = cau = nontriv = 0
    for raw in sequences:
        x = [int(v) % P for v in raw]
        states, y = core.run(x, gate=0)
        if y == E.direct_convolution(x, cfg) == _third_impl(x, cfg):
            rep += 1
        if len(x) >= 4:
            cut = len(x) // 2
            fut = list(x)
            for i in range(cut + 1, len(fut)):
                fut[i] = (fut[i] + 7) % P
            if core.run(fut, gate=0)[1][:cut + 1] == y[:cut + 1]:
                cau += 1
        else:
            cau += 1
        nontriv += sum(1 for s in states if s != 0)
    d = FamilySignal(family=family, cfg_name=cfg.name,
                     n_sequences=len(sequences), replay_ok=rep,
                     causal_ok=cau, nontrivial=nontriv)
    payload = d.to_dict(); payload.pop("checksum", None)
    return FamilySignal(**{**payload, "checksum": _sha(payload)})


# 信号表类型： round -> cfg -> family -> FamilySignal
SignalLog = List[Dict[str, Dict[str, FamilySignal]]]


def _aggregate(log: SignalLog) -> Dict[str, Dict[str, int]]:
    """跨轮跨族聚合（确定性求和，无随机、无加权自评分）。"""
    agg: Dict[str, Dict[str, int]] = {}
    for sig_map in log:
        for cfg_name, by_fam in sig_map.items():
            a = agg.setdefault(cfg_name, {"verified": 0, "nontrivial": 0,
                                          "replay": 0, "causal": 0})
            for s in by_fam.values():
                a["verified"] += s.verified
                a["nontrivial"] += s.nontrivial
                a["replay"] += s.replay_ok
                a["causal"] += s.causal_ok
    return agg


def _apply_selector(rule: MetaRule, log: SignalLog, round_id: int) -> str:
    """按元规则选一个配置名 —— 这就是「改进机制」的具体语义。

    五个固定分支，无 eval/exec/setattr，不构造新规则（契约 Q1）。
    """
    sel = rule.selector
    if sel not in _SELECTORS:
        raise ValueError("未知 selector（META_SPACE 冻结）")
    if sel == "locked":
        return DEFAULT_CFG.name
    if sel == "rotate":
        return CONFIG_SPACE[round_id % len(CONFIG_SPACE)].name
    agg = _aggregate(log if sel != "recency" else log[-1:])
    if sel == "replay_max":
        return min(agg, key=lambda n: (-agg[n]["replay"], -agg[n]["causal"],
                                      agg[n]["nontrivial"], n))
    return min(agg, key=lambda n: (-agg[n]["nontrivial"],
                                   -agg[n]["verified"], n))


def _replay_meta(rule: MetaRule, log: SignalLog,
                 families: Sequence[str]) -> Dict[str, Any]:
    """**反事实独立重放**：假如从 round 0 就用这个元规则，会得到什么
    policy 序列，以及该序列在 3 个隔离族上的可验证表现。

    不读 ``RSILikeImprover`` 的任何自报字段，只用历史信号表重算。
    """
    picks = [_apply_selector(rule, log[:t + 1], t) for t in range(len(log))]
    per_family: Dict[str, Dict[str, int]] = {}
    for fam in families:
        v = n = 0
        for t, name in enumerate(picks):
            s = log[t].get(name, {}).get(fam)
            if s is None:
                continue
            v += s.verified
            n += s.nontrivial
        per_family[fam] = {"verified": v, "nontrivial": n}
    return {
        "rule": rule.name, "picks": picks, "per_family": per_family,
        "meta_nontrivial": per_family.get("meta", {}).get("nontrivial", 0),
        "total_verified": sum(x["verified"] for x in per_family.values()),
        "total_nontrivial": sum(x["nontrivial"] for x in per_family.values()),
        "coverage": len(set(picks)),
    }


# ---------------------------------------------------------------------------
# 受控二阶闭环
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RSIRound:
    round_id: int
    meta_before: str
    meta_after: str
    policy_before: str
    policy_after: str
    signals: Dict[str, Dict[str, Any]]
    checksum: str = ""


class RSILikeImprover:
    """默认守界；显式 opt-in 后元规则可被内生经验替换（有界二阶）。"""

    def __init__(self, *, families: Dict[str, Sequence[Sequence[int]]] | None = None,
                 meta_every: int = 2) -> None:
        src = DEFAULT_FAMILIES if families is None else families
        self.families = {k: tuple(tuple(int(v) for v in s) for s in v)
                         for k, v in src.items()}
        self.family_names = tuple(sorted(self.families))
        self.meta_every = int(meta_every)
        self.rsi_like_enabled = False
        self.meta_rule = META_LOCKED
        self.policy = DEFAULT_CFG
        self.history: List[RSIRound] = []
        self._round_id = 0
        self._strikes = 0
        self._snapshots: List[Dict[str, Any]] = []
        self._audit: List[Dict[str, Any]] = []
        self._signal_log: SignalLog = []
        self._snapshot("genesis")

    # ---- 状态机 -----------------------------------------------------------
    def _check_isolation(self) -> None:
        names = [str(x) for x in self.family_names]
        if len(set(names)) != len(names) or not names:
            raise IsolationViolation("族标识重复或为空（Q4）")
        if not {"train", "held", "meta"} <= set(names):
            raise IsolationViolation("必须含 train / held / meta 三个隔离族")
        seen = set()
        for fam in names:
            seqs = self.families[fam]
            if not seqs or any(not s for s in seqs):
                raise IsolationViolation(f"族 {fam} 含空序列")
            key = tuple(tuple(s) for s in seqs)
            if key in seen:
                raise IsolationViolation(f"族 {fam} 与其他族序列同源（Q2）")
            seen.add(key)

    def enable_rsi_like(self, reason: str, operator: str) -> Dict[str, Any]:
        if not reason or not operator:
            raise ValueError("enable_rsi_like 必须提供 reason 与 operator")
        self._check_isolation()
        self.rsi_like_enabled = True
        rec = {"event": "enable_rsi_like", "reason": reason, "operator": operator}
        self._audit.append(rec)
        self._snapshot("enable_rsi_like")
        return rec

    def disable_rsi_like(self, reason: str, operator: str) -> Dict[str, Any]:
        self.rsi_like_enabled = False
        self.meta_rule = META_LOCKED
        self.policy = DEFAULT_CFG
        self._strikes = 0
        rec = {"event": "disable_rsi_like", "reason": reason, "operator": operator}
        self._audit.append(rec)
        self._snapshot("disable_rsi_like")
        return rec

    # ---- 版本 / 指纹 / 回滚 -----------------------------------------------
    def fingerprint(self) -> str:
        return _sha({"meta": self.meta_rule.to_dict(),
                     "policy": self.policy.to_dict(),
                     "enabled": self.rsi_like_enabled,
                     "round_id": self._round_id, "strikes": self._strikes,
                     "history": [{"round_id": r.round_id,
                                  "meta_before": r.meta_before,
                                  "meta_after": r.meta_after,
                                  "policy_before": r.policy_before,
                                  "policy_after": r.policy_after,
                                  "checksum": r.checksum} for r in self.history]})

    def _snapshot(self, reason: str) -> Dict[str, Any]:
        s = {"index": len(self._snapshots), "reason": reason,
             "meta": self.meta_rule.to_dict(), "policy": self.policy.to_dict(),
             "enabled": self.rsi_like_enabled, "round_id": self._round_id,
             "strikes": self._strikes, "history_len": len(self.history),
             "fingerprint": self.fingerprint()}
        self._snapshots.append(s)
        return s

    def rollback(self) -> Dict[str, Any]:
        if len(self._snapshots) < 2:
            raise RuntimeError("没有可回滚的版本")
        target = self._snapshots[-2]
        old_meta, old_policy = self.meta_rule, self.policy
        self.meta_rule = next(m for m in META_SPACE
                              if m.name == target["meta"]["name"])
        self.policy = next(c for c in CONFIG_SPACE
                           if c.name == target["policy"]["name"])
        self.rsi_like_enabled = target["enabled"]
        self._round_id = target["round_id"]
        self._strikes = target["strikes"]
        self.history = self.history[:target["history_len"]]
        self._signal_log = self._signal_log[:target["history_len"]]
        assert self.fingerprint() == target["fingerprint"], \
            "回滚后指纹未回到目标快照（可回滚性被破坏）"
        return {"from_meta": old_meta.name, "to_meta": self.meta_rule.name,
                "from_policy": old_policy.name, "to_policy": self.policy.name,
                "target_fp": target["fingerprint"]}

    # ---- 每轮 -------------------------------------------------------------
    def _collect_signals(self) -> Dict[str, Dict[str, FamilySignal]]:
        """所有配置的信号**现算**，且**按族保留**（不读 history 存证，Q2）。"""
        out: Dict[str, Dict[str, FamilySignal]] = {}
        for cfg in CONFIG_SPACE:
            out[cfg.name] = {
                fam: family_signal(cfg, fam, self.families[fam])
                for fam in self.family_names
            }
        return out

    def meta_update(self) -> Dict[str, Any]:
        """**二阶核心**：用历史内生信号替换元规则，再用新元规则算 policy。

        固定选择器（不暴露给数据）：
        1. 3 个隔离族的 ``verified`` 必须全满（外部可验证断言）；
        2. **未见 meta 族**响应活跃度不劣于 locked 臂（Q4 未见分布门禁）；
        3. 合格者取 meta 族活跃度最大 → 总量最大 → 名字字典序。

        活跃度 = 主干状态非零拍数，是固定合成探针上可独立重算的**结构量**，
        不是自评分，也不宣称「能力变强」（契约 §6）。
        """
        if not self.rsi_like_enabled:
            raise RSILikeDisabled("守界态下不允许 meta_update；先 enable_rsi_like()")
        if not self._signal_log:
            return {"no_change": True, "reason": "无历史轮次",
                    "meta": self.meta_rule.name, "policy": self.policy.name}
        self._check_isolation()
        table = {m.name: _replay_meta(m, self._signal_log, self.family_names)
                 for m in META_SPACE}
        base = table[META_LOCKED.name]
        max_verified = len(self._signal_log) * sum(
            len(self.families[f]) for f in self.family_names) * 2
        eligible = []
        for m in META_SPACE:
            r = table[m.name]
            hard_ok = (r["total_verified"] >= max_verified
                       or r["total_verified"] >= base["total_verified"])
            unseen_ok = (r["meta_nontrivial"] >= base["meta_nontrivial"])
            if hard_ok and unseen_ok:
                eligible.append(m.name)
        winner = (min(eligible, key=lambda n: (-table[n]["meta_nontrivial"],
                                               -table[n]["total_nontrivial"], n))
                  if eligible else META_LOCKED.name)
        new_meta = next(m for m in META_SPACE if m.name == winner)
        old_meta, old_policy = self.meta_rule, self.policy

        # ★ 二阶传导：用**新元规则**在同一批历史信号上算下一轮 policy
        new_policy_name = _apply_selector(new_meta, self._signal_log,
                                          self._round_id)
        new_policy = next(c for c in CONFIG_SPACE if c.name == new_policy_name)
        cf_policy_name = _apply_selector(old_meta, self._signal_log,
                                         self._round_id)

        meta_changed = new_meta.name != old_meta.name
        policy_changed = new_policy.name != old_policy.name
        no_change = (not meta_changed) and (not policy_changed)
        rep: Dict[str, Any] = {
            "no_change": bool(no_change),
            "meta_before": old_meta.name, "meta_after": new_meta.name,
            "policy_before": old_policy.name, "policy_after": new_policy.name,
            "counterfactual_policy_under_old_meta": cf_policy_name,
            "second_order_transmitted": bool(meta_changed
                                             and new_policy_name != cf_policy_name),
            "meta_changed_but_policy_same": bool(meta_changed
                                                 and new_policy_name == cf_policy_name),
            "table": {n: {"picks": r["picks"], "coverage": r["coverage"],
                          "meta_nontrivial": r["meta_nontrivial"],
                          "total_verified": r["total_verified"],
                          "total_nontrivial": r["total_nontrivial"],
                          "per_family": r["per_family"]}
                      for n, r in table.items()},
            "eligible": eligible,
            "rule": "3 族可验证断言全满 ∧ 未见 meta 族不劣于 locked → meta 活跃度最大 → 名字决胜",
        }
        if not no_change:
            self.meta_rule = new_meta
            self.policy = new_policy
            diff = {"from_meta": old_meta.name, "to_meta": new_meta.name,
                    "from_policy": old_policy.name, "to_policy": new_policy.name,
                    "changed": sorted(k for k in ("meta", "policy")
                                      if (k == "meta" and meta_changed)
                                      or (k == "policy" and policy_changed)),
                    "added": [], "removed": []}
            self._audit.append({"event": "second_order_update",
                                "round_id": self._round_id, "diff": diff})
            rep["diff"] = diff
            self._snapshot("second_order_update")
        else:
            self._audit.append({"event": "no_change", "round_id": self._round_id,
                                "meta": new_meta.name})
        return rep

    def run_round(self) -> Dict[str, Any]:
        self._check_isolation()
        sig = self._collect_signals()
        self._round_id += 1
        self._signal_log.append(sig)
        meta_before, policy_before = self.meta_rule.name, self.policy.name
        out: Dict[str, Any] = {"round_id": self._round_id,
                               "meta": meta_before, "policy": policy_before,
                               "verified": {n: sum(s.verified for s in by.values())
                                            for n, by in sig.items()},
                               "auto_meta": False}
        if (self.rsi_like_enabled and self.meta_every > 0
                and self._round_id % self.meta_every == 0):
            out["auto_meta"] = True
            out["meta_update"] = self.meta_update()
        meta_after, policy_after = self.meta_rule.name, self.policy.name
        sig_dict = {n: {f: s.to_dict() for f, s in by.items()}
                    for n, by in sig.items()}
        payload = {"round_id": self._round_id, "meta_before": meta_before,
                   "meta_after": meta_after, "policy_before": policy_before,
                   "policy_after": policy_after, "signals": sig_dict}
        rec = RSIRound(round_id=self._round_id, meta_before=meta_before,
                       meta_after=meta_after, policy_before=policy_before,
                       policy_after=policy_after, signals=sig_dict,
                       checksum=_sha(payload))
        self.history.append(rec)
        self._audit.append({"event": "run_round", "round_id": self._round_id,
                            "checksum": rec.checksum})
        self._snapshot("run_round")
        return out

    def fuse(self, causal_violations: int) -> Dict[str, Any]:
        degraded = causal_violations > 0
        self._strikes = self._strikes + 1 if degraded else 0
        out = {"alarm": bool(degraded), "strikes": self._strikes, "fused": False}
        if self._strikes >= 2:
            self.rsi_like_enabled = False
            self.meta_rule = META_LOCKED
            self.policy = DEFAULT_CFG
            self._strikes = 0
            out.update({"fused": True, "action": "disable_rsi_like + 守界态"})
            self._audit.append({"event": "fuse", **out})
            self._snapshot("fuse")
        return out

    @property
    def audit_log(self) -> List[Dict[str, Any]]:
        return json.loads(json.dumps(self._audit))

    @property
    def snapshots(self) -> List[Dict[str, Any]]:
        return json.loads(json.dumps(self._snapshots))

    def stats(self) -> Dict[str, Any]:
        return {"enabled": self.rsi_like_enabled, "meta": self.meta_rule.name,
                "policy": self.policy.name, "n_rounds": self._round_id,
                "n_history": len(self.history),
                "n_snapshots": len(self._snapshots),
                "fingerprint": self.fingerprint()}


# ---------------------------------------------------------------------------
# 跨进程持久：只搬名字与观测，不搬规则 / 代码 / 权重（Q8）
# ---------------------------------------------------------------------------
_FORMAT = "simplcore.rsi_like.state"
_VERSION = 1
_ALLOWED = {"format", "version", "families", "meta_every", "enabled",
            "meta_name", "policy_name", "round_id", "strikes", "history",
            "signals", "fingerprint", "checksum"}


def _canonical(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: d[k] for k in sorted(_ALLOWED - {"checksum"}) if k in d}


def export_rsi_state(imp: RSILikeImprover) -> Dict[str, Any]:
    d = {
        "format": _FORMAT, "version": _VERSION,
        "families": {k: [list(s) for s in v] for k, v in imp.families.items()},
        "meta_every": imp.meta_every,
        "enabled": bool(imp.rsi_like_enabled),
        "meta_name": imp.meta_rule.name,       # 只存名字
        "policy_name": imp.policy.name,         # 只存名字
        "round_id": imp._round_id, "strikes": imp._strikes,
        "history": [asdict(r) for r in imp.history],
        "signals": [{n: {f: s.to_dict() for f, s in by.items()}
                     for n, by in m.items()} for m in imp._signal_log],
        "fingerprint": imp.fingerprint(),
    }
    d["checksum"] = _sha(_canonical(d))
    return d


def restore_rsi_state(d: Dict[str, Any], *, reason: str,
                      operator: str) -> RSILikeImprover:
    if not isinstance(d, dict):
        raise StateTamper("状态必须是 dict")
    extra = set(d) - _ALLOWED
    if extra:
        raise StateTamper(f"状态含不允许的字段（可能是伪造规则/代码）：{sorted(extra)}")
    if d.get("format") != _FORMAT or d.get("version") != _VERSION:
        raise StateTamper("format/version 不匹配")
    if not reason or not operator:
        raise StateTamper("恢复必须提供 reason 与 operator（禁止匿名）")
    if d.get("checksum") != _sha(_canonical(d)):
        raise StateTamper("canonical 校验和不匹配：状态被篡改")
    if d["meta_name"] not in {m.name for m in META_SPACE}:
        raise StateTamper(f"未知元规则名 {d['meta_name']!r}：禁止运行时生成新规则")
    if d["policy_name"] not in {c.name for c in CONFIG_SPACE}:
        raise StateTamper(f"未知配置名 {d['policy_name']!r}：冻结空间不可绕过")

    imp = RSILikeImprover(
        families={k: [tuple(s) for s in v] for k, v in d["families"].items()},
        meta_every=int(d["meta_every"]))
    if d["enabled"]:
        imp.enable_rsi_like(reason=reason, operator=operator)
    imp.meta_rule = next(m for m in META_SPACE if m.name == d["meta_name"])
    imp.policy = next(c for c in CONFIG_SPACE if c.name == d["policy_name"])
    imp._round_id = int(d["round_id"])
    imp._strikes = int(d["strikes"])
    imp._signal_log = [
        {n: {f: FamilySignal(**s) for f, s in by.items()}
         for n, by in m.items()} for m in d["signals"]
    ]
    hist = []
    for h in d["history"]:
        payload = {"round_id": h["round_id"], "meta_before": h["meta_before"],
                   "meta_after": h["meta_after"],
                   "policy_before": h["policy_before"],
                   "policy_after": h["policy_after"], "signals": h["signals"]}
        if h["checksum"] != _sha(payload):
            raise StateTamper(f"RSIRound {h['round_id']} 校验和被篡改")
        hist.append(RSIRound(**h))
    imp.history = hist
    if imp.fingerprint() != d["fingerprint"]:
        raise StateTamper("恢复后 fingerprint 与导出时不一致（跨进程持久失败）")
    imp._audit.append({"event": "restore_rsi_state", "reason": reason,
                       "operator": operator, "fingerprint": imp.fingerprint()})
    return imp
