# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""独立验证器（纯函数、无状态、零 IO、零改进器依赖）。

本模块是 既有实验 的**验证者**，与被验证的 ``rsi_like_improver.py`` 物理隔离：

* 不 import 任何改进器 / 自研主干模块，内置**自己第四套**状态实现与
  自己冻结的配置 / 元规则常量；
* 从原始探针序列**重新计算**每个 ``FamilySignal`` 数值，与改进器给的
  信号表逐字段比对 —— 伪造信号（哪怕重算 checksum）也会被抓到；
* 独立重放 5 个元规则语义、独立算 winner、独立复现二阶链与未见族门禁；
* 只接收**可观测产物**（族序列 / 信号表 / RoundRecord / 前后状态名 /
  canonical checksum），**不接收** ``meta_update()`` 的自报 verdict。

``verify_update(witness)`` 是纯函数：给定同一 witness 永远给同一 verdict，
不读文件、不起进程、不写状态。真正起子进程的是
``scripts/verifier_entry.py`` 的 ``run_verifier()``。

**这不是 RSI，也不是严格 RSI 的证据**：验证器只提高可验证性，
不改进「改进者」，不产生递归加速，不引入开放世界反馈。
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Sequence, Tuple

__all__ = ["P", "CONFIGS", "SELECTORS", "WITNESS_FORMAT", "WITNESS_VERSION",
           "sha", "build_witness", "verify_update", "independent_signals",
           "independent_replay", "Verdict"]

P = (1 << 61) - 1

# 验证器自带的冻结常量（第四套，独立定义，不从改进器导入）
CONFIGS: Dict[str, Tuple[int, Tuple[int, ...], int, int]] = {
    "K0_default": (3, (1, 0, 0, 0), 1, 0),
    "K1_damped":  (2, (1, 1, 0, 0), 1, 0),
    "K2_osc":     (5, (1, 0, 1, 0), 1, 0),
    "K3_wide":    (3, (1, 1, 1, 1), 1, 0),
}
SELECTORS: Dict[str, str] = {
    "M0_locked": "locked",
    "M1_replay_max": "replay_max",
    "M2_nontrivial_max": "nontrivial_max",
    "M3_recency": "recency",
    "M4_rotate": "rotate",
}
FAMILY_REQUIRED = ("train", "held", "meta")
WITNESS_FORMAT = "simplcore.independent_verifier.witness"
WITNESS_VERSION = 2

_WITNESS_KEYS = {
    "format", "version", "families", "signals", "history",
    "meta_before", "meta_after", "policy_before", "policy_after",
    "round_id", "checksum",
}
_FORBIDDEN_TOKENS = ("confidence", "self_score", "reward", "weight",
                     "selector", "coeffs", "readout_w", "table", "eligible",
                     "second_order_transmitted", "verdict", "score")
Verdict = Dict[str, Any]


def sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def _canonical(w: Dict[str, Any]) -> Dict[str, Any]:
    return {k: w[k] for k in sorted(_WITNESS_KEYS - {"checksum"}) if k in w}


# ---------------------------------------------------------------------------
# 第四套状态实现：显式 ring buffer（与前面三套循环结构互不相同）
# ---------------------------------------------------------------------------
def _ring(x: Sequence[int], cfg) -> Tuple[List[int], List[int]]:
    rho, coeffs, w, b = cfg
    S, win = 0, [0] * len(coeffs)
    states: List[int] = []
    ys: List[int] = []
    for xt in x:
        win = [int(xt) % P] + win[:-1]          # win[k] == x[t-k]
        acc = rho * S
        for k, ck in enumerate(coeffs):
            acc += ck * win[k]
        S = acc % P
        states.append(S)
        ys.append((w * S + b) % P)
    return states, ys


def _pow_expand(x: Sequence[int], cfg) -> List[int]:
    """验证器内部第二实现：展开 rho 幂，与 _ring 交叉逐位。"""
    rho, coeffs, w, b = cfg
    n = len(x)
    pw = [1] * (n + 1)
    for i in range(1, n + 1):
        pw[i] = (pw[i - 1] * rho) % P
    out: List[int] = []
    for t in range(n):
        total = 0
        for j in range(t + 1):
            inner = 0
            for k, ck in enumerate(coeffs):
                if 0 <= j - k < n:
                    inner += ck * (int(x[j - k]) % P)
            total += pw[t - j] * (inner % P)
        S = total % P
        out.append((w * S + b) % P)
    return out


def independent_signals(families: Dict[str, Sequence[Sequence[int]]]
                        ) -> Dict[str, Dict[str, Dict[str, int]]]:
    """从原始族序列**独立重算** (cfg, fam) 的四个数值 + checksum。

    返回 ``{cfg: {fam: {"n_sequences","replay_ok","causal_ok",
    "nontrivial","checksum"}}}``。
    """
    out: Dict[str, Dict[str, Dict[str, int]]] = {}
    for cfg_name, cfg in CONFIGS.items():
        by_fam: Dict[str, Dict[str, int]] = {}
        for fam, seqs in families.items():
            rep = cau = nt = 0
            for raw in seqs:
                x = [int(v) % P for v in raw]
                states, ys = _ring(x, cfg)
                if ys == _pow_expand(x, cfg):
                    rep += 1
                if len(x) >= 4:
                    cut = len(x) // 2
                    fut = list(x)
                    for i in range(cut + 1, len(fut)):
                        fut[i] = (fut[i] + 7) % P
                    if _ring(fut, cfg)[1][:cut + 1] == ys[:cut + 1]:
                        cau += 1
                else:
                    cau += 1
                nt += sum(1 for s in states if s != 0)
            payload = {"family": fam, "cfg_name": cfg_name,
                       "n_sequences": len(seqs), "replay_ok": rep,
                       "causal_ok": cau, "nontrivial": nt}
            by_fam[fam] = {**payload, "checksum": sha(payload)}
        out[cfg_name] = by_fam
    return out


# ---------------------------------------------------------------------------
# 独立重放元规则语义（第五套判定实现，纯 dict，不调用改进器）
# ---------------------------------------------------------------------------
def _agg(log: List[Dict[str, Dict[str, Dict[str, Any]]]]) -> Dict[str, Dict[str, int]]:
    agg: Dict[str, Dict[str, int]] = {}
    for sm in log:
        for cfg, by in sm.items():
            a = agg.setdefault(cfg, {"verified": 0, "nontrivial": 0,
                                     "replay": 0, "causal": 0})
            for s in by.values():
                a["verified"] += int(s["replay_ok"]) + int(s["causal_ok"])
                a["nontrivial"] += int(s["nontrivial"])
                a["replay"] += int(s["replay_ok"])
                a["causal"] += int(s["causal_ok"])
    return agg


def _apply(meta_name: str, log, rid: int) -> str:
    sel = SELECTORS[meta_name]
    if sel == "locked":
        return "K0_default"
    if sel == "rotate":
        return list(CONFIGS)[rid % len(CONFIGS)]
    agg = _agg(log if sel != "recency" else log[-1:])
    if sel == "replay_max":
        return min(agg, key=lambda n: (-agg[n]["replay"], -agg[n]["causal"],
                                      agg[n]["nontrivial"], n))
    return min(agg, key=lambda n: (-agg[n]["nontrivial"], -agg[n]["verified"], n))


def independent_replay(log, fams: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for meta_name in SELECTORS:
        picks = [_apply(meta_name, log[:t + 1], t) for t in range(len(log))]
        per: Dict[str, Dict[str, int]] = {}
        for f in fams:
            v = n = 0
            for t, pn in enumerate(picks):
                s = log[t].get(pn, {}).get(f)
                if s is not None:
                    v += int(s["replay_ok"]) + int(s["causal_ok"])
                    n += int(s["nontrivial"])
            per[f] = {"verified": v, "nontrivial": n}
        out[meta_name] = {
            "picks": picks, "per_family": per,
            "meta_nontrivial": per.get("meta", {}).get("nontrivial", 0),
            "total_verified": sum(x["verified"] for x in per.values()),
            "total_nontrivial": sum(x["nontrivial"] for x in per.values()),
        }
    return out


def _winner(replay: Dict[str, Dict[str, Any]]) -> str:
    base = replay["M0_locked"]
    eligible = [
        n for n, r in replay.items()
        if (r["total_verified"] >= base["total_verified"]
            and r["meta_nontrivial"] >= base["meta_nontrivial"])
    ]
    return (min(eligible, key=lambda n: (-replay[n]["meta_nontrivial"],
                                         -replay[n]["total_nontrivial"], n))
            if eligible else "M0_locked")


# ---------------------------------------------------------------------------
# witness 构造（只取导出状态的公开字段，不含任何自报结论）
# ---------------------------------------------------------------------------
def build_witness(state_before: Dict[str, Any],
                  state_after: Dict[str, Any]) -> Dict[str, Any]:
    w: Dict[str, Any] = {
        "format": WITNESS_FORMAT, "version": WITNESS_VERSION,
        "families": state_after["families"],
        "signals": state_after["signals"],
        "history": state_after["history"],
        "meta_before": state_before["meta_name"],
        "meta_after": state_after["meta_name"],
        "policy_before": state_before["policy_name"],
        "policy_after": state_after["policy_name"],
        "round_id": int(state_after["round_id"]),
    }
    w["checksum"] = sha(_canonical(w))
    return w


# ---------------------------------------------------------------------------
# 纯函数判定
# ---------------------------------------------------------------------------
def verify_update(witness: Dict[str, Any]) -> Verdict:
    """``ACCEPT`` / ``REJECT`` + 可核对理由。无 IO、无状态、无随机。"""
    reasons: List[str] = []
    checks: Dict[str, bool] = {}

    def chk(name: str, ok: bool, why: str) -> None:
        checks[name] = bool(ok)
        if not ok:
            reasons.append(f"{name}: {why}")

    # V2 结构与白名单
    chk("format", witness.get("format") == WITNESS_FORMAT
        and witness.get("version") == WITNESS_VERSION, "format/version 不匹配")
    extra = set(witness) - _WITNESS_KEYS
    chk("field_whitelist", not extra, f"多出自报/规则字段 {sorted(extra)}")
    flat = json.dumps(witness, ensure_ascii=False, sort_keys=True).lower()
    hits = [t for t in _FORBIDDEN_TOKENS if t in flat]
    chk("no_selfscore", not hits, f"含自评分/自报结论字段 {hits}")
    chk("checksum", witness.get("checksum") == sha(_canonical(witness)),
        "canonical 校验和不匹配（witness 被篡改）")

    fams = witness.get("families")
    if not isinstance(fams, dict):
        chk("families_type", False, "families 必须是 dict")
        fams = {}
    fam_names = tuple(sorted(fams))
    chk("required_families", set(FAMILY_REQUIRED) <= set(fam_names),
        f"缺隔离族，实际 {fam_names}")
    seen = set()
    seq_ok = True
    for f, seqs in fams.items():
        if not seqs or any(not s for s in seqs):
            seq_ok = False
        key = tuple(tuple(s) for s in seqs)
        if key in seen:
            seq_ok = False
        seen.add(key)
    chk("family_isolation", seq_ok and len(seen) == len(fams),
        "族序列同源或含空序列")

    # V2 名字合法性
    chk("meta_names", witness.get("meta_before") in SELECTORS
        and witness.get("meta_after") in SELECTORS,
        f"未知元规则名 {witness.get('meta_before')}/{witness.get('meta_after')}")
    chk("policy_names", witness.get("policy_before") in CONFIGS
        and witness.get("policy_after") in CONFIGS,
        f"未知配置名 {witness.get('policy_before')}/{witness.get('policy_after')}")

    # history 逐条 checksum 重算
    hist = witness.get("history")
    hist_ok = isinstance(hist, list)
    if hist_ok:
        for h in hist:
            payload = {"round_id": h.get("round_id"),
                       "meta_before": h.get("meta_before"),
                       "meta_after": h.get("meta_after"),
                       "policy_before": h.get("policy_before"),
                       "policy_after": h.get("policy_after"),
                       "signals": h.get("signals")}
            if h.get("checksum") != sha(payload):
                hist_ok = False
    chk("history_checksums", hist_ok, "RSIRound 校验和被篡改")

    # V3 从原始族序列独立重算全部信号，逐字段比对
    sig = witness.get("signals")
    replay_ok = isinstance(sig, list) and len(sig) >= 1
    if replay_ok:
        ref = independent_signals(fams)
        for t, sm in enumerate(sig):
            if not isinstance(sm, dict) or set(sm) != set(CONFIGS):
                replay_ok = False; break
            for cfg, by in sm.items():
                if set(by) != set(fams):
                    replay_ok = False; break
                for f, s in by.items():
                    r = ref[cfg][f]
                    for k in ("n_sequences", "replay_ok", "causal_ok",
                              "nontrivial", "checksum"):
                        if s.get(k) != r[k]:
                            replay_ok = False; break
    chk("independent_signal_recompute", replay_ok,
        "信号表与从原始族序列独立重算的结果不一致（伪造信号）")

    # 健康性门槛（恒真，不提供区分力；如实登记）
    health = True
    if isinstance(sig, list):
        for sm in sig:
            for by in sm.values():
                for s in by.values():
                    if int(s.get("replay_ok", 0)) + int(s.get("causal_ok", 0)) \
                            != 2 * int(s.get("n_sequences", 0)):
                        health = False
    chk("algebra_health_gate", health,
        "三实现逐位 / 严格因果断言未满（代数健康性失败）")
    checks["_health_gate_informative"] = False   # 恒真门槛，显式标注

    # V4 独立重放 winner 与二阶链
    if isinstance(sig, list) and len(sig) >= 1:
        rep = independent_replay(sig, fam_names)
        win = _winner(rep)
        rid = int(witness.get("round_id", len(sig)))
        meta_before, meta_after = witness.get("meta_before"), witness.get("meta_after")
        p_after = witness.get("policy_after")
        chk("winner_recomputed", meta_after == win,
            f"独立重算 winner={win}，witness meta_after={meta_after}")
        own = _apply(meta_after, sig, rid) if meta_after in SELECTORS else None
        chk("policy_recomputed", p_after == own,
            f"独立重算 policy={own}，witness policy_after={p_after}")
        if meta_before != meta_after:
            cf = _apply(meta_before, sig, rid) if meta_before in SELECTORS else None
            chk("second_order_chain", own != cf and p_after != cf,
                f"二阶链断裂：新元规则下 {own} 与旧元规则反事实 {cf} 相同")
    else:
        rep, win = {}, None

    # V5 未见族门禁非恒真，且非守界态 policy 必须服从 meta 偏好
    if isinstance(sig, list) and len(sig) >= 1 and fams:
        ref = independent_signals(fams)
        pref: Dict[str, str] = {}
        # 注意 ref 的键是配置名、内层键才是族名；首版写成 `f in ref`
        # 恒为 False（ref 里没有 "train"/"meta" 这两个键），导致门禁
        # 判据空转并把正例误拒。改成查 fam_names。
        for f in ("train", "meta"):
            if f in fam_names:
                pref[f] = max(ref, key=lambda c: ref[c][f]["nontrivial"])
        chk("unseen_gate_informative",
            pref.get("train") != pref.get("meta"),
            f"train/meta 偏好相同，门禁恒真：{pref}")
        if witness.get("meta_after") != "M0_locked":
            chk("unseen_gate_honored",
                witness.get("policy_after") == pref.get("meta"),
                f"未见 meta 族偏好 {pref.get('meta')}，实际 policy "
                f"{witness.get('policy_after')}")

    accepted = all(v for k, v in checks.items() if not k.startswith("_"))
    out: Verdict = {
        "verdict": "ACCEPT" if accepted else "REJECT",
        "reasons": reasons,
        "checks": checks,
        "independent": {
            "winner": win if isinstance(sig, list) and sig else None,
            "meta_rules_replayed": len(SELECTORS),
            "configs_recomputed": len(CONFIGS),
            "signal_cells_recomputed": len(sig) * len(CONFIGS) * len(fams)
                                       if isinstance(sig, list) else 0,
            "health_gate_informative": False,
        },
        "fingerprint": sha({"witness": witness.get("checksum"),
                            "checks": checks, "reasons": reasons}),
    }
    return out
