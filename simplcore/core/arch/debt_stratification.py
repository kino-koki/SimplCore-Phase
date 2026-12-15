"""debt decidability stratification & evidence-status synchrony.

earlier results made 15 debts machine-readable but never asked:
  * what environment is REQUIRED to decide each debt (lambda),
  * is the machine-readable closure condition complete,
  * is the historical ``cleared`` status in sync with evidence already
    on disk?

This module is a PURE READ-ONLY derivation over the existing ledger:

  * freeze gate — 8 CHECK.json sha256 vs current HEAD blob (earlier results discipline);
  * lambda       — total, disjoint D -> {L0_LOCAL, L1_HOST};
  * witness      — real field-level read-back, NOT Path.exists() placebo;
  * closure      — non-empty, format-gated closure condition for every debt;
  * synchrony    — E(d) vs S(d); conservative append-only bits can lock
                   already-landed evidence as "uncleared".

★ Honesty: registering earlier results does NOT touch a single historical cleared bit.
  This is a NEW layer; zero torch, zero numpy, zero arch import,
  zero file writes, zero existing source change.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parents[2]
DOCS = ROOT / "docs"

ROUNDS = (70, 71, 72, 73, 74, 75, 76, 77)
CHECK_NAMES = tuple(f"R{r}_CHECK.json" for r in ROUNDS)

# ---------------------------------------------------------------------------
# lambda: total, disjoint classification of the 15 debts in earlier results's ledger.
# L0_LOCAL — decidable in this sandbox with stdlib only (read-only probes)
# L1_HOST  — needs torch + weights + GPU / a target machine
# ---------------------------------------------------------------------------
STRATA = {
    "L0_LOCAL": (
        "G1", "G8", "G11", "G12", "G13", "G14",
        "G16", "G17", "G18", "G20",
    ),
    "L1_HOST": (
        "G3", "G19", "L2", "L3-b", "R75-cascade",
    ),
}

# Definitional / contractual barriers: NOT debts, must never enter D.
DEFINITIONAL_BARRIERS = (
    "theorem_R", "P3", "P4", "P5", "P6",
    "strict_RSI", "sigma_fully_surpasses_attention",
)

# Machine-readable closure condition for every debt.
# Format gate: must start with "REQUIRES: " or "CLOSED_BY: " and be
# non-trivial (>= 12 chars of body).  L1_HOST must name a host condition.
CLOSURE = {
    "G1":  "REQUIRES: 目标机上的自评估写优先策略真跑与配对 CI；本沙盒零 torch",
    "G3":  "REQUIRES: 1B oracle 权重 + torch/GPU 目标机 + 逐位对照复跑",
    "G8":  "REQUIRES: 归档重跑口径的事实显式登记，不改历史判据、不放宽断言",
    "G11": "REQUIRES: 设备侧 chunked scan 的变系数实现与目标机二进制验证",
    "G12": "REQUIRES: 可写读出地址在 C 契约内的实现与像门复验",
    "G13": "REQUIRES: 干净 HEAD 全链复跑的 11 条级联 FAIL 消除或显式自洽登记",
    "G14": "REQUIRES: 训练侧 lambda/alpha 投影与真实训练框架、目标机",
    "G16": "CLOSED_BY: R70 G18 36 行网格已判非线性读出紧界（证据已落盘）",
    "G17": "CLOSED_BY: R74 189 行网格已判 D_res<=m*b 上界紧性（证据已落盘）",
    "G18": "CLOSED_BY: R70 G18 已判 trainable/hardware-friendly 读出（证据已落盘）",
    "G19": "REQUIRES: 真实 LM 任务上的紧性实测 + ppl/配对 CI + 目标机权重",
    "G20": "CLOSED_BY: R78 命名规范层 kappa 已交付；历史冲突仍如实登记",
    "L2":  "REQUIRES: 1B LM + 标准 benchmark + ppl + 配对 CI + torch/GPU 目标机",
    "L3-b": "REQUIRES: 设备二进制落盘与目标机端到端验证",
    "R75-cascade": "REQUIRES: 有 torch 的目标机重跑 V22-V26 级联",
}
HOST_TOKENS = ("torch", "GPU", "目标机", "权重", "设备二进制")

# Real field-level witness read-back.  Each entry is
# (file, [(dotted-key-path, expected), ...]).
WITNESS = {
    "G13": ("docs/R66_G13_CHAIN_REPRO.json", [
        ("format", "R66_G13_CHAIN_REPRO"),
        ("n_fail", 11),
    ]),
    "G16": ("docs/R70_CHECK.json", [
        ("relations.g18_row_count", 36),
        ("relations.g18_verdict", "G18_BOTH_FALSIFIED_TRIVIAL_PASS_CAUGHT"),
    ]),
    "G17": ("docs/R74_CHECK.json", [
        ("relations.t12a_bound_is_tight", True),
        ("relations.t12b_gap_factor_at_k_eq_cap_bit", 8.0),
    ]),
    "G18": ("docs/R70_CHECK.json", [
        ("relations.nonlinear_readout_trainable", False),
    ]),
    "G20": ("docs/R78_CHECK.json", [
        ("relations.g20_namespace_layer_delivered", True),
        ("relations.g20_historical_conflict_erased", False),
    ]),
}


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _head_blob(rel: str) -> bytes | None:
    r = subprocess.run(
        ["git", "-c", "safe.directory=*", "show", f"HEAD:{rel}"],
        capture_output=True, timeout=120)
    return r.stdout if r.returncode == 0 else None


def _json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _get(obj, dotted: str):
    cur = obj
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return ("__MISSING__",)
        cur = cur[part]
    return cur


# ---------------------------------------------------------------------------

def _freeze_gate() -> dict:
    rows = []
    for rel in CHECK_NAMES:
        local = (DOCS / rel).read_bytes()
        head = _head_blob("docs/" + rel)
        rows.append({
            "file": rel,
            "local_sha256": _sha(local),
            "head_sha256": _sha(head) if head is not None else None,
            "match": bool(head is not None and _sha(local) == _sha(head)),
        })
    return {
        "rows": rows, "n_frozen_files": len(rows),
        "n_hash_mismatches": sum(1 for x in rows if not x["match"]),
        "baseline_source": "git show HEAD:docs/<file> (current HEAD blob)",
    }


def _ledger() -> dict:
    d = _json("docs/R78_CHECK.json")["r78"]["probe"]["debt_ledger"]
    return {
        "entries": d["entries"],
        "ids": [x["id"] for x in d["entries"]],
        "n_debts": d["n_debts"],
        "n_cleared": d["n_cleared"],
    }


def _lambda_check(led: dict) -> dict:
    ids, assign = led["ids"], {}
    for layer, members in STRATA.items():
        for d in members:
            assign.setdefault(d, []).append(layer)
    unclassified = [d for d in ids if d not in assign]
    multilayer = [d for d, v in assign.items() if len(v) != 1]
    extra = [d for d in assign if d not in ids]
    counts = {k: len(v) for k, v in STRATA.items()}
    in_ledger = list(set(DEFINITIONAL_BARRIERS) & set(ids))
    return {
        "assignment": {d: v[0] for d, v in assign.items() if len(v) == 1},
        "n_debts": len(ids),
        "n_l0": counts["L0_LOCAL"], "n_l1": counts["L1_HOST"],
        "n_unclassified": len(unclassified),
        "n_multilayer": len(multilayer),
        "n_assigned_not_in_ledger": len(extra),
        "n_barriers_in_ledger": len(in_ledger),
        "barriers_in_ledger": in_ledger,
        "barriers": list(DEFINITIONAL_BARRIERS),
        "lambda_total": not unclassified,
        "lambda_disjoint": not multilayer,
        "lambda_exact": not extra,
    }


def _witness_check(led: dict) -> dict:
    status = {x["id"]: x["cleared"] for x in led["entries"]}
    rows = []
    for did, (rel, checks) in WITNESS.items():
        try:
            obj = _json(rel)
            results = [
                {"key": k, "expected": e, "got": _get(obj, k)}
                for k, e in checks
            ]
            present = all(x["got"] == x["expected"] for x in results)
        except Exception as ex:
            results, present = [{"error": str(ex)[:80]}], False
        s = status.get(did)
        rows.append({
            "id": did, "file": rel,
            "n_fields": len(checks),
            "field_results": results,
            "evidence_present": bool(present),
            "ledger_cleared": s,
            "syn": bool(present == s),
        })
    ev = [x for x in rows if x["evidence_present"]]
    uns = [x for x in ev if not x["syn"]]
    return {
        "rows": rows,
        "n_witness_checks": len(rows),
        "n_fields_read": sum(x["n_fields"] for x in rows),
        "n_evidence_present": len(ev),
        "n_unsynced": len(uns),
        "unsynced_ids": [x["id"] for x in uns],
        "n_cleared_in_history": sum(
            1 for x in led["entries"] if x["cleared"]),
        "all_syn": len(uns) == 0,
    }


def _closure_check(led: dict, lam: dict) -> dict:
    rows = []
    for did in led["ids"]:
        cond = CLOSURE.get(did, "")
        body = cond.split(": ", 1)[1] if ": " in cond else ""
        fmt = cond.startswith(("REQUIRES: ", "CLOSED_BY: ")) and len(body) >= 12
        layer = lam["assignment"].get(did)
        needs_host = any(t in cond for t in HOST_TOKENS)
        rows.append({
            "id": did, "layer": layer, "condition": cond,
            "format_ok": bool(fmt),
            "has_host_condition": bool(needs_host),
            "l1_host_ok": bool(layer != "L1_HOST" or needs_host),
        })
    return {
        "rows": rows,
        "n_missing_closure": sum(1 for x in rows if not x["condition"]),
        "n_format_violations": sum(1 for x in rows if not x["format_ok"]),
        "n_l1_without_host_condition": sum(
            1 for x in rows if not x["l1_host_ok"]),
    }


def _conservation() -> dict:
    r77 = _json("docs/R77_CHECK.json")["relations"]
    r78 = _json("docs/R78_CHECK.json")["relations"]
    b = _json("docs/BACKEND_VALIDATION.json")["summary"]
    return {
        "t14_verdict": r77["t14_verdict"],
        "t15_verdict": r78["t15_verdict"],
        "t15d_t14_verdict": r78["t15d_t14_verdict"],
        "t13_gap_factor": r77["t13_gap_factor"],
        "t15d_t13_gap_factor": r78["t15d_t13_gap_factor"],
        "l2_real_quality_blocked": r78["l2_real_quality_blocked"],
        "main_chain_passed": b["passed"],
        "main_chain_total": b["total"],
        "strict_rsi": r78["strict_rsi"],
    }


def run_probe() -> dict:
    led = _ledger()
    fz, lam = _freeze_gate(), _lambda_check(led)
    wit, clo, con = _witness_check(led), _closure_check(led, lam), _conservation()
    return {
        "format": "R79_STRATIFICATION_PROBE", "version": 1,
        "ledger": led,
        "freeze": fz,
        "lambda": lam,
        "witness": wit,
        "closure": clo,
        "conservation": con,
        "gates": {
            "n_frozen_files": fz["n_frozen_files"],
            "n_hash_mismatches": fz["n_hash_mismatches"],
            "true_freeze_gate": bool(fz["n_frozen_files"] == 8
                                     and fz["n_hash_mismatches"] == 0),
            "true_witness_gate": bool(wit["n_witness_checks"] >= 4
                                      and wit["n_fields_read"] >= 8),
            "strata_nonempty_gate": bool(lam["n_l0"] >= 5
                                         and lam["n_l1"] >= 3
                                         and lam["n_debts"] == 15),
            "no_overturn_gate": bool(wit["n_cleared_in_history"] == 0
                                     and con["t14_verdict"]
                                     == "T14_NEEDS_REVIEW"),
        },
        "scope": ("账本元数据的纯只读分层 + 证据真回读；零真实 LM / "
                  "零标准 benchmark / 零 ppl / 零配对 CI / 零设备二进制 / "
                  "零 torch / 零注意力文件触碰 / 零既有源码改动"),
    }
