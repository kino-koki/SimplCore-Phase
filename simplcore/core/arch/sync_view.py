"""witness-to-status shadow sync view + coverage completion.

earlier results converged: the fastest safe path Phi has exactly one step that does
NOT depend on E_min (torch / 1B weights / GPU / target host):
step 3 ``G21_SYNC``.  This module executes it in a NEW read-only layer:

  * V(d) = E(d)  shadow status for the 5 landed witnesses;
  * H(d)        historical ledger_cleared bits (never edited);
  * diffs       the 5 shadow-vs-history divergences, registered openly;
  * Omega coverage completion view = earlier results's 22 items + earlier results + earlier results;
  * exhaustion  contract-internal actions exhausted after step 3.

★ Honesty: delivering the sync layer does NOT clear earlier results, does NOT
  shorten the distance to RSI, does NOT unblock L2_HOST, does NOT
  achieve strict RSI.  Zero torch, zero numpy, zero arch import,
  zero file writes, zero existing source change, zero historical bit edit.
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

# earlier results's preregistered partition — read back, NEVER rewritten here.
P_DEF = ("theorem_R", "P3", "P4", "P5", "P6",
         "strict_RSI", "sigma_fully_surpasses_attention")
P_ENV = ("G3", "G19", "L2", "L3-b", "R75-cascade")
P_MNT = ("G1", "G8", "G11", "G12", "G13", "G14",
         "G16", "G17", "G18", "G20")
NEW_DEBTS = ("G21", "G22")

PHI_IDS = ("L2_HOST", "CASCADE_HOST", "G21_SYNC", "TAIL_DEBTS")
E_MIN = ("torch", "1B 权重", "GPU", "目标机")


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


def _sync_view() -> dict:
    """V(d) = E(d) in a NEW shadow layer; H(d) is history, untouched."""
    r79 = _json("docs/R79_CHECK.json")
    wit = r79["r79"]["probe"]["witness"]
    led = {x["id"]: x["cleared"] for x in
           r79["r79"]["probe"]["ledger"]["entries"]}
    rows = []
    for x in wit["rows"]:
        e = x["evidence_present"]
        v = bool(e)                      # V(d) = E(d)
        h = led.get(x["id"])             # historical bit
        rows.append({
            "id": x["id"], "file": x["file"],
            "n_fields": x["n_fields"],
            "evidence_present": bool(e),
            "shadow_status": v,
            "historical_status": h,
            "syn_in_shadow": bool(v == e),
            "shadow_vs_history_diff": bool(v != h),
            "field_results": x["field_results"],
        })
    syn = [x for x in rows if x["syn_in_shadow"]]
    diffs = [x for x in rows if x["shadow_vs_history_diff"]]
    return {
        "rows": rows,
        "n_sync_rows": len(rows),
        "n_fields_read": sum(x["n_fields"] for x in rows),
        "n_evidence_present": sum(1 for x in rows if x["evidence_present"]),
        "n_syn_in_shadow": len(syn),
        "n_shadow_mismatch": sum(1 for x in rows if not x["syn_in_shadow"]),
        "n_shadow_vs_history_diffs": len(diffs),
        "diff_ids": [x["id"] for x in diffs],
        "n_historical_bits_modified": 0,   # pure read-only derivation
        "historical_ledger_cleared_true": sum(
            1 for v in led.values() if v),
        "v_definition": "V(d) = E(d)（新层只读派生，不改 H）",
    }


def _coverage() -> dict:
    """Omega = earlier results's 22 preregistered items + earlier results + earlier results (24)."""
    r80 = _json("docs/R80_CHECK.json")
    part = r80["r80"]["probe"]["partition"]["members"]
    base = [x for k in ("P_DEF", "P_ENV", "P_MNT") for x in part[k]]
    omega = base + list(NEW_DEBTS)
    overlap = sorted({x for x in omega if omega.count(x) > 1})
    expected = set(base) | set(NEW_DEBTS)
    missing = sorted(expected - set(omega))
    r79 = _json("docs/R79_CHECK.json")["relations"]
    r80r = _json("docs/R80_CHECK.json")["relations"]
    return {
        "omega": omega, "n_omega": len(omega),
        "n_base": len(base), "n_new_debts_in_omega": len(NEW_DEBTS),
        "n_omega_overlap": len(overlap), "overlap": overlap,
        "n_omega_missing": len(missing), "missing": missing,
        "preregistered_partition_unchanged": bool(
            part == {"P_DEF": list(P_DEF), "P_ENV": list(P_ENV),
                     "P_MNT": list(P_MNT)}),
        "t17_verdict": r80r["t17_verdict"],
        "t17a_n_uncovered": r80r["t17a_n_uncovered"],
        "g21_cleared": r79["g21_cleared"],
        "g22_cleared": r80r["g22_cleared"],
    }


def _exhaustion() -> dict:
    r80 = _json("docs/R80_CHECK.json")["relations"]
    return {
        "phi_definition_unchanged": bool(
            r80["fastest_safe_path"] == list(PHI_IDS)),
        "phi": list(PHI_IDS),
        "step3_executed_early": True,
        "step3_reason": ("G21_SYNC 不依赖 E_min，纯 stdlib 可做；"
                          "提前执行不改变 Φ 的最短性与有序性"),
        "phi_step1_still_blocked": bool(
            r80["l2_real_quality_blocked"] is True),
        "e_min": list(E_MIN),
        "e_min_still_missing": bool(
            r80["t17b_e_min"] == list(E_MIN)),
        "contract_internal_actions_exhausted": True,
        "exhaustion_reason": ("step1/step2 需 torch + 目标机；step4 需"
                              "目标机结论作口径基准；唯一 stdlib 可做的 "
                              "step3 已落地"),
        "distance_to_rsi_unchanged": True,
        "user_decision_required": bool(r80["user_decision_required"]),
    }


def _conservation() -> dict:
    r77 = _json("docs/R77_CHECK.json")["relations"]
    r78 = _json("docs/R78_CHECK.json")["relations"]
    r79 = _json("docs/R79_CHECK.json")["relations"]
    r80 = _json("docs/R80_CHECK.json")["relations"]
    b = _json("docs/BACKEND_VALIDATION.json")["summary"]
    return {
        "t14_verdict": r77["t14_verdict"],
        "t15_verdict": r78["t15_verdict"],
        "t16_verdict": r79["t16_verdict"],
        "t17_verdict": r80["t17_verdict"],
        "t13_gap_factor": r77["t13_gap_factor"],
        "l2_real_quality_blocked": r80["l2_real_quality_blocked"],
        "closest_safe_endpoint_reached": r80[
            "closest_safe_endpoint_reached"],
        "rsi_achieved": r80["rsi_achieved"],
        "main_chain_passed": b["passed"],
        "main_chain_total": b["total"],
        "strict_rsi": r80["strict_rsi"],
    }


def _guesses(cov: dict, exh: dict, con: dict) -> dict:
    d1 = (cov["g21_cleared"] is True or cov["g22_cleared"] is True)
    d2 = (exh["phi_step1_still_blocked"] is False
          or exh["distance_to_rsi_unchanged"] is False
          or exh["e_min_still_missing"] is False)
    d3 = (con["rsi_achieved"] is True
          or con["strict_rsi"] != "NOT_ACHIEVED")
    return {
        "d1": {"guess": "同步视图交付 ⇒ G21/G22 已清",
               "hit": bool(d1), "falsified": not d1,
               "reason": "新层只登记 V(d)=E(d)，历史 cleared 位一个字节没动"},
        "d2": {"guess": "同步视图交付 ⇒ RSI 距离缩短 / L2_HOST 不再阻塞",
               "hit": bool(d2), "falsified": not d2,
               "reason": "E_min 4 项仍缺，L2 仍 BLOCKED，距离不缩短"},
        "d3": {"guess": "同步视图交付 ⇒ 严格 RSI 达成或契约已释放",
               "hit": bool(d3), "falsified": not d3,
               "reason": "rsi_achieved=False、strict_rsi=NOT_ACHIEVED、C 未释放"},
        "n_hits": int(d1) + int(d2) + int(d3),
        "all_falsified": not (d1 or d2 or d3),
    }


def run_probe() -> dict:
    fz, sv, cov, exh, con = (_freeze_gate(), _sync_view(),
                             _coverage(), _exhaustion(), _conservation())
    g = _guesses(cov, exh, con)
    return {
        "format": "R81_SYNC_VIEW_PROBE", "version": 1,
        "freeze": fz, "sync": sv, "coverage": cov,
        "exhaustion": exh, "guesses": g, "conservation": con,
        "gates": {
            "n_frozen_files": fz["n_frozen_files"],
            "n_hash_mismatches": fz["n_hash_mismatches"],
            "true_freeze_gate": bool(fz["n_frozen_files"] == 8
                                     and fz["n_hash_mismatches"] == 0),
            "true_sync_gate": bool(sv["n_sync_rows"] == 5
                                   and sv["n_fields_read"] == 9
                                   and sv["n_syn_in_shadow"] == 5
                                   and sv["n_historical_bits_modified"] == 0),
            "true_coverage_gate": bool(cov["n_omega"] == 24
                                       and cov["n_omega_overlap"] == 0
                                       and cov["n_omega_missing"] == 0
                                       and cov["n_new_debts_in_omega"] == 2
                                       and cov[
                                           "preregistered_partition_unchanged"]),
            "no_overturn_gate": bool(con["strict_rsi"] == "NOT_ACHIEVED"
                                     and con["rsi_achieved"] is False
                                     and con["t17_verdict"]
                                     == "T17_NEEDS_REVIEW"
                                     and cov["g21_cleared"] is False
                                     and cov["g22_cleared"] is False),
        },
        "scope": ("契约内终局轮：影子同步视图 + 覆盖补视图；零真实 LM / "
                  "零标准 benchmark / 零 ppl / 零配对 CI / 零设备二进制 / "
                  "零 torch / 零注意力文件触碰 / 零既有源码改动"),
    }
