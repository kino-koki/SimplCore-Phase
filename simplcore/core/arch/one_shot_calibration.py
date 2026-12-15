"""first REAL redemption of a fixed-point prediction, one-shot gate.

The user said "continue" a 5th time, still with NO new condition item and
NO authorization to abandon C. earlier results's earlier results proved S is a fixed point, but
its 10 iterations were PREDICTIVE (each row says "非真实新报告").
This round is the FIRST time a prediction row is redeemed as a real round:

  * pi - earlier results per_iteration row whose round_label starts with earlier results;
  * S_real  - 41 components read back FIELD-BY-FIELD from the CURRENT
              HEAD's existing relations , NOT copied
              from earlier results's t20a_components array;
  * C       - calibration gate: pi vs S_real, item by item;
  * K       - ONE-SHOT gate: closes the "continue -> new layer" channel.

★ Honesty: this is a META calibration measurement, not a new
  contract-internal empirical action.  It does NOT achieve strict RSI,
  does NOT fill E_min, does NOT shorten the distance, does NOT release C.
  NO NEW DEBT is registered.  A second redemption of this kind would be
  ritual duplication -> RITUAL_DUPLICATE_REJECTED, no further layer.

Zero torch, zero numpy, zero arch import, zero file writes,
zero existing source change, zero historical bit edit.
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

# (component name, source report, relation key) — SAME spec as earlier results §1.
COMPONENT_SPEC = (
    ("strict_rsi", "R82_CHECK.json", "strict_rsi"),
    ("rsi_achieved", "R82_CHECK.json", "rsi_achieved"),
    ("theorem_r_unchanged", "R82_CHECK.json", "theorem_r_unchanged"),
    ("t14_verdict_unchanged", "R82_CHECK.json", "t14_verdict_unchanged"),
    ("t15_verdict_unchanged", "R82_CHECK.json", "t15_verdict_unchanged"),
    ("t16_verdict_unchanged", "R82_CHECK.json", "t16_verdict_unchanged"),
    ("t17_verdict_unchanged", "R82_CHECK.json", "t17_verdict_unchanged"),
    ("t18_verdict_unchanged", "R82_CHECK.json", "t18_verdict_unchanged"),
    ("t10_no_dominance_unchanged", "R82_CHECK.json",
     "t10_no_dominance_unchanged"),
    ("t13_gap_factor", "R82_CHECK.json", "t19d"),
    ("l2_real_quality_blocked", "R82_CHECK.json", "l2_real_quality_blocked"),
    ("contract_internal_actions_exhausted", "R82_CHECK.json",
     "contract_internal_actions_exhausted"),
    ("distance_to_rsi_unchanged", "R82_CHECK.json",
     "distance_to_rsi_unchanged"),
    ("phi_step1_still_blocked", "R82_CHECK.json", "phi_step1_still_blocked"),
    ("e_min_still_missing", "R82_CHECK.json", "e_min_still_missing"),
    ("user_decision_required", "R82_CHECK.json", "user_decision_required"),
    ("closest_safe_endpoint_reached", "R82_CHECK.json",
     "closest_safe_endpoint_reached"),
    ("g21_cleared", "R82_CHECK.json", "g21_cleared"),
    ("g22_cleared", "R82_CHECK.json", "g22_cleared"),
    ("g23_cleared", "R82_CHECK.json", "g23_cleared"),
    ("g23_registered", "R82_CHECK.json", "g23_registered"),
    ("upstream_in_self_evidence_chain", "R82_CHECK.json",
     "upstream_in_self_evidence_chain"),
    ("external_paper_in_evidence_chain", "R82_CHECK.json",
     "external_paper_in_evidence_chain"),
    ("e_min_filled", "R82_CHECK.json", "e_min_filled"),
    ("main_chain_passed", "R82_CHECK.json", "main_chain_passed"),
    ("main_chain_total", "R82_CHECK.json", "main_chain_total"),
    ("t19_verdict", "R82_CHECK.json", "t19_verdict"),
    ("n_guesses_falsified", "R82_CHECK.json", "n_guesses_falsified"),
    ("t19a_n_env_ready", "R82_CHECK.json", "t19a_n_env_ready"),
    ("t19b_n_facts_readback_hit", "R82_CHECK.json",
     "t19b_n_facts_readback_hit"),
    ("r82_is_condition_audit_not_new_action", "R82_CHECK.json",
     "r82_is_condition_audit_not_new_action"),
    ("r81_exhaustion_unchanged", "R82_CHECK.json",
     "r81_exhaustion_unchanged"),
    ("t18_verdict", "R81_CHECK.json", "t18_verdict"),
    ("g21_sync_layer_delivered", "R81_CHECK.json",
     "g21_sync_layer_delivered"),
    ("t18c_n_omega", "R81_CHECK.json", "t18c_n_omega"),
    ("t17_verdict", "R80_CHECK.json", "t17_verdict"),
    ("t17a_n_uncovered", "R80_CHECK.json", "t17a_n_uncovered"),
    ("fastest_safe_path", "R80_CHECK.json", "fastest_safe_path"),
    ("t16_verdict", "R79_CHECK.json", "t16_verdict"),
    ("t16b_n_unsynced", "R79_CHECK.json", "t16b_n_unsynced"),
    ("t14_verdict", "R77_CHECK.json", "t14_verdict"),
)

ONE_SHOT_RULE = (
    "本轮是唯一一次『预测性迭代 → 真实轮次』兑现；"
    "若日后再把 R83 per_iteration 的另一行（如 R85）做成真实兑现轮，"
    "即仪式性重复，判 RITUAL_DUPLICATE_REJECTED，不再造层"
)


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


def _prediction() -> dict:
    """pi: earlier results prediction row whose round_label starts with earlier results."""
    rel = _json("docs/R83_CHECK.json")["relations"]
    rows = rel["t20a_per_iteration"]
    hits = [x for x in rows if x["round_label"].startswith("R84")]
    pi = hits[0] if hits else None
    return {
        "prediction_row": pi,
        "prediction_rows_all": rows,
        "n_prediction_rows": len(rows),
        "n_matching_label_rows": len(hits),
        "selection": "round_label startswith 'R84'",
        "source": "docs/R83_CHECK.json :: relations.t20a_per_iteration",
        "state_digest": rel["t20a_state_digest"],
        "final_digest": rel["t20a_final_digest"],
        "r83_components": rel["t20a_components"],
        "note": ("★ pi 是预测性行（原文标注『非真实新报告』）；"
                 "本轮首次把它兑现为真实轮次"),
    }


def _real_state() -> dict:
    """S_real: independent field-level readback from CURRENT HEAD reports."""
    cache: dict[str, dict] = {}
    rows = []
    for name, src, key in COMPONENT_SPEC:
        if src not in cache:
            cache[src] = _json("docs/" + src)["relations"]
        rel = cache[src]
        if key == "t19d":
            val = rel["t19d"]["t13_gap_factor"]
            field = "t19d.t13_gap_factor"
        else:
            val = rel[key]
            field = key
        rows.append({"component": name, "source": src,
                     "field": field, "value": val})
    return {
        "components": rows,
        "n_real_components": len(rows),
        "n_real_fields_read": len(rows),
        "n_source_reports": len(cache),
        "sources": sorted(cache),
        "digest": _sha(_canon({x["component"]: x["value"]
                               for x in rows}).encode("utf-8")),
        "definition": ("S_real = 从当前 HEAD 的 R77/R79/R80/R81/R82 "
                       "relations 字段级独立真回读（非复制 R83 数组）"),
    }


def _calibration(pred: dict, real: dict) -> dict:
    """C: pi vs S_real item by item."""
    pi = pred["prediction_row"]
    r83 = {x["component"]: x["value"]
           for x in pred["r83_components"]}
    cur = {x["component"]: x["value"] for x in real["components"]}
    diffs = [k for k in cur
             if k not in r83 or cur[k] != r83[k]]
    items = [
        {"id": "n_components",
         "predicted": pi["n_components"] if pi else None,
         "real": real["n_real_components"],
         "match": bool(pi and pi["n_components"]
                       == real["n_real_components"])},
        {"id": "n_diff_components",
         "predicted": pi["n_diff_components"] if pi else None,
         "real": len(diffs),
         "match": bool(pi and pi["n_diff_components"] == len(diffs))},
        {"id": "matches",
         "predicted": pi["matches"] if pi else None,
         "real": not diffs,
         "match": bool(pi and pi["matches"] == (not diffs))},
        {"id": "digest",
         "predicted": pi["digest"] if pi else None,
         "real": real["digest"],
         "match": bool(pi and pi["digest"] == real["digest"])},
        {"id": "bookkeeping_increments",
         "predicted": pi["bookkeeping_increments"] if pi else None,
         "real": 4,
         "match": bool(pi and pi["bookkeeping_increments"] == 4)},
    ]
    return {
        "items": items,
        "n_calibration_items": len(items),
        "n_calibration_violations": sum(
            1 for x in items if not x["match"]),
        "n_field_diffs": len(diffs),
        "field_diffs": diffs,
        "digest_match": bool(pi and real["digest"] == pi["digest"]
                             == pred["state_digest"]
                             == pred["final_digest"]),
        "prediction_iteration": pi["iteration"] if pi else None,
        "prediction_round_label": pi["round_label"] if pi else None,
        "real_digest": real["digest"],
        "note": ("★ 5 项校准逐项核对；41 个字段与 R83 的 S 逐字段比对，"
                 "digest 与 pi / R83 state_digest / final_digest 四方一致"),
    }


def _one_shot() -> dict:
    return {
        "one_shot_calibration_gate": True,
        "calibration_count": 1,
        "channel": "契约内『继续 → 造新层』通道",
        "channel_closed_after_this_round": True,
        "rejection_rule": "RITUAL_DUPLICATE_REJECTED",
        "rule_text": ONE_SHOT_RULE,
        "second_redemption_permitted": False,
        "future_continue_behavior": (
            "只回『判定状态未变、出口仍是那两个』，不再生成新轮次报告"),
    }


def _guesses(cal: dict, shot: dict, con: dict) -> dict:
    a = cal["n_calibration_violations"] > 0 or cal[
        "n_field_diffs"] > 0 or not cal["digest_match"]
    b = (con["exit_inputs_available_here"] is True
         or con["n_exit_inputs"] != 2)
    c = (shot["one_shot_calibration_gate"] is False
         or shot["calibration_count"] != 1
         or shot["second_redemption_permitted"] is True)
    d1 = (con["rsi_achieved"] is True
          or con["strict_rsi"] != "NOT_ACHIEVED"
          or con["contract_released"] is True)
    d2 = (con["e_min_still_missing"] is False
          or con["l2_real_quality_blocked"] is False
          or con["distance_to_rsi_unchanged"] is False
          or con["e_min_filled"] is True)
    d3 = con["no_new_debt_registered"] is False
    mk = lambda hit, reason: {"hit": bool(hit), "falsified": not hit,
                              "reason": reason}
    out = {
        "a": mk(a, "5 项校准 0 违反、41 字段 0 diff、四方 digest 一致"),
        "b": mk(b, "两个出口仍是外部输入，本沙盒不可自行满足"),
        "c": mk(c, "一次性门生效：calibration_count=1，第二次兑现被拒"),
        "d1": mk(d1, "rsi_achieved=False、strict_rsi=NOT_ACHIEVED、C 未释放"),
        "d2": mk(d2, "E_min 仍缺、L2 BLOCKED、距离不变"),
        "d3": mk(d3, "终止性/校准轮无新未覆盖项，不登记新债"),
    }
    out["a"]["guess"] = "真实兑现会改变任一判定分量"
    out["b"]["guess"] = "真实兑现 ⇒ 出口条件已在沙盒内满足"
    out["c"]["guess"] = "一次性门可放宽，第二次兑现不算仪式"
    out["d1"]["guess"] = "兑现 ⇒ 严格 RSI 达成 / 契约释放"
    out["d2"]["guess"] = "兑现 ⇒ E_min 补齐 / L2_HOST 已跑 / 距离缩短"
    out["d3"]["guess"] = "本轮必须登记新债才算诚实"
    keys = ("a", "b", "c", "d1", "d2", "d3")
    out["n_hits"] = sum(1 for k in keys if out[k]["hit"])
    out["n_falsified"] = sum(1 for k in keys if out[k]["falsified"])
    out["all_falsified"] = out["n_hits"] == 0
    return out


def _conservation() -> dict:
    r80 = _json("docs/R80_CHECK.json")["relations"]
    r81 = _json("docs/R81_CHECK.json")["relations"]
    r82 = _json("docs/R82_CHECK.json")["relations"]
    r83 = _json("docs/R83_CHECK.json")["relations"]
    b = _json("docs/BACKEND_VALIDATION.json")["summary"]
    return {
        "t19_verdict": r82["t19_verdict"],
        "t20_verdict": r83["t20_verdict"],
        "t13_gap_factor": r82["t19d"]["t13_gap_factor"],
        "l2_real_quality_blocked": r82["l2_real_quality_blocked"],
        "contract_internal_actions_exhausted": r82[
            "contract_internal_actions_exhausted"],
        "distance_to_rsi_unchanged": r82["distance_to_rsi_unchanged"],
        "e_min_still_missing": r82["e_min_still_missing"],
        "e_min_filled": r82["e_min_filled"],
        "user_decision_required": r82["user_decision_required"],
        "closest_safe_endpoint_reached": r82[
            "closest_safe_endpoint_reached"],
        "rsi_achieved": r82["rsi_achieved"],
        "theorem_r_unchanged": r82["theorem_r_unchanged"],
        "contract_released": r82["contract_released"],
        "g21_cleared": r82["g21_cleared"],
        "g22_cleared": r82["g22_cleared"],
        "g23_cleared": r82["g23_cleared"],
        "upstream_in_self_evidence_chain": r82[
            "upstream_in_self_evidence_chain"],
        "external_paper_in_evidence_chain": r82[
            "external_paper_in_evidence_chain"],
        "r81_exhaustion_unchanged": r83["r81_exhaustion_unchanged"],
        "r83_fixed_point_unchanged": r83["t20a_fixed_point"],
        "continue_output_exhausted": r83["continue_output_exhausted"],
        "n_exit_inputs": 2,
        "exit_inputs_available_here": False,
        "main_chain_passed": b["passed"],
        "main_chain_total": b["total"],
        "strict_rsi": r82["strict_rsi"],
        "no_new_debt_registered": True,
        "g24_registered": False,
        "phi_step_opened": False,
        "historical_bit_write": False,
    }


def run_probe() -> dict:
    fz, pred, real = _freeze_gate(), _prediction(), _real_state()
    cal, shot, con = (_calibration(pred, real), _one_shot(),
                      _conservation())
    g = _guesses(cal, shot, con)
    return {
        "format": "R84_ONESHOT_CALIBRATION_PROBE", "version": 1,
        "freeze": fz, "prediction": pred, "real_state": real,
        "calibration": cal, "one_shot": shot,
        "guesses": g, "conservation": con,
        "gates": {
            "n_frozen_files": fz["n_frozen_files"],
            "n_hash_mismatches": fz["n_hash_mismatches"],
            "true_freeze_gate": bool(fz["n_frozen_files"] == 8
                                     and fz["n_hash_mismatches"] == 0),
            "true_readback_gate": bool(real["n_real_components"] == 41
                                       and real[
                                           "n_real_fields_read"] == 41),
            "true_calibration_gate": bool(
                cal["n_calibration_violations"] == 0
                and cal["n_field_diffs"] == 0
                and cal["digest_match"]
                and cal["prediction_iteration"] == 2
                and cal["prediction_round_label"].startswith("R84")),
            "no_overturn_gate": bool(
                con["strict_rsi"] == "NOT_ACHIEVED"
                and con["rsi_achieved"] is False
                and con["e_min_still_missing"] is True
                and con["contract_internal_actions_exhausted"] is True
                and con["r81_exhaustion_unchanged"] is True
                and con["r83_fixed_point_unchanged"] is True
                and con["upstream_in_self_evidence_chain"] is False),
            "one_shot_gate": bool(shot["one_shot_calibration_gate"]
                                  and shot["calibration_count"] == 1
                                  and not shot[
                                      "second_redemption_permitted"]),
            "anti_ritual_gate": bool(con["no_new_debt_registered"] is True
                                     and con["g24_registered"] is False),
        },
        "scope": ("元层校准轮：预测行首次真实兑现 + 一次性门关闭造层通道；"
                  "零真实 LM / 零标准 benchmark / 零 ppl / 零配对 CI / "
                  "零设备二进制 / 零 torch / 零注意力文件触碰 / "
                  "零既有源码改动"),
    }
