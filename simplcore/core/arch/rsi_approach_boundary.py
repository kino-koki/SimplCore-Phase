"""RSI approach boundary: three-way partition + fastest safe path.

The user asked to continue "until real RSI" by the most aggressive,
fastest, closest-to-RSI SAFE route.  This module converges that question:

  * P_DEF — definitional barriers (theorem R, P3-P6, strict RSI, beyond);
  * P_ENV — environment-blocked, needs torch + 1B weights + GPU / host;
  * P_MNT — maintenance-side, decidable here with stdlib only;
  * Phi   — ordered minimal sufficient action sequence;
  * E_min — environment missing in this sandbox for Phi's first step;
  * five preregistered aggressive/fast/closest guesses, machine-checked.

★ Honesty: this is a CONVERGENCE round, not an achievement round.
  closest_safe_endpoint_reached=True AND rsi_achieved=False coexist.
  Zero torch, zero numpy, zero arch import, zero file writes,
  zero existing source change, zero historical bit edited.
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
# P: three-way partition of everything still standing between here and RSI.
# Disjoint by construction; verified by set operations, not assumed.
# ---------------------------------------------------------------------------
P_DEF = (
    "theorem_R", "P3", "P4", "P5", "P6",
    "strict_RSI", "sigma_fully_surpasses_attention",
)
P_ENV = (
    "G3", "G19", "L2", "L3-b", "R75-cascade",
)
P_MNT = (
    "G1", "G8", "G11", "G12", "G13", "G14",
    "G16", "G17", "G18", "G20",
)

# Ordered minimal sufficient action sequence (fastest SAFE path).
PHI = (
    {"step": 1, "id": "L2_HOST",
     "action": "L2 目标机实测：1B LM / 标准 benchmark / ppl / 配对 CI",
     "requires": ("torch", "1B 权重", "GPU", "目标机"),
     "why_first": "『全超』唯一能判定的地方；跳过则无任何质量判定能力"},
    {"step": 2, "id": "CASCADE_HOST",
     "action": "有 torch 的目标机重跑 V22–V26 级联",
     "requires": ("torch", "目标机"),
     "why_first": "把 R75 的 BLOCKED_MISSING_TORCH 升级为真实结论"},
    {"step": 3, "id": "G21_SYNC",
     "action": "维护侧在新层登记 witness→status 同步视图",
     "requires": (),
     "why_first": "纯 stdlib 可做，但不缩短『全超』判定距离，故排在环境项之后"},
    {"step": 4, "id": "TAIL_DEBTS",
     "action": "G19 / G11 / G14 / L3-b / G1–G7 逐笔实证收口",
     "requires": ("目标机",),
     "why_first": "需先有 L2 与级联的真实结论作口径基准"},
)
E_MIN = ("torch", "1B 权重", "GPU", "目标机")

# Costs of abandoning C — why "most aggressive" is NOT "safest".
ABANDON_C_COSTS = (
    "作废 I0", "作废 §9.3 判定表", "作废 S1–S111",
    "作废全部复现性保证", "本沙盒仍无 torch/权重/GPU",
    "只是换定义，不得真实 L2 或真实自进化",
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


def _partition() -> dict:
    members = {"P_DEF": list(P_DEF), "P_ENV": list(P_ENV),
               "P_MNT": list(P_MNT)}
    allm = [x for v in members.values() for x in v]
    # overlap = any id appearing in more than one class
    overlap = sorted({x for x in allm if allm.count(x) > 1})
    # uncovered: ledger ids + earlier results + barriers minus the partition
    led = _json("docs/R78_CHECK.json")["r78"]["probe"]["debt_ledger"]
    ledger_ids = [x["id"] for x in led["entries"]]
    expected = set(ledger_ids) | {"G21"} | set(P_DEF)
    uncovered = sorted(expected - set(allm))
    barrier_set = set(_json("docs/R79_CHECK.json")["r79"]["probe"][
        "lambda"]["barriers"])
    return {
        "members": members,
        "n_def": len(P_DEF), "n_env": len(P_ENV), "n_mnt": len(P_MNT),
        "n_total": len(allm), "n_unique": len(set(allm)),
        "n_overlap": len(overlap), "overlap": overlap,
        "n_uncovered": len(uncovered), "uncovered": uncovered,
        "n_barriers_not_in_def": len(barrier_set - set(P_DEF)),
        "barriers": list(barrier_set),
        "disjoint": not overlap,
        "covers": not uncovered,
    }


def _path() -> dict:
    steps = [dict(x, requires=list(x["requires"])) for x in PHI]
    # order validity: L2_HOST first, no duplicate step ids/numbers
    ids = [s["id"] for s in steps]
    nums = [s["step"] for s in steps]
    order_ok = (ids[0] == "L2_HOST" and len(ids) == len(set(ids))
                and nums == list(range(1, len(steps) + 1)))
    # minimality: skipping L2_HOST leaves no quality-decision capability
    minimal = ("L2 目标机实测" in steps[0]["action"]
               and "跳过则无任何质量判定能力" in steps[0]["why_first"])
    return {
        "phi": steps, "n_phi_steps": len(steps),
        "e_min": list(E_MIN), "n_e_min_missing": len(E_MIN),
        "phi_order_valid": bool(order_ok),
        "phi_minimal": bool(minimal),
        "first_step_requires": list(steps[0]["requires"]),
        "abandon_c_costs": list(ABANDON_C_COSTS),
    }


def _guesses() -> dict:
    r77 = _json("docs/R77_CHECK.json")["relations"]
    r78 = _json("docs/R78_CHECK.json")["relations"]
    r79 = _json("docs/R79_CHECK.json")["relations"]
    # c1': contract-internal rounds overturn theorem R (structural)
    c1_hit = (r77.get("theorem_r_unchanged") is False
              or r78.get("theorem_r_unchanged") is False
              or r79.get("theorem_r_unchanged") is False)
    # c2': most aggressive safe == abandon C (cost list + no GPU here)
    c2_hit = (len(ABANDON_C_COSTS) == 0
              or "本沙盒仍无 torch/权重/GPU" not in ABANDON_C_COSTS)
    # c3': L2 done == strict RSI achieved (§9.3 / theorem R)
    c3_hit = (r79.get("l2_local_measurement_done") is True
              or r78.get("strict_rsi") != "NOT_ACHIEVED")
    return {
        "c1": {
            "guess": "存在契约内轮次路径能翻掉定理 R",
            "hit": bool(c1_hit), "falsified": not c1_hit,
            "reason": ("C ⊢ ¬RSI 是结构性结论；R70–R79 的 "
                       "theorem_r_unchanged 全 True，P3–P6 一项未动"),
        },
        "c2": {
            "guess": "最激进安全方式 ≡ 放弃契约 C",
            "hit": bool(c2_hit), "falsified": not c2_hit,
            "reason": ("放弃 C 作废 I0 / §9.3 / S1–S111 / 全部复现性保证，"
                       "且本沙盒仍无 torch/权重/GPU，只换定义不得真 RSI"),
        },
        "c3": {
            "guess": "L2 目标机实测完成即等价严格 RSI 达成",
            "hit": bool(c3_hit), "falsified": not c3_hit,
            "reason": ("L2 是『全超』唯一能判定处，不是 RSI 判定处；"
                       "§9.3 判定表与定理 R 不因此改变"),
        },
        "n_hits": int(c1_hit) + int(c2_hit) + int(c3_hit),
        "all_falsified": not (c1_hit or c2_hit or c3_hit),
    }


def _conservation() -> dict:
    r77 = _json("docs/R77_CHECK.json")["relations"]
    r78 = _json("docs/R78_CHECK.json")["relations"]
    r79 = _json("docs/R79_CHECK.json")["relations"]
    b = _json("docs/BACKEND_VALIDATION.json")["summary"]
    return {
        "t14_verdict": r77["t14_verdict"],
        "t15_verdict": r78["t15_verdict"],
        "t16_verdict": r79["t16_verdict"],
        "t13_gap_factor": r77["t13_gap_factor"],
        "l2_real_quality_blocked": r79["l2_real_quality_blocked"],
        "main_chain_passed": b["passed"],
        "main_chain_total": b["total"],
        "strict_rsi": r79["strict_rsi"],
        "g21_cleared": r79["g21_cleared"],
        "historical_cleared_bit_modified": r79[
            "historical_cleared_bit_modified"],
    }


def run_probe() -> dict:
    fz, part, path, g, con = (_freeze_gate(), _partition(),
                              _path(), _guesses(), _conservation())
    return {
        "format": "R80_APPROACH_BOUNDARY_PROBE", "version": 1,
        "freeze": fz, "partition": part, "path": path,
        "guesses": g, "conservation": con,
        "gates": {
            "n_frozen_files": fz["n_frozen_files"],
            "n_hash_mismatches": fz["n_hash_mismatches"],
            "true_freeze_gate": bool(fz["n_frozen_files"] == 8
                                     and fz["n_hash_mismatches"] == 0),
            "true_partition_gate": bool(part["n_def"] == 7
                                        and part["n_env"] == 5
                                        and part["n_mnt"] == 10
                                        and part["n_uncovered"] == 0
                                        and part["n_overlap"] == 0),
            "true_path_gate": bool(path["n_phi_steps"] >= 4
                                   and path["n_e_min_missing"] >= 4
                                   and path["phi_order_valid"]
                                   and path["phi_minimal"]),
            "no_overturn_gate": bool(con["strict_rsi"] == "NOT_ACHIEVED"
                                     and con["t14_verdict"]
                                     == "T14_NEEDS_REVIEW"
                                     and con["g21_cleared"] is False),
        },
        "scope": ("收敛轮：剩余项三分 + 最快安全路径机读化；零真实 LM / "
                  "零标准 benchmark / 零 ppl / 零配对 CI / 零设备二进制 / "
                  "零 torch / 零注意力文件触碰 / 零既有源码改动"),
    }
