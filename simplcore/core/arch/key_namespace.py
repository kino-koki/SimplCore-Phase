"""append-only namespace invariance probe.

earlier results registered earlier results: the metadata key ``probe_row_count`` is reused across
earlier results with values 18/270/189. This module closes the NAMING HYGIENE
debt WITHOUT touching a single historical file:

  * freeze gate  — sha256 of 8 CHECK.json vs the same blobs at current HEAD;
  * kappa        — injective, reversible k -> r{round}_{k} shadow view;
  * shadow audit — same-key conflicts in the shadow view (should be zero);
  * debt ledger  — machine-readable index of every outstanding debt.

★ Honesty: delivering a namespace layer does NOT upgrade earlier results to HOLDS.
  The historical G still has its one conflict; earlier results stays NEEDS_REVIEW.
  This is a pure READ-ONLY derivation: zero torch, zero numpy, zero arch
  import, zero file writes, zero existing source change.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parents[2]
DOCS = ROOT / "docs"

ROUNDS = (70, 71, 72, 73, 74, 75, 76, 77)
CHECK_NAMES = tuple(f"R{r}_CHECK.json" for r in ROUNDS)
SEP = "_"          # reversible separator used inside the round prefix
PREFIX_FMT = "r{round}{sep}{key}"

# Machine-readable debt ledger (append-only index; nothing is cleared).
DEBTS = (
    {"id": "G1", "kind": "self-assessment as write priority", "cleared": False},
    {"id": "G3", "kind": "1B oracle", "cleared": False},
    {"id": "G8", "kind": "archival rerun whitewash", "cleared": False},
    {"id": "G11", "kind": "chunked scan for variable coefficients",
     "cleared": False},
    {"id": "G12", "kind": "writable readout address", "cleared": False},
    {"id": "G13", "kind": "clean-HEAD chain repro", "cleared": False},
    {"id": "G14", "kind": "trained lambda/alpha projection",
     "cleared": False},
    {"id": "G16", "kind": "nonlinear readout tight bound",
     "cleared": False},
    {"id": "G17", "kind": "self-diagnostic evidence bound",
     "cleared": False},
    {"id": "G18", "kind": "trainable / hardware-friendly readout",
     "cleared": False},
    {"id": "G19", "kind": "real-task tightness", "cleared": False},
    {"id": "G20", "kind": "cross-round metadata key reuse (naming hygiene)",
     "cleared": False},
    {"id": "L2", "kind": "real quality axis (1B LM / benchmark / ppl / CI)",
     "cleared": False},
    {"id": "L3-b", "kind": "device binary", "cleared": False},
    {"id": "R75-cascade", "kind": "V22-V26 cascade on a torch host",
     "cleared": False},
)


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _head_blob(rel: str) -> bytes | None:
    """Read the blob at CURRENT HEAD, not a self-filled constant."""
    r = subprocess.run(
        ["git", "-c", "safe.directory=*", "show", f"HEAD:{rel}"],
        capture_output=True, timeout=120)
    return r.stdout if r.returncode == 0 else None


def _load_relations() -> dict:
    out = {}
    for name in CHECK_NAMES:
        d = json.loads((DOCS / name).read_text(encoding="utf-8"))
        out[name] = d["relations"]
    return out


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
            "size": len(local),
        })
    return {
        "rows": rows, "n_frozen_files": len(rows),
        "n_hash_mismatches": sum(1 for x in rows if not x["match"]),
        "baseline_source": "git show HEAD:docs/<file> (current HEAD blob)",
    }


def kappa_encode(round_no: int, key: str) -> str:
    """Injective canonical name for a (round, key) pair."""
    return PREFIX_FMT.format(round=round_no, sep=SEP, key=key)


def kappa_decode(name: str) -> tuple[int, str] | None:
    """Inverse of kappa_encode; None when the name is not canonical."""
    # prefix is exactly "r" + decimal round + SEP
    if not name.startswith("r"):
        return None
    i = 1
    while i < len(name) and name[i].isdigit():
        i += 1
    if i == 1 or i >= len(name) or name[i] != SEP:
        return None
    try:
        return int(name[1:i]), name[i + len(SEP):]
    except ValueError:
        return None


def _shadow(rel: dict) -> dict:
    """Read-only derived view; NEVER writes a file."""
    view, pairs = {}, []
    for name, d in rel.items():
        round_no = int(name[1:3])
        for k, v in d.items():
            ck = kappa_encode(round_no, k)
            view[ck] = v
            pairs.append((round_no, k, ck))
    keys = sorted(set().union(*[set(x) for x in rel.values()]))
    shared = [k for k in keys
              if sum(1 for x in rel.values() if k in x) >= 2]
    conflicts = []
    # canonical names are unique by construction, but VERIFY, don't assume
    seen = {}
    for round_no, k, ck in pairs:
        if ck in seen and seen[ck] != (round_no, k):
            conflicts.append({"canonical": ck,
                              "pairs": [seen[ck], (round_no, k)]})
        seen[ck] = (round_no, k)
    # original-G conflicts, computed from raw relations (not hard-coded)
    original = []
    for k in shared:
        vals = sorted({_canon(x[k]) for x in rel.values() if k in x})
        if len(vals) > 1:
            original.append({"key": k, "values": vals})
    rt_fail = [p for p in pairs if kappa_decode(p[2]) != (p[0], p[1])]
    # derived field: original conflicts must equal earlier results's registered list
    r77_reg = rel["R77_CHECK.json"].get("t14a_conflicts", [])
    return {
        "itemwise_equal": bool(original == r77_reg),
        "n_shadow_keys": len(view),
        "n_pairs": len(pairs),
        "n_keys_union": len(keys),
        "n_shared_keys": len(shared),
        "n_shadow_conflicts": len(conflicts),
        "shadow_conflicts": conflicts,
        "n_original_conflicts": len(original),
        "original_conflicts": original,
        "n_roundtrip_failures": len(rt_fail),
        "field_count_conserved": len(view) == len(pairs),
        "kappa_injective": len(view) == len(pairs),
        "kappa_reversible": len(rt_fail) == 0,
    }


def _r77_conflict_check(rel: dict) -> dict:
    """Read back earlier results's registered conflict, item by item."""
    r77 = rel["R77_CHECK.json"]
    registered = r77.get("t14a_conflicts", [])
    verdict = r77.get("t14_verdict")
    raw = [x for x in _shadow(rel)["original_conflicts"]]
    return {
        "r77_registered_conflicts": registered,
        "r77_t14_verdict": verdict,
        "recomputed_original_conflicts": raw,
        "itemwise_equal": bool(registered == raw),
        "conflict_still_registered": bool(len(registered) == 1
                                          and registered[0]["key"]
                                          == "probe_row_count"),
        "t14_still_needs_review": verdict == "T14_NEEDS_REVIEW",
        "t13_gap_factor": r77.get("t13_gap_factor"),
        "l2_real_quality_blocked": r77.get("l2_real_quality_blocked"),
    }


def _debt_ledger() -> dict:
    return {
        "entries": [dict(x) for x in DEBTS],
        "n_debts": len(DEBTS),
        "n_cleared": sum(1 for x in DEBTS if x["cleared"]),
        "ids": [x["id"] for x in DEBTS],
        "g20_namespace_layer_delivered": True,
        "g20_historical_conflict_erased": False,
        "g20_semantics": ("命名规范层已交付；历史冲突仍如实登记，"
                          "不是被抹掉"),
    }


def run_probe() -> dict:
    rel = _load_relations()
    freeze = _freeze_gate()
    sh = _shadow(rel)
    r77 = _r77_conflict_check(rel)
    debt = _debt_ledger()
    return {
        "format": "R78_NAMESPACE_PROBE", "version": 1,
        "rounds": list(ROUNDS),
        "check_files": list(CHECK_NAMES),
        "freeze": freeze,
        "shadow": sh,
        "r77": r77,
        "debt_ledger": debt,
        "gates": {
            "n_frozen_files": freeze["n_frozen_files"],
            "n_hash_mismatches": freeze["n_hash_mismatches"],
            "n_shadow_keys": sh["n_shadow_keys"],
            "n_pairs": sh["n_pairs"],
            "true_freeze_gate": bool(freeze["n_frozen_files"] == 8
                                     and freeze["n_hash_mismatches"] == 0),
            "true_shadow_gate": bool(sh["n_shadow_keys"] >= 300
                                     and sh["n_pairs"] >= 300),
            "no_overturn_gate": bool(r77["t14_still_needs_review"]
                                     and r77["conflict_still_registered"]
                                     and not debt[
                                         "g20_historical_conflict_erased"]),
        },
        "scope": ("命名规范层的纯只读核对 + 债务账本机读化；零真实 LM / "
                  "零标准 benchmark / 零 ppl / 零配对 CI / 零设备二进制 / "
                  "零 torch / 零注意力文件触碰 / 零既有源码改动"),
    }
