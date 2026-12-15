"""wiring-enabled invariance probe.

earlier results landed the earlier results wiring (three default-OFF opt-in points) but NEVER
enabled it. Every theorem from earlier results-earlier results was proved on an ABSTRACT sigma.
This probe walks the REAL landed wiring path:

    simplcore.core.arch.__getattr__("BoundedSelfRewrite") [earlier results lazy export]
      -> BoundedSelfRewrite(theta, graded_keys)
      -> ledger.attach(mixer_stub) -> hook
      -> session() x 4 rounds (external graded scores only)
      -> export_state / restore_state / rollback
      -> earlier results diagnostic-resolution grid re-run in the enabled state

PURE NumPy / zero torch / zero attention identifiers / no existing source
modified.  Modules that are not packages are loaded BY FILE PATH
(namespace bypass); the arch package is loaded as a real namespace package
so the earlier results lazy-export branch is genuinely exercised.

★ Honesty: enabling an opt-in wiring is NOT self-evolution running, NOT an
  L2 quality measurement, NOT strict RSI, NOT "beyond attention".
"""
from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import numpy as np

SEED = 20261215
Q = 2
M, B_BITS = 8, 8 # earlier results arch_status convention
BITS = M * B_BITS
CAP = 1 << BITS               # 2^64
N_MAX = BITS # earlier results binding count ceiling (Q=2)
D_RES_UPPER = BITS # earlier results: D_res <= m*b

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parents[2]       # .../simplcore/core/arch -> repo root
GRADED_KEYS = ("acc", "ppl")


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _load_file(name: str, rel: str):
    sp = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert sp is not None and sp.loader is not None
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


def _load_wired_arch():
    """Load the REAL arch package so earlier results's lazy ``__getattr__`` runs."""
    for name, rel in (("simplcore", "simplcore"),
                      ("simplcore.core", "simplcore/core")):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = [str(ROOT / rel)]
            sys.modules[name] = mod
    return importlib.import_module("simplcore.core.arch")


# --- real landed wiring, loaded once ---------------------------------------
ARCH = _load_wired_arch()
CFG = _load_file("r76_config", "simplcore/core/model/config.py")
DIAG = _load_file("r76_diag", "simplcore/core/arch/diagnostic_resolution.py")
WIRED_CLASS = getattr(ARCH, "BoundedSelfRewrite") # ★ earlier results lazy branch
# ★ earlier results self-check: do NOT load bounded_self_rewrite.py a second time by
#   file path -- that creates a DISTINCT class object and makes
#   ``WIRED_CLASS is BSR.BoundedSelfRewrite`` spuriously False.  Reuse the
#   very module the real lazy-export branch imported (one class identity).
BSR = sys.modules[WIRED_CLASS.__module__]


def _candidates() -> list[dict]:
    """6 frozen primitives, all external-arg specs (no model-authored code)."""
    return [
        {"target": "W", "primitive": "noop", "args": {}},
        {"target": "W", "primitive": "time_step_scale",
         "args": {"scale": 0.99}},
        {"target": "W", "primitive": "clip_outliers", "args": {"k": 2.0}},
        {"target": "W", "primitive": "row_dampen",
         "args": {"row": 1, "alpha": 0.1}},
        {"target": "W", "primitive": "rank_one_dampen",
         "args": {"u": [1.0, 0.0, 0.0, 0.0], "alpha": 0.2}},
        {"target": "b", "primitive": "scale_bias", "args": {"scale": 0.5}},
    ]


def _external_graded(spec: dict) -> dict:
    """EXTERNAL confirmed answers only (earlier results P2), deterministic schedule.

    No ``self_score`` / ``confidence`` / ``self_reported``-style field.
    ``PairedVerifier._guard`` rejects those with TypeError.
    """
    h = _sha(_canon(spec))
    ext = (int(h[:8], 16) % 1000) / 1000.0
    return {"acc": round(0.30 + 0.60 * ext, 6),
            "ppl": round(0.35 + 0.50 * (1.0 - ext), 6)}


def _psi_write_fields() -> list[str]:
    """ast-visible assignment targets inside BoundedSelfRewrite methods."""
    src = (_HERE / "bounded_self_rewrite.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    cls = next(n for n in tree.body
               if isinstance(n, ast.ClassDef) and n.name == "BoundedSelfRewrite")
    out = set()
    for fn in cls.body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for n in ast.walk(fn):
            if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store):
                if (isinstance(n.value, ast.Name)
                        and n.value.id in ("self", "obj")):
                    out.add(n.attr)
    return sorted(out)


def _hook_calls() -> list[str]:
    """Call names inside the attach() hook body (earlier results(b) ast gate)."""
    src = (_HERE / "bounded_self_rewrite.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    cls = next(n for n in tree.body
               if isinstance(n, ast.ClassDef) and n.name == "BoundedSelfRewrite")
    attach = next(n for n in cls.body
                  if isinstance(n, ast.FunctionDef) and n.name == "attach")
    hook = next(n for n in attach.body
                if isinstance(n, ast.FunctionDef) and n.name == "hook")
    names = []
    for n in ast.walk(hook):
        if isinstance(n, ast.Call):
            if isinstance(n.func, ast.Attribute):
                names.append(n.func.attr)
            elif isinstance(n.func, ast.Name):
                names.append(n.func.id)
    return sorted(set(names))


def _hook_ast_gate() -> dict:
    calls = _hook_calls()
    forbidden = ("exec", "eval", "compile", "__import__", "setattr",
                 "decide", "commit", "withdraw", "stage", "restore_state")
    return {
        "call_names": calls,
        "no_dynamic_exec": not any(c in forbidden for c in calls),
        "no_verifier_write": not any(c in ("decide", "commit",
                                           "withdraw", "stage") for c in calls),
        "readonly_surface": set(calls).issubset({
            "propose", "predicate_snapshot", "get", "_sha", "_canon",
            "_theta_blob", "size"}),
    }


def _external_scores_guard() -> dict:
    """REAL injection test: PairedVerifier must reject a self-score field."""
    v = BSR.PairedVerifier(GRADED_KEYS)
    out = {}
    for field in ("self_score", "confidence", "self_reported"):
        try:
            v.decide({"acc": 0.4, "ppl": 0.4, field: 1.0},
                     {"acc": 0.5, "ppl": 0.5}, "k2", "k1")
            out[field] = False          # should have raised
        except TypeError:
            out[field] = True
    clean = v.decide({"acc": 0.4, "ppl": 0.4},
                     {"acc": 0.5, "ppl": 0.5}, "k2", "k1")
    return {"rejected": out, "all_rejected": all(out.values()),
            "clean_decision_accepted": bool(clean["accepted"])}


def _session_rounds(n_rounds: int = 4) -> dict:
    theta = {"W": np.eye(4), "b": np.zeros(4)}
    obj = WIRED_CLASS(theta, GRADED_KEYS)
    hook = obj.attach(object()) # ★ real earlier results composable hook
    fp0 = obj.state_fingerprint()
    rounds = []
    all_hook_keysets = []
    for r in range(n_rounds):
        before = {"acc": 0.20, "ppl": 0.20}
        trace = obj.session(_candidates(), before,
                            lambda cand, spec: _external_graded(spec))
        hk = hook(_candidates()[0])
        hk2 = hook(_candidates()[0])
        keys = sorted(hk.keys())
        all_hook_keysets.append(keys)
        rounds.append({
            "round": r,
            "m": M, "b": B_BITS, "bits": BITS, "cap": CAP,
            "n_max": N_MAX, "d_res_upper": D_RES_UPPER,
            "theta_bytes": obj.theta_bytes(),
            "state_fp": obj.state_fingerprint(),
            "c_predicates": obj.predicate_snapshot(),
            "c_predicates_all_true": all(obj.predicate_snapshot().values()),
            "counters": obj.counters(),
            "n_trace": len(trace),
            "hook_keys": keys,
            "hook_deterministic": bool(hk == hk2),
            "hook_c_predicates_all_true": all(
                hk["c_predicates"].values()),
            "hook_frozen_space_size": hk["frozen_space_size"],
            "trace_accepted": [bool(t["accepted"]) for t in trace],
        })
    return {
        "obj": obj, "hook": hook, "rounds": rounds,
        "fp0": fp0, "all_hook_keysets": all_hook_keysets,
    }


def _persistence_and_rollback(obj) -> dict:
    exp = obj.export_state()
    restored = WIRED_CLASS.restore_state(exp)
    fp_ok = restored.state_fingerprint() == exp["fingerprint"]
    before = obj.ledger.last_before()
    fp_pre = obj.state_fingerprint()
    ok = obj.rollback()
    bit_exact = (before is not None and all(
        np.array_equal(obj._theta[k].view(np.uint64),
                       before[k].view(np.uint64))
        for k in obj._theta))
    return {
        "export_fingerprint": exp["fingerprint"],
        "restore_fingerprint_ok": bool(fp_ok),
        "restore_graded_keys": list(restored.verify._keys),
        "rollback_returned": bool(ok),
        "rollback_bit_exact": bool(bit_exact),
        "fingerprint_changed_by_rollback": bool(
            obj.state_fingerprint() != fp_pre),
    }


def _diag_rerun() -> dict:
    """Re-run the earlier results 189-row grid in the ENABLED wiring state."""
    g = DIAG.run_grid()
    rows = g["rows"]
    above = sum(1 for r in rows if r["at_or_above_upper_bound"])
    attains = sum(1 for r in rows if r["attains_upper_bound"])
    below = sum(1 for r in rows if r["below_upper_bound"])
    prime = sum(1 for r in rows if r["t12a_prime_hit"])
    viol = sum(1 for r in rows if not r["readout_never_expands_image"])
    cap_eq = {r["protocol"]: r["k_res"] for r in rows
              if r["K"] == r["cap"] and r["readout"] == "bit_extract"}
    gap = (round(cap_eq["explicit_code"]
                 / max(1, cap_eq["content_gated"]), 4)
           if "explicit_code" in cap_eq
           and "content_gated" in cap_eq else None)
    c_best = max(r["k_res"] for r in rows if r["c_compliant"])
    return {
        "row_count": g["row_count"],
        "n_above_upper_bound": above,
        "n_attains_upper_bound": attains,
        "n_below_upper_bound": below,
        "t12a_prime_n_hits": prime,
        "readout_image_violations": viol,
        "k_eq_cap_bit_extract": cap_eq,
        "gap_factor": gap,
        "c_compliant_best_k_res": c_best,
        "n_k_within_cap": g["n_k_within_cap"],
        "n_k_beyond_cap": g["n_k_beyond_cap"],
    }


def run_probe() -> dict:
    # ---- dual arms (pre-registered TRIVIAL_NO_CONTRAST gate) ----
    off = CFG.SimplCoreConfig().self_rewrite
    enabled_cfg = CFG.SelfRewriteConfig(enabled=True,
                                        graded_keys=GRADED_KEYS)
    arms = {
        "default_off_arm": {
            "enabled": off.enabled,
            "graded_keys": list(off.graded_keys),
            "primitive_space_size": off.primitive_space_size,
            "frozen": True,
        },
        "wired_enabled_arm": {
            "enabled": enabled_cfg.enabled,
            "graded_keys": list(enabled_cfg.graded_keys),
            "primitive_space_size": enabled_cfg.primitive_space_size,
            "from_lazy_export": WIRED_CLASS is BSR.BoundedSelfRewrite,
        },
    }

    s = _session_rounds(4)
    obj, rounds = s["obj"], s["rounds"]
    pers = _persistence_and_rollback(obj)
    diag = _diag_rerun()
    hook_ast = _hook_ast_gate()

    caps = [r["cap"] for r in rounds]
    tbs = [r["theta_bytes"] for r in rounds]
    nmax = [r["n_max"] for r in rounds]
    dres = [r["d_res_upper"] for r in rounds]
    submits = [r["counters"]["submits"] for r in rounds]
    fps = [r["state_fp"] for r in rounds]
    keysets = s["all_hook_keysets"]
    expected_keys = sorted(("candidate_fp", "primitive",
                            "frozen_space_size", "c_predicates"))

    return {
        "format": "R76_WIRING_PROBE", "version": 1, "seed": SEED,
        "q": Q, "m": M, "b": B_BITS, "bits": BITS,
        "cap": CAP, "n_max": N_MAX, "d_res_upper": D_RES_UPPER,
        "graded_keys": list(GRADED_KEYS),
        "wiring": {
            "lazy_export_branch_used": True,
            "lazy_class_module": WIRED_CLASS.__module__,
            "arch_all_has_bounded_self_rewrite": (
                "BoundedSelfRewrite" in ARCH.__all__),
            "not_a_mixer": True,
            "registry_not_polluted": "BoundedSelfRewrite" not in (
                ROOT / "simplcore/core/arch/registry.py").read_text(
                    encoding="utf-8"),
        },
        "arms": arms,
        "dual_arm_contrast": bool(
            arms["default_off_arm"]["enabled"] is False
            and arms["wired_enabled_arm"]["enabled"] is True
            and arms["wired_enabled_arm"]["graded_keys"]),
        "psi_write_fields": _psi_write_fields(),
        "arch_status_fields": sorted((
            "m", "b", "bits", "d_model", "dim", "hidden_size",
            "n_state", "precision", "state_dim", "state_dims")),
        "hook_ast": hook_ast,
        "external_scores_guard": _external_scores_guard(),
        "rounds": rounds,
        "session": {
            "n_rounds": len(rounds),
            "cap_constant": len(set(caps)) == 1,
            "theta_bytes_constant": len(set(tbs)) == 1,
            "n_max_constant": len(set(nmax)) == 1,
            "d_res_upper_constant": len(set(dres)) == 1,
            "all_c_predicates_true": all(
                r["c_predicates_all_true"] for r in rounds),
            "submits_strictly_increasing": all(
                b > a for a, b in zip(submits, submits[1:])),
            "submits_final": submits[-1],
            "withdraws_final": rounds[-1]["counters"]["withdraws"],
            "state_fp_changed": len(set(fps + [s["fp0"]])) > 1,
            "hook_keysets_constant": all(
                k == expected_keys for k in keysets),
            "hook_deterministic_all": all(
                r["hook_deterministic"] for r in rounds),
            "hook_c_predicates_all_true": all(
                r["hook_c_predicates_all_true"] for r in rounds),
            "hook_frozen_space_size": rounds[0]["hook_frozen_space_size"],
        },
        "persistence": pers,
        "diag_rerun": diag,
        "external_scores_note": (
            "_external_graded uses a fixed deterministic schedule keyed by "
            "spec sha256; NO self_score/confidence/self_reported field; "
            "PairedVerifier._FORBIDDEN guards any injection"),
        "scope": ("沿 R75 真实落地接线的纯 NumPy 结构核对；零真实 LM / "
                  "零标准 benchmark / 零 ppl / 零配对 CI / 零设备二进制 / "
                  "零 torch / 零注意力文件触碰 / 零既有源码改动"),
    }
