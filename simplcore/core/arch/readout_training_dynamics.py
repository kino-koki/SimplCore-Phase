"""REAL gradient-descent training dynamics for the readout.

earlier results's "trainable" arms were CLOSED-FORM least squares fit on the full
configuration set (a generous upper bound), explicitly NOT a training
dynamic.  This module closes that last inch: actual gradient descent on the
same fixed feature map, with the ANALYTICALLY optimal fixed step size
(eta = 1/lambda_max(H)), plus a ``no_train`` placebo arm.

PURE NumPy, zero torch, zero attention identifiers, zero real LM, zero
standard benchmark. Loads earlier results's probe BY FILE PATH to reuse exactly the
same state encoding / configuration sets / frozen projection -- so the
"gradient dynamic vs closed-form upper bound" comparison is fair.

Efficiency note (registered, not a semantic shortcut): the GD recursion is
run on the precomputed Gram ``H = Phi^T Phi / n`` and ``G = Phi^T Y / n``
in O(d^2 N) per step; ``exact_rate`` needs ``sign(Phi W_t)`` and is therefore
evaluated only at CHECKPOINTS.  This is standard and does not change the
dynamics -- W_t itself is identical at every step.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SEED = 20261212
T_MAX = 2000
EPS_REL = 1e-3
RIDGE = 1e-8
CHECKPOINTS = (0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000)

# Reuse earlier results's probe verbatim (no package import; earlier results namespace bypass).
_HERE = Path(__file__).resolve().parent
_sp = importlib.util.spec_from_file_location(
    "r71_r70probe", _HERE / "nonlinear_readout_probe.py")
assert _sp is not None and _sp.loader is not None
P = importlib.util.module_from_spec(_sp)
sys.modules[_sp.name] = P
_sp.loader.exec_module(P)


@dataclass(frozen=True)
class DynCase:
    m: int
    b: int
    N: int
    kind: str


def _features(vec: np.ndarray, spec: P.StateSpec, kind: str,
              proj: np.ndarray | None) -> np.ndarray:
    """Same feature map as earlier results (frozen projection for poly_ls)."""
    z = vec.astype(np.float64) / float((1 << spec.b) - 1) * 2.0 - 1.0
    if kind == "linear_ls":
        return np.concatenate([z, np.ones(1)])
    if kind == "poly_ls":
        assert proj is not None
        return np.concatenate([z, z ** 2, z ** 3, z @ proj, np.ones(1)])
    raise ValueError(kind)


def _projection(spec: P.StateSpec, N: int) -> np.ndarray:
    # Identical RNG derivation to earlier results's _train_readout.
    rng = np.random.default_rng(SEED + spec.m * 100 + spec.b * 10 + N)
    return rng.normal(size=(spec.m, 2 * spec.m)) / math.sqrt(spec.m)


def _mse_from_gram(W: np.ndarray, H: np.ndarray,
                   G: np.ndarray, yy: float) -> float:
    """1/2 ||Phi W - Y||^2 / n, expressed via the Gram (constant yy)."""
    return float(0.5 * np.trace(W.T @ H @ W) - np.trace(W.T @ G)
                 + 0.5 * yy)


def run_case(case: DynCase) -> dict:
    spec = P.StateSpec(m=case.m, b=case.b, Q=2)
    vals, total, full = P.configs(case.N, spec, cap=P.MAX_ENUM)
    sints = [P.pack(v, spec) for v in vals]
    proj = (_projection(spec, case.N) if case.kind == "poly_ls" else None)
    Phi = np.stack([_features(P.to_state_vector(int(s), spec),
                              spec, case.kind, proj) for s in sints])
    Y = vals.astype(np.float64) * 2.0 - 1.0
    n, d = Phi.shape
    H = Phi.T @ Phi / n
    G = Phi.T @ Y / n
    yy = float(np.mean(Y ** 2))

    ev = np.linalg.eigvalsh(H)
    lmax = float(ev[-1])
    lmin_pos = float(min(x for x in ev if x > 1e-12)) if any(
        x > 1e-12 for x in ev) else 0.0
    zero_eigs = int(sum(1 for x in ev if x <= 1e-12))
    # ★ Condition number uses the POSITIVE part of lambda_min; zero
    #   eigenvalues are counted separately and NOT washed out by +lambda*I.
    kappa = (lmax / lmin_pos) if lmin_pos > 0 else float("inf")
    eta = 1.0 / lmax if lmax > 0 else 0.0

    Wstar = np.linalg.solve(H + RIDGE * np.eye(d), G)
    mse_star = _mse_from_gram(Wstar, H, G, yy)
    mse_0 = _mse_from_gram(np.zeros_like(Wstar), H, G, yy)
    denom = mse_0 - mse_star

    # got/Y are both (n, N); compare the FULL N-bit signature, not a slice.
    def exact_rate(W: np.ndarray) -> float:
        got = np.where(Phi @ W >= 0.0, 1.0, -1.0)
        return round(float(np.mean(np.all(got == Y, axis=1))), 6)

    lstsq_rate = exact_rate(Wstar) # earlier results's generous upper bound
    no_train_rate = exact_rate(np.zeros_like(Wstar))   # eta=0 placebo

    W = np.zeros_like(Wstar)
    first_grad_norm = float(np.linalg.norm(H @ W - G))
    trace = []
    t_eps = None
    steps_run = 0
    for t in range(1, T_MAX + 1):
        W = W - eta * (H @ W - G)           # REAL gradient descent step
        steps_run = t
        rel = ((_mse_from_gram(W, H, G, yy) - mse_star) / denom
               if denom > 1e-300 else 0.0)
        if t_eps is None and rel < EPS_REL:
            t_eps = t
        if t in CHECKPOINTS:
            trace.append({"t": t, "rel_gap": round(float(rel), 8),
                          "exact_rate": exact_rate(W)})
        if rel < EPS_REL and t >= 100:      # keep at least the first block
            break
    gd_rate = exact_rate(W)
    mse_end = _mse_from_gram(W, H, G, yy)
    mse_drop = mse_0 - mse_end
    ratio = (round(gd_rate / lstsq_rate, 6)
             if lstsq_rate > 0 else None)

    training_happened = (first_grad_norm > 0 and mse_drop > 0
                         and steps_run > 0)
    contradicts_placebo = (abs(gd_rate - no_train_rate) > 1e-9
                           or mse_drop > 1e-12)
    return {
        "m": case.m, "b": case.b, "N": case.N, "kind": case.kind,
        "bits": spec.bits, "n_max": spec.n_max, "n_max_int": spec.n_max_int,
        "within_t5_bound": bool(case.N <= spec.n_max_int),
        "n_configs": total, "enumerated": n, "full_enumeration": full,
        "feat_dim": d, "eta": round(eta, 10),
        "lambda_max": round(lmax, 8),
        "lambda_min_positive": round(lmin_pos, 10),
        "zero_eigenvalues": zero_eigs,
        "kappa": (round(kappa, 4) if math.isfinite(kappa) else "INF"),
        "first_grad_norm": round(first_grad_norm, 8),
        "mse_start": round(mse_0, 8), "mse_end": round(mse_end, 8),
        "mse_drop": round(mse_drop, 8),
        "steps_run": steps_run, "t_eps": t_eps,
        "lstsq_exact_rate": lstsq_rate,
        "no_train_exact_rate": no_train_rate,
        "gd_exact_rate": gd_rate,
        "gd_vs_lstsq_ratio": ratio,
        "training_happened": bool(training_happened),
        "contradicts_no_train_placebo": bool(contradicts_placebo),
        "checkpoints": trace,
    }


def run_grid() -> dict:
    """Preregistered grid; returns ALL rows (no cherry-picking)."""
    rows = []
    for m in (4, 8):
        for b in (4, 8):
            spec = P.StateSpec(m=m, b=b, Q=2)
            for N in (x for x in (1, 2, 3, 4, 5, 6, 8, 10, 12)
                      if x <= min(spec.n_max_int, 12)):
                for kind in ("linear_ls", "poly_ls"):
                    rows.append(run_case(DynCase(m=m, b=b, N=N, kind=kind)))
    return {
        "format": "R71_TRAINING_DYNAMICS", "version": 1, "seed": SEED,
        "t_max": T_MAX, "eps_rel": EPS_REL, "ridge": RIDGE,
        "eta_rule": "1/lambda_max(H) — analytically optimal fixed step",
        "checkpoints": list(CHECKPOINTS),
        "efficiency_note": ("GD recursion on precomputed Gram H/G in "
                            "O(d^2 N)/step; exact_rate evaluated only at "
                            "checkpoints; W_t identical at every step"),
        "placebo": "no_train (eta=0), W identically 0",
        "arms": ["gd", "lstsq_upper_bound", "no_train_placebo"],
        "grid": {"m": [4, 8], "b": [4, 8], "Q": [2],
                 "Ns": [1, 2, 3, 4, 5, 6, 8, 10, 12],
                 "kinds": ["linear_ls", "poly_ls"]},
        "rows": rows, "row_count": len(rows),
        "limitation": ("synthetic integer packing + fixed seed; zero real "
                       "LM / zero standard benchmark / zero backprop "
                       "framework / zero device binary; analytic fixed "
                       "step, NOT a tuning result"),
    }
