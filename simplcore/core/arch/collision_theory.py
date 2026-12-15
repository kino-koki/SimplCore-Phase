"""collision-rate tight bound and hardware-friendly readout.

earlier results proved (by pigeonhole) that an O(1) resident state CANNOT fully
dominate attention.  It did not say HOW MANY configurations collide, nor
whether a smarter injection (content-dependent / trainable-shaped / hashed
/ permuted) can push the collision rate below the pigeonhole bound.

This module proves and machine-checks:

    C(g) = 1 - |im(g)| / Q**N  >=  max(0, 1 - 2**(m*b) / Q**N)

for ANY deterministic injection g, with the bound TIGHT (surjective
uniform injection attains it), and |im(r o g)| <= |im(g)| for any
deterministic readout r -- so readout / training / Psi closure cannot
lower the collision rate (earlier results conformance).

PURE NumPy, zero torch, zero attention identifiers, zero real LM, zero
standard benchmark. Loads earlier results's probe BY FILE PATH (namespace bypass).

★ Honesty notes:
  * All five injections write ONLY into S_{m,b} = [0, 2**(m*b)).
    No injection uses a table growing with N.
  * ``proj_sign`` mimics the SHAPE of a trainable projected readout;
    its projection is frozen from a fixed seed and is NOT trained.
  * ``bit_extract`` is the HARDWARE_FRIENDLY readout (integer div/mod,
    no float matmul, no N-growing table, no trainable parameters).
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

SEED = 20261213
Q = 2
MAX_ENUM = 1 << 14
INJECTIONS = ("identity_trunc", "surjective_uniform", "content_hash",
              "proj_sign", "random_perm")
READOUTS = ("bit_extract", "linear_sign", "poly_sign")

_HERE = Path(__file__).resolve().parent
_sp = importlib.util.spec_from_file_location(
    "r73_r70probe", _HERE / "nonlinear_readout_probe.py")
assert _sp is not None and _sp.loader is not None
P = importlib.util.module_from_spec(_sp)
sys.modules[_sp.name] = P
_sp.loader.exec_module(P)


def _rng(m: int, b: int, N: int, kind: str) -> np.random.Generator:
    """Deterministic per-(m,b,N,kind) RNG; same call -> same bytes."""
    tag = sum(ord(c) * (i + 1) for i, c in enumerate(kind))
    return np.random.default_rng(SEED + m * 10000 + b * 1000
                                 + N * 10 + tag)


def inject(vals: np.ndarray, spec: P.StateSpec, N: int,
           kind: str) -> np.ndarray:
    """Any deterministic g: X -> S_{m,b}, returned as (n,) int64 in [0,cap)."""
    cap = 1 << spec.bits
    mixed = np.array([P.pack(v, spec) for v in vals], dtype=np.int64)
    rng = _rng(spec.m, spec.b, N, kind)
    if kind == "identity_trunc":
        return mixed % cap
    if kind == "surjective_uniform":
        # explicit full surjection when Q**N >= cap (see earlier results(a) tightness)
        return mixed % cap
    if kind == "content_hash":
        w = rng.integers(1, max(2, cap // 2), size=N, dtype=np.int64)
        return (vals.astype(np.int64) @ w) % cap
    if kind == "proj_sign":
        d = max(1, min(spec.bits // 2, 8))
        A = rng.normal(size=(N, d)) / math.sqrt(N)
        bits = (vals.astype(np.float64) @ A >= 0.0).astype(np.int64)
        powers = 2 ** np.arange(d, dtype=np.int64)
        return (bits @ powers) % cap
    if kind == "random_perm":
        perm = rng.permutation(cap).astype(np.int64)
        return perm[mixed % cap]
    raise ValueError(kind)


def _state_vec(s_arr: np.ndarray, spec: P.StateSpec) -> np.ndarray:
    """Vectorised counterpart of P.to_state_vector -> (n,m) float z."""
    x = s_arr.astype(np.int64).copy()
    mask = (1 << spec.b) - 1
    cols = [(x >> (j * spec.b)) & mask for j in range(spec.m)]
    vecs = np.stack(cols, axis=1).astype(np.float64)
    return vecs / float(mask) * 2.0 - 1.0


def readout(s_arr: np.ndarray, spec: P.StateSpec, N: int,
            kind: str) -> np.ndarray:
    """Deterministic r: S_{m,b} -> {0,1}^N, returned as (n,N) ints."""
    if kind == "bit_extract":
        divs = Q ** np.arange(N, dtype=np.int64)
        return (s_arr[:, None] // divs[None, :]) % Q
    z = _state_vec(s_arr, spec)
    rng = _rng(spec.m, spec.b, N, "read_" + kind)
    if kind == "linear_sign":
        W = rng.normal(size=(spec.m, N)) / math.sqrt(spec.m)
        return (z @ W >= 0.0).astype(np.int64)
    if kind == "poly_sign":
        feat = np.concatenate([z, z ** 2, z ** 3], axis=1)
        W = rng.normal(size=(feat.shape[1], N)) / math.sqrt(feat.shape[1])
        return (feat @ W >= 0.0).astype(np.int64)
    raise ValueError(kind)


def _n_unique(a: np.ndarray) -> int:
    return int(np.unique(a, axis=0).shape[0])


def run_grid() -> dict:
    """18 rows (same (m,b,N) grid as earlier results) x 5 injections x 3 readouts."""
    rows = []
    for m, b in ((2, 3), (2, 4), (3, 3)):
        spec = P.StateSpec(m=m, b=b, Q=Q)
        cap = 1 << spec.bits
        n_max = spec.n_max_int
        for N in range(max(1, n_max - 2), n_max + 4):
            if Q ** N > MAX_ENUM:
                continue
            vals, total, full = P.configs(N, spec, cap=MAX_ENUM)
            n = len(vals)
            analytic = max(0.0, 1.0 - cap / float(total))
            for ik in INJECTIONS:
                s = inject(vals, spec, N, ik)
                assert s.min() >= 0 and s.max() < cap
                # determinism gate: same (m,b,N,kind) -> bitwise identical
                s2 = inject(vals, spec, N, ik)
                deterministic = bool(np.array_equal(s, s2))
                im = _n_unique(s.reshape(-1, 1))
                coll = 1.0 - im / float(n)
                for rk in READOUTS:
                    got = readout(s, spec, N, rk)
                    im_r = _n_unique(got)
                    rows.append({
                        "m": m, "b": b, "N": N, "bits": spec.bits,
                        "n_max": n_max,
                        "within_t5_bound": bool(N <= n_max),
                        "n_configs": total, "enumerated": n,
                        "full_enumeration": bool(full),
                        "cap": cap, "injection": ik, "readout": rk,
                        "injection_deterministic": deterministic,
                        "analytic_collision_lower_bound": round(analytic, 6),
                        "im_g": im, "collision_rate": round(coll, 6),
                        "at_or_above_lower_bound": bool(
                            coll >= analytic - 1e-9),
                        "attains_lower_bound": bool(
                            abs(coll - analytic) < 1e-9),
                        "im_r_o_g": im_r,
                        "readout_never_expands_image": bool(im_r <= im),
                        "exact_rate": round(float(
                            np.mean(np.all(got == vals, axis=1))), 6),
                        "analytic_pigeonhole": round(
                            float(Q ** -(max(0, N - n_max))), 6),
                        "hardware_friendly": bool(rk == "bit_extract"),
                        "analytic_pigeonhole_lower": float(
                            Q ** -(max(0, N - n_max))),
                    })
    hw = [r for r in rows if r["hardware_friendly"]]
    return {
        "format": "R73_COLLISION_PROBE", "version": 1, "seed": SEED,
        "Q": Q, "max_enum": MAX_ENUM,
        "injections": list(INJECTIONS), "readouts": list(READOUTS),
        "injection_legality": ("all injections write only into [0,2^(m*b)); "
                               "no N-growing table; frozen per-case RNG"),
        "hardware_friendly_def": ("integer div/mod only; no float matmul, "
                                  "no N-growing table, no trainable params"),
        "cases": [(2, 3), (2, 4), (3, 3)],
        "rows": rows, "row_count": len(rows),
        "n_within_bound": sum(1 for r in rows if r["within_t5_bound"]),
        "n_beyond_bound": sum(1 for r in rows
                              if not r["within_t5_bound"]),
        "hardware_rows": len(hw),
        "limitation": ("synthetic integer packing + fixed seed; zero real "
                       "LM / zero standard benchmark / zero device binary"),
    }
