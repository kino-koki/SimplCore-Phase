"""self-diagnostic resolution tightness .

earlier results gave ``D <= m*b`` as an UPPER-BOUND comparison (2048 bits vs a
>=16384-bit conservative diagnostic lower bound = 8.0x) and explicitly
deferred tightness to earlier results. earlier results attaches that abstract bound to an RSI-
relevant question:

    can the O(1) resident state tell WHICH frozen improvement policy is
    currently in effect? (earlier results FrozenPrimitiveSpace K=6, earlier results's 5 meta-rules
    were swapped / persisted / verified -- but never diagnosed from state.)

The bound ``K_res <= min(K, 2^(m*b))`` is TIGHT under an explicit-code
construction, but that construction is NOT contract-C compliant (it is
self-reporting of an external constant).  Under the C-compliant
content-gated write (earlier results gated_carry semantics) the resolution falls
strictly below the bound.

PURE NumPy, zero torch, zero attention identifiers, zero real LM, zero
standard benchmark. Loads earlier results's probe BY FILE PATH (namespace bypass).

★ Honesty notes:
  * ``explicit_code`` is UPPER_BOUND_CONSTRUCTION, c_compliant=False.
    It is an analytic ceiling, NOT an architecture capability .
  * ``content_gated`` follows ``GatedCarry.step`` / ``lam_content``
    semantics: lambda_t = sigmoid(E[x_t] @ W_lambda), strategy affects the
    state ONLY through the content sequence, no explicit policy code.
  * ``frozen_transfer`` is the degenerate C-compliant control.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

SEED = 20261214
Q = 2
PROTOCOLS = ("explicit_code", "content_gated", "frozen_transfer")
READOUTS = ("bit_extract", "linear_sign", "poly_sign")
C_COMPLIANT = {"explicit_code": False,
               "content_gated": True,
               "frozen_transfer": True}
CASES = ((2, 3), (2, 4), (3, 3))
KS = (2, 4, 8, 16, 32, 64, 128)
T_STEPS = 8

_HERE = Path(__file__).resolve().parent
_sp = importlib.util.spec_from_file_location(
    "r74_r70probe", _HERE / "nonlinear_readout_probe.py")
assert _sp is not None and _sp.loader is not None
P = importlib.util.module_from_spec(_sp)
sys.modules[_sp.name] = P
_sp.loader.exec_module(P)


def _rng(m: int, b: int, K: int, tag: str) -> np.random.Generator:
    t = sum(ord(c) * (i + 1) for i, c in enumerate(tag))
    return np.random.default_rng(SEED + m * 100000 + b * 10000
                                 + K * 100 + t)


def _content_gated(pi: int, spec: P.StateSpec, K: int) -> int:
    """earlier results GatedCarry.step with lam_content; strategy only via content seq."""
    rng = _rng(spec.m, spec.b, K, "gated")
    d = 4
    E = rng.normal(size=(d, spec.m)) / math.sqrt(d)
    W = rng.normal(size=(spec.m, spec.m)) / math.sqrt(spec.m)
    # content sequence is the ONLY channel through which pi enters
    xseq = np.random.default_rng(SEED + 900000 + pi * 37 + K).normal(
        size=(T_STEPS, d))
    U = xseq @ E                       # (T, m): in_proj(h) analogue
    rho, theta, c = 0.8, 1.0, 1.0
    a = 2.0 * rho * math.cos(theta)
    bb = -rho * rho
    y1 = np.zeros(spec.m)
    y2 = np.zeros(spec.m)
    for t in range(T_STEPS):
        lam = 1.0 / (1.0 + np.exp(-np.clip(U[t] @ W, -30, 30)))
        ynew = a * (lam * y1) + bb * (lam * y2) + c * U[t]
        y2, y1 = y1, ynew
    mask = (1 << spec.b) - 1
    q = np.rint((np.clip(y1, -8.0, 8.0) + 8.0) / 16.0 * mask)
    q = np.clip(q, 0, mask).astype(np.int64)
    return int(P.from_state_vector(q, spec)) % (1 << spec.bits)


def _frozen_transfer(spec: P.StateSpec, K: int) -> int:
    """Degenerate C-compliant control: strategy does not affect state."""
    rng = _rng(spec.m, spec.b, K, "frozen")
    d = 4
    E = rng.normal(size=(d, spec.m)) / math.sqrt(d)
    xseq = rng.normal(size=(T_STEPS, d))
    U = xseq @ E
    rho, theta, c = 0.8, 1.0, 1.0
    a, bb = 2.0 * rho * math.cos(theta), -rho * rho
    y1 = np.zeros(spec.m)
    y2 = np.zeros(spec.m)
    for t in range(T_STEPS):
        ynew = a * y1 + bb * y2 + c * U[t]     # lam == 1 (frozen)
        y2, y1 = y1, ynew
    mask = (1 << spec.b) - 1
    q = np.rint((np.clip(y1, -8.0, 8.0) + 8.0) / 16.0 * mask)
    q = np.clip(q, 0, mask).astype(np.int64)
    return int(P.from_state_vector(q, spec)) % (1 << spec.bits)


def write_states(spec: P.StateSpec, K: int, protocol: str) -> list[int]:
    """w : Pi -> S_{m,b}; list of K states (one per policy)."""
    cap = 1 << spec.bits
    if protocol == "explicit_code":
        return [pi % cap for pi in range(K)]
    if protocol == "content_gated":
        return [_content_gated(pi, spec, K) for pi in range(K)]
    if protocol == "frozen_transfer":
        s = _frozen_transfer(spec, K)
        return [s] * K
    raise ValueError(protocol)


def _state_vec(s: int, spec: P.StateSpec) -> np.ndarray:
    v = P.to_state_vector(s, spec).astype(np.float64)
    mask = (1 << spec.b) - 1
    return v / float(mask) * 2.0 - 1.0


def readout(states: list[int], spec: P.StateSpec, K: int,
            kind: str) -> list[tuple[int, ...]]:
    """r : S_{m,b} -> {0,1}^L, L = ceil(log2 K)."""
    L = max(1, int(math.ceil(math.log2(K))))
    rng = _rng(spec.m, spec.b, K, "read_" + kind)
    z = np.stack([_state_vec(s, spec) for s in states])   # (K,m)
    if kind == "bit_extract":
        divs = Q ** np.arange(L, dtype=np.int64)
        sig = (np.array(states, dtype=np.int64)[:, None]
               // divs[None, :]) % Q
        return [tuple(int(v) for v in row) for row in sig]
    if kind == "linear_sign":
        W = rng.normal(size=(spec.m, L)) / math.sqrt(spec.m)
        sig = (z @ W >= 0.0).astype(np.int64)
        return [tuple(int(v) for v in row) for row in sig]
    if kind == "poly_sign":
        feat = np.concatenate([z, z ** 2, z ** 3], axis=1)
        W = rng.normal(size=(feat.shape[1], L)) / math.sqrt(feat.shape[1])
        sig = (feat @ W >= 0.0).astype(np.int64)
        return [tuple(int(v) for v in row) for row in sig]
    raise ValueError(kind)


def run_grid() -> dict:
    """3 (m,b) x 7 K x 3 protocols x 3 readouts = 189 rows."""
    rows = []
    for m, b in CASES:
        spec = P.StateSpec(m=m, b=b, Q=Q)
        cap = 1 << spec.bits
        for K in KS:
            upper = min(K, cap)
            for proto in PROTOCOLS:
                st = write_states(spec, K, proto)
                st2 = write_states(spec, K, proto)
                det = bool(st == st2)
                assert all(0 <= s < cap for s in st)
                im_w = len(set(st))
                for rk in READOUTS:
                    sig = readout(st, spec, K, rk)
                    k_res = len(set(sig))
                    rows.append({
                        "m": m, "b": b, "bits": spec.bits, "cap": cap,
                        "K": K, "upper_bound": upper,
                        "K_within_cap": bool(K <= cap),
                        "protocol": proto, "readout": rk,
                        "c_compliant": C_COMPLIANT[proto],
                        "upper_bound_construction": bool(
                            proto == "explicit_code"),
                        "write_deterministic": det,
                        "im_w": im_w, "k_res": k_res,
                        "d_res": round(math.log2(max(1, k_res)), 6),
                        "d_upper": round(math.log2(max(1, upper)), 6),
                        "at_or_above_upper_bound": bool(k_res > upper),
                        "attains_upper_bound": bool(k_res == upper),
                        "below_upper_bound": bool(k_res < upper),
                        "readout_never_expands_image": bool(
                            k_res <= im_w),
                        "t12a_prime_hit": bool(
                            C_COMPLIANT[proto] and k_res == upper
                            and K == cap),
                    })
    return {
        "format": "R74_DIAGNOSTIC_PROBE", "version": 1, "seed": SEED,
        "Q": Q, "cases": CASES, "Ks": list(KS),
        "protocols": list(PROTOCOLS), "readouts": list(READOUTS),
        "c_compliant": C_COMPLIANT,
        "upper_bound_formula": "min(K, 2^(m*b))",
        "d_bound_formula": "D_res = log2(K_res) <= m*b (T6)",
        "explicit_code_note": ("UPPER_BOUND_CONSTRUCTION, c_compliant=False; "
                               "analytic ceiling, NOT architecture "
                               "capability (S85)"),
        "content_gated_note": ("R66 GatedCarry.step / lam_content semantics; "
                               "strategy enters ONLY via content sequence"),
        "rows": rows, "row_count": len(rows),
        "n_k_within_cap": sum(1 for r in rows if r["K_within_cap"]),
        "n_k_beyond_cap": sum(1 for r in rows if not r["K_within_cap"]),
        "limitation": ("synthetic integer packing + fixed seed; zero real "
                       "LM / zero standard benchmark / zero device binary"),
    }
