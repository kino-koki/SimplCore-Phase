"""feasibility probe for NONLINEAR readout of an O(1) state.

earlier results proved earlier results (pigeonhole): distinguishing N bindings with alphabet Q in a
state of m dimensions x b bits requires ``N <= m*b/log2(Q)``. The earlier results(b)
counterexample used an INTEGER div/mod readout, a *constructive existence*
proof. earlier results asks the preregistered engineering question :

    can a TRAINABLE smooth readout reach that bound, and does bit extraction
    survive finite-precision quantization?

This module is PURE NumPy, zero torch, zero attention identifiers, zero
real LM, zero standard benchmark.  Everything is synthetic with a fixed seed.
The "trainable" arms use CLOSED-FORM least squares (lstsq), NOT backprop,
and are explicitly labelled as such.

State representation: an element of S_{m,b}, i.e. m dimensions each in
[0, 2^b). Its integer repacking ``s_int`` holds m*b bits, so earlier results's bound
``N_max = m*b`` for Q=2 is exactly the number of available bits.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

SEED = 20261212
MAX_ENUM = 1 << 12          # cap on enumerating Q**N configurations
NOISE_EPS = None            # per-case: half an LSB of b-bit precision


@dataclass(frozen=True)
class StateSpec:
    m: int
    b: int
    Q: int = 2

    @property
    def bits(self) -> int:
        return self.m * self.b

    @property
    def n_max(self) -> float:
        return self.m * self.b / math.log2(self.Q)

    @property
    def n_max_int(self) -> int:
        return int(math.floor(self.n_max + 1e-12))


def pack(vals: np.ndarray, spec: StateSpec) -> int:
    """Injective mixed-radix packing (the earlier results(b) construction)."""
    s = 0
    mult = 1
    for v in vals:
        s += int(v) * mult
        mult *= spec.Q
    return s


def to_state_vector(s_int: int, spec: StateSpec) -> np.ndarray:
    """Split the m*b-bit integer into m dimensions of b bits each."""
    out = np.zeros(spec.m, dtype=np.int64)
    x = s_int
    for j in range(spec.m):
        out[j] = x & ((1 << spec.b) - 1)
        x >>= spec.b
    return out


def from_state_vector(vec: np.ndarray, spec: StateSpec) -> int:
    x = 0
    for j, d in enumerate(vec):
        x += int(d) << (j * spec.b)
    return x


def ideal_int_readout(s_int: int, N: int, spec: StateSpec) -> tuple[int, ...]:
    """NONLINEAR integer div/mod readout (constructive earlier results(b) existence)."""
    out = []
    x = s_int
    for _ in range(N):
        out.append(x % spec.Q)
        x //= spec.Q
    return tuple(out)


def configs(N: int, spec: StateSpec, cap: int = MAX_ENUM):
    """Enumerate Q**N binding configurations, or a deterministic sample."""
    total = spec.Q ** N
    if total <= cap:
        idx = np.arange(total, dtype=np.int64)
        full = True
    else:
        rng = np.random.default_rng(SEED + N)
        idx = np.sort(rng.choice(total, size=cap, replace=False))
        full = False
    vals = np.stack(
        [(idx // (spec.Q ** i)) % spec.Q for i in range(N)], axis=1
    ).astype(np.int64)
    return vals, int(total), full


def _features(vec: np.ndarray, spec: StateSpec, kind: str,
              P: np.ndarray | None = None) -> np.ndarray:
    """Feature map phi(s) for the TRAINABLE smooth-readout arms.

    ``P`` is a FROZEN projection generated once per (spec, N, kind).  The
    first draft regenerated it from a live RNG inside the readout closure,
    so train-time and read-time feature maps differed — that would have
    produced a meaningless random result.  Frozen here.
    """
    z = vec.astype(np.float64) / float((1 << spec.b) - 1) * 2.0 - 1.0
    if kind == "linear_ls":
        return np.concatenate([z, np.ones(1)])
    if kind == "poly_ls":
        assert P is not None
        proj = z @ P
        return np.concatenate([z, z ** 2, z ** 3, proj, np.ones(1)])
    raise ValueError(kind)


def _train_readout(spec: StateSpec, N: int, kind: str,
                   vals: np.ndarray) -> Callable[[int], tuple[int, ...]]:
    """Closed-form least-squares fit of w_i so that <w_i, phi(s)> ~ v_i.

    This is the "trainable" arm: fitting on the FULL configuration set
    (a generous upper bound on what training could achieve), then reading
    out by rounding/clipping.  NOT backprop, NOT a training dynamic.
    """
    rng = np.random.default_rng(SEED + spec.m * 100 + spec.b * 10 + N)
    P = (rng.normal(size=(spec.m, 2 * spec.m)) / math.sqrt(spec.m)
         if kind == "poly_ls" else None)
    sints = np.array([pack(v, spec) for v in vals], dtype=np.int64)
    Phi = np.stack([_features(to_state_vector(int(s), spec), spec, kind, P)
                    for s in sints])
    Y = vals.astype(np.float64) * 2.0 - 1.0      # Q=2 -> {-1,+1}
    # lstsq per output coordinate with a tiny ridge for numerical stability
    G = Phi.T @ Phi + 1e-8 * np.eye(Phi.shape[1])
    W = np.linalg.solve(G, Phi.T @ Y)            # (d_feat, N)
    feat_dim = int(Phi.shape[1])
    param_count = int(W.size)

    def readout(s_int: int) -> tuple[int, ...]:
        z = _features(to_state_vector(s_int, spec), spec, kind, P)
        a = z @ W
        return tuple(int(1 if x >= 0.0 else 0) for x in a[:N])

    readout.param_count = param_count       # type: ignore[attr-defined]
    readout.feat_dim = feat_dim             # type: ignore[attr-defined]
    return readout


def _hash_readout(spec: StateSpec, N: int, H: int) -> Callable[
        [int], tuple[int, ...]]:
    """Frozen hash-bucket readout; A/c from the fixed seed.

    ``H`` is FIXED by (m,b) and does NOT grow with N (unlike a lookup table
    of size Q**N, which would leave the O(1) state class).  ``W`` is a
    readout-side table with H*N entries — its size DOES grow with N, and
    that is registered as an external resource, not resident state.
    """
    rng = np.random.default_rng(SEED + 777 + N)
    A = int(rng.integers(1, 1 << 20))
    c = int(rng.integers(0, 1 << 20))
    W = rng.integers(0, spec.Q, size=(H, N))

    def readout(s_int: int) -> tuple[int, ...]:
        row = W[(s_int * A + c) % H]
        return tuple(int(x) for x in row[:N])

    readout.param_count = int(W.size)       # type: ignore[attr-defined]
    readout.feat_dim = H                    # type: ignore[attr-defined]
    return readout


def _quantize_noise(vec: np.ndarray, spec: StateSpec,
                    rng: np.random.Generator, lsbs: float = 0.5) -> np.ndarray:
    """Finite-precision loss: perturb each dimension by U(-eps,eps) where
    eps = lsbs/denom in normalized [0,1] units, then re-quantize to b bits.

    ★ FINDING : with ``lsbs=0.5`` and an integer-lattice state this is
    an IDENTITY — half an LSB cannot leave the quantization cell, so the
    "noise" is silently removed by ``rint``.  A green result on that arm is
    a TRIVIAL PASS, not evidence that bit extraction is noise-robust.
    ``lsbs=1.0`` is the NON-TRIVIAL arm: one full LSB can flip adjacent
    cells with nonzero probability.

    This is an INJECTED precision-loss model, not measured hardware noise.
    """
    denom = float((1 << spec.b) - 1)
    z = vec.astype(np.float64) / denom
    eps = lsbs / denom
    z = z + rng.uniform(-eps, eps, size=spec.m)
    return np.clip(np.rint(z * denom), 0, (1 << spec.b) - 1).astype(np.int64)


def evaluate(spec: StateSpec, N: int) -> dict:
    """Return per-arm distinguishability / collision data for one (m,b,N)."""
    vals, total, full = configs(N, spec)
    sints = [pack(v, spec) for v in vals]
    within_bound = N <= spec.n_max_int

    rng = np.random.default_rng(SEED + spec.m * 1000 + spec.b * 100 + N)
    noisy, noisy1 = {}, {}
    for s in sints:
        v0 = to_state_vector(s, spec)
        noisy[s] = from_state_vector(
            _quantize_noise(v0, spec, rng, lsbs=0.5), spec)
        noisy1[s] = from_state_vector(
            _quantize_noise(v0, spec, rng, lsbs=1.0), spec)
    # How often did the 0.5-LSB arm actually change ANY state dimension?
    trivial_changed = sum(1 for s in sints if noisy[s] != s)

    arms: dict[str, Callable[[int], tuple[int, ...]]] = {
        "ideal_int": lambda s: ideal_int_readout(s, N, spec),
        "linear_ls": _train_readout(spec, N, "linear_ls", vals),
        "poly_ls": _train_readout(spec, N, "poly_ls", vals),
        # H is a function of (m,b) ONLY, deliberately not Q**N.
        "hash_bucket": _hash_readout(spec, N, H=1 << min(spec.bits, 12)),
        "noisy_int": lambda s: ideal_int_readout(noisy[s], N, spec),
        "noisy_int_1lsb": lambda s: ideal_int_readout(noisy1[s], N, spec),
    }

    out = {}
    for name, fn in arms.items():
        sigs = [fn(s) for s in sints]
        uniq = len(set(sigs))
        exact = sum(1 for v, g in zip(vals, sigs)
                    if tuple(int(x) for x in v) == g)
        out[name] = {
            "unique_signatures": uniq,
            "param_count": int(getattr(fn, "param_count", 0)),
            "feat_dim": int(getattr(fn, "feat_dim", 0)),
            "n_configs": total,
            "enumerated": len(sigs),
            "full_enumeration": full,
            "fully_distinguishable": bool(uniq == total) if full else None,
            "exact_recovery": exact,
            "exact_rate": round(exact / len(sigs), 6),
            "collision_rate": round(1.0 - uniq / len(sigs), 6),
        }
    return {
        "m": spec.m, "b": spec.b, "Q": spec.Q, "N": N,
        "bits": spec.bits, "n_max": spec.n_max, "n_max_int": spec.n_max_int,
        "within_t5_bound": bool(within_bound),
        "n_configs": total, "full_enumeration": full,
        "half_lsb_states_changed": trivial_changed,
        "half_lsb_is_trivial": trivial_changed == 0,
        "arms": out,
    }


def run_grid() -> dict:
    """Preregistered grid; returns ALL rows (no cherry-picking)."""
    rows = []
    for m in (4, 8):
        for b in (4, 8):
            spec = StateSpec(m=m, b=b, Q=2)
            # N up to min(n_max, 12) to keep Q**N enumerable
            ns = [n for n in (1, 2, 3, 4, 5, 6, 8, 10, 12)
                  if n <= min(spec.n_max_int, 12)]
            for N in ns:
                rows.append(evaluate(spec, N))
    return {
        "format": "R70_G18_PROBE", "version": 1, "seed": SEED,
        "max_enum": MAX_ENUM,
        "arms": ["ideal_int", "linear_ls", "poly_ls", "hash_bucket",
                 "noisy_int", "noisy_int_1lsb"],
        "trainable_arms": ["linear_ls", "poly_ls"],
        "training_note": ("closed-form least-squares fit on the full "
                          "configuration set (generous upper bound); "
                          "NOT backprop / NOT a training dynamic"),
        "noise_note": ("injected precision-loss model, NOT measured "
                       "hardware noise; noisy_int (0.5 LSB) is a TRIVIAL "
                       "PASS control (identity on an integer lattice), "
                       "noisy_int_1lsb (1.0 LSB) is the non-trivial arm"),
        "rows": rows, "row_count": len(rows),
        "grid": {"m": [4, 8], "b": [4, 8], "Q": [2],
                 "Ns": [1, 2, 3, 4, 5, 6, 8, 10, 12]},
    }
