"""content-writable O(1) transition AND address for the spectral carry.

earlier results opened only the transition (a time-varying forget gate) and found it made
the shallow pointer WORSE (0.2500 -> 0.1593).  Its open hypothesis was that
the dividing line is a *pair*: writable transition + writable readout address.

This module opens the second half::

    y_new = a * (lam_t * y1) + b * (lam_t * y2) + c * u_t # as in earlier results
    nxt_t  = einsum("md,bmd->bd", coef, y_new * alpha_t)          # NEW

``alpha_t`` is an input-dependent per-oscillator readout gain.  It is applied
to the STATE side (not to ``coef``) on purpose: multiplying by exactly 1.0 is
bitwise identity in fp64, so ``alpha == 1`` reproduces earlier results's frozen-readout
``einsum("md,bmd->bd", coef, y_new)`` bit for bit.  That is the cross-round
regression anchor (contract P1).

Still O(1) in the sequence length: state is (y1, y2), each (M, D).  Zero KV,
zero quadratic pairwise form, zero positional table, zero L-growing cache.
Strictly causal (both gates see only ``x_t``).  The gate projection ``W`` is
FROZEN (not trained) so every arm is parameter-identical; the only learned
object in the probe is the linear head.  See debt G14.

Pure NumPy, float64, no torch, no I/O, no global RNG.
"""
from __future__ import annotations

import hashlib
from typing import Optional, Sequence

import numpy as np


class AddressState:
    """Two carry planes (M, D) each, plus a step counter.  O(1) in L.

    A plain class (not a dataclass) so the module can be loaded by file path
    without ``sys.modules`` registration (earlier results namespace bypass, see earlier results).
    """

    __slots__ = ("y1", "y2", "length")

    def __init__(self, y1: np.ndarray, y2: np.ndarray, length: int = 0):
        self.y1 = y1
        self.y2 = y2
        self.length = int(length)

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(str(self.length).encode("ascii"))
        h.update(self.y1.tobytes())
        h.update(self.y2.tobytes())
        return h.hexdigest()

    def snapshot(self) -> dict:
        return {"length": int(self.length),
                "y1": self.y1.tolist(), "y2": self.y2.tolist()}

    @classmethod
    def restore(cls, snap: dict) -> "AddressState":
        return cls(np.asarray(snap["y1"], dtype=np.float64),
                   np.asarray(snap["y2"], dtype=np.float64),
                   int(snap["length"]))


class AddressableCarry:
    """Second-order carry with a writable transition and a writable address.

    Parameters
    ----------
    d, m : channel width and number of oscillator bases.
    rho, theta : (M,) frozen decay / frequency grids.
    coef : (M, D) frozen readout.
    w : (D, 2M) FROZEN gate projection.  Both halves exist in EVERY arm so
        that the arms are parameter-identical; only the *source* of the gates
        varies.  ``z = x @ w`` -> ``lam = sigmoid(z[:M])``,
        ``alpha = 2*sigmoid(z[M:])``.
    """

    def __init__(self, d: int, m: int, rho: np.ndarray, theta: np.ndarray,
                 coef: np.ndarray, w: np.ndarray) -> None:
        self.d, self.m = int(d), int(m)
        self.rho = np.asarray(rho, dtype=np.float64).reshape(m)
        self.theta = np.asarray(theta, dtype=np.float64).reshape(m)
        self.coef = np.asarray(coef, dtype=np.float64).reshape(m, d)
        self.w = np.asarray(w, dtype=np.float64).reshape(d, 2 * m)
        if not np.all((self.rho > 0) & (self.rho < 1)):
            raise ValueError("rho must lie in (0, 1) for a stable carry")
        self.a = (2.0 * self.rho * np.cos(self.theta)).reshape(m, 1)
        self.b = (-(self.rho ** 2)).reshape(m, 1)
        self.c = np.sin(self.theta).reshape(m, 1)

    # -- gate sources ------------------------------------------------------
    def z_of(self, x: np.ndarray) -> np.ndarray:
        """(..., 2M) frozen projection of the CURRENT token only (causal)."""
        return np.asarray(x, dtype=np.float64) @ self.w

    @staticmethod
    def sigmoid(v: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-v))

    def gates_split(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Two independent halves of z -> (lam, alpha). earlier results core arm."""
        z = self.z_of(x)
        return self.sigmoid(z[..., :self.m]), 2.0 * self.sigmoid(z[..., self.m:])

    def gates_shared(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Both gates from the SAME half of z (de-correlation control)."""
        z = self.z_of(x)[..., :self.m]
        return self.sigmoid(z), 2.0 * self.sigmoid(z)

    def gates_trans_only(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """earlier results anchor: writable transition, address frozen at 1."""
        z = self.z_of(x)[..., :self.m]
        return self.sigmoid(z), np.ones_like(z)

    def gates_addr_only(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Address writable, transition frozen at 1."""
        z = self.z_of(x)[..., self.m:]
        return np.ones_like(z), 2.0 * self.sigmoid(z)

    @staticmethod
    def gates_const(m: int) -> tuple[np.ndarray, np.ndarray]:
        return np.ones(m, dtype=np.float64), np.ones(m, dtype=np.float64)

    def gates_position(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        """Time-varying, content-independent control."""
        k = np.arange(self.m, dtype=np.float64) + 1.0
        lam = 1.0 / (1.0 + np.exp(-np.sin(k * (0.37 + 0.011 * float(t)))))
        alpha = 2.0 / (1.0 + np.exp(-np.cos(k * (0.29 + 0.013 * float(t)))))
        return lam, alpha

    # -- core recurrence ---------------------------------------------------
    def step(self, u_t: np.ndarray, st: AddressState,
             lam: np.ndarray, alpha: np.ndarray
             ) -> tuple[np.ndarray, AddressState]:
        """One token.  Identical arithmetic order in every path (0 ULP)."""
        g = np.asarray(lam, dtype=np.float64).reshape(self.m, 1)
        q = np.asarray(alpha, dtype=np.float64).reshape(self.m, 1)
        u = np.asarray(u_t, dtype=np.float64).reshape(1, self.d)
        y_new = self.a * (g * st.y1) + self.b * (g * st.y2) + self.c * u
        # Single-sample path (B=1): 2-D einsum.  The batch-vectorised probe
        # uses "md,bmd->bd"; both reduce over the SAME m axis in the same
        # order, and alpha on the STATE side keeps q==1 a bitwise identity.
        out = np.einsum("md,md->d", self.coef, y_new * q)
        return out, AddressState(y_new, st.y1, st.length + 1)

    def init_state(self) -> AddressState:
        z = np.zeros((self.m, self.d), dtype=np.float64)
        return AddressState(z, z.copy(), 0)

    def scan(self, U: np.ndarray, Lam: np.ndarray, Alpha: np.ndarray,
             st: Optional[AddressState] = None
             ) -> tuple[np.ndarray, AddressState]:
        """Whole-sequence scan.  U (L,D), Lam/Alpha (L,M)."""
        st = st or self.init_state()
        L = U.shape[0]
        out = np.empty((L, self.d), dtype=np.float64)
        for t in range(L):
            out[t], st = self.step(U[t], st, Lam[t], Alpha[t])
        return out, st

    def scan_chunked(self, U: np.ndarray, Lam: np.ndarray, Alpha: np.ndarray,
                     cuts: Sequence[int],
                     st: Optional[AddressState] = None
                     ) -> tuple[np.ndarray, AddressState]:
        """Chunked scan with explicit state hand-off (earlier results training-side form).

        Marked as a TRIVIAL invariant in the report: same step order, so 0 ULP
        is structural, not evidence.  Discriminating power comes from the
        multi-arm comparison and the cross-path restore below.
        """
        st = st or self.init_state()
        L = U.shape[0]
        bounds = [0] + [int(c) for c in cuts if 0 < int(c) < L] + [L]
        out = np.empty((L, self.d), dtype=np.float64)
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            for t in range(lo, hi):
                out[t], st = self.step(U[t], st, Lam[t], Alpha[t])
        return out, st

    def scan_restored(self, U: np.ndarray, Lam: np.ndarray, Alpha: np.ndarray,
                      cuts: Sequence[int]) -> np.ndarray:
        """Cross-path: serialize/deserialize state at every chunk edge."""
        st = self.init_state()
        L = U.shape[0]
        bounds = [0] + [int(c) for c in cuts if 0 < int(c) < L] + [L]
        out = np.empty((L, self.d), dtype=np.float64)
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            if lo > 0:
                st = AddressState.restore(st.snapshot())
            for t in range(lo, hi):
                out[t], st = self.step(U[t], st, Lam[t], Alpha[t])
        return out

    # -- accounting --------------------------------------------------------
    def state_bytes(self) -> int:
        """fp64, two carry planes.  Independent of L by construction."""
        return 2 * self.m * self.d * 8

    def frozen_param_count(self) -> int:
        """rho, theta, coef, w — all frozen in earlier results (debt earlier results)."""
        return 2 * self.m + self.m * self.d + self.d * 2 * self.m

    def macs_per_step(self) -> int:
        return 4 * self.m * self.d + self.m * self.d + self.m * self.d
