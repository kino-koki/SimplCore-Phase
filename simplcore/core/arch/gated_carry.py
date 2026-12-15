"""content-writable O(1) carry for the spectral mixer.

Why this module exists
----------------------
The stock SGC step is::

    y_new = a * y1 + b * y2 + c * u_t          # a = 2*rho*cos(theta), b = -rho^2

``u_t`` is already content-gated (``in_proj(h) * sigmoid(gate_proj(h))``), so
the *value written* into the state depends on the token.  But ``a``, ``b``,
``c`` and the readout ``coef`` are frozen after training: the *transition* and
the *address* are not writable.  Every token is therefore folded into the same
fixed damped-oscillator basis, which is the structural reason an O(1) state
cannot form content-distinguishable addresses.

This module adds exactly one thing: an input-dependent forget factor on the
carry, in the spirit of a gated recurrence,

    y_new = a * (lam_t * y1) + b * (lam_t * y2) + c * u_t,   lam_t in (0, 1]

with ``lam_t`` a causal function of the current token.  It is deliberately
minimal and deliberately NOT wired into ``sgc.py``:

* state is still (y1, y2), shape (M, D), independent of sequence length;
* zero KV, zero quadratic pairwise form, zero positional table;
* strictly causal (``lam_t`` sees only ``x_t``);
* ``lam == 1`` is a bitwise identity with the const-transition recurrence;
* no module in this file contains a pairwise/scaled-dot identifier, so the
  existing purity guards are untouched.

The price, registered as debt earlier results, is honest: a time-varying transition kills
the global Toeplitz kernel, so the FFT dual form no longer holds.  The training
side must become a chunked scan (see ``scan_chunked``), not an FFT.  The
streaming side is unchanged in shape and byte count.

Pure NumPy, float64, no torch, no I/O, no global RNG.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class CarryState:
    """Two carry planes, (M, D) each.  O(1) in the sequence length."""

    y1: np.ndarray
    y2: np.ndarray
    length: int = 0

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
    def restore(cls, snap: dict) -> "CarryState":
        return cls(np.asarray(snap["y1"], dtype=np.float64),
                   np.asarray(snap["y2"], dtype=np.float64),
                   int(snap["length"]))


class GatedCarry:
    """Second-order damped-oscillator carry with a writable forget gate.

    Parameters
    ----------
    d, m : channel width and number of oscillator bases.
    rho, theta : (M,) decay / frequency grids (frozen, as in SGC).
    coef : (M, D) readout (frozen).
    w_lam : (D, M) fixed random projection for the content gate.  It is NOT a
        trainable parameter in earlier results: keeping it frozen makes every experimental
        arm parameter-identical, so any difference is attributable to the
        *source* of ``lam_t`` alone.
    """

    def __init__(self, d: int, m: int, rho: np.ndarray, theta: np.ndarray,
                 coef: np.ndarray, w_lam: np.ndarray) -> None:
        self.d, self.m = int(d), int(m)
        self.rho = np.asarray(rho, dtype=np.float64).reshape(m)
        self.theta = np.asarray(theta, dtype=np.float64).reshape(m)
        self.coef = np.asarray(coef, dtype=np.float64).reshape(m, d)
        self.w_lam = np.asarray(w_lam, dtype=np.float64).reshape(d, m)
        if not np.all((self.rho > 0) & (self.rho < 1)):
            raise ValueError("rho must lie in (0, 1) for a stable carry")
        self.a = (2.0 * self.rho * np.cos(self.theta)).reshape(m, 1)
        self.b = (-(self.rho ** 2)).reshape(m, 1)
        self.c = np.sin(self.theta).reshape(m, 1)

    # -- gate sources ------------------------------------------------------
    def lam_const(self) -> np.ndarray:
        """Identity gate: bitwise returns the const-transition recurrence."""
        return np.ones(self.m, dtype=np.float64)

    def lam_content(self, x_t: np.ndarray) -> np.ndarray:
        """Causal, content-dependent.  ``x_t`` is a (D,) embedding."""
        z = np.asarray(x_t, dtype=np.float64).reshape(self.d) @ self.w_lam
        return 1.0 / (1.0 + np.exp(-z))

    def lam_position(self, t: int) -> np.ndarray:
        """Time-varying but content-independent control."""
        z = np.sin((np.arange(self.m, dtype=np.float64) + 1.0)
                   * (0.37 + 0.011 * float(t)))
        return 1.0 / (1.0 + np.exp(-z))

    def lam_random(self, rng: np.random.Generator) -> np.ndarray:
        """Time-varying, content-independent, stochastic control."""
        return rng.uniform(0.05, 1.0, size=self.m)

    # -- core recurrence ---------------------------------------------------
    def step(self, u_t: np.ndarray, st: CarryState,
             lam: np.ndarray) -> tuple[np.ndarray, CarryState]:
        """One token.  Same arithmetic order in every path (needed for 0 ULP)."""
        g = np.asarray(lam, dtype=np.float64).reshape(self.m, 1)
        u = np.asarray(u_t, dtype=np.float64).reshape(1, self.d)
        y_new = self.a * (g * st.y1) + self.b * (g * st.y2) + self.c * u
        nxt = CarryState(y_new, st.y1, st.length + 1)
        return self.readout(y_new), nxt

    def readout(self, y: np.ndarray) -> np.ndarray:
        """Frozen (M, D) readout -> (D,). Fixed address, see debt earlier results."""
        return np.einsum("md,md->d", self.coef, y)

    def init_state(self) -> CarryState:
        return CarryState(np.zeros((self.m, self.d), dtype=np.float64),
                          np.zeros((self.m, self.d), dtype=np.float64), 0)

    def scan(self, U: np.ndarray, Lam: np.ndarray,
             st: Optional[CarryState] = None) -> tuple[np.ndarray, CarryState]:
        """Whole-sequence scan.  ``U`` (L,D), ``Lam`` (L,M)."""
        st = st or self.init_state()
        L = U.shape[0]
        out = np.empty((L, self.d), dtype=np.float64)
        for t in range(L):
            out[t], st = self.step(U[t], st, Lam[t])
        return out, st

    def scan_chunked(self, U: np.ndarray, Lam: np.ndarray,
                     cuts: Sequence[int],
                     st: Optional[CarryState] = None
                     ) -> tuple[np.ndarray, CarryState]:
        """Chunked scan with explicit state hand-off between chunks.

        This is the *training-side* parallel form once the transition is
        time-varying: no global Toeplitz kernel exists, so the FFT dual is
        replaced by a scan that carries ``(y1, y2)`` across chunk boundaries.
        Bitwise agreement with :meth:`scan` is structural (identical step
        order), and is marked as a trivial invariant in the report; the
        non-trivial check is :meth:`scan_restored`.
        """
        st = st or self.init_state()
        L = U.shape[0]
        bounds = [0] + [int(c) for c in cuts if 0 < int(c) < L] + [L]
        out = np.empty((L, self.d), dtype=np.float64)
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            for t in range(lo, hi):
                out[t], st = self.step(U[t], st, Lam[t])
        return out, st

    def scan_restored(self, U: np.ndarray, Lam: np.ndarray,
                      cuts: Sequence[int]) -> np.ndarray:
        """Cross-path check: serialize/deserialize state at every chunk edge.

        A genuinely different path (state leaves the object, goes through a
        plain Python list, comes back), so a 0-ULP match is not a self-compare.
        """
        st = self.init_state()
        L = U.shape[0]
        bounds = [0] + [int(c) for c in cuts if 0 < int(c) < L] + [L]
        out = np.empty((L, self.d), dtype=np.float64)
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            if lo > 0:
                st = CarryState.restore(st.snapshot())
            for t in range(lo, hi):
                out[t], st = self.step(U[t], st, Lam[t])
        return out

    # -- accounting --------------------------------------------------------
    def state_bytes(self) -> int:
        """fp64, two carry planes.  Independent of L by construction."""
        return 2 * self.m * self.d * 8

    def param_count(self) -> int:
        """Frozen grids + frozen gate projection (gate is not learned here)."""
        return 2 * self.m + self.m * self.d + self.d * self.m

    def macs_per_step(self) -> int:
        """Two gated carries + one write + one readout, all O(M*D)."""
        return 4 * self.m * self.d + self.m * self.d


def bandwidth_ledger(d: int = 1024, layers: int = 24, batch: int = 32,
                     slots: int = 512) -> dict:
    """Infra-axis ledger for the '512 slots vs 1 vector' question.

    Honest framing: neither is a memory-capacity bottleneck at this scale.
    What differs is per-step re-read bandwidth, which multiplies by layers and
    batch.  We do NOT claim this makes zero-KV necessary.
    """
    per_vec = d * 4
    one = per_vec * layers * batch
    many = per_vec * slots * layers * batch
    return {"dtype": "fp32", "d": d, "layers": layers, "batch": batch,
            "slots": slots, "bytes_one_vector": per_vec,
            "bytes_512_slots": per_vec * slots,
            "reread_per_step_one": one, "reread_per_step_512": many,
            "ratio": slots,
            "capacity_bottleneck": False,
            "note": "bandwidth scales by layers*batch; absolute bytes remain small"}
