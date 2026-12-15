"""NumPy reference backend = frozen numerical oracle.

The core object is a *bank of damped-oscillator (biquad) spectral filters*.
Each section has transfer function

    H_k(z) = c_k * (1 - z_k z^-1) / (1 + 2 r_k cos(w_k) z^-1 + r_k^2 z^-2)

with 0 < r_k < 1. Because H_k is rational, the SAME operator has two exact
implementations:

  training  : one rfft/irfft linear convolution  -> O(L log L)
  streaming : a 2nd-order recursion with 4K scalars of state -> O(1)

No positional embedding is needed: the phase/decay of the poles encodes
position intrinsically, and the filter is strictly causal.
"""
from __future__ import annotations

import math
import numpy as np

Array = np.ndarray


def next_fast_len(n: int) -> int:
    try:
        from scipy.fft import next_fast_len as f
        return int(f(n, real=True))
    except Exception:
        m = 1
        while m < n:
            m *= 2
        return m


def pole_params(r: Array, w: Array, c: Array, z: Array):
    """Return (b0,b1,b2,a1,a2), each shape (K,C) or broadcastable."""
    a1 = -2.0 * r * np.cos(w)
    a2 = r * r
    b0 = c
    b1 = -z * c
    b2 = np.zeros_like(c)
    return b0, b1, b2, a1, a2


def effective_tail(r: Array, eps: float, cap: int) -> int:
    rmax = float(np.min([np.max(r), 0.999999]))
    if rmax <= 0.0:
        return 4
    t = int(math.ceil(math.log(max(eps, 1e-16)) / math.log(rmax))) + 3
    return max(4, min(cap, t))


def _biquad_impulse(p: dict, k: int, T: int) -> Array:
    """Impulse response of section k, shape (T, C)."""
    b0, b1, b2, a1, a2 = pole_params(p["r"], p["w"], p["c"], p["z"])
    C = b0.shape[1]
    h = np.zeros((T, C), dtype=np.float64)
    y1 = np.zeros(C, dtype=np.float64)
    y2 = np.zeros(C, dtype=np.float64)
    for t in range(T):
        d0 = 1.0 if t == 0 else 0.0
        d1 = 1.0 if t == 1 else 0.0
        y = (b0[k] * d0 + b1[k] * d1 + b2[k] * 0.0
             - a1[k] * y1 - a2[k] * y2)
        h[t] = y
        y2, y1 = y1, y
    return h


def total_impulse(p: dict, T: int) -> Array:
    """Parallel bank = sum of section impulses, shape (T, C)."""
    h = np.zeros((T, p["c"].shape[1]), dtype=np.float64)
    for k in range(p["c"].shape[0]):
        h += _biquad_impulse(p, k, T)
    return h


def causal_spectral_conv(X: Array, p: dict, chunk_size: int = 0,
                         tail_eps: float = 1e-7, tail: int | None = None) -> Array:
    """Strictly-causal spectral convolution, O(L log L).

    X: (L, C). Returns (L, C). With tail=L the result is *exactly* the
    streaming recursion (up to floating point round-off).
    """
    X = np.asarray(X, dtype=np.float64)
    L, C = X.shape
    q = {k: np.asarray(v, dtype=np.float64) for k, v in p.items()}
    if tail is None:
        tail = effective_tail(q["r"], tail_eps, L)
    H = total_impulse(q, tail)

    if chunk_size and 0 < chunk_size < L:
        B = int(chunk_size)
        nfft = next_fast_len(B + tail - 1)
        Hf = np.fft.rfft(H, n=nfft, axis=0)
        out = np.zeros((L, C), dtype=np.float64)
        for s in range(0, L, B):
            xb = X[s:s + B]
            yb = np.fft.irfft(np.fft.rfft(xb, n=nfft, axis=0) * Hf,
                              n=nfft, axis=0)
            e = min(L, s + len(yb))
            out[s:e] += yb[:e - s]
        return out.astype(X.dtype)

    nfft = next_fast_len(L + tail - 1)
    Y = np.fft.irfft(np.fft.rfft(X, n=nfft, axis=0)
                     * np.fft.rfft(H, n=nfft, axis=0), n=nfft, axis=0)[:L]
    return Y.astype(X.dtype)


class BiquadStream:
    """O(1)-state causal filter. State = 4*K*C scalars, independent of L."""

    __slots__ = ("p", "x1", "x2", "y1", "y2")

    def __init__(self, p: dict):
        q = {k: np.asarray(v, dtype=np.float64) for k, v in p.items()}
        self.p = q
        K, C = q["c"].shape
        z = np.zeros((K, C), dtype=np.float64)
        self.x1, self.x2, self.y1, self.y2 = z.copy(), z.copy(), z.copy(), z.copy()

    def step(self, x_t: Array) -> Array:
        b0, b1, b2, a1, a2 = pole_params(self.p["r"], self.p["w"],
                                          self.p["c"], self.p["z"])
        xt = np.broadcast_to(np.asarray(x_t, dtype=np.float64), b0.shape)
        y = b0 * xt + b1 * self.x1 + b2 * self.x2 - a1 * self.y1 - a2 * self.y2
        self.x2, self.x1 = self.x1, xt
        self.y2, self.y1 = self.y1, y
        return y.sum(axis=0)

    def state_nbytes(self) -> int:
        return sum(a.nbytes for a in (self.x1, self.x2, self.y1, self.y2))


def make_pole_params(K: int, C: int, seed: int = 0,
                     r_range=(0.45, 0.92)) -> dict:
    """Stable random damped-oscillator dictionary."""
    rng = np.random.default_rng(seed)
    lo, hi = r_range
    return {
        "r": rng.uniform(lo, hi, (K, C)).astype(np.float64),
        "w": rng.uniform(0.15, 2.85, (K, C)).astype(np.float64),
        "c": (rng.standard_normal((K, C)) / math.sqrt(K)).astype(np.float64),
        "z": rng.uniform(-0.7, 0.7, (K, C)).astype(np.float64),
    }


# ---- shared elementwise ops ------------------------------------------------

def rms_norm(x: Array, w: Array, eps: float = 1e-6) -> Array:
    return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w


def silu(x: Array) -> Array:
    return x / (1.0 + np.exp(-x))


def swiglu(gate: Array, up: Array) -> Array:
    return silu(gate) * up


def softmax(x: Array, axis: int = -1) -> Array:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def topk(x: Array, k: int):
    idx = np.argpartition(-x, k - 1, axis=-1)[..., :k]
    val = np.take_along_axis(x, idx, axis=-1)
    order = np.argsort(-val, axis=-1)
    idx = np.take_along_axis(idx, order, axis=-1)
    val = np.take_along_axis(val, order, axis=-1)
    return idx, val
