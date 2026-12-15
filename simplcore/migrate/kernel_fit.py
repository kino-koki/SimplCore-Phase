"""A2.0 stage ② — Attention → SGC kernel fitting (gradient-free).

Upstream A2.0 §02 defines a *closed-form* fit from teacher attention to an
input-independent spectral convolution kernel, and honestly reports its
structural ceiling: mixer cosine 0.1024 bare, because

    attention is content-based (input-dependent routing)
    SGC is an input-independent linear kernel

so a kernel fit can only reproduce the AVERAGE positional distribution, never
per-token content routing. That is why stage ③ exists.

This module exposes a single replaceable interface. Our default
`closed_form_eig` derives poles from eig(Wv@Wo) (see migrate/ts2sc.py). If the
upstream docs/02 fit uses a different basis (Chebyshev / Legendre / learned
codebook), implement it here as another `fit_kernel` branch — nothing
downstream changes.

NOTE ON OUR ARCHITECTURE
The content-based part that a bare SGC loses is NOT discarded here: teacher
q/k/v/o are GQA-folded into CAMM-Exact (migrate/qkv_init.py), which reproduces
the per-head softmax exactly. The SGC kernel therefore only has to fit the
*residual* (positional / smoothing) component. activation_distill.py uses
`mode="residual"` by default: target = teacher_attn_out - retrieval_out.
This is the structural repair for the A2.0 §02 ceiling, and it should reduce
the distillation burden. It is a hypothesis to measure on the GPU, not a
pre-declared result.
"""
from __future__ import annotations

import math

import numpy as np


def fit_kernel(teacher_tensors: dict, cfg, cache=None, variant: int = 0) -> dict:
    """Return an SGC pole dictionary {r,w,c,z,W_mix} + meta.

    Gradient-free by construction. `cache` is only used by `activation_ls`
    (still a closed-form least-squares fit, NOT distillation: no optimizer,
    no iterative training, no loss backprop).
    """
    method = cfg.a2_kernel_fit
    if method == "closed_form_eig":
        from .ts2sc import extract_poles
        out = extract_poles(teacher_tensors, cfg, variant=variant)
        out["meta"]["a2_stage"] = "② closed-form kernel fit"
        return out
    if method == "activation_ls":
        return _activation_ls(teacher_tensors, cfg, cache, variant)
    raise ValueError(f"unknown a2_kernel_fit: {method}")


def _activation_ls(teacher_tensors: dict, cfg, cache, variant: int) -> dict:
    """Closed-form least-squares fit of an SGC kernel to cached activations.

    Given cached (H, Y) pairs with H=[L,D] attention inputs and Y=[L,D] its
    outputs, build the fixed damped-oscillator design matrix Phi(H) (the same
    biquad bank as backend/numpy_ops.py) and solve

        min_W || Phi(H) W - Y ||_F^2   =>   W = pinv(Phi) Y

    This is a single linear solve — no SGD, no epochs, no gradients through
    a model. It still cannot reproduce content-based routing; it only fits the
    average positional response. Kept as an alternative A2.0 §02 basis.
    """
    from ..backend.numpy_ops import make_pole_params, total_impulse
    from .ts2sc import writeback_operator

    D, K = cfg.hidden_size, cfg.num_poles
    B, _ = writeback_operator(teacher_tensors)
    base = make_pole_params(K, D, seed=variant * 977 + 11)

    if cache is None or "mixer_in" not in cache:
        # No activations available: fall back to the deterministic eig fit.
        from .ts2sc import extract_poles
        out = extract_poles(teacher_tensors, cfg, variant=variant)
        out["meta"]["a2_stage"] = "② closed-form (ls fallback, no cache)"
        return out

    H = np.asarray(cache["mixer_in"], dtype=np.float64)
    Y = np.asarray(cache["teacher_attn_out"], dtype=np.float64)
    L = min(H.shape[0], Y.shape[0])
    H, Y = H[:L], Y[:L]
    tail = min(L, 64)
    imp = total_impulse(base, tail)                       # [tail, D]
    # causal design: Phi[t] = sum_{j<=t} H[t-j] * imp[j]
    Phi = np.zeros((L, D), dtype=np.float64)
    for t in range(L):
        for j in range(min(tail, t + 1)):
            Phi[t] += H[t - j] * imp[j]
    W, *_ = np.linalg.lstsq(Phi, Y, rcond=1e-4)           # [D,D] closed form
    Wn = W / (np.linalg.norm(W, ord="fro") + 1e-9)

    r = np.repeat(base["r"], D, axis=1).astype(np.float32)
    w = np.repeat(base["w"], D, axis=1).astype(np.float32)
    z = np.repeat(base["z"], D, axis=1).astype(np.float32)
    c = (np.real(Wn[:K]) * float(cfg.ts2sc_gain_scale)).astype(np.float32)
    if c.shape[0] < K:
        c = np.pad(c, ((0, K - c.shape[0]), (0, 0)))
    c = c[:K]

    pred = Phi @ W
    cos = float(np.sum(pred * Y) /
                (np.linalg.norm(pred) * np.linalg.norm(Y) + 1e-9))
    return {
        "r": r, "w": w, "c": c, "z": z,
        "W_mix": (Wn * float(cfg.ts2sc_mix_scale)).astype(np.float32),
        "meta": {
            "method": "A2.0/activation-least-squares",
            "a2_stage": "② closed-form kernel fit (linear solve)",
            "gradient_steps": 0, "iterative_training": False,
            "fit_cosine": round(cos, 6),
            "stable": bool(float(np.max(r)) < 1.0),
            "note": "Cannot reproduce content-based routing; stage ③ required.",
        },
    }


def fit_report(cfg, meta: dict) -> dict:
    return {
        "a2_stage": "② kernel fitting",
        "method": cfg.a2_kernel_fit,
        "gradient_steps": 0,
        "poles": cfg.num_poles,
        "meta": meta,
        "next_stage": "③ real-activation distillation (REQUIRED)",
    }
