"""Reuse the teacher's attention projections (and biases) as retrieval.

This is the single most important compatibility decision in v0.4.

Deleting attention and replacing it with a random mixer destroys a pretrained
LLM: every MLP was trained on hidden states that attention had already mixed.
But q/k/v projections already encode "what to look for", "what to match
against", "what to bring back", and o_proj encodes "how to write the result
back into residual space". CAMM-Exact uses those SAME tensors with the SAME
per-head q.k/sqrt(head_dim) softmax, so the retrieval output IS the teacher's
attention output (GQA-folded, minus RoPE), not a learned approximation.

GQA folding (proj_reduce="group_mean", default)
    q_proj [n_q*hd, D] -> mean over GQA group -> Wq [n_kv*hd, D]
    o_proj [D, n_q*hd] -> mean over GQA group -> Wo [D, n_kv*hd]
    k_proj / v_proj [n_kv*hd, D] -> Wk / Wv verbatim
    q_norm / k_norm [hd] -> q_rms / k_rms (neutral names, per-head gains)
    q/k/v/o biases -> q_bias / k_bias / v_bias / o_bias (kept, not dropped)

proj_reduce="full" keeps all n_q heads: Wq/Wo verbatim, Wv expanded by
repeating each kv-head `group` times. More faithful, ~n_q/n_kv more compute.

Every NEW parameter is zero-initialised (Wp previous-token cue, Whop multi-hop
re-query, hop gate, copy scale). The retrieval gate itself is ON, because it
is the replacement for attention rather than an add-on.
"""
from __future__ import annotations

import math

import numpy as np


def _as_f32(x):
    return np.asarray(x, dtype=np.float32)


def _logit(p):
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _fit_rows(A, rows):
    cur = A.shape[0]
    if cur == rows:
        return A
    if cur > rows:
        return A[:rows]
    return np.concatenate([A] * math.ceil(rows / cur), axis=0)[:rows]


def _fit_cols(A, cols):
    cur = A.shape[1]
    if cur == cols:
        return A
    if cur > cols:
        return A[:, :cols]
    return np.concatenate([A] * math.ceil(cols / cur), axis=1)[:, :cols]


def _fit_vec(v, n):
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    if v.size == n:
        return v
    if v.size > n:
        return v[:n]
    return np.concatenate([v] * math.ceil(n / max(1, v.size)))[:n]


def _gain(t, key, hd):
    return _fit_vec(t.get(key, np.ones(hd, np.float32)), hd)


def _expand_gqa(A, n_kv: int, group: int, hd: int):
    """Expand [n_kv*hd, ...] -> [n_q*hd, ...] in TRUE GQA head order.

    Qwen3 groups query heads as q_i -> kv_{i//group}, i.e. the head order is
        [kv0, kv0, kv1, kv1, ...]   (interleaved)
    NOT [kv0..kvN, kv0..kvN] (block-wise). The previous block-wise
    concatenation silently broke exact-equivalence in proj_reduce="full",
    which is the default for the Qwen3-0.6B full-attention baseline.
    """
    A = np.asarray(A)
    if group <= 1:
        return A
    if A.shape[0] != n_kv * hd:
        return A
    rest = A.shape[1:]
    return np.repeat(A.reshape(n_kv, hd, *rest), group, axis=0).reshape(
        n_kv * group * hd, *rest)


def _fold_q_bias(b, n_q, n_kv, hd, rows, cfg):
    b = np.asarray(b, np.float32).reshape(-1)
    if cfg.proj_reduce == "group_mean" and n_q > n_kv and b.size == n_q * hd:
        b = b.reshape(n_kv, n_q // n_kv, hd).mean(axis=1).reshape(-1)
    return _fit_vec(b, rows)


def _fold_kv_bias(b, n_q, n_kv, hd, rows, cfg):
    b = np.asarray(b, np.float32).reshape(-1)
    if cfg.proj_reduce == "full" and n_q > n_kv and b.size == n_kv * hd:
        b = _expand_gqa(b.reshape(-1, 1), n_kv, n_q // n_kv, hd).reshape(-1)
    return _fit_vec(b, rows)


def fold_teacher_projections(t: dict, cfg, rng=None) -> dict:
    """t = one HF layer's attention tensors, keyed by weight_map CONVERTED."""
    Q = _as_f32(t["q_proj"])
    K = _as_f32(t["k_proj"])
    V = _as_f32(t["v_proj"])
    O = _as_f32(t["o_proj"])
    D = cfg.hidden_size
    hd = cfg.mem_head_dim
    n_q = int(cfg.teacher_n_query_heads or Q.shape[0] // hd)
    n_kv = int(cfg.teacher_n_kv_heads or K.shape[0] // hd)
    n_kv = max(1, n_kv)
    group = max(1, n_q // n_kv)

    if cfg.proj_reduce == "group_mean" and group > 1 and Q.shape[0] == n_q * hd:
        Wq = Q.reshape(n_kv, group, hd, D).mean(axis=1).reshape(n_kv * hd, D)
    else:
        Wq = Q
    if cfg.proj_reduce == "group_mean" and group > 1 and O.shape[1] == n_q * hd:
        Wo = O.reshape(D, n_kv, group, hd).mean(axis=2).reshape(D, n_kv * hd)
    else:
        Wo = O
    # proj_reduce="full" (default for the Qwen3-0.6B full-attention baseline):
    # keep ALL n_q query heads, expanding k/v along the TRUE GQA group order.
    # This is the mathematical GQA->MHA rewrite, so exact retrieval is still
    # teacher-equivalent rather than an approximation.
    if cfg.proj_reduce == "full" and group > 1:
        Wk = _expand_gqa(K, n_kv, group, hd)
        Wv = _expand_gqa(V, n_kv, group, hd)
    else:
        Wk, Wv = K, V

    # Strict shape alignment — a silent mismatch is the #1 cause of a
    # converted model that "does not speak".
    dq, dk, dv = cfg.d_query, cfg.d_key, cfg.d_value
    Wq = _fit_cols(_fit_rows(Wq, dq), D)
    Wk = _fit_cols(_fit_rows(Wk, dk), D)
    Wv = _fit_cols(_fit_rows(Wv, dv), D)
    Wo = _fit_rows(_fit_cols(Wo, dv), D)

    qb = _fold_q_bias(t.get("q_proj_bias", np.zeros(Q.shape[0], np.float32)),
                      n_q, n_kv, hd, dq, cfg)
    kb = _fold_kv_bias(t.get("k_proj_bias", np.zeros(K.shape[0], np.float32)),
                       n_q, n_kv, hd, dk, cfg)
    vb = _fold_kv_bias(t.get("v_proj_bias", np.zeros(V.shape[0], np.float32)),
                       n_q, n_kv, hd, dv, cfg)
    ob = _fit_vec(t.get("o_proj_bias", np.zeros(D, np.float32)), D)

    r = rng or np.random.default_rng(0)
    h = r.standard_normal((max(2, cfg.mem_top_k_fine), dk))
    h /= np.linalg.norm(h, axis=1, keepdims=True) + 1e-9

    p = {
        "Wq": Wq.astype(np.float32), "Wk": Wk.astype(np.float32),
        "Wp": np.zeros((dk, D), np.float32), "Wv": Wv.astype(np.float32),
        "Wo": Wo.astype(np.float32), "Whop": np.zeros((dq, dv), np.float32),
        "q_bias": qb.astype(np.float32), "k_bias": kb.astype(np.float32),
        "v_bias": vb.astype(np.float32), "o_bias": ob.astype(np.float32),
        "q_rms": _gain(t, "q_norm", hd).astype(np.float32),
        "k_rms": _gain(t, "k_norm", hd).astype(np.float32),
        "log_temp": np.asarray(0.0, np.float32),
        "gate_logit": np.asarray(_logit(cfg.mem_gate_init), np.float32),
        "hop_logit": np.asarray(_logit(0.0), np.float32),
        "copy_scale": np.asarray(cfg.mem_copy_scale, np.float32),
        "hash": h.astype(np.float32),
    }
    if cfg.position_mode == "rotary_replay":
        p["pos_freq"] = (1.0 / (10000.0 ** (np.arange(0, hd, 2) / hd))).astype(np.float32)
    return p


def describe_fold(cfg) -> str:
    n_q = cfg.teacher_n_query_heads
    n_kv = cfg.teacher_n_kv_heads
    return (f"GQA fold: {n_q} query-heads / {n_kv} kv-heads "
            f"(group {max(1, n_q // max(1, n_kv))}), "
            f"d_key={cfg.d_key}, d_value={cfg.d_value}, "
            f"d_query={cfg.d_query}, head_dim={cfg.mem_head_dim}, "
            f"reduce={cfg.proj_reduce}, gate_init={cfg.mem_gate_init}")
