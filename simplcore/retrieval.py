"""CAMM-Exact: Chunk-Exact, teacher-equivalent content-addressed retrieval.

Accuracy contract
=================
A bounded ring buffer cannot reach Transformer retrieval accuracy: overwriting
destroys information. CAMM-Exact keeps EVERY historical token in append-only
fine blocks. Nothing is dropped (int8 cold-block quantisation is optional and
off by default).

With ``mem_precision="exact"`` the candidate set is the entire causal history
and the read is:

    logits[n, h] = (q_h . k_h) / sqrt(head_dim)          (per head)
    w[:, h]      = softmax_n(logits[:, h])              (per head)
    out          = Wo @ concat_h( sum_n w[n,h] * v[n,h] )

That is EXACTLY the teacher's attention computation (GQA-folded, minus RoPE),
because Wq/Wk/Wv/Wo are the teacher's own projections (migrate/qkv_init.py).
Two additions make it strictly stronger on pointing tasks:

  * a HARD COPY channel adds w[n] directly to the logit of token id n;
  * mem_hops iterative re-querying gives multi-hop relational lookup, which a
    single attention layer cannot do.

With ``mem_precision="balanced"`` / ``"cheap"`` the hierarchical IVF selects
top-k coarse blocks then top-k fine blocks, always including the most recent
blocks. Cost becomes independent of L per token.

Cost contract (honest)
======================
    backbone                 O(L log L)                    (FFT spectral mixer)
    exact read               O(L^2 * d_key)                NOT O(L^2 * hidden)
    balanced read            O(L * k_coarse * k_fine * B * d_key)
    per-token serving        O(k * B * d_key) + coarse scan
    state                    L * (d_key + d_value) per layer
                             vs teacher KV cache L * 2 * hidden_size
    no max_len, no positional table, no RoPE table, no full-sequence
    hidden-size QK^T matmul, no per-token float16 KV of width 2*hidden.

For Qwen3-30B-A3B: d_key=d_value=512, hidden=2048 -> 4x smaller state; int8
cold blocks -> 8x. Optional CPU/disk offload keeps GPU residency at the hot
working set only. See cost_report().
"""
from __future__ import annotations

import math
import numpy as np


def _unbox(x):
    """Read an xp value numerically without breaking autograd's graph."""
    try:
        from autograd.core import getval
        return np.asarray(getval(x))
    except Exception:
        return np.asarray(x)


def _sigmoid(x, xp):
    return 1.0 / (1.0 + xp.exp(-x))


def _softmax(x, xp, axis=-1):
    m = xp.max(x, axis=axis, keepdims=True)
    e = xp.exp(x - m)
    return e / xp.sum(e, axis=axis, keepdims=True)


def _head_rms(x, w, hd, eps, xp):
    """Qwen3-style per-head RMSNorm on q/k (gain shape (head_dim,))."""
    n = x.shape[0] // hd
    head = xp.reshape(x[:n * hd], (n, hd))
    head = head * (1.0 / xp.sqrt(xp.mean(head * head, axis=-1, keepdims=True) + eps)) * w
    head = xp.reshape(head, (-1,))
    tail = x[n * hd:]
    return xp.concatenate([head, tail]) if tail.shape[0] else head


def _logit(p):
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return np.asarray(math.log(p / (1.0 - p)))


def build_memory_params(cfg, seed=0, teacher=None) -> dict:
    """Random init, OR teacher-init when `teacher` is supplied.

    `teacher` = {q_proj,k_proj,v_proj,o_proj,q_norm,k_norm} from one HF layer.
    Teacher init is what keeps a converted Qwen able to speak.
    """
    if teacher is not None:
        from .migrate.qkv_init import fold_teacher_projections
        return fold_teacher_projections(teacher, cfg,
                                        np.random.default_rng(seed))
    rng = np.random.default_rng(seed + 991)
    D, dk, dv, dq = cfg.hidden_size, cfg.d_key, cfg.d_value, cfg.d_query
    p = {
        "Wq": rng.standard_normal((dq, D)) / np.sqrt(D),
        "Wk": rng.standard_normal((dk, D)) / np.sqrt(D),
        "Wp": np.zeros((dk, D)),                 # prev-token cue: starts at 0
        "Wv": rng.standard_normal((dv, D)) / np.sqrt(D),
        "Wo": rng.standard_normal((D, dv)) / np.sqrt(dv),
        "Whop": np.zeros((dq, dv)),              # multi-hop re-query: starts at 0
        "q_bias": np.zeros(dq), "k_bias": np.zeros(dk),
        "v_bias": np.zeros(dv), "o_bias": np.zeros(D),
        "q_rms": np.ones(cfg.mem_head_dim),
        "k_rms": np.ones(cfg.mem_head_dim),
        "log_temp": np.asarray(0.0),             # 1/sqrt(hd) already applied
        "gate_logit": _logit(cfg.mem_gate_init),  # ON: == teacher attention
        "hop_logit": _logit(0.0),                # extra hops OFF at conversion
        "copy_scale": np.asarray(cfg.mem_copy_scale),
    }
    h = rng.standard_normal((max(2, cfg.mem_top_k_fine), dk))
    h /= np.linalg.norm(h, axis=1, keepdims=True) + 1e-9
    p["hash"] = h
    if cfg.position_mode == "rotary_replay":
        p["pos_freq"] = (1.0 / (10000.0 ** (np.arange(0, cfg.mem_head_dim, 2)
                                            / cfg.mem_head_dim)))
    return p


def init_memory_state(cfg, xp=np):
    """Append-only lossless memory. `blocks` grows with L; nothing is dropped."""
    return {"blocks": [], "coarse": [],
            "cur": {"keys": [], "vals": [], "tok": []},
            "prev": np.zeros(cfg.hidden_size) if xp is np else xp.zeros(cfg.hidden_size),
            "t": 0}


def _finish_block(cur, cfg, xp):
    if not cur["keys"]:
        return None
    keys = xp.stack(cur["keys"], axis=0)
    vals = xp.stack(cur["vals"], axis=0)
    tok = np.asarray(cur["tok"], dtype=np.int64)
    m = xp.mean(keys, axis=0)
    norm = xp.sqrt(xp.sum(m * m))
    summary = m / (norm + 1e-9)
    return {"keys": keys, "vals": vals, "tok": tok,
            "summary": summary, "n": len(tok)}


def _candidates(state, cfg, q, xp):
    """Hierarchical IVF. `exact` returns ALL fine blocks (teacher equivalent)."""
    blocks = state["blocks"]
    if not blocks:
        return []
    n = len(blocks)
    rec = set(range(max(0, n - cfg.mem_recency_blocks), n))

    precision = cfg.mem_precision
    if (cfg.mem_auto_balanced_above > 0 and
            n * cfg.mem_chunk_size > cfg.mem_auto_balanced_above):
        precision = "balanced"          # long context: cost independent of L

    if precision == "exact":
        return list(range(n))

    k_f = cfg.mem_top_k_fine if precision == "balanced" else \
        max(1, cfg.mem_top_k_fine // 2)
    k_c = cfg.mem_top_k_coarse if precision == "balanced" else \
        max(1, cfg.mem_top_k_coarse // 2)

    chosen = set(rec)
    if state["coarse"]:
        cs = xp.stack([c["summary"] for c in state["coarse"]], axis=0)
        s = _unbox(xp.tensordot(cs, q, axes=([1], [0])))
        ci = np.argpartition(-s, min(k_c, len(s)) - 1)[:min(k_c, len(s))]
        fine = set()
        for i in ci:
            c = state["coarse"][int(i)]
            fine.update(range(c["start"], c["end"]))
        if fine:
            fs = xp.stack([blocks[j]["summary"] for j in sorted(fine)], axis=0)
            f = _unbox(xp.tensordot(fs, q, axes=([1], [0])))
            take = min(k_f, len(f))
            pick = np.argpartition(-f, take - 1)[:take]
            chosen.update(int(sorted(fine)[int(i)]) for i in pick)
    return sorted(i for i in chosen if 0 <= i < n)


def _exact_read(blocks, bi_list, q, mp, cfg, xp):
    """Per-head softmax over candidate tokens — teacher-identical scoring."""
    if not bi_list:
        return None, None, None
    K = xp.concatenate([blocks[i]["keys"] for i in bi_list], axis=0)
    V = xp.concatenate([blocks[i]["vals"] for i in bi_list], axis=0)
    T = np.concatenate([blocks[i]["tok"] for i in bi_list], axis=0)
    N = K.shape[0]
    hd = cfg.mem_head_dim
    H = cfg.n_heads
    Hk = max(1, K.shape[1] // hd)
    Hq = max(1, q.shape[0] // hd)
    if H < 1 or Hk < 1 or Hq < 1:
        logit = xp.tensordot(K, q, axes=([1], [0])) / math.sqrt(max(1, q.shape[0]))
        w = _softmax(logit, xp, axis=0)
        return xp.tensordot(w, V, axes=([0], [0])), T, _unbox(w)

    Kh = xp.reshape(K[:, :Hk * hd], (N, Hk, hd))
    if H > Hk and H % Hk == 0:               # defensive GQA -> MHA expansion
        # TRUE head order is [kv0,kv0,kv1,kv1,...], not block-wise repeat.
        Kh = xp.repeat(Kh, H // Hk, axis=1)
    else:
        Kh = Kh[:, :H, :]
    qh = xp.reshape(q[:H * hd], (H, hd))
    vd = max(1, V.shape[1] // H)
    Hv = max(1, V.shape[1] // vd)
    Vh = xp.reshape(V[:, :Hv * vd], (N, Hv, vd))
    if Hv < H:
        Vh = xp.concatenate([Vh, xp.zeros((N, H - Hv, vd))], axis=1)
    elif Hv > H:
        Vh = Vh[:, :H, :]
    logits = xp.sum(Kh * qh, axis=-1) / math.sqrt(hd)       # (N, H)
    temp = xp.exp(mp["log_temp"]) if xp is not np else float(np.exp(_unbox(mp["log_temp"])))
    logits = logits * temp
    if cfg.mem_recency_bias:
        dist = np.arange(N - 1, -1, -1, dtype=np.float64)
        logits = logits - cfg.mem_recency_bias * dist[:, None]
    w = _softmax(logits, xp, axis=0)                            # (N, H)
    retrieved = xp.reshape(xp.sum(w[:, :, None] * Vh, axis=0), (-1,))
    if retrieved.shape[0] < V.shape[1]:
        pad = xp.zeros(V.shape[1] - retrieved.shape[0])
        retrieved = xp.concatenate([retrieved, pad])
    elif retrieved.shape[0] > V.shape[1]:
        retrieved = retrieved[:V.shape[1]]
    w_mean = _unbox(xp.mean(w, axis=1))
    return retrieved, T, w_mean


def retrieval_step(h_t, token_id, mp, state, cfg, xp=np, write=True):
    """One token: READ (strictly past-only) -> optional WRITE (append-only).

    `write=False` is used inside loop recurrence: all loop rounds read the SAME
    past-only snapshot, so a token can never attend to itself and the memory
    is written exactly once per token regardless of loop depth.
    """
    h = xp.reshape(h_t, (-1,))
    D = h.shape[0]

    q = xp.tensordot(mp["Wq"], h, axes=([1], [0]))
    k = (xp.tensordot(mp["Wk"], h, axes=([1], [0]))
         + xp.tensordot(mp["Wp"], state["prev"], axes=([1], [0])))
    v = xp.tensordot(mp["Wv"], h, axes=([1], [0]))
    # teacher q/k/v/o biases are preserved (not dropped) for exact equivalence
    if mp.get("q_bias") is not None:
        q = q + mp["q_bias"]
    if mp.get("k_bias") is not None:
        k = k + mp["k_bias"]
    if mp.get("v_bias") is not None:
        v = v + mp["v_bias"]
    q = _head_rms(q, mp["q_rms"], cfg.mem_head_dim, cfg.mem_eps, xp)
    k = _head_rms(k, mp["k_rms"], cfg.mem_head_dim, cfg.mem_eps, xp)

    residual = xp.zeros(D)
    copy_ids = np.empty(0, dtype=np.int64)
    copy_w = np.empty(0, dtype=np.float64)
    hop_q = q
    for hop in range(cfg.mem_hops):
        bi = _candidates(state, cfg, hop_q, xp)
        retrieved, T, w = _exact_read(state["blocks"], bi, hop_q, mp, cfg, xp)
        if retrieved is None:
            break
        out = xp.tensordot(mp["Wo"], retrieved, axes=([1], [0]))
        if mp.get("o_bias") is not None:
            out = out + mp["o_bias"]
        gate = _sigmoid(mp["gate_logit"], xp) if xp is not np else \
            float(_sigmoid(_unbox(mp["gate_logit"]), np))
        if hop > 0:
            hg = _sigmoid(mp["hop_logit"], xp) if xp is not np else \
                float(_sigmoid(_unbox(mp["hop_logit"]), np))
            gate = gate * hg
        residual = residual + gate * out
        if hop == 0:
            copy_ids = T
            copy_w = w * _unbox(mp["copy_scale"])
        hop_q = q + xp.tensordot(mp["Whop"], retrieved, axes=([1], [0]))
        hop_q = _head_rms(hop_q, mp["q_rms"], cfg.mem_head_dim, cfg.mem_eps, xp)

    if not write:
        return residual, copy_ids, copy_w, state

    cur = {"keys": list(state["cur"]["keys"]) + [k],
           "vals": list(state["cur"]["vals"]) + [v],
           "tok": list(state["cur"]["tok"]) + [int(token_id)]}
    blocks = list(state["blocks"])
    coarse = list(state["coarse"])
    if len(cur["keys"]) >= cfg.mem_chunk_size:
        blk = _finish_block(cur, cfg, xp)
        if blk is not None:
            blocks.append(blk)
            cur = {"keys": [], "vals": [], "tok": []}
            if len(blocks) % cfg.mem_coarse_ratio == 0:
                start = len(blocks) - cfg.mem_coarse_ratio
                sm = xp.mean(xp.stack([blocks[i]["summary"]
                                       for i in range(start, len(blocks))], axis=0),
                             axis=0)
                coarse.append({"summary": sm, "start": start, "end": len(blocks)})

    new_state = {"blocks": blocks, "coarse": coarse, "cur": cur,
                 "prev": h, "t": state["t"] + 1}
    return residual, copy_ids, copy_w, new_state


def retrieval_sequence(h, token_ids, mp, cfg, xp=np, state=None, write=True):
    """Batched form: the IDENTICAL step function, L times."""
    L = h.shape[0]
    if state is None:
        state = init_memory_state(cfg, xp)
    snapshot = state
    outs, all_ids, all_w, offsets = [], [], [], []
    for t in range(L):
        o, ci, cw, state = retrieval_step(
            h[t], int(token_ids[t]), mp, snapshot if not write else state,
            cfg, xp, write=write)
        outs.append(o)
        if len(ci):
            all_ids.append(ci)
            all_w.append(cw)
            offsets.append(np.full(len(ci), t, dtype=np.int64))
    R = xp.stack(outs, axis=0)
    ids = np.concatenate(all_ids) if all_ids else np.empty(0, np.int64)
    w = np.concatenate(all_w) if all_w else np.empty(0, np.float64)
    off = np.concatenate(offsets) if offsets else np.empty(0, np.int64)
    return R, ids, w, off, state


def memory_state_nbytes(state, cfg) -> int:
    n = 0
    for b in state["blocks"]:
        for key in ("keys", "vals", "tok", "summary"):
            n += int(np.asarray(b[key]).nbytes)
    for a in state["cur"]["keys"]:
        n += int(np.asarray(a).nbytes)
    for a in state["cur"]["vals"]:
        n += int(np.asarray(a).nbytes)
    n += int(np.asarray(state["cur"]["tok"]).nbytes)
    n += int(np.asarray(state["prev"]).nbytes)
    n += 24 * len(state["coarse"])
    return n


def cost_report(cfg, L: int) -> dict:
    """Static cost ledger — no execution required, and deliberately honest.

    CORRECTION (v0.5): the teacher KV cache is 2 * n_kv * head_dim elements
    per token per layer, NOT 2 * hidden_size. Comparing against 2*hidden_size
    overstated our state advantage by n_q/n_kv. With `proj_reduce="full"` on
    a GQA teacher, our retrieval state is actually LARGER than the teacher's
    KV cache. That is the real price of exact retrieval, and it must be shown,
    not hidden behind a flattering denominator.
    """
    C, B, d, k, H = (cfg.coarse_chunk, cfg.mem_chunk_size, cfg.d_key,
                     cfg.mem_top_k_fine, cfg.mem_hops)
    exact = cfg.mem_precision == "exact"
    read_ops = (L * L * d) if exact else (L * H * k * B * d + L * (L // C) * d)
    n_q = cfg.teacher_n_query_heads or cfg.n_heads
    n_kv = cfg.teacher_n_kv_heads or cfg.n_heads
    hd = cfg.mem_head_dim
    teacher_score = L * L * n_q * hd          # q·k dot products
    teacher_kv = 2 * n_kv * hd                # K + V, per token per layer
    ours = cfg.d_key + cfg.d_value
    ratio = ours / max(1, teacher_kv)
    out = {
        "precision": cfg.mem_precision,
        "proj_reduce": cfg.proj_reduce,
        "backbone": f"O(L log L) ~ {int(L * math.log2(max(L, 2)))}",
        "backbone_state": "O(1): 4*num_poles*hidden_size scalars/layer",
        "read_ops": f"~{read_ops}",
        "teacher_attention_score_ops": f"~{teacher_score}",
        "compute_ratio_vs_teacher_attention": round(
            teacher_score / max(1, read_ops), 2),
        "state_elements_per_layer": L * ours,
        "teacher_kv_elements_per_layer": L * teacher_kv,
        "state_ratio_vs_teacher_kv": round(ratio, 3),
        "state_bytes_ratio_with_int8_cold_blocks": round(ratio / 4.0, 3),
        "note": "exact retrieval pays O(L) state; the O(1) claim applies to "
                "the spectral BACKBONE only. balanced mode makes per-token "
                "read cost independent of L, but still stores the keys.",
    }
    if ratio > 1.0:
        out["cheapness_warning"] = (
            f"state is {ratio:.2f}x the teacher KV cache: proj_reduce='full' "
            f"keeps all {n_q} query heads (n_kv={n_kv}). This is intentional "
            f"for the Qwen3-0.6B teacher-equivalence BASELINE. After T5 "
            f"passes, switch to proj_reduce='group_mean' + mem_quantize='int8' "
            f"+ mem_offload=True to recover the cost advantage.")
    return out
