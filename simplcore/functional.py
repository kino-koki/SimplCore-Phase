"""SimplCore v0.4 functional model.

One code path serves batch training, batch inference and one-token streaming:
the spectral mixer has an O(L log L) FFT form and an O(1)-state recursion that
are numerically identical; the MoE has a dense (trainable) and a routed
(sparse, serving) form that are numerically identical; CAMM-Exact and the loop
controller use the SAME step function in both modes.

Parameter container (mixed layout, shared with convert.py / checkpoint I/O):
    params["embed.weight"], params["final_norm.weight"],
    params["lm_head.weight"], params["loop.gate"], params["loop.depth_cue"]
    params["blocks.0"]["ln1.weight" | "ln2.weight" | "mixer" | "moe" | "memory"]

At conversion time (see purity.compatibility_contract):
    * teacher embeddings / norms / router / experts / lm_head  -> copied
    * teacher q/k/v/o -> retrieval projections (GQA-folded)
    * retrieval gate = ON  -> replaces attention with the same softmax
    * new spectral mixer W_mix = 0, extra loop rounds / hops / copy = OFF
    => the migrated model is coherent from the very first forward pass.
"""
from __future__ import annotations

import numpy as np

from .backend.numpy_ops import causal_spectral_conv, make_pole_params
from .retrieval import (build_memory_params, init_memory_state,
                        retrieval_sequence, retrieval_step,
                        memory_state_nbytes)
from .loop import (build_loop_params, make_loop_plan, round_gate,
                   depth_cue, should_halt, loop_snapshot)


# ---------------------------------------------------------------- primitives
def _rms(x, w, eps, xp):
    return x * (1.0 / xp.sqrt(xp.mean(x * x, axis=-1, keepdims=True) + eps)) * w


def _silu(x, xp):
    return x / (1.0 + xp.exp(-x))


def _softmax(x, xp, axis=-1):
    m = xp.max(x, axis=axis, keepdims=True)
    e = xp.exp(x - m)
    return e / xp.sum(e, axis=axis, keepdims=True)


def _sigmoid(x, xp):
    return 1.0 / (1.0 + xp.exp(-x))


def _pole(mp, xp):
    r, w, c, z = mp["r"], mp["w"], mp["c"], mp["z"]
    return (-2.0 * r * xp.cos(w), r * r, c, -z * c, xp.zeros_like(c))


# --------------------------------------------------------------------- mixer
def _bank_stream(h, mp, xp, state=None):
    a1, a2, b0, b1, b2 = _pole(mp, xp)
    K, C = b0.shape
    L = h.shape[0]
    if state is None:
        z = np.zeros((K, C))
        x1, x2, y1, y2 = z.copy(), z.copy(), z.copy(), z.copy()
    else:
        x1, x2, y1, y2 = state
    ys = []
    for t in range(L):
        xt = xp.reshape(h[t], (1, C))
        y = b0 * xt + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        ys.append(xp.sum(y, axis=0))
        x2, x1 = x1, xt
        y2, y1 = y1, y
    return xp.stack(ys, axis=0), (x1, x2, y1, y2)


def _bank_step(x_t, mp, state, xp):
    a1, a2, b0, b1, b2 = _pole(mp, xp)
    x1, x2, y1, y2 = state
    xt = xp.reshape(x_t, (1, -1))
    y = b0 * xt + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
    return xp.sum(y, axis=0), (xt, x1, y, y1)


def _bank_forward(h, mp, cfg, xp, stream, return_state=False):
    if stream or xp is not np:
        y, st = _bank_stream(h, mp, xp)
    else:
        y = causal_spectral_conv(h, {k: mp[k] for k in ("r", "w", "c", "z")},
                                 chunk_size=cfg.chunk_size, tail_eps=cfg.tail_eps)
        st = None
    out = xp.tensordot(y, mp["W_mix"], axes=([1], [1]))
    return (out, st) if return_state else out


def mixer_forward(h, mp, cfg, xp=np, stream=False, return_state=False):
    if "bank_b" in mp:
        ra = _bank_forward(h, mp["bank_a"], cfg, xp, stream, return_state)
        rb = _bank_forward(h, mp["bank_b"], cfg, xp, stream, return_state)
        g = _sigmoid(xp.tensordot(h, mp["gate"], axes=([1], [1])), xp)
        out = g * (ra[0] if return_state else ra) + \
              (1.0 - g) * (rb[0] if return_state else rb)
        return (out, {"a": ra[1], "b": rb[1]}) if return_state else out
    return _bank_forward(h, mp, cfg, xp, stream, return_state)


def _new_bank_state(mp, C):
    K = mp["c"].shape[0]
    z = np.zeros((K, C))
    return (z.copy(), z.copy(), z.copy(), z.copy())


def mixer_step(x_t, mp, state, xp=np):
    if "bank_b" in mp:
        ya, sa = _bank_step(x_t, mp["bank_a"], state["a"], xp)
        yb, sb = _bank_step(x_t, mp["bank_b"], state["b"], xp)
        ya = xp.tensordot(ya, mp["bank_a"]["W_mix"], axes=([0], [1]))
        yb = xp.tensordot(yb, mp["bank_b"]["W_mix"], axes=([0], [1]))
        g = _sigmoid(xp.tensordot(x_t, mp["gate"], axes=([0], [1])), xp)
        return g * ya + (1.0 - g) * yb, {"a": sa, "b": sb}
    y, st = _bank_step(x_t, mp, state, xp)
    return xp.tensordot(y, mp["W_mix"], axes=([0], [1])), st


# ----------------------------------------------------------------------- MoE
def _expert_apply(h, mp, j, xp):
    hj = h if h.ndim == 1 else h[0]
    g = xp.tensordot(hj, mp["gate"][j], axes=([0], [1]))
    u = xp.tensordot(hj, mp["up"][j], axes=([0], [1]))
    return xp.tensordot(_silu(g, xp) * u, mp["down"][j], axes=([0], [1]))


def moe_forward(h, mp, cfg, xp=np, sparse=False):
    L, D = h.shape
    # A2.0 dense teachers (Qwen3-0.6B / MiniCPM5-1B / LLaMA / Mistral) have
    # NO router tensor: the FFN is a single "expert". This path keeps their
    # gate/up/down weights bitwise-identical (upstream measured FFN cosine
    # 1.0000), which is the 66% of parameters that carry the knowledge.
    if "router" not in mp:
        g = xp.tensordot(h, mp["gate"][0], axes=([1], [1]))
        u = xp.tensordot(h, mp["up"][0], axes=([1], [1]))
        a = _silu(g, xp) * u
        out = xp.tensordot(a, mp["down"][0], axes=([1], [1]))
        if "shared_gate" in mp:
            sg = xp.tensordot(h, mp["shared_gate"], axes=([1], [1]))
            su = xp.tensordot(h, mp["shared_up"], axes=([1], [1]))
            sh = xp.tensordot(_silu(sg, xp) * su,
                              mp["shared_down"], axes=([1], [1]))
            coef = _sigmoid(mp["shared_gate_coef"][0], xp) \
                if "shared_gate_coef" in mp else 1.0
            out = out + coef * sh
        return out

    E = mp["router"].shape[0]
    scores = xp.tensordot(h, mp["router"], axes=([1], [1]))
    s = np.asarray(_unbox(scores))
    idx = np.argpartition(-s, cfg.top_k - 1, axis=-1)[..., :cfg.top_k]
    sel = np.zeros((L, E), dtype=np.float64)
    sel[np.arange(L)[:, None], idx] = 1.0
    w = _softmax(scores + (sel - 1.0) * 1e9, xp, axis=-1)

    if sparse and xp is np:
        out = np.zeros((L, D))
        for t in range(L):
            for j in idx[t]:
                out[t] += w[t, j] * _expert_apply(h[t:t + 1], mp, int(j), np)
    else:
        parts = []
        for j in range(E):
            g = xp.tensordot(h, mp["gate"][j], axes=([1], [1]))
            u = xp.tensordot(h, mp["up"][j], axes=([1], [1]))
            a = _silu(g, xp) * u
            parts.append(xp.tensordot(a, mp["down"][j], axes=([1], [1])))
        o = xp.stack(parts, axis=1)
        out = xp.sum(w[:, :, None] * o, axis=1)

    if "shared_gate" in mp:
        sg = xp.tensordot(h, mp["shared_gate"], axes=([1], [1]))
        su = xp.tensordot(h, mp["shared_up"], axes=([1], [1]))
        out = out + xp.tensordot(_silu(sg, xp) * su,
                                 mp["shared_down"], axes=([1], [1]))
    if "shared_gate_coef" in mp:
        out = out * _sigmoid(mp["shared_gate_coef"][0], xp)
    return out


def _unbox(x):
    try:
        from autograd.core import getval
        return np.asarray(getval(x))
    except Exception:
        return np.asarray(x)


def _add_copy(logits, ids, w, off, V, xp):
    """Hard pointer channel: add retrieval mass directly to token logits."""
    if len(ids) == 0 or not np.any(w):
        return logits
    dense = np.zeros(logits.shape, dtype=np.float64)
    ok = (ids >= 0) & (ids < V)
    if off is not None and len(off) == len(ids):
        np.add.at(dense, (off[ok], ids[ok]), w[ok])
    else:
        np.add.at(dense, ids[ok], w[ok])
    return logits + dense


# -------------------------------------------------------------- batch stack
def _stack_batch(x, token_ids, params, cfg, xp, stream, sparse_moe,
                 mem_states, mem_snapshot, r, plan, collect_state=False):
    cue = depth_cue(params, r, cfg, xp)
    if cue is not None:
        x = x + cue
    copies = ([], [], [])
    P = plan.physical_blocks
    mixer_states = [None] * P
    for l in range(P):
        p = params[f"blocks.{l}"]
        h = _rms(x, p["ln1.weight"], cfg.rms_norm_eps, xp)
        if collect_state:
            mx, mixer_states[l] = mixer_forward(
                h, p["mixer"], cfg, xp, stream=stream, return_state=True)
        else:
            mx = mixer_forward(h, p["mixer"], cfg, xp, stream=stream)
        # Teacher q_proj/k_proj/v_proj receive the POST-input_layernorm hidden
        # state. Our Wq/Wk/Wv ARE those projections, so retrieval must consume
        # the same `h`, not the residual after the mixer. This keeps the
        # teacher-equivalence argument exact and makes stage ③ separable.
        if cfg.retrieval_enabled and "memory" in p:
            write = (r == plan.write_round)
            base = mem_states[l] if write else mem_snapshot[l]
            R, ci, cw, off, st = retrieval_sequence(
                h, token_ids, p["memory"], cfg, xp, state=base, write=write)
            x = x + mx + R
        else:
            x = x + mx
            if write:
                mem_states[l] = st
            if r == 0 and l == P - 1 and len(ci):
                copies[0].append(ci)
                copies[1].append(cw)
                copies[2].append(off)
        h2 = _rms(x, p["ln2.weight"], cfg.rms_norm_eps, xp)
        x = x + moe_forward(h2, p["moe"], cfg, xp, sparse=sparse_moe)
    return x, copies, mixer_states


def model_forward(params, ids, cfg, xp=np, stream=False, sparse_moe=False,
                  memory_states=None, return_state=False, plan=None):
    """Full-sequence forward. `memory_states` enables incremental decoding."""
    ids = np.asarray(ids, dtype=np.int64)
    x = params["embed.weight"][ids]                   # NO positional table
    plan = plan or make_loop_plan(cfg)
    P = plan.physical_blocks
    if memory_states is None:
        mem_states = [init_memory_state(cfg, xp) for _ in range(P)]
    else:
        # accept either bare memory states or full {mixer, memory} states
        mem_states = [s["memory"] if isinstance(s, dict) and "memory" in s else s
                      for s in memory_states]
    mem_snapshot = [m for m in mem_states]           # past-only, all rounds

    all_ids, all_w, all_off = [], [], []
    final_mixer_states = [None] * P
    for r in range(plan.rounds):
        x_prev = x
        collect = (r == plan.write_round and stream)
        x_after, copies, mstates = _stack_batch(
            x, ids, params, cfg, xp, stream, sparse_moe,
            mem_states, mem_snapshot, r, plan, collect_state=collect)
        if collect:
            final_mixer_states = mstates
        g = round_gate(params, r, cfg, xp)
        x = x_prev + g * (x_after - x_prev)
        if r == 0 and all(len(c) for c in copies):
            all_ids.append(np.concatenate(copies[0]))
            all_w.append(np.concatenate(copies[1]))
            all_off.append(np.concatenate(copies[2]))
        if should_halt(x_prev, x, plan, r):
            break

    x = _rms(x, params["final_norm.weight"], cfg.rms_norm_eps, xp)
    logits = xp.tensordot(x, params["lm_head.weight"], axes=([1], [1]))
    if all_ids:
        logits = _add_copy(logits, all_ids[0], all_w[0], all_off[0],
                           cfg.vocab_size, xp)
    if return_state or memory_states is not None:
        C = params["embed.weight"].shape[1]
        states = []
        for l in range(P):
            ms = final_mixer_states[l] if l < len(final_mixer_states) else None
            if ms is None:
                mp = params[f"blocks.{l}"]["mixer"]
                if "bank_b" in mp:
                    ms = {"a": _new_bank_state(mp["bank_a"], C),
                          "b": _new_bank_state(mp["bank_b"], C)}
                else:
                    ms = _new_bank_state(mp, C)
            st = {"mixer": ms}
            if cfg.retrieval_enabled:
                st["memory"] = mem_states[l]
            states.append(st)
        return logits, states
    return logits


# ----------------------------------------------------------- streaming state
def init_state(params, cfg, xp=np):
    states = []
    C = params["embed.weight"].shape[1]
    for l in range(cfg.physical_blocks):
        mp = params[f"blocks.{l}"]["mixer"]
        if "bank_b" in mp:
            mixer_state = {"a": _new_bank_state(mp["bank_a"], C),
                           "b": _new_bank_state(mp["bank_b"], C)}
        else:
            mixer_state = _new_bank_state(mp, C)
        st = {"mixer": mixer_state}
        if cfg.retrieval_enabled and "memory" in params[f"blocks.{l}"]:
            st["memory"] = init_memory_state(cfg, xp)
        states.append(st)
    return states


def _stack_token(x, token, params, cfg, xp, snapshot, r, plan):
    states = []
    copy_ids, copy_w = np.empty(0, np.int64), np.empty(0, np.float64)
    P = plan.physical_blocks
    cue = depth_cue(params, r, cfg, xp)
    if cue is not None:
        x = x + cue
    for l in range(P):
        p = params[f"blocks.{l}"]
        snap = snapshot[l]
        h = _rms(x, p["ln1.weight"], cfg.rms_norm_eps, xp)
        m, mixer_st = mixer_step(h, p["mixer"], snap["mixer"], xp)
        mem_st = snap.get("memory")
        if cfg.retrieval_enabled and "memory" in p and mem_st is not None:
            write = (r == plan.write_round)
            rv, ci, cw, mem_st = retrieval_step(
                h, token, p["memory"], mem_st, cfg, xp, write=write)
            x = x + m + rv
        else:
            x = x + m
            if r == 0 and l == P - 1 and len(ci):
                copy_ids, copy_w = ci, cw
        h2 = _rms(x, p["ln2.weight"], cfg.rms_norm_eps, xp)
        x = x + moe_forward(xp.reshape(h2, (1, -1)), p["moe"], cfg,
                            xp, sparse=(xp is np))[0]
        states.append({"mixer": mixer_st, "memory": mem_st})
    return x, states, copy_ids, copy_w


def model_step(params, token, state, cfg, xp=np, plan=None):
    """One-token streaming inference. State is committed ONCE per token."""
    token = int(token)
    plan = plan or make_loop_plan(cfg)
    snapshot = loop_snapshot(state)                  # past-only for all rounds
    x = params["embed.weight"][token]
    committed = None
    copy_ids, copy_w = np.empty(0, np.int64), np.empty(0, np.float64)

    for r in range(plan.rounds):
        x_prev = x
        x_after, states, ci, cw = _stack_token(
            x, token, params, cfg, xp, snapshot, r, plan)
        g = round_gate(params, r, cfg, xp)
        x = x_prev + g * (x_after - x_prev)
        if r == plan.write_round:
            committed = states
        if r == 0 and len(ci):
            copy_ids, copy_w = ci, cw
        if should_halt(x_prev, x, plan, r):
            break

    if committed is not None:
        for l, st in enumerate(committed):
            state[l]["mixer"] = st["mixer"]
            if st["memory"] is not None:
                state[l]["memory"] = st["memory"]
    x = _rms(x, params["final_norm.weight"], cfg.rms_norm_eps, xp)
    logits = xp.tensordot(x, params["lm_head.weight"], axes=([0], [1]))
    logits = _add_copy(logits, copy_ids, copy_w, None, cfg.vocab_size, xp)
    return logits, state


def state_nbytes(state, cfg) -> int:
    def walk(s):
        if isinstance(s, dict):
            return sum(walk(v) for v in s.values())
        if isinstance(s, (tuple, list)):
            return sum(walk(v) for v in s)
        if isinstance(s, np.ndarray):
            return int(s.nbytes)
        return 0
    total = 0
    for l in state:
        total += walk(l["mixer"])
        if "memory" in l:
            total += memory_state_nbytes(l["memory"], cfg)
    return total


# ------------------------------------------------------- parameter skeleton
def build_params(cfg, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    D, V = cfg.hidden_size, cfg.vocab_size

    def mixer():
        p = make_pole_params(cfg.num_poles, D, seed=int(rng.integers(1 << 30)))
        # Skeleton only for a model built WITHOUT a teacher. During TS2SC
        # migration convert.py overwrites the entire dictionary with poles
        # derived from eig(Wv@Wo) and W_mix from normalize(Wo@Wv) — no
        # training, no random init in the converted checkpoint.
        p["W_mix"] = np.zeros((D, D))
        if cfg.mixer_type == "gated_spectral":
            q = make_pole_params(cfg.num_poles, D, seed=int(rng.integers(1 << 30)))
            q["W_mix"] = np.zeros((D, D))
            p = {"bank_a": p, "bank_b": q,
                 "gate": rng.standard_normal((D, D)) / np.sqrt(D),
                 "W_mix": np.zeros((D, D))}
        return p

    def moe():
        E, I = cfg.num_experts, cfg.moe_intermediate_size
        dense = (cfg.model_family == "llama_dense" or E == 1)
        m = {"gate": rng.standard_normal((E, I, D)) / np.sqrt(D),
             "up": rng.standard_normal((E, I, D)) / np.sqrt(D),
             "down": rng.standard_normal((E, D, I)) / np.sqrt(I)}
        # A dense LlamaForCausalLM FFN has NO router. Omitting the key is the
        # signal that moe_forward must use its single-expert bitwise path.
        if not dense:
            m["router"] = rng.standard_normal((E, D)) / np.sqrt(D)
        if cfg.shared_expert_intermediate_size:
            S = cfg.shared_expert_intermediate_size
            m.update({"shared_gate": rng.standard_normal((S, D)) / np.sqrt(D),
                      "shared_up": rng.standard_normal((S, D)) / np.sqrt(D),
                      "shared_down": rng.standard_normal((D, S)) / np.sqrt(S)})
        return m

    params = {"embed.weight": rng.standard_normal((V, D)) * 0.02,
              "final_norm.weight": np.ones(D),
              "lm_head.weight": None}
    params.update(build_loop_params(cfg, seed))
    for l in range(cfg.physical_blocks):
        blk = {"ln1.weight": np.ones(D), "ln2.weight": np.ones(D),
               "mixer": mixer(), "moe": moe()}
        if cfg.retrieval_enabled:
            blk["memory"] = build_memory_params(cfg, seed=seed * 1000 + l + 17)
        params[f"blocks.{l}"] = blk
    if cfg.tie_word_embeddings:
        params["lm_head.weight"] = params["embed.weight"]
    else:
        params["lm_head.weight"] = rng.standard_normal((V, D)) * 0.02
    return params
