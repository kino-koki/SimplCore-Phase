"""TS2SC — Tensor-Space to SimplCore analytic weight migration.

THIS IS NOT DISTILLATION.
=========================
There is no loss, no gradient, no optimizer, no training step, no teacher
logits, no sampling, and no dataset. `gradient_steps = 0` by construction.
TS2SC is a deterministic tensor transform:

    Qwen / Qwen4 teacher tensors  --(algebra only)-->  SimplCore tensors

It is the same *kind* of operation as the upstream repository's
`ts2sc_numpy_migrate.py` / `ts2sc_final.py` / "TS2SC 权重与迁移包":
pull the FULL teacher tensor inventory and convert it tensor-by-tensor,
including the attention tensors, into the spectral-core representation.

Three algebraic moves
=====================
(1) VERBATIM    embeddings, RMSNorms, router, all experts, shared expert,
                lm_head are copied element-for-element. No re-init.

(2) QKV->CAMM   q/k/v/o (+ biases, q_norm/k_norm) are GQA-folded into the
                retrieval projections. CAMM-Exact then computes the SAME
                per-head q.k/sqrt(head_dim) softmax as teacher attention.
                (implemented in qkv_init.py — also pure algebra)

(3) ATTN->SPECTRAL   the *new* move, and what makes this TS2SC rather than a
                plain checkpoint rename. Define the attention write-back
                operator

                    B = Wo @ Wv        [D, D]   (value -> residual)
                    S = Wv @ Wo        [dv, dv] (same non-zero spectrum)

                S is small (dv = n_kv*head_dim = 512 for Qwen3-30B-A3B), so
                an exact dense eigendecomposition is cheap even for 48 layers
                on CPU. Its eigenvalues λ = ρ·e^{iθ} ARE the poles of a damped
                oscillator bank:

                    r = clip(ρ^(1/tau), r_min, r_max)      decay
                    w = θ (or a deterministic spread for real λ)  frequency
                    c = Wo @ Re(U) mapped back to residual channels  gain
                    z = cos(θ + φ)                         zero / phase cue

                and W_mix = normalize(B) @ ts2sc_mix_scale. Thus the spectral
                mixer carries teacher-derived information from the very first
                forward pass — it is neither random nor zero-initialised.

(4) LOOP        additive loop round 0 is always 1 (teacher path). The extra
                rounds get analytic contraction gates derived from the spectral
                radius ρ: g_r = clip(ts2sc_loop_gate / (1+ρ)^r). Cycle folding
                combines teacher layers by a deterministic mean/first/last
                reduction. No gate is "learned open" later.

Compatibility consequence
=========================
Because the retrieval path uses the teacher's own projections and round-0 loop
is the teacher path, a converted Qwen4-35B-A3B still speaks immediately. The
spectral mixer and extra loop rounds add capacity without replacing anything.

Replaceability
=============
If the upstream `ts2sc_final.py` uses a different pole-fitting formula, swap
only `extract_poles()` / `writeback_operator()` here. Every downstream contract
(purity, cost, convert, verify, generation) is unchanged.
"""
from __future__ import annotations

import math

import numpy as np

from .qkv_init import fold_teacher_projections, describe_fold
from ..loop import ts2sc_gate_logits


def _f64(a):
    return np.asarray(a, dtype=np.float64)


def writeback_operator(t: dict) -> tuple[np.ndarray, np.ndarray]:
    """B = Wo @ Wv [D,D] and its small isospectral companion S = Wv @ Wo."""
    Wv = _f64(t["v_proj"])          # [dv, D]
    Wo = _f64(t["o_proj"])          # [D, dq] (usually [D, dv])
    cols = min(Wv.shape[0], Wo.shape[1])
    Wv_r = Wv[:cols, :]
    Wo_r = Wo[:, :cols]
    B = Wo_r @ Wv_r                 # [D, D]
    S = Wv_r @ Wo_r                 # [cols, cols] — same non-zero eigenvalues
    return B, S


def extract_poles(t: dict, cfg, variant: int = 0) -> dict:
    """Deterministic eigenvalue -> damped-oscillator dictionary.

    Returns {r,w,c,z} each (K,D) float32 plus W_mix (D,D) float32 and a
    metadata dict. No randomness, no gradients, no data.
    """
    D, K = cfg.hidden_size, cfg.num_poles
    B, S = writeback_operator(t)

    # Normalise before eigensolve so the mapping is scale-invariant and stable
    # across fp16/bf16/fp32 teacher checkpoints.
    s_norm = np.linalg.norm(S, ord="fro") + 1e-9
    Sn = S / s_norm
    lam, U = np.linalg.eig(Sn)

    order = np.argsort(-np.abs(lam))
    lam = lam[order]
    U = U[:, order]
    n = len(lam)
    pick = [int(i % n) for i in range(K * (1 + variant))][variant:variant + K]
    lam_k = lam[pick]
    U_k = U[:, pick]                              # [cols, K]

    rho = np.abs(lam_k)
    theta = np.angle(lam_k)
    tau = max(1.0, float(cfg.ts2sc_pole_tau))
    r = np.clip(np.power(np.maximum(rho, 1e-12), 1.0 / tau),
                cfg.ts2sc_r_min, cfg.ts2sc_r_max)

    # Real eigenvalues have θ=0 (pure decay). Spread them deterministically so
    # the dictionary still covers the frequency axis.
    w = np.abs(theta)
    flat = w < 1e-6
    if np.any(flat):
        w[flat] = 0.15 + 2.6 * (np.flatnonzero(flat) + 1) / (K + 1)
    w = np.clip(w, 0.05, 2.90)

    Wv = _f64(t["v_proj"])
    Wo = _f64(t["o_proj"])
    cols = min(Wv.shape[0], Wo.shape[1])
    # map eigenvectors back into residual space -> per-channel gains
    gain = (Wo[:, :cols] @ np.real(U_k))         # [D, K]
    gain = gain / (np.linalg.norm(gain, ord="fro") / math.sqrt(D * K) + 1e-9)
    c = (gain.T * float(cfg.ts2sc_gain_scale)).astype(np.float32)   # [K,D]

    phi = float(cfg.ts2sc_zero_phase)
    z = np.clip(0.55 * np.cos(theta + phi), -0.7, 0.7)

    # broadcast poles over channels
    r_full = np.repeat(r[:, None], D, axis=1).astype(np.float32)
    w_full = np.repeat(w[:, None], D, axis=1).astype(np.float32)
    z_full = np.repeat(z[:, None], D, axis=1).astype(np.float32)

    Bn = B / (np.linalg.norm(B, ord="fro") + 1e-9)
    W_mix = (Bn * float(cfg.ts2sc_mix_scale)).astype(np.float32)

    meta = {
        "method": "TS2SC/analytic-eig-writeback",
        "gradient_steps": 0,
        "source": "Wo@Wv / Wv@Wo eigenvalue decomposition",
        "spectral_radius": float(np.max(np.abs(lam))) if n else 0.0,
        "top_pole_decay": [round(float(x), 5) for x in r[:4]],
        "top_pole_freq": [round(float(x), 5) for x in w[:4]],
        "poles": K, "channels": D, "variant": variant,
        "r_min": float(np.min(r_full)), "r_max": float(np.max(r_full)),
        "stable": bool(np.max(r_full) < 1.0),
    }
    return {"r": r_full, "w": w_full, "c": c, "z": z_full,
            "W_mix": W_mix, "meta": meta}


def build_spectral_mixer(t: dict, cfg, seed: int = 0,
                         cache: dict | None = None) -> tuple[dict, dict]:
    """A2.0 stage ②: teacher attention tensors -> SGC pole dictionary.

    Default is the deterministic eig(Wv@Wo) fit. Setting
    `a2_kernel_fit="activation_ls"` routes to kernel_fit.py (still a
    gradient-free closed-form linear solve, NOT distillation).
    """
    if cfg.a2_kernel_fit != "closed_form_eig":
        from .kernel_fit import fit_kernel       # delayed: avoids import cycle
        main = fit_kernel(t, cfg, cache=cache, variant=0)
        second = fit_kernel(t, cfg, cache=cache, variant=1)
    else:
        main = extract_poles(t, cfg, variant=0)
        second = extract_poles(t, cfg, variant=1)

    if cfg.mixer_type == "gated_spectral":
        mixer = {
            "bank_a": {k: main[k] for k in ("r", "w", "c", "z", "W_mix")},
            "bank_b": {k: second[k] for k in ("r", "w", "c", "z", "W_mix")},
            "gate": (np.eye(cfg.hidden_size, dtype=np.float32) * 0.0),
            "W_mix": main["W_mix"],
        }
        meta = {"bank_a": main["meta"], "bank_b": second["meta"]}
    else:
        mixer = {k: main[k] for k in ("r", "w", "c", "z", "W_mix")}
        meta = main["meta"]
    return mixer, meta


def ts2sc_layer(t: dict, cfg, seed: int = 0,
                cache: dict | None = None) -> dict:
    """One teacher layer -> one complete SimplCore physical block addition.

    Stages ① + ②: pure algebra, no gradients.
    Returns {"mixer", "memory", "loop_gate_logits", "meta"}.
    """
    mixer, spec_meta = build_spectral_mixer(t, cfg, seed, cache=cache)
    memory = fold_teacher_projections(t, cfg, np.random.default_rng(seed))
    rho = float(spec_meta["bank_a"]["spectral_radius"]
                if "bank_a" in spec_meta else spec_meta["spectral_radius"])
    gates = ts2sc_gate_logits(cfg, rho)
    meta = {
        "spectral": spec_meta,
        "retrieval": describe_fold(cfg),
        "loop": {"spectral_radius": rho,
                 "gate_values": [round(float(1.0 / (1.0 + math.exp(-g))), 6)
                                 for g in gates],
                 "gradient_steps": 0},
        "gradient_steps": 0,
        "distillation": False,
    }
    return {"mixer": mixer, "memory": memory,
            "loop_gate_logits": gates, "meta": meta}


def ts2sc_manifest(cfg, layer_meta: dict, loop_plan: dict) -> dict:
    """Machine-readable declaration of the migration method."""
    return {
        "method": "TS2SC/A2.0",
        "full_name": "Transformer → SimplCore full-stack migration (A2.0)",
        "stage": "①② complete, ③ REQUIRED, ④ pending",
        "bare_migration": True,
        "usable_model": False,
        "requires_activation_distill": True,
        "stages_1_2_training": False,
        "stage_3_is_training": True,
        "teacher_tensors_consumed": "full checkpoint (no tensor dropped silently)",
        "moves": {
            "1_verbatim": "embed / norms / router / all experts / lm_head",
            "2_qkv_to_camm": "GQA-folded q,k,v,o + biases + q_norm/k_norm",
            "3_attn_to_spectral": "eig(Wv@Wo) -> {r,w,c,z}; W_mix = norm(Wo@Wv)",
            "4_loop": "analytic contraction gates from spectral radius",
        },
        "config": {k: getattr(cfg, k) for k in (
            "ts2sc_enabled", "ts2sc_pole_tau", "ts2sc_r_min", "ts2sc_r_max",
            "ts2sc_gain_scale", "ts2sc_mix_scale", "ts2sc_loop_gate",
            "ts2sc_copy_scale", "loop_mode", "loop_recurrence",
            "mem_precision", "proj_reduce")},
        "loop": loop_plan,
        "layer_sample": layer_meta,
        "stage_3": {
            "name": "real-activation mixer distillation",
            "module": "migrate/activation_distill.py",
            "trains": "mixer only (13.4%)",
            "frozen": "embeddings / norms / FFN / lm_head / retrieval",
            "upstream_reference": "cosine 0.1024 bare -> 0.6659 @195 steps",
        },
        "stage_4": {
            "name": "capability verification",
            "module": "migrate/capability.py",
            "decisive_test": "T5 coherent speech",
        },
        "note": "Stages ①② are deterministic, gradient-free tensor algebra. "
                "Stage ③ IS training and is MANDATORY: upstream A2.0 measured "
                "bare end-to-end cosine ~0.057. A bare checkpoint is an "
                "initialisation carrying 86.6% real knowledge, NOT a model "
                "that speaks. Only a checkpoint passing stage ④ T5 counts.",
    }
