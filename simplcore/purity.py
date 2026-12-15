"""Purity / compatibility guards.

Two different audits, deliberately kept separate:

  * INPUT (teacher checkpoint)  — attention tensors are EXPECTED. They are
    classified as `converted` (q/k/v/o -> retrieval projections) or `dropped`
    (rotary buffers, masks). An unknown tensor is a hard error, never silently
    ignored, because a silently dropped tensor is the classic reason a
    converted LLM "stops speaking".
  * OUTPUT (SimplCore checkpoint) — no attention tensor may remain. The
    retrieval projections carry neutral names (Wq/Wk/Wv/Wo/q_rms/k_rms), so
    the audit is about *function*, not about string-matching intent.

Config-level guard rejects fields that would destroy the cost contract
(KV cache, full attention, positional tables, max_len, RoPE/YaRN/GQA knobs).
Teacher provenance counters are explicitly whitelisted.
"""
from __future__ import annotations

import re
from dataclasses import fields

# Attention-era *output* tensor names. Note: q_rms / k_rms are per-head RMSNorm
# gains inside the retrieval read — they are NOT query/key projections.
OUTPUT_FORBIDDEN = (
    "self_attn", "self_attention", "q_proj", "k_proj", "v_proj", "o_proj",
    "q_norm.", "k_norm.", "rotary", "inv_freq", "kv_cache", "attn_mask",
    "position_embeddings", "pos_emb", "position_ids", "scaled_dot_product",
)
OUTPUT_RE = [re.compile(p) for p in (
    r"self_attn\.", r"self_attention\.", r"\.(q|k|v|o)_proj\.",
    r"rotary_emb", r"inv_freq", r"kv_cache", r"attn_mask",
)]

CONFIG_BANNED = ("kv_cache", "full_attention", "self_attn", "self_attention",
                 "q_proj", "k_proj", "v_proj", "position_embedding",
                 "pos_emb", "max_position", "max_len", "sliding_window",
                 "gqa", "yarn", "attn_mask")

PROVENANCE_FIELDS = {"teacher_name", "teacher_n_query_heads",
                     "teacher_n_kv_heads", "teacher_head_dim",
                     "provisional", "position_mode"}


def assert_config_clean(cfg) -> None:
    cfg.validate()
    for f in fields(cfg):
        if f.name in PROVENANCE_FIELDS:
            continue
        low = f.name.lower()
        for tok in CONFIG_BANNED:
            if tok in low:
                raise AssertionError(f"cost-destroying config field: {f.name}")


def assert_module_clean(obj, _depth: int = 0) -> None:
    if _depth > 4 or obj is None:
        return
    cname = type(obj).__name__.lower()
    for tok in ("selfattention", "qkvattention", "rotaryembedding", "kvcache"):
        if tok in cname:
            raise AssertionError(f"attention-era class: {type(obj).__name__}")
    d = getattr(obj, "__dict__", None)
    if not isinstance(d, dict):
        return
    for key, val in d.items():
        low = key.lower()
        for tok in ("self_attn", "self_attention", "kv_cache", "rotary_emb",
                    "q_proj", "k_proj", "v_proj", "o_proj"):
            if tok in low:
                raise AssertionError(f"attention-era attribute: {key}")
        if key.startswith("_") or isinstance(val, (int, float, str, bool, type(None))):
            continue
        if hasattr(val, "__dict__") and not isinstance(val, (list, tuple, dict)):
            assert_module_clean(val, _depth + 1)


def assert_state_dict_clean(state_dict: dict) -> None:
    bad = [k for k in state_dict
           if any(p.search(k) for p in OUTPUT_RE) or
           any(t in k.lower() for t in OUTPUT_FORBIDDEN)]
    if bad:
        raise AssertionError(f"attention tensors survived conversion: {bad[:8]}")


def scan_weight_names(names) -> dict:
    """Audit a TEACHER checkpoint's tensor names (input side)."""
    from .migrate.weight_map import classify
    out = {"accepted": [], "converted": [], "dropped": [], "unknown": []}
    for n in names:
        cat, dest = classify(n)
        out[cat].append({"name": n, "dest": dest} if dest else n)
    return out


def assert_conversion_clean(report: dict, strict: bool = True) -> None:
    """Fail the conversion if any tensor was unaccounted for."""
    if report.get("shape_mismatch"):
        raise AssertionError(
            f"shape mismatch: {report['shape_mismatch'][:4]}")
    if strict and report.get("unknown"):
        raise AssertionError(
            f"unmapped teacher tensors: {report['unknown'][:8]}")
    if not report.get("accepted") or not report.get("converted"):
        raise AssertionError("conversion did not copy teacher weights")


def compatibility_contract(cfg) -> dict:
    """The invariants that make a TS2SC-migrated Qwen still speak. Kept as
    data so the cloud preflight can audit it without running the model."""
    return {
        "method": "TS2SC/A2.0",
        "stage": "①② complete — ③ REQUIRED before any capability claim",
        "bare_migration": True, "usable_model": False,
        "stage_1_2_gradient_steps": 0,
        "stage_3_is_training": cfg.a2_activation_distill,
        "requires_activation_distill": cfg.a2_requires_distill,
        "upstream_bare_end_to_end_cosine": 0.057,
        "model_family": cfg.model_family,
        "teacher_embeddings_copied": True,
        "teacher_norms_copied": True,
        "teacher_router_and_all_experts_copied": True,
        "teacher_qkv_o_biases_reused_as_retrieval": True,
        "teacher_attention_biases_preserved": True,
        "retrieval_gate_on": cfg.mem_gate_init > 0.5,
        "spectral_mixer_ts2sc_derived": cfg.ts2sc_enabled,
        "spectral_poles_from_eig_WvWo": True,
        "loop_round_0_is_teacher_path": True,
        "extra_loop_rounds_ts2sc_gated": True,
        "extra_hops_gated": True,
        "copy_channel_off_at_migration": cfg.mem_copy_scale == 0.0,
        "positional_table": cfg.position_mode,
        "provisional_target": cfg.provisional,
        "note": "Stages ①② preserve 86.6% of the teacher bitwise and reuse "
                "q/k/v/o for exact content routing. This is NOT sufficient: "
                "A2.0 measured bare end-to-end cosine ~0.057 because an "
                "input-independent SGC kernel cannot reproduce attention. "
                "Stage ③ real-activation distillation (mixer only, 13.4%) "
                "and stage ④ T5 coherent-speech test are MANDATORY before "
                "this checkpoint may be called a working model.",
    }
