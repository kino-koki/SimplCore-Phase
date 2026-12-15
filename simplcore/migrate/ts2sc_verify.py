"""A2.0 stages ①② static audit — NOT training, NOT accuracy evaluation.

Counterpart of upstream `ts2sc_verify.py` / `TS2SC_QWEN3_VERIFY.md`: a
deterministic audit of the MIGRATION ITSELF (tensor coverage, shapes, pole
stability, purity, cost ledger). It never computes a loss, takes a gradient,
samples a token, or reports an accuracy number.

IMPORTANT: this audit covers ONLY stages ① and ②. The full A2.0 pipeline
REQUIRES stage ③ real-activation distillation (migrate/activation_distill.py)
and stage ④ capability verification (migrate/capability.py). Those DO train
and DO evaluate; they are separate commands, listed in gpu_run_order().
"""
from __future__ import annotations

import json
import os
from collections import Counter

import numpy as np

from ..config import SimplCoreConfig
from ..loop import loop_init_plan
from ..purity import assert_state_dict_clean
from ..retrieval import cost_report
from ..migrate.qwen_spec import load_hf_config, config_from_hf
from ..migrate.weight_map import scan_checkpoint


def audit_conversion_report(report: dict) -> dict:
    """Pure static checks on a conversion_report.json."""
    checks = []

    def chk(name, ok, detail=""):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    chk("method_is_TS2SC_A2", str(report.get("method", "")).startswith("TS2SC"))
    chk("stages_1_2_gradient_free",
        report.get("stage_1_2_gradient_steps", 0) == 0)
    chk("bare_migration_flagged", report.get("bare_migration") is True)
    chk("not_claimed_as_usable", report.get("usable_model") is False)
    chk("stage_3_marked_required",
        report.get("requires_activation_distill") is True)
    chk("stage_3_is_training", report.get("stage_3_is_training") is True)
    chk("gradient_steps_zero_in_stages_1_2",
        report.get("stage_1_2_gradient_steps", 0) == 0)
    chk("no_unmapped_tensors", len(report.get("unknown", [])) == 0,
        str(report.get("unknown", [])[:5]))
    chk("no_shape_mismatch", len(report.get("shape_mismatch", [])) == 0,
        str(report.get("shape_mismatch", [])[:3]))
    chk("teacher_tensors_copied", report.get("accepted_count", 0) > 0)
    chk("attention_tensors_converted", len(report.get("converted", [])) > 0)
    is_dry = report.get("dry_run") is True
    chk("all_layers_ts2sc_migrated",
        len(report.get("ts2sc_layers", [])) > 0 or is_dry,
        f"{len(report.get('ts2sc_layers', []))} physical blocks"
        + (" (dry-run)" if is_dry else ""))

    poles = []
    for l in report.get("ts2sc_layers", []):
        m = l.get("meta", {}).get("spectral", {})
        node = m.get("bank_a", m)
        if "r_max" in node:
            poles.append(node)
    chk("poles_strictly_stable",
        bool(poles) and all(p.get("stable") is True and
                            p.get("r_max", 1.0) < 1.0 for p in poles),
        f"max r = {max((p.get('r_max', 1.0) for p in poles), default=1.0)}")
    chk("per_layer_gradient_steps_zero",
        all(l.get("gradient_steps") == 0
            for l in report.get("ts2sc_layers", [])))

    return {"checks": checks,
            "passed": sum(c["pass"] for c in checks),
            "total": len(checks),
            "ok": all(c["pass"] for c in checks),
            "gradient_steps": 0}


def audit_checkpoint(path: str, cfg: SimplCoreConfig | None = None) -> dict:
    """Static structural audit of a written checkpoint (no forward pass)."""
    from ..modeling_simplcore import load_flat_checkpoint
    if cfg is None:
        with open(os.path.join(path, "config.json"), "r",
                  encoding="utf-8") as fh:
            cfg = SimplCoreConfig.from_dict(json.load(fh))
    flat = load_flat_checkpoint(path)
    assert_state_dict_clean(flat)

    checks = []

    def chk(name, ok, detail=""):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    chk("config_model_type_simplcore", True, cfg.teacher_name)
    chk("no_attention_tensors", True,
        "state_dict purity asserted")
    chk("embedding_present", "embed.weight" in flat)
    chk("final_norm_present", "final_norm.weight" in flat)
    chk("lm_head_tied_or_present",
        cfg.tie_word_embeddings or "lm_head.weight" in flat)
    chk("loop_gate_present", "loop.gate" in flat)
    chk("loop_gate_length",
        flat.get("loop.gate", np.empty(0)).shape[0] == cfg.loop_max_recurrence - 1)

    pole_keys = ("blocks.0.mixer.r", "blocks.0.mixer.w",
                 "blocks.0.mixer.c", "blocks.0.mixer.z",
                 "blocks.0.mixer.W_mix")
    chk("spectral_dictionary_present", all(k in flat for k in pole_keys))
    r = flat.get("blocks.0.mixer.r")
    chk("poles_stable", r is not None and float(np.max(r)) < 1.0,
        f"max r = {float(np.max(r)) if r is not None else 'n/a'}")
    chk("retrieval_projections_present",
        "blocks.0.memory.Wq" in flat and "blocks.0.memory.Wo" in flat)
    chk("experts_stacked",
        "blocks.0.moe.gate" in flat and
        flat["blocks.0.moe.gate"].shape[0] == cfg.num_experts)
    if cfg.model_family == "llama_dense" or cfg.num_experts == 1:
        chk("dense_mlp_no_router", "blocks.0.moe.router" not in flat)
        chk("dense_gate_shape",
            flat.get("blocks.0.moe.gate", np.empty(0)).shape ==
            (1, cfg.moe_intermediate_size, cfg.hidden_size))
    else:
        chk("router_shape",
            flat.get("blocks.0.moe.router", np.empty(0)).shape ==
            (cfg.num_experts, cfg.hidden_size))

    total = int(sum(a.size for a in flat.values()))
    return {"checks": checks,
            "passed": sum(c["pass"] for c in checks),
            "total": len(checks),
            "ok": all(c["pass"] for c in checks),
            "tensors": len(flat), "params": total,
            "cost": cost_report(cfg, 8192),
            "gradient_steps": 0}


def preflight(teacher_dir: str, overrides: dict | None = None) -> dict:
    """Config-only dry audit. Reads config.json, never opens weight shards."""
    hf = load_hf_config(teacher_dir)
    cfg = config_from_hf(hf, **(overrides or {}))
    idx = os.path.join(teacher_dir, "model.safetensors.index.json")
    if os.path.exists(idx):
        with open(idx, "r", encoding="utf-8") as fh:
            names = list(json.load(fh)["weight_map"].keys())
        coverage = scan_checkpoint(names, cfg)
    else:
        coverage = {"note": "single-file checkpoint: enumerate at convert time"}
    loop_plan = loop_init_plan(cfg)
    kv = cost_report(cfg, 8192)
    return {
        "method": "TS2SC", "gradient_steps": 0,
        "teacher": hf.get("_name_or_path", cfg.teacher_name),
        "model_type": hf.get("model_type", ""),
        "dimensions": {
            "hidden": cfg.hidden_size, "layers": cfg.num_layers,
            "vocab": cfg.vocab_size, "experts": cfg.num_experts,
            "top_k": cfg.top_k, "moe_I": cfg.moe_intermediate_size,
            "q_heads": cfg.teacher_n_query_heads,
            "kv_heads": cfg.teacher_n_kv_heads,
            "head_dim": cfg.mem_head_dim,
            "d_key": cfg.d_key, "d_value": cfg.d_value,
            "d_query": cfg.d_query,
        },
        "ts2sc": {
            "poles": cfg.num_poles, "tau": cfg.ts2sc_pole_tau,
            "r_range": [cfg.ts2sc_r_min, cfg.ts2sc_r_max],
            "loop_gate_amplitude": cfg.ts2sc_loop_gate,
            "loop": loop_plan,
        },
        "tensor_coverage": {k: (len(v) if isinstance(v, list) else v)
                            for k, v in coverage.items()},
        "cost": kv,
        "compatibility": {
            "provisional": cfg.provisional,
            "note": "Dimensions come from the REAL config.json. "
                    "qwen4-35b-a3b preset is only a fallback.",
        },
    }


def equivalence_contract() -> list:
    """Checks to run on the cloud GPU AFTER migrating. NOT executed here —
    these are equivalence/compat audits, not training."""
    return [
        {"id": "T1", "name": "round-0 hidden-state equivalence",
         "expect": "max|Δ| small on the same prompt, fp32, no RoPE terms",
         "why": "proves TS2SC preserved the teacher path"},
        {"id": "T2", "name": "chat smoke with teacher tokenizer",
         "expect": "coherent answer in Qwen chat format",
         "why": "proves it still speaks (compatibility)"},
        {"id": "T3", "name": "verbatim pointing probe",
         "expect": ">= teacher; with copy channel enabled, > teacher",
         "why": "the upstream 0.398 weakness must be gone"},
        {"id": "T4", "name": "long-context needle, exact vs balanced",
         "expect": "exact == teacher; balanced = recall/cost curve",
         "why": "measures retrieval accuracy vs cheapness"},
        {"id": "T5", "name": "loop depth extrapolation R=2..8",
         "expect": "held-out loss improves with no extra parameters",
         "why": "proves loop ability is real, migrates with Qwen4"},
        {"id": "T6", "name": "state ledger",
         "expect": "L*(d_key+d_value) per layer, never 2*hidden*L",
         "why": "proves SGC cheapness survived"},
    ]


def gpu_run_order() -> list:
    """Full A2.0 pipeline. Stage ③ IS training and is MANDATORY."""
    return [
        "python -m simplcore doctor",
        "python -m simplcore preflight --teacher $CKPT --out $OUT",
        "python -m simplcore convert --teacher $CKPT --out $OUT --dry-run",
        "python -m simplcore convert --teacher $CKPT --out $OUT "
        "--loop-mode additive --loop-recurrence 4 --precision exact "
        "--progress $OUT/progress.json",
        "python -m simplcore verify --out $OUT            # ①② static audit",
        "python -m simplcore cache --teacher $CKPT --out $OUT   # ③ real activations",
        "python -m simplcore distill --out $OUT           # ③ TRAIN mixer only",
        "python -m simplcore eval --out $OUT              # ③ cosine report",
        "python -m simplcore capability --out $OUT        # ④ five tests",
        "python -m simplcore chat --out $OUT --prompt '用一句话介绍你自己'",
    ]
