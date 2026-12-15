"""Teacher specifications and HF-config-driven dimension inference.

CURRENT TEST TARGET: qwen3-0.6b
-------------------------------
The upstream A2.0 baseline is Qwen3-0.6B -> SimplCore 0.6646B. It is a DENSE
full-attention model (no MoE routing), so it is the easiest possible migration
and the one we validate FIRST. Its real HF config is used verbatim below.

HONESTY NOTE
------------
`qwen4-35b-a3b` is a FORWARD-LOOKING target name, not a published checkpoint
identifier at the time of writing. Its numbers are marked provisional=True.
The production path is `config_from_hf()`, which reads the REAL config.json of
whatever checkpoint is mounted on the cloud GPU and derives every dimension
from it.
"""
from __future__ import annotations

import json
import os

from ..config import SimplCoreConfig

SPECS = {
    # ---- FIRST test target: upstream A2.0 baseline ------------------------
    # Qwen3-0.6B: dense MLP, full softmax attention, GQA 16q/8kv, head_dim=128
    # (note head_dim != hidden_size // n_heads = 64 — MUST be read explicitly).
    # 28 layers, 1024 hidden, 3072 FFN, 151936 vocab, tied embeddings.
    # A2.0 measured: 99.84% bitwise weights, FFN cosine 1.0000, bare mixer
    # 0.1024 -> 0.6659 after 195 real-activation steps.
    "qwen3-0.6b": {
        "provisional": False,
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": 151936,
        "hidden_size": 1024,
        "num_hidden_layers": 28,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 3072,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
        "note": "PRIMARY test target. Dense full attention; no router.",
    },
    "qwen3-30b-a3b": {
        "provisional": False,
        "model_type": "qwen3_moe",
        "vocab_size": 151936,
        "hidden_size": 2048,
        "num_hidden_layers": 48,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 768,
        "shared_expert_intermediate_size": 0,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
    },
    "qwen4-35b-a3b": {
        "provisional": True,
        "model_type": "qwen4_moe",
        "vocab_size": 151936,
        "hidden_size": 2560,
        "num_hidden_layers": 48,
        "num_attention_heads": 40,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 768,
        "shared_expert_intermediate_size": 0,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
        "note": "PROVISIONAL. Use config_from_hf() on the real checkpoint.",
    },
}


def _first(d: dict, *keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def infer_family(hf: dict) -> str:
    """A2.0 §01: decide 直搬/变换/重组 by inspecting the REAL config.json.

    Upstream baselines are `architectures == ["LlamaForCausalLM"]` dense
    models; our Qwen4-35B-A3B target is a sparse MoE. Never guess from the
    model name alone.
    """
    arch = _first(hf, "architectures", default=[])
    if isinstance(arch, str):
        arch = [arch]
    arch_s = " ".join(arch).lower()
    has_experts = any(k in hf for k in (
        "num_experts", "n_experts", "num_local_experts",
        "num_experts_per_tok", "moe_intermediate_size"))
    if has_experts or "moe" in arch_s:
        return "qwen_moe"
    if "llama" in arch_s or "qwen" in str(hf.get("model_type", "")).lower() \
            or "minicpm" in str(hf.get("model_type", "")).lower():
        return "llama_dense"
    return "llama_dense"      # safest default: dense MLP naming


def config_from_hf(hf: dict, **overrides) -> SimplCoreConfig:
    """Derive a SimplCoreConfig from a real HuggingFace config.json.

    Handles LlamaForCausalLM (Qwen3-0.6B/1.7B, MiniCPM5-1B, LLaMA, Mistral,
    TinyLlama) AND Qwen2Moe / Qwen3Moe / Qwen4Moe, nested `text_config`,
    `num_experts_per_tok`, and GQA head counts.
    """
    if isinstance(hf.get("text_config"), dict):
        hf = {**hf, **hf["text_config"]}

    D = int(_first(hf, "hidden_size", "n_embd", "d_model"))
    layers = int(_first(hf, "num_hidden_layers", "n_layer", "num_layers"))
    n_q = int(_first(hf, "num_attention_heads", "n_head", "n_query_heads",
                     default=max(1, D // 128)))
    n_kv = int(_first(hf, "num_key_value_heads", "num_kv_heads",
                      "n_kv_heads", default=n_q))          # LLaMA: == n_q
    hd = int(_first(hf, "head_dim", "attention_head_dim",
                    default=D // n_q if n_q else 128))
    family = infer_family(hf)
    E = int(_first(hf, "num_experts", "n_experts", "num_local_experts",
                   default=1 if family == "llama_dense" else 128))
    topk = int(_first(hf, "num_experts_per_tok", "num_experts_per_topk",
                      "top_k", default=1 if family == "llama_dense" else 8))
    I = int(_first(hf, "moe_intermediate_size", "expert_intermediate_size",
                   "intermediate_size", "ffn_hidden_size", default=4 * D))
    S = int(_first(hf, "shared_expert_intermediate_size",
                   "shared_expert_intermediate", default=0))
    V = int(_first(hf, "vocab_size", default=151936))
    eps = float(_first(hf, "rms_norm_eps", "layer_norm_eps", default=1e-6))
    tie = bool(_first(hf, "tie_word_embeddings", default=False))
    reduce = overrides.get("proj_reduce", "group_mean")
    arch = _first(hf, "architectures", default=[])
    arch_s = ",".join(arch) if isinstance(arch, (list, tuple)) else str(arch)

    # proj_reduce="full" keeps ALL n_q query heads: k/v are expanded along
    # the GQA group order, so key/value/query widths are all n_q*hd.
    # (Previously dk stayed at n_kv*hd, which silently truncated the
    #  expanded Wk and broke exact retrieval for the 0.6B baseline.)
    full = (reduce == "full")
    dk = (n_q if full else n_kv) * hd
    dq = n_q * hd if full else dk
    dv = n_q * hd if full else dk
    heads = n_q if full else n_kv

    cfg = SimplCoreConfig(
        vocab_size=V, hidden_size=D, num_layers=layers,
        model_family=family, architectures=arch_s,
        num_experts=max(1, E), top_k=max(1, min(topk, max(1, E))),
        moe_intermediate_size=I, shared_expert_intermediate_size=S,
        mem_key_dim=dk, mem_value_dim=dv, mem_query_dim=dq,
        mem_head_dim=hd, mem_heads=heads,
        teacher_n_query_heads=n_q, teacher_n_kv_heads=n_kv,
        teacher_head_dim=hd,
        teacher_name=str(_first(hf, "_name_or_path", "model_type", default="")),
        tie_word_embeddings=tie, rms_norm_eps=eps,
        provisional=False,
    )
    for k, v in overrides.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg.validate()


def spec_to_config(spec: dict, target_name: str = "", **overrides) -> SimplCoreConfig:
    hf = {k: v for k, v in spec.items()
          if k not in ("provisional", "note")}
    cfg = config_from_hf(hf, **overrides)
    cfg.provisional = bool(spec.get("provisional", False))
    cfg.teacher_name = target_name or str(overrides.get("teacher_name", ""))
    return cfg.validate()


def load_hf_config(path: str) -> dict:
    with open(os.path.join(path, "config.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)
