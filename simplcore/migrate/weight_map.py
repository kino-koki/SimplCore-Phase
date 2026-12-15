"""HF Qwen-MoE tensor name -> SimplCore parameter name.

Shape convention: HF `Linear.weight` is [out_features, in_features], applied as
y = x @ W.T. Direct mappings preserve that convention, so NO transpose is
needed for embeddings / norms / router / experts / lm_head.

Attention tensors are NOT discarded: they become retrieval projections. Their
biases are preserved too (q_bias / k_bias / v_bias / o_bias) — dropping them is
a subtle but real source of quality loss in converted LLMs.

`classify(name, cfg)` honours the LOOP folding plan: in cycle mode a teacher
layer index is mapped onto its physical block, so weights land in the right
place without post-hoc reshuffling.
"""
from __future__ import annotations

import re

from ..loop import loop_init_plan

CONVERTED = [
    re.compile(r"^model\.layers\.(\d+)\.self_attn\.(q|k|v|o)_proj\.(weight|bias)$"),
    re.compile(r"^model\.layers\.(\d+)\.self_attn\.(q_norm|k_norm)\.weight$"),
]

DROPPED = [
    re.compile(r"rotary_emb"), re.compile(r"inv_freq"),
    re.compile(r"\.rotary"), re.compile(r"position_ids"),
    re.compile(r"attn_mask"), re.compile(r"causal_mask"),
]

DIRECT = [
    (re.compile(r"^model\.embed_tokens\.weight$"), lambda m: "embed.weight"),
    (re.compile(r"^model\.norm\.weight$"), lambda m: "final_norm.weight"),
    (re.compile(r"^lm_head\.weight$"), lambda m: "lm_head.weight"),
    (re.compile(r"^model\.layers\.(\d+)\.input_layernorm\.weight$"),
     lambda m: f"blocks.{m[1]}.ln1.weight"),
    (re.compile(r"^model\.layers\.(\d+)\.post_attention_layernorm\.weight$"),
     lambda m: f"blocks.{m[1]}.ln2.weight"),
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.gate\.weight$"),
     lambda m: f"blocks.{m[1]}.moe.router"),
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.gate_proj\.weight$"),
     lambda m: f"blocks.{m[1]}.moe.gate[{m[2]}]"),
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.up_proj\.weight$"),
     lambda m: f"blocks.{m[1]}.moe.up[{m[2]}]"),
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.down_proj\.weight$"),
     lambda m: f"blocks.{m[1]}.moe.down[{m[2]}]"),
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.shared_expert\.gate_proj\.weight$"),
     lambda m: f"blocks.{m[1]}.moe.shared_gate"),
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.shared_expert\.up_proj\.weight$"),
     lambda m: f"blocks.{m[1]}.moe.shared_up"),
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.shared_expert\.down_proj\.weight$"),
     lambda m: f"blocks.{m[1]}.moe.shared_down"),
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.shared_expert_gate\.weight$"),
     lambda m: f"blocks.{m[1]}.moe.shared_gate_coef"),

    # ---- LlamaForCausalLM DENSE MLP (A2.0 upstream baselines) -------------
    # Qwen3-0.6B / 1.7B, MiniCPM5-1B, LLaMA, Mistral, TinyLlama.
    # Represented as a single "expert" (E=1) so the SAME forward path serves
    # dense and sparse teachers; no router tensor exists in these models and
    # functional.moe_forward short-circuits to expert 0 when it is absent.
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.gate_proj\.weight$"),
     lambda m: f"blocks.{m[1]}.moe.gate[0]"),
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.up_proj\.weight$"),
     lambda m: f"blocks.{m[1]}.moe.up[0]"),
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.down_proj\.weight$"),
     lambda m: f"blocks.{m[1]}.moe.down[0]"),
    # some Llama-family checkpoints use these aliases
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.w1\.weight$"),
     lambda m: f"blocks.{m[1]}.moe.gate[0]"),
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.w3\.weight$"),
     lambda m: f"blocks.{m[1]}.moe.up[0]"),
    (re.compile(r"^model\.layers\.(\d+)\.mlp\.w2\.weight$"),
     lambda m: f"blocks.{m[1]}.moe.down[0]"),
    (re.compile(r"^model\.layers\.(\d+)\.input_layernorm\.bias$"),
     lambda m: f"blocks.{m[1]}.ln1.bias"),
    (re.compile(r"^model\.layers\.(\d+)\.post_attention_layernorm\.bias$"),
     lambda m: f"blocks.{m[1]}.ln2.bias"),
]


def _remap(dest: str, src_layer: int, cfg) -> str:
    if cfg is None or dest is None:
        return dest
    plan = loop_init_plan(cfg)
    if not plan["map"]:
        return dest
    block = plan["map"].get(src_layer, src_layer)
    if block == src_layer:
        return dest
    return re.sub(r"^blocks\.\d+\.", f"blocks.{block}.", dest, count=1)


def classify(name: str, cfg=None) -> tuple[str, str | None]:
    for p in DROPPED:
        if p.search(name):
            return "dropped", None
    for p in CONVERTED:
        m = p.match(name)
        if m:
            layer = int(m[1])
            if p.groups >= 3:
                kind, suffix = m[2], m[3]
                dest = (f"blocks.{layer}.memory.{kind}_proj" if suffix == "weight"
                        else f"blocks.{layer}.memory.{kind}_proj_bias")
            else:
                dest = f"blocks.{layer}.memory.{m[2]}"
            return "converted", _remap(dest, layer, cfg)
    for p, fn in DIRECT:
        m = p.match(name)
        if m:
            layer = int(m[1]) if m.lastindex else 0
            return "accepted", _remap(fn(m), layer, cfg)
    return "unknown", None


def map_weight_name(name: str, cfg=None) -> str | None:
    cat, dest = classify(name, cfg)
    return dest if cat == "accepted" else None


def scan_checkpoint(names, cfg=None) -> dict:
    out = {"accepted": [], "converted": [], "dropped": [], "unknown": []}
    for n in names:
        cat, dest = classify(n, cfg)
        out[cat].append({"name": n, "dest": dest} if dest else n)
    return out


def dest_shape(dest: str, cfg) -> tuple | None:
    """Expected shape; convert.py checks every accepted tensor against it."""
    D, I, E = cfg.hidden_size, cfg.moe_intermediate_size, cfg.num_experts
    V, hd = cfg.vocab_size, cfg.mem_head_dim
    table = {"embed.weight": (V, D), "final_norm.weight": (D,),
             "lm_head.weight": (V, D)}
    if dest in table:
        return table[dest]
    if re.match(r"blocks\.(\d+)\.(ln1|ln2)\.weight$", dest):
        return (D,)
    if dest.endswith("moe.router"):
        return (E, D)
    if re.match(r"blocks\.(\d+)\.moe\.(gate|up)\[(\d+)\]$", dest):
        return (I, D)
    if re.match(r"blocks\.(\d+)\.moe\.down\[(\d+)\]$", dest):
        return (D, I)
    if dest.endswith("moe.shared_gate") or dest.endswith("moe.shared_up"):
        return (cfg.shared_expert_intermediate_size, D)
    if dest.endswith("moe.shared_down"):
        return (D, cfg.shared_expert_intermediate_size)
    # shape varies across Qwen releases ((1,) or (1,D)); normalized in convert
    if dest.endswith("moe.shared_gate_coef"):
        return None
    mem = {
        "q_proj": (cfg.d_query, D), "k_proj": (cfg.d_key, D),
        "v_proj": (cfg.d_value, D), "o_proj": (D, cfg.d_value),
        "q_proj_bias": (cfg.d_query,), "k_proj_bias": (cfg.d_key,),
        "v_proj_bias": (cfg.d_value,), "o_proj_bias": (D,),
        "q_norm": (hd,), "k_norm": (hd,),
        "Wq": (cfg.d_query, D), "Wk": (cfg.d_key, D),
        "Wv": (cfg.d_value, D), "Wo": (D, cfg.d_value),
        "Wp": (cfg.d_key, D), "Whop": (cfg.d_query, cfg.d_value),
        "q_bias": (cfg.d_query,), "k_bias": (cfg.d_key,),
        "v_bias": (cfg.d_value,), "o_bias": (D,),
        "q_rms": (hd,), "k_rms": (hd,),
    }
    m = re.search(r"\.memory\.(\w+)$", dest)
    if m and m.group(1) in mem:
        return mem[m.group(1)]
    return None
