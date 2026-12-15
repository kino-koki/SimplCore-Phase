"""SimplCore v0.5 configuration — A2.0 full-stack TS2SC migration.

A2.0 FIVE STAGES (upstream github.com/kino-koki/TS2SC)
  ① architecture mapping   : 直搬 / 变换 / 重组 — pure tensor algebra
  ② kernel fitting         : Attention -> SGC closed-form fit
  ③ real-activation distill: cache REAL teacher activations, train ONLY the
                             mixer layer by layer, resumable, 86.6% frozen
  ④ capability verification: 5 tests + stream/parallel duality + O(1) state
  ⑤ SimplUnity fusion      : multi-teacher merge (planned hook)

Stages ①② are gradient-free. Stage ③ IS training and is REQUIRED: upstream
measured bare migration end-to-end cosine 0.057. A bare checkpoint is a
99.84%-real-weight INITIALISATION, not a model that speaks.

Three contracts, all enforced in code:

1. COMPATIBILITY  A converted checkpoint copies the teacher's embeddings,
   norms, router, all experts / dense MLP and lm_head verbatim (A2.0 measured
   FFN cosine 1.0000, 99.84% bitwise-identical weights); GQA-folds q/k/v/o
   into retrieval projections; derives spectral poles from eig(Wv@Wo).
   BUT a bare migration is NOT a usable model — stage ③ is mandatory before
   claiming coherent speech. Our CAMM-Exact path preserves the teacher's
   content-based routing (the exact thing A2.0 §02 identifies as the
   structural loss of an input-independent SGC kernel), so the distillation
   burden should be lower; that is a hypothesis to measure, not a claim.

2. RETRIEVAL ACCURACY  mem_precision="exact" scans all history with the
   teacher's own per-head q.k/sqrt(hd) softmax, plus a hard copy channel and
   multi-hop re-query. It is teacher-equivalent (minus RoPE) and stronger on
   verbatim pointing. "balanced"/"cheap" trade recall for a cost independent
   of L per token.

3. CHEAPNESS  backbone stays O(L log L) FFT + O(1) recursion state. Retrieval
   state is L*(d_key+d_value) per layer, not L*2*hidden_size; int8 cold
   blocks + CPU offload are available. No max_len, no positional table,
   no full-sequence hidden-size QK^T matmul.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, fields

ALLOWED_MIXERS = ("sgc", "srfn", "gated_spectral")
ALLOWED_POSITION_MODES = ("none", "alibi_like", "rotary_replay")
ALLOWED_PROJ_REDUCE = ("group_mean", "full")
ALLOWED_LOOP_MODES = ("none", "additive", "cycle")
ALLOWED_PRECISION = ("exact", "balanced", "cheap")


@dataclass
class SimplCoreConfig:
    # ---- backbone ----
    vocab_size: int = 151936
    hidden_size: int = 2048
    num_layers: int = 48
    num_poles: int = 8
    mixer_type: str = "sgc"
    chunk_size: int = 0
    tail_eps: float = 1e-7

    # ---- teacher family (A2.0 §01: 直搬 / 变换 / 重组) --------------------
    # "auto" infers from config.json. A2.0 upstream baselines are LlamaForCausalLM
    # dense models (Qwen3-0.6B / MiniCPM5-1B / LLaMA / Mistral); our Qwen4
    # target is a sparse MoE. BOTH must load through the same converter.
    model_family: str = "auto"          # auto | llama_dense | qwen_moe
    architectures: str = ""

    # ---- Qwen sparse MoE / dense MLP (copied verbatim from teacher) ----
    num_experts: int = 128
    top_k: int = 8
    moe_intermediate_size: int = 768
    shared_expert_intermediate_size: int = 0
    router_jitter: float = 0.0

    # ---- CAMM-Exact retrieval ----
    retrieval_enabled: bool = True
    mem_key_dim: int = 0
    mem_value_dim: int = 0
    mem_query_dim: int = 0
    mem_head_dim: int = 128
    mem_heads: int = 0
    mem_chunk_size: int = 64
    mem_coarse_ratio: int = 8
    mem_top_k_coarse: int = 4
    mem_top_k_fine: int = 4
    mem_precision: str = "exact"       # exact | balanced | cheap
    mem_full_block_scan: bool = True
    mem_recency_blocks: int = 2
    mem_hops: int = 2
    mem_copy_scale: float = 0.0        # hard pointer channel: OFF at conversion
    mem_gate_init: float = 1.0         # retrieval ON == teacher attention
    mem_quantize: str = "none"         # none | int8 (cold blocks)
    mem_offload: bool = False
    mem_recency_bias: float = 0.0
    mem_eps: float = 1e-6
    mem_auto_balanced_above: int = 8192  # long context -> cheap IVF mode

    # ---- A2.0 stage ③: real-activation mixer distillation -----------------
    # Upstream A2.0 measured: bare migration mixer cosine 0.1024, end-to-end
    # 0.057; after 195 steps of REAL-activation distillation -> 0.6659 and
    # still rising. A bare migration is an INITIALISATION, not a usable model.
    # This stage is therefore REQUIRED before claiming "it speaks".
    # Only the mixer (13.4% of params) is trainable; embeddings / norms /
    # FFN / lm_head / retrieval projections stay FROZEN.
    a2_kernel_fit: str = "closed_form_eig"   # closed_form_eig | activation_ls
    a2_activation_distill: bool = True
    a2_requires_distill: bool = True         # bare migration flagged as unfinished
    distill_layers: str = "all"              # "all" or "0,1,2"
    distill_steps_per_layer: int = 400
    distill_lr: float = 3e-4
    distill_batch: int = 8
    distill_seq_len: int = 512
    distill_freeze_non_mixer: bool = True
    distill_resume: bool = True
    distill_target_cosine: float = 0.90
    distill_log_every: int = 10
    distill_optimizer: str = "adam"           # adam | adafactor | sgd
    distill_loss: str = "1_minus_cosine"      # + mse auxiliary
    distill_mse_weight: float = 0.05
    distill_clip_grad: float = 1.0
    distill_device: str = "auto"              # auto | cpu | cuda
    distill_corpus: str = ""                  # path to real text corpus

    # ---- A2.0 stage ④: capability verification -----------------------------
    a2_capability_check: bool = True
    capability_dual_tol: float = 4e-5        # upstream Theorem-3 threshold
    capability_lengths: str = "128,512,2048,8192"

    # ---- TS2SC analytic migration (stage ① + ②, no gradients) -------------
    ts2sc_enabled: bool = True
    ts2sc_pole_tau: float = 2.0        # r = |lambda|^(1/tau)
    ts2sc_r_min: float = 0.35          # stability floor / ceiling, both < 1
    ts2sc_r_max: float = 0.94
    ts2sc_gain_scale: float = 1.0
    ts2sc_mix_scale: float = 1.0       # W_mix = norm(Wo@Wv) * scale
    ts2sc_zero_phase: float = 0.78539816339   # pi/4, zero-position cue
    ts2sc_loop_gate: float = 1.0       # analytic contraction gate amplitude
    ts2sc_copy_scale: float = 0.0      # hard pointer channel (off by default)

    # ---- LOOP (weight-shared recurrent depth) ----
    # Enabled by default so a converted Qwen4 CARRIES the ability. Round 0 is
    # always the teacher path; extra rounds get TS2SC-derived gates.
    loop_enabled: bool = True
    loop_mode: str = "additive"        # none | additive | cycle
    loop_recurrence: int = 2
    loop_max_recurrence: int = 8
    loop_gate_init: float = 1.0        # overwritten by TS2SC analytic gates
    loop_halt_threshold: float = 0.0   # >0 enables adaptive computation time
    loop_jitter: int = 0               # optional recurrence jitter at serving
    loop_depth_cue: bool = True
    loop_share_memory_write: bool = True
    loop_physical_blocks: int = 0      # 0 -> num_layers (no folding)
    loop_init_from_teacher: str = "first"  # first | mean | last (cycle fold)

    # ---- teacher compatibility / provenance ----
    position_mode: str = "none"
    proj_reduce: str = "group_mean"
    tie_word_embeddings: bool = True
    rms_norm_eps: float = 1e-6
    dtype: str = "bfloat16"
    teacher_name: str = ""
    teacher_n_query_heads: int = 0
    teacher_n_kv_heads: int = 0
    teacher_head_dim: int = 0
    provisional: bool = False

    def validate(self) -> "SimplCoreConfig":
        if self.mixer_type not in ALLOWED_MIXERS:
            raise ValueError(f"mixer_type: {ALLOWED_MIXERS}")
        if self.position_mode not in ALLOWED_POSITION_MODES:
            raise ValueError(f"position_mode: {ALLOWED_POSITION_MODES}")
        if self.proj_reduce not in ALLOWED_PROJ_REDUCE:
            raise ValueError(f"proj_reduce: {ALLOWED_PROJ_REDUCE}")
        if self.loop_mode not in ALLOWED_LOOP_MODES:
            raise ValueError(f"loop_mode: {ALLOWED_LOOP_MODES}")
        if self.mem_precision not in ALLOWED_PRECISION:
            raise ValueError(f"mem_precision: {ALLOWED_PRECISION}")
        if self.loop_init_from_teacher not in ("first", "mean", "last"):
            raise ValueError("loop_init_from_teacher: first | mean | last")
        if min(self.num_poles, self.hidden_size, self.num_layers,
               self.num_experts, self.top_k, self.moe_intermediate_size,
               self.mem_chunk_size, self.mem_head_dim, self.mem_hops) < 1:
            raise ValueError("all dimensions must be positive")
        if not (1 <= self.top_k <= self.num_experts):
            raise ValueError("top_k must be in [1, num_experts]")
        if not (1 <= self.loop_recurrence <= self.loop_max_recurrence):
            raise ValueError("loop_recurrence must be in [1, loop_max_recurrence]")
        if self.loop_physical_blocks < 0 or self.loop_physical_blocks > self.num_layers:
            raise ValueError("loop_physical_blocks must be in [0, num_layers]")
        if self.mem_quantize not in ("none", "int8"):
            raise ValueError("mem_quantize: none | int8")
        if self.ts2sc_enabled:
            if not (0.0 < self.ts2sc_r_min <= self.ts2sc_r_max < 1.0):
                raise ValueError("TS2SC poles must satisfy 0 < r_min <= r_max < 1")
            if self.ts2sc_pole_tau < 1.0 or self.ts2sc_mix_scale < 0:
                raise ValueError("ts2sc_pole_tau >= 1 and mix_scale >= 0 required")
        if self.loop_init_from_teacher not in ("first", "mean", "last"):
            raise ValueError("loop_init_from_teacher: first | mean | last")
        if self.model_family not in ("auto", "llama_dense", "qwen_moe"):
            raise ValueError("model_family: auto | llama_dense | qwen_moe")
        if self.a2_kernel_fit not in ("closed_form_eig", "activation_ls"):
            raise ValueError("a2_kernel_fit: closed_form_eig | activation_ls")
        if self.distill_steps_per_layer < 0 or self.distill_lr <= 0:
            raise ValueError("distill steps/lr must be positive")
        if self.distill_freeze_non_mixer is not True:
            raise ValueError("A2.0 requires freezing all non-mixer params")
        if self.num_experts == 1 and self.top_k != 1:
            self.top_k = 1                    # dense MLP: single "expert"

        # Guard the cost contract at the configuration boundary.
        banned = ("kv_cache", "full_attention", "self_attn", "self_attention",
                  "q_proj", "k_proj", "v_proj", "position_embedding",
                  "pos_emb", "max_position", "max_len", "sliding_window",
                  "gqa", "yarn", "attn_mask")
        for f in fields(self):
            if any(b in f.name.lower() for b in banned):
                raise ValueError(f"cost-destroying config field: {f.name}")
        return self

    # ------------------------------------------------------------------ dims
    @property
    def d_key(self) -> int:
        return self.mem_key_dim or max(1, self.hidden_size // 4)

    @property
    def d_value(self) -> int:
        return self.mem_value_dim or self.d_key

    @property
    def d_query(self) -> int:
        return self.mem_query_dim or self.d_key

    @property
    def n_heads(self) -> int:
        return self.mem_heads or max(1, self.d_key // self.mem_head_dim)

    @property
    def coarse_chunk(self) -> int:
        return self.mem_chunk_size * self.mem_coarse_ratio

    @property
    def physical_blocks(self) -> int:
        return self.loop_physical_blocks or self.num_layers

    @property
    def recurrence(self) -> int:
        return self.loop_recurrence if self.loop_enabled else 1

    # --------------------------------------------------------------- presets
    @classmethod
    def llama_dense(cls, hidden: int = 1024, layers: int = 28,
                    heads: int = 16, kv_heads: int = 8,
                    intermediate: int = 3072,
                    vocab: int = 151936,
                    head_dim: int = 128) -> "SimplCoreConfig":
        """A2.0 upstream baseline family (Qwen3-0.6B / MiniCPM5-1B / LLaMA).

        Qwen3-0.6B has head_dim=128 while hidden/n_heads=64. head_dim MUST be
        passed explicitly; deriving it from hidden//heads silently corrupts
        q/k/v shapes when the teacher uses non-standard head dimensions.
        """
        dk = kv_heads * head_dim
        return cls(vocab_size=vocab, hidden_size=hidden, num_layers=layers,
                   model_family="llama_dense", architectures="LlamaForCausalLM",
                   num_experts=1, top_k=1,
                   moe_intermediate_size=intermediate,
                   teacher_n_query_heads=heads, teacher_n_kv_heads=kv_heads,
                   teacher_head_dim=head_dim,
                   mem_key_dim=dk, mem_value_dim=dk, mem_query_dim=dk,
                   mem_head_dim=head_dim, mem_heads=kv_heads,
                   tie_word_embeddings=True).validate()

    @classmethod
    def qwen3_06b(cls, **overrides) -> "SimplCoreConfig":
        """PRIMARY test target: Qwen3-0.6B dense full attention.

        Defaults to proj_reduce="full" (keep all 16 query heads — the exact
        GQA->MHA rewrite, no averaging) and mem_precision="exact" (scan the
        full causal history) so the 0.6B run is the cleanest possible
        teacher-equivalence baseline before any cost optimisation.
        """
        return cls.from_teacher("qwen3-0.6b", **overrides)

    @classmethod
    def tiny(cls) -> "SimplCoreConfig":
        return cls(vocab_size=256, hidden_size=32, num_layers=2, num_poles=4,
                   num_experts=8, top_k=2, moe_intermediate_size=24,
                   shared_expert_intermediate_size=24,
                   mem_key_dim=16, mem_value_dim=16, mem_query_dim=16,
                   mem_head_dim=8, mem_heads=2, mem_chunk_size=8,
                   mem_coarse_ratio=2, mem_top_k_coarse=2, mem_top_k_fine=2,
                   mem_hops=1, dtype="float32").validate()

    @classmethod
    def from_teacher(cls, target: str = "qwen3-0.6b",
                     **overrides) -> "SimplCoreConfig":
        """Preset for ANY registered teacher. Prefer `config_from_hf()` on a
        real checkpoint: it derives every dimension from the actual
        config.json, so a config variant cannot silently break the migration.
        """
        from .migrate.qwen_spec import SPECS, spec_to_config
        if target not in SPECS:
            raise KeyError(f"unknown target {target!r}; available: "
                           f"{sorted(SPECS)} (or use config_from_hf())")
        ov = dict(overrides)
        if target == "qwen3-0.6b":
            # "全注意力": keep every query head, exact full-history retrieval.
            ov.setdefault("proj_reduce", "full")
            ov.setdefault("mem_precision", "exact")
        return spec_to_config(SPECS[target], target_name=target, **ov)

    @classmethod
    def from_qwen_moe(cls, target: str = "qwen4-35b-a3b",
                      **overrides) -> "SimplCoreConfig":
        """Backwards-compatible alias. `from_teacher()` is preferred."""
        return cls.from_teacher(target, **overrides)

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, d: dict) -> "SimplCoreConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names}).validate()

    def save(self, path: str) -> None:
        payload = {
            "model_type": "simplcore",
            "architectures": ["SimplCoreForCausalLM"],
            "auto_map": {
                "AutoConfig": "configuration_simplcore.SimplCoreConfig",
                "AutoModelForCausalLM": "modeling_simplcore.SimplCoreForCausalLM",
            },
            **self.to_dict(),
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
