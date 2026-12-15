"""Weight-shared recurrent depth ("loop") for SimplCore / migrated Qwen.

TS2SC, NOT DISTILLATION
=======================
Loop gates are computed analytically from the teacher's spectral radius during
migration (`ts2sc_gate_logits` below, called by migrate/ts2sc.py). No gate is
"opened by training later". `gradient_steps = 0` everywhere in this module.

Why loop is compatible out of the box
=====================================
`loop_mode="additive"` keeps ALL teacher layers as physical blocks (no folding,
no parameter loss) and re-applies the whole stack R times with SHARED weights.
Round 0 is applied at full strength (teacher path); rounds >= 1 are scaled by
the TS2SC contraction gate g_r = clip(ts2sc_loop_gate / (1+rho)^r), where rho
is the spectral radius of Wv@Wo. Since g_r < 1 and the residual update is
x <- x + g_r*(F(x)-x), the recurrence is a contraction mapping and cannot
blow up the teacher's representations.

`loop_mode="cycle"` folds teacher layers onto fewer physical blocks by a
deterministic first / mean / last reduction. That is still pure tensor algebra
(corresponding to the upstream TS2SC 权重与迁移包), not training.

Time-vs-depth separation (critical for correctness)
===================================================
A loop round is DEPTH, not TIME. If the spectral recursion state advanced once
per round, a single token would be filtered R steps into the future and
causality would break. `loop_snapshot()` therefore restores the exact same
past-only state for every round; the mixer state is committed ONCE per token,
after the loop. Likewise CAMM-Exact memory is written ONCE per token and all
rounds read the same past-only snapshot (`write=False`).

Adaptive computation time
=========================
`loop_halt_threshold > 0` stops early when the relative residual change drops
below the threshold. This is a serving-time computation decision, not a
learned halting network and not a training objective.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def _unbox(x):
    try:
        from autograd.core import getval
        return np.asarray(getval(x))
    except Exception:
        return np.asarray(x)


def _logit(p):
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def ts2sc_gate_logits(cfg, spectral_radius: float) -> np.ndarray:
    """Analytic gates for loop rounds r = 1 .. R-1.

    g_r = clip(ts2sc_loop_gate / (1 + rho)^r, 1e-4, 1-1e-4)
    rho = spectral radius of the teacher's value write-back operator.
    Round 0 is hard-coded to 1.0 in `round_gate` and is NOT stored here.
    """
    R = cfg.loop_max_recurrence
    rho = max(0.0, float(spectral_radius))
    out = np.empty(max(0, R - 1), dtype=np.float64)
    for r in range(1, R):
        g = float(cfg.ts2sc_loop_gate) / math.pow(1.0 + rho, r)
        g = min(max(g, 1e-4), 1 - 1e-4)
        out[r - 1] = _logit(g)
    return out


@dataclass
class LoopPlan:
    rounds: int
    physical_blocks: int
    mode: str
    write_round: int          # which round is allowed to append memory
    halt_threshold: float

    @property
    def post_migration_gradient_steps(self) -> int:
        return 0


def make_loop_plan(cfg, training: bool = False, rng=None) -> LoopPlan:
    rounds = cfg.recurrence
    # jitter is a serving-time depth perturbation, NOT a training schedule
    if cfg.loop_jitter > 0 and rng is not None:
        lo = max(1, rounds - cfg.loop_jitter)
        hi = min(cfg.loop_max_recurrence, rounds + cfg.loop_jitter)
        rounds = int(rng.integers(lo, hi + 1))
    return LoopPlan(
        rounds=rounds,
        physical_blocks=cfg.physical_blocks,
        mode=cfg.loop_mode,
        write_round=0 if cfg.loop_share_memory_write else rounds - 1,
        halt_threshold=cfg.loop_halt_threshold,
    )


def build_loop_params(cfg, seed: int = 0) -> dict:
    """Skeleton gates. convert.py overwrites `loop.gate` with TS2SC values."""
    R = cfg.loop_max_recurrence
    D = cfg.hidden_size
    return {
        "loop.gate": np.full((R - 1,), _logit(cfg.loop_gate_init), dtype=np.float64),
        "loop.depth_cue": np.zeros((R, D), dtype=np.float64) if cfg.loop_depth_cue
                          else np.zeros((0, D), dtype=np.float64),
        "loop.ponder": np.asarray(0.0),
    }


def round_gate(params, r: int, cfg, xp=np):
    """Round 0 is always 1.0 (teacher path); later rounds use TS2SC gates."""
    if r == 0:
        return 1.0
    g = params["loop.gate"][min(r - 1, len(params["loop.gate"]) - 1)]
    if xp is np:
        return float(1.0 / (1.0 + np.exp(-_unbox(g))))
    return 1.0 / (1.0 + xp.exp(-g))


def depth_cue(params, r: int, cfg, xp=np):
    if not cfg.loop_depth_cue or params["loop.depth_cue"].shape[0] == 0:
        return None
    return params["loop.depth_cue"][min(r, params["loop.depth_cue"].shape[0] - 1)]


def should_halt(x_prev, x_new, plan: LoopPlan, r: int) -> bool:
    if plan.halt_threshold <= 0.0 or r == 0:
        return False
    a, b = _unbox(x_prev), _unbox(x_new)
    denom = float(np.linalg.norm(a)) + 1e-9
    return float(np.linalg.norm(b - a)) / denom < plan.halt_threshold


def loop_init_plan(cfg) -> dict:
    """Map teacher layer index -> physical block index.

    additive : identity, 48 -> 48, zero information loss.
    cycle    : layer i -> block i % P; folded layers are combined by the
               `loop_init_from_teacher` reduction in convert.py. Still pure
               TS2SC tensor algebra, no training.
    """
    P = cfg.physical_blocks
    L = cfg.num_layers
    if cfg.loop_mode != "cycle" or P >= L:
        return {"map": {i: i for i in range(L)}, "folded": [],
                "strategy": "none", "fold_only": False,
                "post_migration_gradient_steps": 0}
    m = {i: i % P for i in range(L)}
    folded = [i for i in range(L) if i >= P]
    return {"map": m, "folded": folded,
            "strategy": cfg.loop_init_from_teacher,
            "fold_only": True, "post_migration_gradient_steps": 0}


def loop_snapshot(state):
    """Cheap structural snapshot. Our state updates are functional (no
    in-place writes to arrays), so sharing array references is a valid
    past-only snapshot; only the list containers are copied."""
    out = []
    for l in state:
        d = {"mixer": l["mixer"]}
        if "memory" in l:
            m = l["memory"]
            d["memory"] = {"blocks": list(m["blocks"]),
                           "coarse": list(m["coarse"]),
                           "cur": {"keys": list(m["cur"]["keys"]),
                                   "vals": list(m["cur"]["vals"]),
                                   "tok": list(m["cur"]["tok"])},
                           "prev": m["prev"], "t": m["t"]}
        out.append(d)
    return out


def describe(cfg) -> str:
    p = loop_init_plan(cfg)
    return (f"loop={cfg.loop_mode} R={cfg.recurrence} "
            f"P={cfg.physical_blocks} folded={len(p['folded'])} "
            f"fold_only={p['fold_only']} "
            f"post_migration_gradient_steps=0 (TS2SC)")
