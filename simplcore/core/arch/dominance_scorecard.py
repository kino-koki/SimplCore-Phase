"""falsifiable scorecard for "fully surpass attention".

earlier results theorem R proved ``C |- ¬RSI``; earlier results proved capacity invariance
under Psi; earlier results proved real gradient dynamics do not break earlier results. This
module moves the impossibility to the FORWARD expressivity axis against
an attention-style opponent:

    earlier results: with a finite O(1) resident state (m,b), there EXISTS a task
    family (exact content-position binding with N > N_max) where the
    attention-style L-growing table is provably better.

The probe deliberately gives the O(1) arm its MOST FAVOURABLE readout:
any deterministic (even non-smooth integer div/mod) readout is allowed,
and the state injection is the identity whenever N <= m*b.  So the
collapse beyond N_max is pigeonhole, not a training/readout deficiency.

PURE NumPy, zero torch, zero attention identifiers, zero real LM, zero
standard benchmark. Loads earlier results's probe BY FILE PATH (namespace bypass).

★ Honesty: the "growing table" arm is NOT a resident O(1) state.  It is
  an attention-style opponent with Q**N externally stored slots; its
  parameter count grows with N and is registered as such.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

SEED = 20261212
MAX_ENUM = 1 << 14          # cap on enumerating Q**N configurations
Q = 2

_HERE = Path(__file__).resolve().parent
_sp = importlib.util.spec_from_file_location(
    "r72_r70probe", _HERE / "nonlinear_readout_probe.py")
assert _sp is not None and _sp.loader is not None
P = importlib.util.module_from_spec(_sp)
sys.modules[_sp.name] = P
_sp.loader.exec_module(P)


def _o1_readout(s_int: int, N: int, bits: int) -> tuple[int, ...]:
    """MOST favourable deterministic readout of an (m,b) state.

    s_int holds exactly ``bits = m*b`` bits.  Extract N low bits with
    zero-padding above ``bits``.  When N > bits the missing bits are
    structurally unavailable -> pigeonhole, not a readout defect.
    """
    out = []
    x = s_int
    for _ in range(N):
        out.append(x % Q)
        x //= Q
    return tuple(out)


def evaluate(m: int, b: int, N: int) -> dict:
    """One (m,b,N) row: O(1) resident arm vs growing-table opponent."""
    spec = P.StateSpec(m=m, b=b, Q=Q)
    bits = spec.bits
    n_max = spec.n_max_int
    vals, total, full = P.configs(N, spec, cap=MAX_ENUM)
    within = N <= n_max

    # O(1) arm: identity injection when possible, truncation otherwise.
    # This is the BEST possible deterministic map from Q**N configs into
    # the 2**bits states (a surjection that is injective iff N<=bits).
    cap_o1 = 1 << bits
    sints = [P.pack(v, spec) % cap_o1 for v in vals]
    o1_sig = [_o1_readout(int(s), N, bits) for s in sints]
    o1_exact = sum(1 for v, g in zip(vals, o1_sig)
                   if tuple(int(x) for x in v) == g)
    o1_score = o1_exact / len(vals)
    o1_unique = len(set(o1_sig))
    # analytic pigeonhole bound (earlier results(a)): Q^-(N - N_max) when N > N_max
    analytic = 1.0 if within else float(Q ** -(N - n_max))

    # Opponent: Q**N externally stored slots; exact by construction.
    table_sig = [tuple(int(x) for x in v) for v in vals]
    table_exact = sum(1 for v, g in zip(vals, table_sig)
                      if tuple(int(x) for x in v) == g)
    table_score = table_exact / len(vals)

    return {
        "m": m, "b": b, "N": N, "bits": bits, "n_max": n_max,
        "within_t5_bound": bool(within),
        "n_configs": total, "enumerated": len(vals),
        "full_enumeration": full,
        "o1_state_cap": cap_o1,
        "o1_score": round(o1_score, 6),
        "o1_exact": o1_exact,
        "o1_unique_signatures": o1_unique,
        "o1_fully_distinguishable": bool(o1_unique == total) if full
        else None,
        "analytic_pigeonhole_bound": round(analytic, 6),
        "o1_matches_analytic": bool(abs(o1_score - analytic) < 1e-6),
        "table_score": round(table_score, 6),
        "table_exact": table_exact,
        "table_slots": total,
        "table_param_count": total * N,
        "table_is_o1_resident": False,
        "gap": round(table_score - o1_score, 6),
        "attention_better": bool(table_score > o1_score + 1e-9),
    }


def run_grid() -> dict:
    """Preregistered grid: N from n_max-2 to n_max+3 for each (m,b)."""
    rows = []
    cases = [(2, 3), (2, 4), (3, 3)]
    for m, b in cases:
        spec = P.StateSpec(m=m, b=b, Q=Q)
        n_max = spec.n_max_int
        for N in range(max(1, n_max - 2), n_max + 4):
            if Q ** N > MAX_ENUM:
                continue
            rows.append(evaluate(m, b, N))
    return {
        "format": "R72_DOMINANCE_PROBE", "version": 1, "seed": SEED,
        "Q": Q, "max_enum": MAX_ENUM,
        "o1_arm": ("deterministic non-smooth integer readout of an "
                   "(m,b) state; identity injection when N<=m*b "
                   "(MOST favourable condition)"),
        "opponent_arm": ("Q**N externally stored slots, exact by "
                         "construction; NOT an O(1) resident state"),
        "analytic_bound": "Q^-(N-N_max) when N > N_max (T10(a))",
        "cases": cases,
        "rows": rows, "row_count": len(rows),
        "n_within_bound": sum(1 for r in rows if r["within_t5_bound"]),
        "n_beyond_bound": sum(1 for r in rows
                              if not r["within_t5_bound"]),
        "limitation": ("synthetic integer packing + fixed seed; zero real "
                       "LM / zero standard benchmark / zero device binary"),
    }


# ---------------------------------------------------------------------------
# Seven-axis scorecard (layered; L0 mechanics != L2 quality)
# ---------------------------------------------------------------------------
AXES = [
    {"id": "D1", "name": "infra / 常驻状态", "layer": "L0",
     "verdict": "SIGMA_BETTER_MECHANISM",
     "evidence": "36,868 B 恒定 vs 1M KV ~120 GiB；无 KV cache / 位置表 / max_len",
     "quality_claim": False,
     "note": "机制层结构性质（可运行断言），不是实测质量结论"},
    {"id": "D2", "name": "训练缩放斜率", "layer": "L0",
     "verdict": "SIGMA_BETTER_MECHANISM",
     "evidence": "1.09 vs 2.35（效率轴，越小越省）；登记不重跑",
     "quality_claim": False,
     "note": "效率轴登记，不是质量轴"},
    {"id": "D3", "name": "逐字精确指向", "layer": "L2",
     "verdict": "ATTENTION_BETTER_ARCHIVAL",
     "evidence": "2 层探针 SGC 0.398 / attention 1.000 / chance 0.125 / 局部卷积 0.427",
     "quality_claim": True,
     "note": "★ 0.1-α 归档前哨；README 已重写口径，不重跑、不当现役读数"},
    {"id": "D4", "name": "聚合任务", "layer": "L2",
     "verdict": "ATTENTION_BETTER_ARCHIVAL",
     "evidence": "0.875 vs 0.938",
     "quality_claim": True,
     "note": "★ 归档前哨，逐字登记不洗白"},
    {"id": "D5", "name": "质量轴 parity / 对手步数", "layer": "L2",
     "verdict": "ATTENTION_BETTER_UPSTREAM",
     "evidence": "COMPLETE_BEYOND=False；质量轴只到稳态 parity；2× 对手步数对照失败",
     "quality_claim": True,
     "note": "上游 v9–v11 结论，按 S10 只登记、不进自研证据链"},
    {"id": "D6", "name": "长程召回", "layer": "L2",
     "verdict": "ATTENTION_BETTER_EXTERNAL",
     "evidence": "线性类 RULER 0.1–0.35 vs 全注意力 0.423",
     "quality_claim": True,
     "note": "外部文献，按 S10 只作边界参照"},
    {"id": "D7", "name": "内容–位置绑定", "layer": "L1",
     "verdict": "ATTENTION_BETTER_SYNTHETIC",
     "evidence": ("本轮跨 N_max 鸽巢对照：界内两臂皆 1.0，"
                  "跨界后 O(1) 臂按 Q^-(N-N_max) 崩，表臂恒 1.0"),
     "quality_claim": False,
     "note": "L1 合成探针，不外推 1B LM / 标准 benchmark"},
]


def scorecard(probe: dict) -> dict:
    rows = probe["rows"]
    n_attn = sum(1 for a in AXES
                 if a["verdict"].startswith("ATTENTION_BETTER"))
    n_sigma = sum(1 for a in AXES
                  if a["verdict"] == "SIGMA_BETTER_MECHANISM")
    n_blocked = sum(1 for a in AXES
                    if a["verdict"] == "UNVERIFIED_BLOCKED")
    # L2 real-quality axes are exactly where "全超" would have to be decided
    l2 = [a for a in AXES if a["layer"] == "L2"]
    l2_blocked = all(a["verdict"].startswith("ATTENTION_BETTER")
                     for a in l2)
    return {
        "format": "R72_SCORECARD", "version": 1,
        "layers": {"L0": "机制/结构层（能判定）",
                   "L1": "合成探针层（能判定）",
                   "L2": "真实质量层（BLOCKED，不假测）"},
        "axes": AXES,
        "n_axes": len(AXES),
        "n_sigma_better_mechanism": n_sigma,
        "n_attention_better": n_attn,
        "n_unverified_blocked": n_blocked,
        "n_l2_axes": len(l2),
        "l2_all_attention_better": bool(l2_blocked),
        "all_axes_dominant": bool(n_attn == 0 and n_blocked == 0
                                  and n_sigma == len(AXES)),
        "complete_beyond": False,
        "prereg_t10a_guess": ("存在某 N<=N_max 使表臂已显著更优"),
        "prereg_t10a_falsified": bool(
            not any(r["attention_better"] for r in rows
                    if r["within_t5_bound"])),
        "gap_appears_only_beyond": bool(
            all(not r["attention_better"] for r in rows
                if r["within_t5_bound"])
            and all(r["attention_better"] for r in rows
                    if not r["within_t5_bound"])),
        "trivial_all_within_bound": bool(
            probe["n_beyond_bound"] == 0),
        "note": ("★ 「全超」是 L2 经验命题；本轮只把 L2 拆成可核对判据，"
                 "跑实 L0/L1，并用 T10 证明在契约 C 下存在任务族使 "
                 "attention 必然占优。机制层「超」≠ 质量层「超」"),
    }
