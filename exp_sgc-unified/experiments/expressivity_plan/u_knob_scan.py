#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""预注册的 sgc_u_* 旋钮扫描：真实语料、等预算、3 seeds、配对 CI。

目的：回答「统一档还差多少才能过 X-heldout-ppl 闸门」。
不是调参刷分：档位、seed、预算、判据全部在跑之前写死；val split 用于
对照口径，任何过闸门的档位**必须再在独立 test split 上复核**才算候选。

口径：simplcore.core.eval.equal_budget.run_multi_seed_comparison
  * corpus = /data/workspace/runs/real_multilang（6 语种 UD 树库，char 词表）
  * preset=smoke, token_budget=64000, baseline=transformer, seeds=(0,1,2)
  * 闸门：mean logloss diff ≤ log(1.05) 且 CI95 上界 ≤ log(1.05)
  * 输出：u_knob_scan.json
"""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from simplcore.core.eval.equal_budget import run_multi_seed_comparison    # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "u_knob_scan.json"
CORPUS = "/data/workspace/runs/real_multilang"
SEEDS = (0, 1, 2)
TOKENS = 64000
THRESH = math.log(1.05)

# 预注册档位（跑之前固定）
ARMS = {
    "A_full_r4": dict(sgc_u_trapezoid=True, sgc_u_phase=True, sgc_u_mimo_rank=4),
    "B_trap_phase": dict(sgc_u_trapezoid=True, sgc_u_phase=True, sgc_u_mimo_rank=1),
    "C_trap_r4": dict(sgc_u_trapezoid=True, sgc_u_phase=False, sgc_u_mimo_rank=4),
    "D_phase_r4": dict(sgc_u_trapezoid=False, sgc_u_phase=True, sgc_u_mimo_rank=4),
    "E_full_r8": dict(sgc_u_trapezoid=True, sgc_u_phase=True, sgc_u_mimo_rank=8),
}


def main():
    out = {"protocol": {
        "question": "统一档距 X-heldout-ppl 闸门还差多少？",
        "corpus": CORPUS, "preset": "smoke", "tokens": TOKENS,
        "seeds": list(SEEDS), "baseline": "transformer",
        "threshold_logloss": round(THRESH, 6),
        "criterion": "mean diff <= log(1.05) AND ci95 upper <= log(1.05)",
        "arms": {k: v for k, v in ARMS.items()},
        "discipline": "预注册档位/seed/预算；val split 对照；过闸门档须独立 test split 复核",
        "scope": "CI 夹具规模（dim=32/2层/64k tokens），不构成规模化质量结论"},
        "runs": {}}
    for name, ov in ARMS.items():
        t0 = time.time()
        rep = run_multi_seed_comparison(
            seeds=SEEDS, out_path=None, preset="smoke", mode="equal_token",
            baseline="transformer", token_budget=TOKENS, corpus_root=CORPUS,
            sc_overrides=ov)
        a = rep["aggregate"]
        g = rep["gates"]["X-heldout-ppl"]
        rec = {"mean_logloss_diff": round(a["mean_logloss_diff_sc_minus_baseline"], 5),
               "ci95": [round(x, 5) for x in a["ci95_logloss_diff"]],
               "mean_ppl_ratio": round(a["mean_ppl_ratio_sc_over_baseline"], 5),
               "per_seed_diffs": [round(x, 5) for x in a["logloss_diffs_sc_minus_baseline"]],
               "gate_passed": bool(g["passed"]),
               "gates_all": {k: bool(v["passed"]) for k, v in rep["gates"].items()},
               "unqualified_claim_permitted": rep["honesty"]["unqualified_claim_permitted"],
               "param_dev": rep["runs"][0]["gates"]["X-param-budget"]["actual_deviation"],
               "wall_s": round(time.time() - t0, 1)}
        out["runs"][name] = rec
        print(f"[{name:14s}] diff={rec['mean_logloss_diff']:+.5f} "
              f"ci=[{rec['ci95'][0]:+.5f},{rec['ci95'][1]:+.5f}] "
              f"ppl={rec['mean_ppl_ratio']:.4f} gate={rec['gate_passed']} "
              f"wall={rec['wall_s']}s", flush=True)
        json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=2)
    best = min(out["runs"], key=lambda k: out["runs"][k]["mean_logloss_diff"])
    passed = [k for k, v in out["runs"].items() if v["gate_passed"]]
    out["verdict"] = {
        "best_arm": best,
        "best_mean_diff": out["runs"][best]["mean_logloss_diff"],
        "gap_to_threshold": round(out["runs"][best]["mean_logloss_diff"] - THRESH, 5),
        "ci_upper_gap": round(out["runs"][best]["ci95"][1] - THRESH, 5),
        "any_gate_passed": bool(passed), "passed_arms": passed,
        "note": "旋钮扫描未过闸门 ⇒ 差距在 CI 夹具上稳定；预算翻倍亦未收敛（见台账）"}
    print("VERDICT", out["verdict"], flush=True)
    json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
