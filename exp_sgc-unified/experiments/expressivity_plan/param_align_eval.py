#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""参数对齐预注册实验：修掉 X-param-budget 的离散粒度假失败。

背景（README §9 / 旧读数）：small 档（dim=256 / 8 层）在 synthetic 上
ppl 比 0.617，但参数偏差 5.69% 且语料合成 ⇒ 不可引用。本轮换成真实语料后
发现偏差仍是 5.6935% —— 来源是 match_ts_layers 只能选整数层数，单层粒度
≈1.05M（D=256），最优层数也跳不过 5% 阈值。这是**对照口径缺陷**，不是
架构能力问题。

做法（``match_ts_ffn_hidden``，默认关）：在 base_ffn 的 ±10% 内微调 TS 的
ffn_hidden，把非嵌入参数偏差压到远低于 5%；调整量、前后 ffn、偏差全部
写进报告 ``param_alignment``，FLOPs 账与实例化模型同步用同一个值。

预注册判据（跑前写死，3 seeds、真实语料、等预算、统一档 R=4）：
  P1 对齐档 X-param-budget PASS（偏差 ≤ 0.05）
  P2 对齐档 X-heldout-ppl PASS（3-seed aggregate）
  P3 对齐档五闸门全 PASS ⇒ unqualified_claim_permitted=True
  P4 敏感性：关闭对齐时（TS 反而大 5.69%）SC 仍赢 ⇒ 优势不是靠削弱基线
  P5 调整幅度 ≤ 10%（防止借对齐之名实质改基线容量）

诚实标注：即使 P3 成立，也**只是 CI 夹具规模**（dim256/8层/64k tokens）的
全闸门表，不是规模化质量结论；README §9「只验证机制、通用能力超过
transformer 不可证」继续有效。

输出: param_align_eval.json + 两份 aggregate 报告
"""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from simplcore.core.eval.equal_budget import (                             # noqa: E402
    run_multi_seed_comparison, match_ts_layers, match_ts_ffn_hidden)

HERE = Path(__file__).resolve().parent
OUT = HERE / "param_align_eval.json"
CORPUS = "/data/workspace/runs/real_multilang"
SEEDS = (0, 1, 2)
OV = dict(sgc_u_trapezoid=True, sgc_u_phase=True, sgc_u_mimo_rank=4)
COMMON = dict(preset="small", mode="equal_token", baseline="transformer",
              token_budget=64000, seq_len=256, corpus_root=CORPUS,
              sc_overrides=OV)


def run(align, tag):
    t0 = time.time()
    rep = run_multi_seed_comparison(seeds=SEEDS, out_path=None,
                                    param_align=align, **COMMON)
    p = HERE / f"eq_small_{tag}_multiseed.json"
    p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    a = rep["aggregate"]
    gates = {k: bool(v["passed"]) for k, v in rep["gates"].items()}
    rec = {"param_alignment": rep["runs"][0].get("param_alignment"),
           "gates": gates,
           "mean_logloss_diff": round(a["mean_logloss_diff_sc_minus_baseline"], 5),
           "ci95": [round(x, 5) for x in a["ci95_logloss_diff"]],
           "mean_ppl_ratio": round(a["mean_ppl_ratio_sc_over_baseline"], 5),
           "per_seed_diffs": [round(x, 5) for x in a["logloss_diffs_sc_minus_baseline"]],
           "unqualified_claim_permitted": rep["honesty"]["unqualified_claim_permitted"],
           "wall_s": round(time.time() - t0, 1),
           "report": str(p)}
    return rec


def main():
    out = {"protocol": {
        "question": "修掉整数层数粒度造成的参数偏差后，能拿到第一张全闸门表吗？",
        "corpus": CORPUS, "preset": "small (dim256/8层)", "tokens": 64000,
        "seq_len": 256, "seeds": list(SEEDS), "baseline": "transformer",
        "sc_overrides": OV,
        "criteria": {
            "P1": "aligned X-param-budget PASS",
            "P2": "aligned X-heldout-ppl PASS",
            "P3": "aligned all 5 gates PASS => unqualified_claim_permitted",
            "P4": "off arm (TS 5.69% LARGER) still SC wins => not from weakening baseline",
            "P5": "ffn shift <= 10%"},
        "honesty": "CI-fixture scale only; not a scaled-quality claim; "
                   "README section 9 boundaries remain",
        "scope": "CPU-only"}, "arms": {}, "verdict": {}}
    out["arms"]["off"] = run(False, "pa_off")
    print("off", json.dumps({k: v for k, v in out["arms"]["off"].items()
                             if k != "report"}, ensure_ascii=False), flush=True)
    json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=2)
    out["arms"]["on"] = run(True, "pa_on")
    print("on ", json.dumps({k: v for k, v in out["arms"]["on"].items()
                             if k != "report"}, ensure_ascii=False), flush=True)
    json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=2)

    off, on = out["arms"]["off"], out["arms"]["on"]
    pa = on["param_alignment"]
    shift = abs(pa["aligned_ffn_hidden"] - pa["base_ffn_hidden"]) / pa["base_ffn_hidden"]
    v = {
        "P1_param_budget": on["gates"]["X-param-budget"],
        "P2_heldout_ppl": on["gates"]["X-heldout-ppl"],
        "P3_all_gates": bool(all(on["gates"].values()) and on["unqualified_claim_permitted"]),
        "P4_off_arm_sc_wins": off["mean_logloss_diff"] < 0 and off["ci95"][1] < 0,
        "P5_shift_within_10pct": bool(shift <= 0.10),
    }
    out["verdict"] = {
        "checks": v, "all_pass": bool(all(v.values())),
        "ffn_shift": round(shift, 5),
        "deviation_off": off["param_alignment"]["deviation"],
        "deviation_on": on["param_alignment"]["deviation"],
        "off_mean_diff": off["mean_logloss_diff"],
        "on_mean_diff": on["mean_logloss_diff"],
        "on_ppl_ratio": on["mean_ppl_ratio"],
        "note": ("第一张真实语料全闸门表（CI 夹具规模）；不是规模化质量结论"
                 if all(v.values()) else "未达成，如实记录")}
    print("VERDICT", json.dumps(out["verdict"], ensure_ascii=False), flush=True)
    json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
