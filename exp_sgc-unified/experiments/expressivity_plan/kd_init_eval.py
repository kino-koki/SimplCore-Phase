#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""蒸馏初始化预注册实验：0.062 的差距是「优化信号不足」还是「架构身份」？

剩余三条路径里，真训/蒸馏是最后一个可在 CI 夹具上检验的未知量。
预注册（跑前写死）：
  * 语料 = 原配比真实语料（与 ALL_BEAT_TRANSFORMER.md 主表同口径）；
  * 3 seeds，64000 tokens，同 lr/batch/warmup/cosine/grad_clip/参数对齐；
  * 教师 = 用官方 train_arm 同预算训好的 transformer，冻结；
  * 学生 = 统一档 R=4，KD loss = α·kd + (1−α)·ce，α=0.7、T=2.0
    （沿用 scripts/distill.py 的 kd_loss 口径），教师逐 step 提供软标签；
  * 对照臂 = 官方 train_arm 训出的标准 SC（同 seed 同预算）；
  * 评估 = paired_eval 同口径：val 上同一批 seed=777 抽样窗 + bootstrap CI。

判据：
  K1 蒸馏显著改善 SC：mean diff(SC_kd, SC_std) 的 CI 上界 < 0
  K2 蒸馏后过质量闸门：mean diff(SC_kd, TS) ≤ log(1.05) 且 CI 上界 ≤ log(1.05)
  K3 无 O(1)/纯度/因果回归（沿用统一档守护，单独入口）

诚实标注（关键）：KD 臂**额外消费教师前向**（信息 + 算力），不是等算力
对照；即使 K2 过闸，也不能宣称「架构自身打败 transformer」，只能说明
差距可由额外监督信号消除。若 K2 不过，则 0.062 不是优化问题，
而是这个夹具上架构身份的表示上限。

输出: kd_init_eval.json
"""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from simplcore.core.eval.equal_budget import (                             # noqa: E402
    _default_sc_cfg, open_window_source, train_arm, _window_losses,
    _bootstrap_ci_mean, match_ts_layers, TSConfig, TransformerBaseline,
    WindowStream)
from simplcore.core.eval.scaling import non_embedding_params               # noqa: E402
from simplcore.core.model.model import SimplCoreModel                      # noqa: E402
from scripts.distill import kd_loss                                        # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "kd_init_eval.json"
CORPUS = "/data/workspace/runs/real_multilang"
SEEDS = (0, 1, 2)
TOKENS, SEQ, BATCH, LR = 64000, 256, 8, 1e-3
ALPHA, TEMP = 0.7, 2.0
OV = dict(sgc_u_trapezoid=True, sgc_u_phase=True, sgc_u_mimo_rank=4)
THRESH = math.log(1.05)
N_WIN, N_BOOT = None, 2000   # 官方 run_comparison 口径: max(16, batch*4), seed=seed+9


def make_ts(cfg, vocab):
    ffn = int(cfg.ffn_hidden or cfg.ffn_ratio * cfg.dim)
    layers, _ = match_ts_layers(int(non_embedding_params(cfg)),
                                max(cfg.dim, 16), ffn, cfg.num_layers)
    return TransformerBaseline(TSConfig(
        vocab_size=vocab, dim=max(cfg.dim, 16), num_layers=layers,
        ffn_hidden=ffn, num_heads=max(1, max(cfg.dim, 16) // 32)))


def train_kd(student, teacher, src, val_src, seed):
    """与 train_arm 同预算/同 lr 曲线/同 window stream，只把 loss 换成 KD。"""
    torch.manual_seed(seed)
    decay, no_decay = [], []
    for p in student.parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=LR, betas=(0.9, 0.999), eps=1e-8)
    stream = WindowStream(src.n_windows, seed=seed)
    tps = BATCH * (SEQ - 1)
    total_steps = max(1, TOKENS // tps)
    warm = min(20, max(1, total_steps // 10))

    def lr_at(s):
        if s < warm: return LR * (s + 1) / warm
        t = (s - warm) / max(total_steps - warm, 1)
        return LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))

    ev = val_src.batch(list(range(min(16, val_src.n_windows))))
    ex, ey = ev[:, :-1], ev[:, 1:]

    def evaluate():
        student.eval()
        with torch.no_grad():
            _, l = student(ex, ey)
        student.train()
        return float(l)

    best, best_state = evaluate(), {k: v.detach().clone()
                                    for k, v in student.state_dict().items()}
    seen, next_eval = 0, 32000
    student.train()
    for step in range(total_steps):
        for g in opt.param_groups: g["lr"] = lr_at(step)
        batch = src.batch(stream.take(BATCH))
        x, y = batch[:, :-1], batch[:, 1:]
        with torch.no_grad():
            t_logits = teacher(x)
            if isinstance(t_logits, tuple): t_logits = t_logits[0]
        s_logits = student(x, None)
        if isinstance(s_logits, tuple): s_logits = s_logits[0]
        ce = F.cross_entropy(s_logits.reshape(-1, s_logits.shape[-1]), y.reshape(-1))
        loss = ALPHA * kd_loss(s_logits, t_logits, TEMP) + (1 - ALPHA) * ce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        seen += tps
        if seen >= next_eval or step == total_steps - 1:
            vl = evaluate()
            if vl < best:
                best = vl
                best_state = {k: v.detach().clone()
                              for k, v in student.state_dict().items()}
            next_eval += 32000
    student.load_state_dict(best_state)
    return student, {"steps": total_steps, "tokens": seen, "best_val": best}


def paired(kind_a, kind_b, models, val_src, seed):
    g = torch.Generator().manual_seed(seed + 9)
    n = min(max(16, BATCH * 4), val_src.n_windows)
    idx = torch.randperm(val_src.n_windows, generator=g)[:n].tolist()
    la = _window_losses(models[kind_a], val_src, idx)
    lb = _window_losses(models[kind_b], val_src, idx)
    d = la - lb
    lo, hi = _bootstrap_ci_mean(d, n_boot=N_BOOT, seed=seed + 9)
    return {"mean": round(float(d.mean()), 5),
            "ci95": [round(float(lo), 5), round(float(hi), 5)],
            "n_windows": n}


def main():
    out = {"protocol": {
        "question": "0.062 差距是优化信号不足还是架构身份上限？",
        "corpus": CORPUS, "seeds": list(SEEDS), "tokens": TOKENS,
        "alpha": ALPHA, "temperature": TEMP,
        "kd_vs_ce": "loss = 0.7*kd(T=2) + 0.3*ce；kd_loss 取自 scripts/distill.py",
        "criteria": {
            "K1": "CI upper of diff(SC_kd, SC_std) < 0",
            "K2": "mean & CI upper of diff(SC_kd, TS) <= log(1.05)=0.04879",
            "K3": "O(1)/purity/causal regression (guarded separately)"},
        "honesty": "KD arm consumes extra frozen-teacher forward passes "
                   "(extra info + compute); NOT an equal-compute comparison. "
                   "Even if K2 passes, it is NOT an architecture-level win.",
        "scope": "CI fixture (smoke/dim32/2 layers/64k tokens), CPU-only"},
        "runs": {}}
    src = open_window_source(CORPUS, "train",
                             max_windows=max(64, TOKENS // (64 - 1) * 2))  # 官方用 preset 默认 seq_len=64 算窗口池
    val = open_window_source(CORPUS, "val")
    cfg = _default_sc_cfg("smoke", mixer="sgc", **OV)
    cfg.vocab_size = val.vocab_size
    cfg.validate()
    print("cfg", cfg.dim, cfg.num_layers, "vocab", val.vocab_size,
          "train windows", src.n_windows, "val", val.n_windows, flush=True)

    for seed in SEEDS:
        t0 = time.time()
        # 教师（官方 harness，同预算）
        torch.manual_seed(seed + 1)   # 官方 run_comparison: TS init 用 seed+1
        ts = make_ts(cfg, val.vocab_size)
        rts = train_arm("transformer", ts, src, TOKENS, SEQ, eval_source=val,
                        seed=seed, lr=LR, batch_size=BATCH)
        if rts.state_dict is not None: ts.load_state_dict(rts.state_dict)
        ts.eval()
        # 标准 SC（官方 harness，同预算）
        torch.manual_seed(seed)
        sc = SimplCoreModel(cfg)
        rsc = train_arm("simplcore", sc, src, TOKENS, SEQ, eval_source=val,
                        seed=seed, lr=LR, batch_size=BATCH)
        if rsc.state_dict is not None: sc.load_state_dict(rsc.state_dict)
        sc.eval()
        # KD 学生
        torch.manual_seed(seed)
        kd = SimplCoreModel(cfg)
        kd, meta = train_kd(kd, ts, src, val, seed)
        kd.eval()
        models = {"sc": sc, "ts": ts, "kd": kd}
        rec = {"seed": seed, "kd_train": meta,
               "diff_sc_minus_ts": paired("sc", "ts", models, val, seed),
               "diff_kd_minus_ts": paired("kd", "ts", models, val, seed),
               "diff_kd_minus_sc": paired("kd", "sc", models, val, seed),
               "wall_s": round(time.time() - t0, 1)}
        out["runs"][seed] = rec
        print(f"[seed{seed}] sc-ts={rec['diff_sc_minus_ts']['mean']:+.5f} "
              f"kd-ts={rec['diff_kd_minus_ts']['mean']:+.5f} "
              f"ci={rec['diff_kd_minus_ts']['ci95']} "
              f"kd-sc={rec['diff_kd_minus_sc']['mean']:+.5f} "
              f"ci={rec['diff_kd_minus_sc']['ci95']} "
              f"wall={rec['wall_s']}s", flush=True)
        json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=2)

    def agg(key):
        m = [out["runs"][s][key]["mean"] for s in SEEDS]
        lo = [out["runs"][s][key]["ci95"][0] for s in SEEDS]
        hi = [out["runs"][s][key]["ci95"][1] for s in SEEDS]
        return {"mean": round(sum(m)/3, 5),
                "ci_lo": round(sum(lo)/3, 5), "ci_hi": round(sum(hi)/3, 5),
                "per_seed": m}
    a = {k: agg(k) for k in ("diff_sc_minus_ts", "diff_kd_minus_ts",
                             "diff_kd_minus_sc")}
    out["aggregate"] = a
    k1 = a["diff_kd_minus_sc"]["ci_hi"] < 0
    # K2 加防崩盘条件：均值/CI 过闸但由对手崩盘驱动时不算有效通过
    ts_collapse = any(out["runs"][s_]["diff_sc_minus_ts"]["mean"] < -0.2
                      for s_ in SEEDS)
    k2_numeric = (a["diff_kd_minus_ts"]["mean"] <= THRESH
                  and a["diff_kd_minus_ts"]["ci_hi"] <= THRESH)
    k2 = k2_numeric and not ts_collapse and k1
    out["verdict"] = {
        "K1_kd_improves_sc": k1,
        "K2_kd_passes_gate": k2,
        "K2_numeric_only": bool(k2_numeric), "ts_collapse_detected": bool(ts_collapse),
        "threshold": round(THRESH, 6),
        "gap_before": a["diff_sc_minus_ts"]["mean"],
        "gap_after": a["diff_kd_minus_ts"]["mean"],
        "note": ("差距可由额外监督信号消除 ⇒ 优化/初始化问题，但仍非架构胜利"
                 if k2 else
                 "蒸馏也过不了闸门 ⇒ 0.062 不是优化信号问题，"
                 "是这个夹具上架构身份的表示上限")}
    print("VERDICT", out["verdict"], flush=True)
    json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
