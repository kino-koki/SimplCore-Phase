#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 1（MoK / 读出侧 rank-R）与 Stage 3（两点门控）的 A 类预注册实验。

依据《SimplCore_表达力改造实施方案》Stage 1 / Stage 3，接在被证伪的
Stage 2（输入侧累积相位）之后：既然"输入侧相位"不稳定，就测方案里
**不破不变量**的另外两根轴能否修复 A1 缺口（SGC 在 parity 近随机）。

关键发现（本轮先核验、再实验）：产品树 `SpectralGlobalConv` 原生已有
`num_kernels` = MoK（Mixture-of-Kernels，逐位置内容路由多核 readout），
源码注释明确「所有核共享同一组振荡基 psi，只有 readout 系数不同 ⇒
IIR 递推与核无关，O(1) 流式状态逐字节不变」。它是方案六轴里
「并行度 / 读出侧 rank-R」的**原生对应**，不需要自写代理，也不需要改产品树。

Stage 3 提案实现（输入侧两点门控 / 指数-梯形式的端点加权）：
    λ_t = σ(w·h_t + b)（b 初始 +4 ⇒ λ≈0.982，接近基线且可学）
    u_t = (1−λ_t)·h_{t−1} + λ_t·h_t      宽度 2 因果短卷积
    再喂给**原来的 LTI 核**；核本身不动，FFT/IIR 对偶不动。
不是 Mamba-3 复刻：没有 α_t/β_t/γ_t 的指数-梯形状态转移，只是
「作用在 SSM 输入上的宽度 2 隐式卷积」这一侧的近似对照。

不变量：LTI 核 / FFT-IIR / 纯度三层 / 16-op / configs 唯一真源 /
无 QKV-softmax-RoPE-位置表（attn 为评测白名单）/ 状态与 L 无关，
产品树**零改动**。O(1) 口径不变 ⇒ 不触发 CHANGELOG/CLAIM_STATUS 改写义务。

用法: python experiments/expressivity_plan/stage13.py [--steps 300] [--seed 0]
输出: stage13_results.json
"""
# purity: allow-attention-reference
from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from simplcore.core.arch.sgc import SpectralGlobalConv                # noqa: E402
from upper_A import (Block, AttnRef, make, evaluate, D, LAY, H,       # noqa: E402
                     TRAIN_LEN, EVAL_LENS)

HERE = Path(__file__).resolve().parent
BASE_FFN = 128
ARMS = ["sgc", "mok4", "trap", "mok4_trap", "attn"]


class TrapInput(nn.Module):
    """Stage 3 提案：输入侧宽度 2 因果端点加权（不写状态转移）。"""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.w = nn.Parameter(torch.zeros(dim))
        self.b = nn.Parameter(torch.tensor(4.0))

    def forward(self, h, prev=None):
        lam = torch.sigmoid((h * self.w.to(h.dtype)).sum(-1, keepdim=True) + self.b)
        if prev is None:
            prev = torch.zeros_like(h[:, :1])
        shifted = torch.cat([prev, h[:, :-1]], dim=1)
        return (1 - lam) * shifted + lam * h, h[:, -1:]

    def state_bytes(self):
        return self.dim * 4 + 4       # h_{t-1} (fp32) + 一个标量角记账


class StageMixer(nn.Module):
    def __init__(self, arm, **kw):
        super().__init__()
        self.arm = arm
        self.trap = TrapInput(kw["dim"]) if "trap" in arm else None
        r = 4 if "mok4" in arm else 1
        self.core = SpectralGlobalConv(num_kernels=r, **kw) if arm != "attn" \
            else AttnRef(kw["dim"], H)

    def forward(self, x):
        if self.trap is not None:
            x, _ = self.trap(x)
        return self.core(x)

    def streaming_state_bytes(self, batch=1, dtype=torch.float32):
        n = self.core.streaming_state_bytes(batch, dtype)
        if self.trap is not None:
            n += self.trap.state_bytes()
        return n


class LM(nn.Module):
    def __init__(self, arm, vocab, ncls, ffn):
        super().__init__()
        kw = dict(dim=D, num_bases=32, decay_max=256, local_kernel=4,
                  init_mode="linear", kernel_norm="analytic_l2")
        self.emb = nn.Embedding(vocab, D)
        self.blocks = nn.ModuleList([Block(StageMixer(arm, **kw), D, ffn)
                                   for _ in range(LAY)])
        self.nf = nn.LayerNorm(D)
        self.head = nn.Linear(D, ncls, bias=False)
        self.arm = arm

    def forward(self, x, y=None):
        h = self.emb(x)
        for b in self.blocks: h = b(h)
        logits = self.head(self.nf(h))
        if y is None: return logits
        return logits, F.cross_entropy(logits[:, -1].float(), y)

    def cost(self):
        p = sum(x.numel() for x in self.parameters())
        sb = sum(b.mixer.streaming_state_bytes(1) for b in self.blocks)
        return {"params": p, "non_embed": p - self.emb.weight.numel(),
                "state_bytes": sb}


def solve_ffn(arm, vocab, ncls, target):
    """解 FFN 使非嵌入参数与 sgc 基线相差 <1%（等预算闸门）。"""
    lo, hi = 8, 512
    for _ in range(28):
        mid = (lo + hi) // 2
        p = LM(arm, vocab, ncls, mid).cost()["non_embed"]
        if p < target: lo = mid
        else: hi = mid
    best = min((c for c in range(max(8, lo - 2), min(512, hi + 3))),
               key=lambda c: abs(LM(arm, vocab, ncls, c).cost()["non_embed"] - target))
    return best


def run(arm, task, steps, batch, lr, seed, ffn):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 1000)
    _, _, V, ncls = make(task, 2, TRAIN_LEN, g)
    m = LM(arm, V, ncls, ffn)
    c = m.cost()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    warm, tail = 20, 0.25
    def f(s):
        if s < warm: return (s + 1) / warm
        z = (s - warm) / max(1, steps - warm)
        return 1.0 if z < 1 - tail else 0.5 * (1 + math.cos(math.pi * (z - (1 - tail)) / tail))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, f)
    gen = torch.Generator().manual_seed(seed + 1000)
    t0 = time.time(); curve = []
    m.train()
    for s in range(1, steps + 1):
        x, y, _, _ = make(task, batch, TRAIN_LEN, gen)
        _, loss = m(x, y)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step()
        if s % max(1, steps // 4) == 0: curve.append(round(float(loss), 4))
    acc = evaluate(m, task, seed)
    m.eval()
    xx = torch.randint(0, V, (2, 12), generator=torch.Generator().manual_seed(3))
    xx2 = xx.clone(); xx2[:, 6:] = torch.randint(0, V, (2, 6), generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        cd = float((m(xx)[:, :6] - m(xx2)[:, :6]).abs().max())
    return {"acc_by_len": acc, "causal_maxdiff": cd, "causal_pass": cd < 1e-5,
            "wall_s": round(time.time() - t0, 1), "loss_curve": curve,
            "ffn": ffn, **c}


def ood(r):
    return sum(r["acc_by_len"][f"L{L}"] for L in EVAL_LENS[1:]) / 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()
    out = {"protocol": {
        "document": "SimplCore_表达力改造实施方案 Stage 1 (MoK/readout rank-R) + Stage 3 (two-point gate)",
        "upper_bound": "A (状态追踪/形式语言); 不得据此宣称 B 或 C",
        "budget": f"{a.steps} steps x batch {a.batch} x L={TRAIN_LEN}, lr={a.lr}, seed={a.seed}, "
                  f"dim={D}, {LAY} layers; FFN solved per arm for <1% non-embed param match",
        "tasks": {"parity": "累积和 mod 2", "mod3": "累积和 mod 3",
                  "s5": "4 个相邻换位生成元的累积置换 (5 类)"},
        "eval": f"independent stream, 256 samples per length, lengths {list(EVAL_LENS)}",
        "arms": {"sgc": "product-tree SpectralGlobalConv (linear + analytic_l2, num_bases=32)",
                 "mok4": "same core with native num_kernels=4 (Mixture-of-Kernels, Stage 1)",
                 "trap": "same core + input-side width-2 two-point gate (Stage 3 proposal)",
                 "mok4_trap": "both",
                 "attn": "eval-whitelist minimal causal 4-head attention with RoPE"},
        "invariants": "LTI core / FFT-IIR dual / purity guards / 16-op contract untouched; "
                      "streaming state independent of L; product tree zero changes; O(1) ledger unchanged"}}
    tasks = ["parity", "mod3", "s5"]
    # 等预算：先解出每个臂在每个任务上的 FFN
    ffns = {}
    for task in tasks:
        g = torch.Generator().manual_seed(a.seed + 1000)
        _, _, V, ncls = make(task, 2, TRAIN_LEN, g)
        target = LM("sgc", V, ncls, BASE_FFN).cost()["non_embed"]
        ffns[task] = {arm: (BASE_FFN if arm == "sgc" else solve_ffn(arm, V, ncls, target))
                      for arm in ARMS}
        print("FFN", task, ffns[task], "target", target, flush=True)
    out["ffn_solve"] = ffns
    for arm in ARMS:
        out[arm] = {}
        for task in tasks:
            r = run(arm, task, a.steps, a.batch, a.lr, a.seed, ffns[task][arm])
            out[arm][task] = r
            print(f"[{arm:10s} {task:6s}] {r['acc_by_len']} ood={ood(r):.4f} "
                  f"nonembed={r['non_embed']} ffn={r['ffn']} state={r['state_bytes']} "
                  f"causal={r['causal_pass']} wall={r['wall_s']}s", flush=True)
            json.dump(out, open(HERE / "stage13_results.json", "w"), ensure_ascii=False, indent=2)
    # 预注册判据
    base_p = ood(out["sgc"]["parity"])
    dev = {arm: round((out[arm][task]["non_embed"] - out["sgc"][task]["non_embed"]) /
                      out["sgc"][task]["non_embed"], 5)
           for arm in ARMS[1:] for task in tasks}
    v = {
        "A1_sgc_parity_ood": round(base_p, 4),
        "A1_gap_supported": base_p < 0.65,
        "mok4_parity_ood_gain": round(ood(out["mok4"]["parity"]) - base_p, 4),
        "mok4_mod3_ood_gain": round(ood(out["mok4"]["mod3"]) - ood(out["sgc"]["mod3"]), 4),
        "mok4_s5_ood_gain": round(ood(out["mok4"]["s5"]) - ood(out["sgc"]["s5"]), 4),
        "trap_parity_ood_gain": round(ood(out["trap"]["parity"]) - base_p, 4),
        "combo_parity_ood_gain": round(ood(out["mok4_trap"]["parity"]) - base_p, 4),
        "stage13_lever_supported": (ood(out["mok4"]["parity"]) - base_p >= 0.10
                                   and ood(out["mok4_trap"]["parity"]) - base_p >= 0.10),
        "equal_budget_param_dev_max": round(max(abs(x) for x in dev.values()), 5),
        "equal_budget_within_5pct": all(abs(x) < 0.05 for x in dev.values()),
        "state_ledger": {arm: out[arm]["parity"]["state_bytes"] for arm in ARMS},
        "all_causal": all(out[x][t]["causal_pass"] for x in ARMS for t in tasks),
    }
    out["verdict"] = v
    print("VERDICT", v, flush=True)
    json.dump(out, open(HERE / "stage13_results.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
