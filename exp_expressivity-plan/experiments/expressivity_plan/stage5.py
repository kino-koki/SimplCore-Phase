#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 5：sgc-d → 二阶在线学习器（MesaNet）的上限 B 预注册实验。

依据《SimplCore_表达力改造实施方案》Stage 5 / A4：
  一步 delta 规则 = 在线 SGD 一步；MesaNet 因损失对 Φ 二次有**闭式最优解**：
      G_t = γ G_{t-1} + β_t v_t k_tᵀ
      H_t = γ H_{t-1} + β_t k_t k_tᵀ      (Hessian 累积)
      o_t = G_{t-1} (H_{t-1} + Λ)⁻¹ q_t   （读在写前，严格因果）
  声称"能 one-shot 写入新关联，delta 规则往往需反复呈现才压低记忆误差"。
  状态仍是两个 (B,H,d,d) 矩阵，**与 L 无关**，属方案六轴「学习器阶数」，
  ◎ 原生对应、不破不变量。

本实验把这个声称变成可证伪判据（上限 B：联想召回 / 低秩聚合），
**不写成上限 A 或 C 结论**：
  * 对照用产品树真实 `simplcore.core.arch.delta.DeltaMemory`（一步 delta），
    `MesaMemory` 只在实验目录内实现，产品树零改动。
  * 数据用仓库自带 `simplcore.core.eval.mqar.make_mqar_batch`（X-mqar 协议），
    沿用其 chunk / shift=1 的好配方与独立新数据流评测。
  * 核心判据 = **低预算 / 大负载**（训练步数少、pairs 大、filler 长）：
    mesa 是否比 delta 更快达到高召回。若否 ⇒ 该二阶读出在本骨架上被证伪。

不变量：LTI 核 / FFT-IIR 对偶 / 纯度三层 / 16-op 契约 / configs 唯一真源 /
无 QKV-softmax-RoPE-位置表（attn 为评测白名单）/ 流式状态与 L 无关，
产品树零改动；O(1) 口径不变 ⇒ 不触发 CHANGELOG/CLAIM_STATUS 改写义务。

用法: python experiments/expressivity_plan/stage5.py [--steps 200] [--seed 0]
输出: stage5_results.json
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
sys.path.insert(0, str(ROOT / "experiments" / "expressivity_plan"))
from simplcore.core.arch.delta import DeltaMemory                       # noqa: E402
from simplcore.core.arch.sgc import SpectralGlobalConv                  # noqa: E402
from simplcore.core.eval.mqar import make_mqar_batch                    # noqa: E402
from upper_A import AttnRef, D, H                                      # noqa: E402

HERE = Path(__file__).resolve().parent
LAY, FFN, CHUNK = 2, 128, 32
ARMS = ["sgc", "delta", "mesa", "attn"]


class MesaMemory(nn.Module):
    """二阶在线学习器的闭式读出（提案实现，不进产品树）。

    每头维护 G (d×d) 与 H (d×d)；读出解 (H+ΛI) X = q 后取 G X，
    等价于 o = G(H+Λ)⁻¹q 但数值更稳。状态与 L 无关。
    """

    def __init__(self, dim, heads=4, lam=1.0, shift=1):
        super().__init__()
        self.dim, self.heads, self.dh, self.lam, self.shift = dim, heads, dim // heads, lam, shift
        self.key_w = nn.Linear(dim, dim, bias=False)
        self.qry_w = nn.Linear(dim, dim, bias=False)
        self.val_w = nn.Linear(dim, dim, bias=False)
        self.beta_w = nn.Linear(dim, heads, bias=False)
        eye = torch.eye(dim).view(1, dim, dim).repeat(heads, 1, 1)
        for w in (self.key_w, self.qry_w, self.val_w):
            nn.init.orthogonal_(w.weight)
        # 分头单位矩阵（按头切分 dim×dim 的 block-diag 等价于逐头独立）
        self._proj_identity()

    def _proj_identity(self):
        with torch.no_grad():
            for w in (self.key_w, self.qry_w, self.val_w):
                w.weight.copy_(torch.eye(self.dim))

    def init_state(self, batch, device=None, dtype=torch.float32):
        d = self.dh
        z = torch.zeros(batch, self.heads, d, d, device=device, dtype=torch.float32)
        carry = torch.zeros(batch, self.shift, self.dim, device=device, dtype=torch.float32) \
            if self.shift > 0 else None
        return (z.clone(), z.clone(), carry)

    def state_bytes(self, batch=1, dtype=torch.float32):
        return 2 * batch * self.heads * self.dh * self.dh * 4 + \
               (batch * self.shift * self.dim * 4 if self.shift > 0 else 0)

    def _project(self, h, carry=None):
        B, T, _ = h.shape
        if self.shift > 0:
            if carry is None:
                carry = torch.zeros(B, self.shift, self.dim, device=h.device, dtype=h.dtype)
            hk = torch.cat([carry.to(h.dtype), h[:, :-self.shift]], dim=1)
        else:
            hk = h
        k = F.normalize(self.key_w(hk), dim=-1).view(B, T, self.heads, self.dh).transpose(1, 2)
        q = F.normalize(self.qry_w(h), dim=-1).view(B, T, self.heads, self.dh).transpose(1, 2)
        v = self.val_w(h).view(B, T, self.heads, self.dh).transpose(1, 2)
        beta = torch.sigmoid(self.beta_w(h)).transpose(1, 2).unsqueeze(-1)
        return k, q, v, beta

    def forward(self, h):
        """整段前向：逐位置闭式读出 + 秩一写入，块间只传状态。"""
        B, T, _ = h.shape
        G, Hm, carry = self.init_state(B, h.device)
        k, q, v, beta = self._project(h, carry)
        k, q, v, beta = [z.to(torch.float32) for z in (k, q, v, beta)]
        eye = torch.eye(self.dh, device=h.device, dtype=torch.float32)[None, None] * self.lam
        outs = []
        for t in range(T):
            kt, qt, vt, bt = k[:, :, t], q[:, :, t], v[:, :, t], beta[:, :, t].unsqueeze(-1)
            # 闭式读出：解 (H+Λ) X = q_t，o = G X
            X = torch.linalg.solve(Hm + eye, qt.unsqueeze(-1)).squeeze(-1)
            o = torch.einsum("bhde,bhe->bhd", G, X)
            G = G + bt * vt.unsqueeze(-1) * kt.unsqueeze(-2)
            Hm = Hm + bt * kt.unsqueeze(-1) * kt.unsqueeze(-2)
            outs.append(o)
        o = torch.stack(outs, dim=2).transpose(1, 2).reshape(B, T, self.dim)
        new_carry = h[:, -self.shift:].to(torch.float32) if self.shift > 0 else None
        return o.to(h.dtype), (G, Hm, new_carry)

    def streaming_state_bytes(self, batch=1, dtype=torch.float32):
        return self.state_bytes(batch, dtype)


class StageMixer(nn.Module):
    def __init__(self, arm, **kw):
        super().__init__()
        self.arm = arm
        if arm == "sgc":
            self.m = SpectralGlobalConv(num_kernels=1, **kw)
        elif arm == "delta":
            self.m = DeltaMemory(dim=kw["dim"], heads=H, chunk=CHUNK, shift=1)
        elif arm == "mesa":
            self.m = MesaMemory(dim=kw["dim"], heads=H, shift=1)
        else:
            self.m = AttnRef(kw["dim"], H)
        self.arm_type = arm

    def forward(self, x):
        out = self.m(x)
        return out[0] if isinstance(out, tuple) else out

    def streaming_state_bytes(self, batch=1, dtype=torch.float32):
        if hasattr(self.m, "streaming_state_bytes"):
            return self.m.streaming_state_bytes(batch, dtype)
        if hasattr(self.m, "state_bytes"):
            return self.m.state_bytes(batch, dtype)
        return 0


class Block(nn.Module):
    def __init__(self, mixer, dim, ffn):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim); self.mixer = mixer
        self.ln2 = nn.LayerNorm(dim)
        self.w1 = nn.Linear(dim, ffn, bias=False)
        self.w3 = nn.Linear(dim, ffn, bias=False)
        self.w2 = nn.Linear(ffn, dim, bias=False)

    def forward(self, x):
        x = x + self.mixer(self.ln1(x))
        h = self.ln2(x)
        return x + self.w2(F.silu(self.w1(h)) * self.w3(h))


class LM(nn.Module):
    def __init__(self, arm, vocab, ffn):
        super().__init__()
        kw = dict(dim=D, num_bases=32, decay_max=256, local_kernel=4,
                  init_mode="linear", kernel_norm="analytic_l2")
        self.emb = nn.Embedding(vocab, D)
        self.blocks = nn.ModuleList([Block(StageMixer(arm, **kw), D, ffn)
                                   for _ in range(LAY)])
        self.nf = nn.LayerNorm(D)
        self.head = nn.Linear(D, vocab, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, x, targets=None):
        h = self.emb(x)
        for b in self.blocks: h = b(h)
        logits = self.head(self.nf(h))
        if targets is None: return logits
        return logits, F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                                       targets.reshape(-1), ignore_index=-100)

    def cost(self):
        p = sum(x.numel() for x in self.parameters())
        sb = sum(b.mixer.streaming_state_bytes(1) for b in self.blocks)
        return {"params": p, "non_embed": p - self.emb.weight.numel(),
                "state_bytes": sb}


def solve_ffn(arm, vocab, target):
    lo, hi = 8, 512
    for _ in range(26):
        mid = (lo + hi) // 2
        if LM(arm, vocab, mid).cost()["non_embed"] < target: lo = mid
        else: hi = mid
    return min((c for c in range(max(8, lo - 2), min(512, hi + 3))),
               key=lambda c: abs(LM(arm, vocab, c).cost()["non_embed"] - target))


def run(arm, steps, batch, lr, seed, ffn, pairs, filler, vocab):
    torch.manual_seed(seed)
    m = LM(arm, vocab, ffn)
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
        b = make_mqar_batch(batch, pairs, vocab, filler, None, gen)
        _, loss = m(b.tokens, b.targets)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step()
        if s % max(1, steps // 4) == 0: curve.append(round(float(loss), 4))
    m.eval(); eg = torch.Generator().manual_seed(seed + 9999)
    with torch.no_grad():
        b = make_mqar_batch(512, pairs, vocab, filler, None, eg)
        pred = m(b.tokens)[:, b.answer_pos].argmax(-1)
        acc = (pred == b.targets[:, b.answer_pos]).float().mean().item()
    # 因果硬判定
    Lseq = b.tokens.shape[1]
    cut = max(1, Lseq // 2)
    x = b.tokens[:2].clone(); x2 = x.clone()
    x2[:, cut:] = torch.randint(0, vocab, (2, Lseq - cut),
                                generator=torch.Generator().manual_seed(77))
    with torch.no_grad():
        cd = float((m(x)[:, :cut] - m(x2)[:, :cut]).abs().max())
    return {"acc": round(acc, 4), "causal_maxdiff": cd, "causal_pass": cd < 1e-4,  # FFT 全域舍入（非泄漏），与 verify_pipeline 口径一致
            "wall_s": round(time.time() - t0, 1), "loss_curve": curve,
            "ffn": ffn, "chance": round(1.0 / (vocab // 2), 4), **c}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()
    # 低预算 / 大负载 三档（上限 B 的 one-shot 写入判据）
    conds = [
        ("small_load", dict(pairs=4, filler=0, vocab=32, steps=a.steps)),
        ("big_load", dict(pairs=8, filler=16, vocab=32, steps=a.steps)),
        ("big_load_lowbudget", dict(pairs=8, filler=16, vocab=32, steps=max(60, a.steps // 3))),
    ]
    out = {"protocol": {
        "document": "SimplCore_表达力改造实施方案 Stage 5 / A4 (MesaNet 二阶在线学习器)",
        "upper_bound": "B (联想召回 / 低秩聚合); 不得据此宣称 A 或 C",
        "arms": {"sgc": "product-tree SpectralGlobalConv (linear+analytic_l2, num_bases=32)",
                 "delta": "product-tree DeltaMemory (one-step delta rule, shift=1) [REAL product-tree class]",
                 "mesa": "MesaMemory: closed-form G(H+Λ)⁻¹q readout, rank-1 writes (proposal impl, experiment dir only)",
                 "attn": "eval-whitelist minimal causal 4-head attention with RoPE"},
        "data": "repo X-mqar (eval/mqar.make_mqar_batch); independent eval stream 512 samples",
        "budget": f"seed={a.seed}, batch={a.batch}, lr={a.lr}, dim={D}, layers={LAY}, "
                  f"FFN solved per arm/cond so non-embed params match baseline <1%",
        "conditions": {n: c for n, c in conds},
        "invariants": "LTI core / FFT-IIR dual / purity guards / 16-op contract untouched; "
                      "streaming state independent of L; product tree zero changes; O(1) ledger unchanged"}}
    ffns = {}
    for name, cd in conds:
        target = LM("sgc", cd["vocab"], FFN).cost()["non_embed"]
        ffns[name] = {arm: (FFN if arm == "sgc" else solve_ffn(arm, cd["vocab"], target))
                      for arm in ARMS}
        print("FFN", name, ffns[name], "target", target, flush=True)
    out["ffn_solve"] = ffns
    for name, cd in conds:
        out[name] = {}
        for arm in ARMS:
            r = run(arm, cd["steps"], a.batch, a.lr, a.seed, ffns[name][arm],
                    cd["pairs"], cd["filler"], cd["vocab"])
            out[name][arm] = r
            print(f"[{name:20s} {arm:6s}] acc={r['acc']:.4f} chance={r['chance']} "
                  f"nonembed={r['non_embed']} ffn={r['ffn']} state={r['state_bytes']} "
                  f"causal={r['causal_pass']} wall={r['wall_s']}s", flush=True)
            json.dump(out, open(HERE / "stage5_results.json", "w"), ensure_ascii=False, indent=2)
    dev = {}
    for name, cd in conds:
        base = out[name]["sgc"]["non_embed"]
        for arm in ARMS[1:]:
            dev[f"{name}/{arm}"] = round((out[name][arm]["non_embed"] - base) / base, 5)
    v = {
        "delta_vs_mesa_small_load": round(out["small_load"]["mesa"]["acc"] - out["small_load"]["delta"]["acc"], 4),
        "delta_vs_mesa_big_load": round(out["big_load"]["mesa"]["acc"] - out["big_load"]["delta"]["acc"], 4),
        "delta_vs_mesa_lowbudget": round(out["big_load_lowbudget"]["mesa"]["acc"] -
                                        out["big_load_lowbudget"]["delta"]["acc"], 4),
        "mesa_oneshot_hypothesis_supported": (
            out["big_load_lowbudget"]["mesa"]["acc"] -
            out["big_load_lowbudget"]["delta"]["acc"] >= 0.10),
        "delta_beats_sgc_on_recall": all(out[n]["delta"]["acc"] > out[n]["sgc"]["acc"] + 0.3
                                         for n, _ in conds),
        "equal_budget_param_dev_max": round(max(abs(x) for x in dev.values()), 5),
        "equal_budget_within_5pct": all(abs(x) < 0.05 for x in dev.values()),
        "state_ledger": {arm: out["small_load"][arm]["state_bytes"] for arm in ARMS},
        "all_causal": all(out[n][arm]["causal_pass"] for n, _ in conds for arm in ARMS),
    }
    out["verdict"] = v
    print("VERDICT", v, flush=True)
    json.dump(out, open(HERE / "stage5_results.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
