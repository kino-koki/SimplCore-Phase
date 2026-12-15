#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""上限 A（状态追踪 / 形式语言）预注册对照实验。

来源：《SimplCore_表达力改造实施方案》Stage 2（输入侧数据依赖相位 +
正交参数化）与 Stage 4（加性注入路径消融）的**可证伪评测臂**。
方案 §0 三条上限必须分开治：本脚本只测 A，绝不写成 B（精确召回）或
C（通用 LM 质量）结论。

不变量（方案 §0 红线），本实验逐条守住：
  * LTI 核不变：所有臂复用产品树 ``SpectralGlobalConv`` 的同一份实例参数化；
    数据依赖相位只作用在**喂给核的输入**上，不写进状态转移。
  * FFT/IIR 双形式对偶不受影响（核没动）。
  * 纯度三层守卫：attention 参考臂仅在脚本内白名单
    （``purity: allow-attention-reference``），不进注册表、不进运行时。
  * 16-op 算子契约 / configs 唯一真源 / 无 QKV-softmax-RoPE-位置表：
    产品树零改动；参考臂的 RoPE 是评测白名单，不是产品线算子。
  * 流式状态字节与 L 无关：新增相位注入不带状态（逐位置由当前输入 +
    累积角决定，累积角在整段前向里是前缀和、流式里是一个标量累加器，
    与 L 无关）。

任务（形式语言 / 状态追踪，训练长 16，评测 16/32/64/128）：
  parity : token∈{0,1}, 末位目标 = 累积和 mod 2
  mod3   : token∈{0,1,2}, 末位目标 = 累积和 mod 3
  s5     : token∈4 个相邻换位生成元, 末位目标 = 累积置换把元素 0 映到的位置

臂（同骨架、同预算、同 seed，只换序列混合算子）：
  sgc        产品树 SpectralGlobalConv（推荐迁移配方 linear + analytic_l2）
  sgc_phase  同上 + 输入侧**累积的数据依赖相位**（Stage 2 提案实现）
  sgc_nogate 同上 content_gate=False（Stage 4 加性注入消融的近似对照）
  attn       带 RoPE 的最小因果 4 头注意力（评测白名单参考臂）

用法: python experiments/expressivity_plan/upper_A.py [--steps 300] [--seed 0]
输出: experiments/expressivity_plan/upper_A_results.json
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
from simplcore.core.arch.sgc import SpectralGlobalConv                # noqa: E402

HERE = Path(__file__).resolve().parent
D, LAY, FFN, H = 64, 2, 128, 4
TRAIN_LEN, EVAL_LENS = 16, (16, 32, 64, 128)


# ---------------- 输入侧累积数据依赖相位（Stage 2 提案实现） ----------------
class InputPhase(nn.Module):
    """逐位置 2D 旋转，角 = 输入决定的增量角之**累积和**。

    不写进状态转移：核仍是时不变 FFT/IIR，旋转等价于把「累计旋转搬到
    B/C 投影上」（Mamba-3 复值状态的输入侧对应）。流式时只需累计一个
    D/2 维角向量，状态与 L 无关。
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        # 轻量：只有 D 个可学参数（初始 0 ⇒ 前向逐位等价于 sgc 臂），
        # 通道频率是固定随机向量（不学），把标量累积角铺成 D/2 个相位。
        self.w = nn.Parameter(torch.zeros(dim))
        self.register_buffer("omega", torch.arange(1, dim // 2 + 1,
                             dtype=torch.float32) * (2 * math.pi / (dim // 2)))

    def forward(self, h, theta_state=None):
        B, T, _ = h.shape
        delta = (h * self.w.to(h.dtype)).sum(-1)                 # (B,T) 数据依赖增量角
        acc = torch.cumsum(delta, dim=1)
        if theta_state is not None:
            acc = acc + theta_state[:, None]
        theta = acc[..., None] * self.omega                      # (B,T,D/2)
        c, s = torch.cos(theta), torch.sin(theta)
        x = h.reshape(B, T, self.dim // 2, 2)
        a, b = x[..., 0], x[..., 1]
        out = torch.stack([a * c - b * s, a * s + b * c], dim=-1)
        return out.reshape(B, T, self.dim), acc[:, -1]


class PhaseSGC(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.phase = InputPhase(kw["dim"])
        self.core = SpectralGlobalConv(**kw)

    def forward(self, x):
        z, _ = self.phase(x)
        return self.core(z)

    def streaming_state_bytes(self, batch=1, dtype=torch.float32):
        # 核状态 + 一个标量累积角（fp32），与 L 无关
        return self.core.streaming_state_bytes(batch, dtype) + 4


class AttnRef(nn.Module):
    """评测白名单：最小因果多头注意力 + RoPE（不进注册表）。"""

    def __init__(self, dim, heads=4):
        super().__init__()
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)
        self.heads = heads
        self.hd = dim // heads

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        q = q.view(B, T, self.heads, self.hd).transpose(1, 2)
        k = k.view(B, T, self.heads, self.hd).transpose(1, 2)
        v = v.view(B, T, self.heads, self.hd).transpose(1, 2)
        inv = 1.0 / (10000 ** (torch.arange(0, self.hd // 2, device=x.device,
                                            dtype=torch.float32) / (self.hd // 2)))
        ang = torch.outer(torch.arange(T, device=x.device, dtype=torch.float32), inv)
        co, si = ang.cos()[None, None], ang.sin()[None, None]
        def rope(z):
            a, b = z[..., :self.hd // 2], z[..., self.hd // 2:]
            return torch.cat([a * co - b * si, a * si + b * co], -1)
        q, k = rope(q), rope(k)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(a.transpose(1, 2).reshape(B, T, -1))

    def streaming_state_bytes(self, batch=1, dtype=torch.float32):
        return 0     # 参考臂不参与流式状态口径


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
    def __init__(self, arm, vocab, ncls):
        super().__init__()
        kw = dict(dim=D, num_bases=32, decay_max=256, local_kernel=4,
                  init_mode="linear", kernel_norm="analytic_l2")
        def mk():
            if arm == "sgc": return SpectralGlobalConv(content_gate=True, **kw)
            if arm == "sgc_nogate": return SpectralGlobalConv(content_gate=False, **kw)
            if arm == "sgc_phase": return PhaseSGC(content_gate=True, **kw)
            if arm == "attn": return AttnRef(D, H)
            raise ValueError(arm)
        self.emb = nn.Embedding(vocab, D)
        self.blocks = nn.ModuleList([Block(mk(), D, FFN) for _ in range(LAY)])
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


# ---------------- 形式语言任务 ----------------
S5_GENS = [(0, 1), (1, 2), (2, 3), (3, 4)]     # 相邻换位

def make(task, batch, length, gen):
    V = {"parity": 2, "mod3": 3, "s5": 4}[task]
    ncls = {"parity": 2, "mod3": 3, "s5": 5}[task]
    x = torch.randint(0, V, (batch, length), generator=gen)
    if task == "parity": y = x.sum(1) % 2
    elif task == "mod3": y = x.sum(1) % 3
    else:
        ys = []
        for row in x.tolist():
            p = list(range(5))
            for g in row:
                a, b = S5_GENS[g]; p[a], p[b] = p[b], p[a]
            ys.append(p[0])
        y = torch.tensor(ys)
    return x, y, V, ncls


def evaluate(model, task, seed, lens=EVAL_LENS, n=256):
    model.eval(); out = {}
    for L in lens:
        g = torch.Generator().manual_seed(seed + 9999 + L)
        x, y, _, _ = make(task, n, L, g)
        with torch.no_grad():
            acc = (model(x)[:, -1].argmax(-1) == y).float().mean().item()
        out[f"L{L}"] = round(acc, 4)
    return out


def run(arm, task, steps, batch, lr, seed):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 1000)
    _, _, V, ncls = make(task, 2, TRAIN_LEN, g)
    m = LM(arm, V, ncls)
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
    # 因果硬判定：扰动末位之后的输入（用更长序列），前半 logits 不变
    m.eval()
    xx = torch.randint(0, V, (2, 12), generator=torch.Generator().manual_seed(3))
    xx2 = xx.clone(); xx2[:, 6:] = torch.randint(0, V, (2, 6), generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        a, b = m(xx)[:, :6], m(xx2)[:, :6]
    cd = float((a - b).abs().max())
    return {"acc_by_len": acc, "causal_maxdiff": cd, "causal_pass": cd < 1e-5,
            "wall_s": round(time.time() - t0, 1), "loss_curve": curve, **c}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()
    out = {"protocol": {
        "document": "SimplCore_表达力改造实施方案 Stage 0/2/4 预注册评测",
        "upper_bound": "A (状态追踪 / 形式语言); 不得据此宣称 B 或 C",
        "budget": f"{a.steps} steps x batch {a.batch} x L={TRAIN_LEN}, lr={a.lr}, seed={a.seed}, "
                  f"dim={D}, {LAY} layers, ffn={FFN}; identical skeleton/seed/data streams",
        "tasks": {"parity": "累积和 mod 2", "mod3": "累积和 mod 3",
                  "s5": "4 个相邻换位生成元的累积置换，目标 = 元素 0 的像 (5 类)"},
        "eval": f"independent stream, 256 samples per length, lengths {list(EVAL_LENS)}; "
                f"length generalization is the primary A-class readout",
        "arms": {"sgc": "product-tree SpectralGlobalConv (linear + analytic_l2, content_gate=True)",
                 "sgc_phase": "same LTI core + input-side cumulative data-dependent phase (Stage 2 proposal)",
                 "sgc_nogate": "same core with content_gate=False (approximate -b ablation, Stage 4)",
                 "attn": "eval-whitelist minimal causal 4-head attention with RoPE"},
        "invariants": "LTI core / FFT-IIR dual / purity guards / 16-op contract untouched; "
                      "streaming state independent of L; product tree has zero changes"}}
    arms = ["sgc", "sgc_phase", "sgc_nogate", "attn"]
    tasks = ["parity", "mod3", "s5"]
    for arm in arms:
        out[arm] = {}
        for task in tasks:
            r = run(arm, task, a.steps, a.batch, a.lr, a.seed)
            r["params_gate_dev_vs_sgc"] = None
            out[arm][task] = r
            print(f"[{arm:10s} {task:6s}] {r['acc_by_len']} "
                  f"nonembed={r['non_embed']} state={r['state_bytes']} "
                  f"causal={r['causal_pass']} wall={r['wall_s']}s", flush=True)
            json.dump(out, open(HERE / "upper_A_results.json", "w"), ensure_ascii=False, indent=2)
    # ---- 预注册判据（只做可证伪裁决，不扩写成宣称） ----
    def mean_ood(arm, task):
        d = out[arm][task]["acc_by_len"]
        return sum(d[f"L{L}"] for L in EVAL_LENS[1:]) / 3
    def mean_all(arm, task):
        d = out[arm][task]["acc_by_len"]
        return sum(d.values()) / len(d)
    base = mean_ood("sgc", "parity")
    ph = mean_ood("sgc_phase", "parity")
    phm = mean_ood("sgc_phase", "mod3")
    bm = mean_ood("sgc", "mod3")
    devs = {}
    for arm in arms[1:]:
        for task in tasks:
            devs[f"{arm}/{task}"] = round((out[arm][task]["non_embed"] -
                out["sgc"][task]["non_embed"]) / out["sgc"][task]["non_embed"], 5)
    v = {
        "A1_sgc_parity_ood_mean": round(base, 4),
        "A1_gap_hypothesis_supported": base < 0.65,
        "A1_gap_hypothesis_falsified": base >= 0.9,
        "A2_phase_parity_ood_gain": round(ph - base, 4),
        "A2_phase_mod3_ood_gain": round(phm - bm, 4),
        "A2_phase_lever_supported": (ph - base) >= 0.10 and (phm - bm) >= 0.10,
        "A3_nogate_parity_ood_gain": round(mean_ood("sgc_nogate", "parity") - base, 4),
        "A3_nogate_mod3_ood_gain": round(mean_ood("sgc_nogate", "mod3") - bm, 4),
        "param_deviation_lt_5pct_excluding_ablation": all(
            abs(x) < 0.05 for k, x in devs.items() if not k.startswith("sgc_nogate")),
        "note_ablation": "sgc_nogate is a deliberate -gate ablation with fewer params; "
                         "not an equal-budget claim, mechanism control only",
        "param_deviations": devs,
        "all_causal": all(out[x][t]["causal_pass"] for x in arms for t in tasks),
        "attn_ref_parity_ood_mean": round(mean_ood("attn", "parity"), 4),
    }
    out["verdict"] = v
    print("VERDICT", {k: x for k, x in v.items() if k != "param_deviations"}, flush=True)
    json.dump(out, open(HERE / "upper_A_results.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
