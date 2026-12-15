#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""无 tokenize（UTF-8 字节）真正对比实验：表达能力 + 多语言公平性 + 互补方向。

「真正的对比」口径
------------------
* 同一批数据、同一 batch 顺序、同一 seed、同一 lr / 步数 / token 预算；
* 臂之间只换**序列混合算子**（产品树里的 SGC / 层级 SGC / 外部最小注意力对照）；
* 统一 embedding dim=128, 2 层, vocab=256 (id = utf-8 byte + 1, 0 保留),
  同一个 LM head、同一个优化器、同一个自写训练循环（不借仓库训练脚本的口径差）；
* 读数用 **test bits/byte**（CE/ln2），不是训练 loss；并按 6 种语言分别报，
  用极差 / 标准差度量多语言公平性。

「无 tokenize」设计
-------------------
byte256 固定词表：没有 BPE 训练、没有子词切分、没有 OOV、没有语言相关的
tokenizer 规则。任何 UTF-8 文本都直接变成字节 id 序列，所有语言每字节 1 token。

「不在注意力这层突破表达能力」的互补方向
-----------------------------------------
sgc_hier：字节 patch（每 r 个字节线性聚合下采样）→ patch 级 SGC 主干 →
上采样回字节级 + 局部卷积细化。序列混合仍在 SGC 里做，表达能力来自**层级
组合与感受野放大 r 倍**，而不是引入成对打分；每字节成本反而降到 1/r。

用法: python scripts/no_tokenize_ab.py [--steps 250] [--seed 0]
输出: runs/no_tokenize_ab.json（真字节版）
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simplcore.core.arch.sgc import SpectralGlobalConv  # noqa: E402

RUNS = Path("/data/workspace/runs")
DATA = RUNS / "true_bytes"
LANGS = ["en", "fr", "hi", "zh", "ar", "ja"]
V, D, LAY, H = 256, 128, 2, 4


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


# ---------------- 统一骨架 ----------------
class Block(nn.Module):
    """mixer + 残差 + RMSNorm；head 与 embed 所有臂共享结构。"""

    def __init__(self, mixer):
        super().__init__()
        self.n = nn.LayerNorm(D)
        self.mixer = mixer
        self.n2 = nn.LayerNorm(D)

    def forward(self, x):
        return x + self.mixer(self.n(x))


class SGCMixer(nn.Module):
    def __init__(self, bases=16, local_kernel=4, **kw):
        super().__init__()
        self.c = SpectralGlobalConv(dim=D, num_bases=bases, decay_max=256,
                                    local_kernel=local_kernel, **kw)

    def forward(self, x):
        return self.c(x)


class AttnMixer(nn.Module):
    """外部最小因果多头注意力对照（只在实验脚本里，不进产品树/注册表）。"""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D, 3 * D)
        self.o = nn.Linear(D, D)
        self.register_buffer("mask", torch.triu(torch.ones(256, 256, dtype=torch.bool), diagonal=1))

    def forward(self, x):
        B, L, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        q = q.view(B, L, H, D // H).transpose(1, 2)
        k = k.view(B, L, H, D // H).transpose(1, 2)
        v = v.view(B, L, H, D // H).transpose(1, 2)
        sc = (q @ k.transpose(-1, -2)) / math.sqrt(D // H)
        sc = sc.masked_fill(self.mask[:L, :L], float("-inf"))
        return self.o((F.softmax(sc, -1) @ v).transpose(1, 2).reshape(B, L, D))


class HierSGCMixer(nn.Module):
    """互补方向（严格因果）：字节 patch 聚合 → patch 级 SGC → **跨块后移**上采样
    + 因果局部细化。表达能力来自层级组合与 r 倍感受野，不引入成对打分。

    因果要点：第 k 个 patch 的 SGC 输出只能喂给第 k+1 个 patch 的位置
    （shift 一整块），否则块内均值会把后面的 token 泄漏给前面的位置；
    refine 用左侧 padding 的因果 depthwise 卷积，不看未来。
    """

    def __init__(self, r=4, bases=16):
        super().__init__()
        self.r = r
        self.sgc = SpectralGlobalConv(dim=D, num_bases=bases, decay_max=256,
                                      local_kernel=4)
        self.refine = nn.Conv1d(D, D, 3, padding=0, groups=D)

    def forward(self, x):
        B, L, _ = x.shape
        r = self.r
        p = (L // r) * r
        head = x[:, :p].reshape(B, p // r, r, D).mean(dim=2)   # (B,np,D)
        g = self.sgc(head)                                       # patch 级，严格因果
        g = torch.cat([torch.zeros_like(g[:, :1]), g[:, :-1]], dim=1)  # 后移一块
        y = g.repeat_interleave(r, dim=1)                        # (B,p,D)
        z = F.pad(x[:, :p].transpose(1, 2), (2, 0))
        y = y + self.refine(z).transpose(1, 2)                  # 因果局部细化
        if p < L:
            y = torch.cat([y, y[:, -1:].expand(-1, L - p, -1)], dim=1)
        return y


class LM(nn.Module):
    def __init__(self, kind, **kw):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        def mk():
            if kind == "sgc": return SGCMixer(**kw)
            if kind == "attn": return AttnMixer()
            if kind == "hier": return HierSGCMixer(**kw)
            raise ValueError(kind)
        self.blocks = nn.ModuleList([Block(mk()) for _ in range(LAY)])
        self.nf = nn.LayerNorm(D)
        self.head = nn.Linear(D, V)

    def forward(self, x):
        h = self.emb(x)
        for b in self.blocks: h = b(h)
        return self.head(self.nf(h))


# ---------------- 数据 ----------------
def load_split(which, n=256):
    a = np.fromfile(DATA / f"{which}.bin", dtype="<u4").astype(np.int64)
    a = a[: (len(a) // n) * n].reshape(-1, n)
    return torch.from_numpy(a[:min(len(a), 4000)])


def lang_windows(lang, n=256, cap=64):
    f = RUNS / f"{lang}.conllu"
    if not f.exists(): return None
    ss = []
    with open(f, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("# text = "):
                ss.append(line[9:].strip())
    if not ss: return None
    r = random.Random(7); r.shuffle(ss)
    b = b"\n".join(x.encode("utf-8") for x in ss[:4000])
    a = np.frombuffer(b[: (len(b) // n) * n], dtype=np.uint8).astype(np.int64) + 1
    a = a.reshape(-1, n)
    return torch.from_numpy(a[:cap])


@torch.no_grad()
def bits_per_byte(model, windows):
    model.eval(); tot, n = 0.0, 0
    for i in range(0, len(windows), 32):
        w = windows[i:i + 32]
        x, y = w[:, :-1], w[:, 1:]
        with torch.no_grad():
            logits = model(x)
        ce = F.cross_entropy(logits.reshape(-1, V).float(), y.reshape(-1), reduction="sum")
        tot += ce.item() / math.log(2); n += y.numel()
    return tot / max(n, 1)


def train_arm(kind, steps, seed, **kw):
    set_seed(seed)
    model = LM(kind, **kw)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.0)
    train = load_split("train"); test = load_split("test")
    lw = {l: lang_windows(l) for l in LANGS}
    idx = torch.randint(0, len(train), (steps, 16))
    t0 = time.time(); losses = []
    model.train()
    for s, bi in enumerate(idx):
        w = train[bi]
        x, y = w[:, :-1], w[:, 1:]
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, V).float(), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (s + 1) % 50 == 0: losses.append(round(loss.item(), 4))
    wall = time.time() - t0
    res = {"params": params, "wall_s": round(wall, 1), "train_loss_curve": losses,
           "test_bits_per_byte": round(bits_per_byte(model, test), 4),
           "per_lang_bits_per_byte": {l: (round(bits_per_byte(model, lw[l]), 4)
                                          if lw[l] is not None else None)
                                      for l in LANGS}}
    vals = [v for v in res["per_lang_bits_per_byte"].values() if v is not None]
    res["lang_spread"] = round(max(vals) - min(vals), 4)
    res["lang_std"] = round(float(np.std(vals)), 4)
    # 因果硬判定：扰动位置 128 之后，前 128 个位置的 logits 必须逐位不变
    model.eval()
    xx = test[0:1, :256].clone(); xx2 = xx.clone(); xx2[:, 128:] = torch.randint(1, V, (1, 128))
    with torch.no_grad():
        a, b = model(xx), model(xx2)
    res["causal_maxdiff"] = float((a[:, :128] - b[:, :128]).abs().max())
    res["causal_pass"] = res["causal_maxdiff"] < 1e-4
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    set_seed(a.seed)
    out = {"protocol": {
        "units": "utf-8 bytes, id=byte+1, vocab=256, no tokenizer / no BPE / no OOV",
        "budget": f"{a.steps} steps x 16 x 256 = {a.steps*16*256} byte-tokens, seed={a.seed}, lr=3e-4, AdamW",
        "model": "shared emb(D=128) + 2 blocks + shared LM head; only the mixer differs",
        "metric": "test bits/byte (CE/ln2) on held-out windows; per-language on 6 UD treebanks",
        "arms": {"sgc": "product-tree SpectralGlobalConv (bases=16)",
                 "sgc_b64": "product-tree SpectralGlobalConv (bases=64, capacity lever)",
                 "attn": "external minimal causal 4-head attention (comparison only, NOT in product tree)",
                 "hier_r4": "byte patches r=4 -> patch-level SGC -> upsample + depthwise refine",
                 "hier_r2": "same with r=2"}}}
    arms = [("sgc", dict(bases=16)), ("sgc_b64", dict(bases=64)),
            ("attn", {}), ("hier_r4", dict(r=4)), ("hier_r2", dict(r=2))]
    for name, kw in arms:
        kind = "sgc" if name.startswith("sgc") else ("attn" if name == "attn" else "hier")
        t = time.time()
        r = train_arm(kind, a.steps, a.seed, **kw)
        out[name] = r
        print(f"[{name}] params={r['params']} test_bpb={r['test_bits_per_byte']} "
              f"spread={r['lang_spread']} std={r['lang_std']} wall={r['wall_s']}s "
              f"total={round(time.time()-t,1)}s", flush=True)
        json.dump(out, open(RUNS / "no_tokenize_ab.json", "w"),
                  ensure_ascii=False, indent=2)
    print("saved", RUNS / "no_tokenize_ab.json")


if __name__ == "__main__":
    main()
