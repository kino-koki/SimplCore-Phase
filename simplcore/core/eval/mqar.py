# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""MQAR 联想召回：内容寻址的**判别性**评测（协议 ``X-mqar``）。

为什么不看语言模型 ppl
----------------------
ppl 是混合指标：字符级语料上 loss 降一点可能只是 unigram 频次学得更好，
与"能不能按内容取回历史某个值"无关。``docs/RETRIEVAL_BOUND.md`` 已经
把缺陷定位到"读出结构"：容量够、但固定维线性读出对 L 个 key 的干扰
``SNR ≈ sqrt(S/(L−1))``。要检验**取址**，必须用"给定 key 取 value"的
任务（Zoology 的 MQAR，arXiv:2312.04927），并且把对照组做对。

对照臂的公平性（上一轮实测出的缺陷）
--------------------------------------
``equal_budget.TransformerBaseline`` **没有位置编码**——纯因果掩码 +
无位置信息的注意力分不清"最近的 key"和"很早的 key"，在 MQAR 上会
直接退化到 chance 附近（本仓库 ``BINDING_MEMORY_MIXER.md`` 里
attention 0.31 就是这个原因）。本协议的参考臂**必须带 RoPE**：
RoPE 是 decoder-only 注意力区分相对位置的标准做法（作者自己在
``docs/SRFN.md`` 也写了"RoPE 是必须的"）。

本文件因此是"对照臂允许调用注意力 API"的白名单文件（文件头标记
``purity: allow-attention-reference``），但它**不进 mixer 注册表、
不进运行时**；产品线的纯度守卫仍对所有 mixer 生效。

参数对齐口径
------------
三臂共用 ``dim / num_layers / heads / 残差结构 / SwiGLU``，参考臂的
``ffn_hidden`` 由 :func:`match_reference_ffn` 解出，使**非嵌入参数**
逐臂相差 < 1%。报告里同时打印实际参数与 token 预算，任何一条闸门
不过都会在 ``gates`` 里标 fail，不影响原始读数。

用法::

    python -m simplcore.core.eval.mqar --arms sgc,sgc-d,ref \\
        --pairs 4 --steps 300 --batch 32 --dim 64 --layers 2 --seeds 3
"""
# purity: allow-attention-reference
from __future__ import annotations

import argparse
import json
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model.config import SimplCoreConfig
from ..model.model import SimplCoreModel


# ---------------------------------------------------------------------------
# MQAR 数据
# ---------------------------------------------------------------------------
class MQARBatch:
    """一批 MQAR 序列。

    序列 = ``[(k_1,v_1), …, (k_G,v_G)]`` + ``filler`` 个干扰 token + ``query``，
    目标 = 与 query 同 key 的 value。key 取前半词表、value 取后半词表，
    两组不重叠（防止"就近复制"捷径）。
    """

    def __init__(self, tokens: torch.Tensor, targets: torch.Tensor,
                 answer_pos: int) -> None:
        self.tokens = tokens          # (B, L) 输入
        self.targets = targets        # (B,) 末位要预测的 value
        self.answer_pos = answer_pos  # = L-1（预测位）

    def __len__(self) -> int:
        return self.tokens.shape[0]


def make_mqar_batch(batch: int, pairs: int, vocab: int, filler: int = 0,
                    device=None, generator: Optional[torch.Generator] = None,
                    ) -> MQARBatch:
    if vocab % 2 or vocab < 8:
        raise ValueError("vocab must be even and >= 8 (keys/values disjoint)")
    if pairs < 1 or pairs * 2 > vocab:
        raise ValueError("need 1 <= pairs <= vocab/2")
    half = vocab // 2
    g = generator
    # 每行一对独立的 key/value 集合
    keys = torch.stack([torch.randperm(half, generator=g)[:pairs]
                        for _ in range(batch)])                     # (B,G)
    vals = torch.stack([torch.randperm(half, generator=g)[:pairs] + half
                        for _ in range(batch)])                     # (B,G)
    order = torch.stack([torch.randperm(pairs, generator=g)
                         for _ in range(batch)])                    # 打乱对序
    keys = torch.gather(keys, 1, order)
    vals = torch.gather(vals, 1, order)
    qi = torch.randint(0, pairs, (batch,), generator=g)
    query = keys[torch.arange(batch), qi]                          # (B,)
    target = vals[torch.arange(batch), qi]

    L = 2 * pairs + filler + 1
    tokens = torch.zeros(batch, L + 1, dtype=torch.long)
    for b in range(batch):
        seq = [0] * L
        for i in range(pairs):
            seq[2 * i] = int(keys[b, i])
            seq[2 * i + 1] = int(vals[b, i])
        if filler:
            pos = 2 * pairs
            seq[pos:pos + filler] = torch.randint(
                0, vocab, (filler,), generator=g).tolist()
        seq[L - 1] = int(query[b])
        tokens[b, :L] = torch.tensor(seq, dtype=torch.long)
        tokens[b, L] = int(target[b])       # 目标 token 贴在末尾（不参与输入）
    # 输入 = 前 L 个 token，标签 = 末位 value；只在末位计 loss
    inp = tokens[:, :L]
    tgt = torch.full_like(inp, -100)
    tgt[:, L - 1] = target
    if device is not None:
        inp, tgt = inp.to(device), tgt.to(device)
    return MQARBatch(inp, tgt, L - 1)


# ---------------------------------------------------------------------------
# 参考臂：带 RoPE 的 decoder-only 注意力（仅评测）
# ---------------------------------------------------------------------------
def _rope_tables(length: int, head_dim: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv = 1.0 / (10000 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    t = torch.arange(length, device=device, dtype=torch.float32)
    ang = torch.outer(t, inv)                       # (L, half)
    return ang.cos(), ang.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B,H,L,d)；相邻两维成对旋转（GPT-NeoX 口径）。"""
    d = x.shape[-1]
    x1, x2 = x[..., :d // 2], x[..., d // 2:]
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class ReferenceBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ffn: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(dim, eps=eps)
        self.ln2 = nn.LayerNorm(dim, eps=eps)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.w1 = nn.Linear(dim, ffn, bias=False)
        self.w3 = nn.Linear(dim, ffn, bias=False)
        self.w2 = nn.Linear(ffn, dim, bias=False)
        self.heads = heads

    def forward(self, x: torch.Tensor, cos: torch.Tensor,
                sin: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        hd = D // self.heads
        q = q.view(B, L, self.heads, hd).transpose(1, 2)
        k = k.view(B, L, self.heads, hd).transpose(1, 2)
        v = v.view(B, L, self.heads, hd).transpose(1, 2)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(B, L, D))
        h = self.ln2(x)
        return x + self.w2(F.silu(self.w1(h)) * self.w3(h))


class ReferenceLM(nn.Module):
    """评测专用参考臂：pre-LN + RoPE + SwiGLU + tied embedding。"""

    def __init__(self, vocab: int, dim: int, layers: int, heads: int,
                 ffn: int) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList([ReferenceBlock(dim, heads, ffn)
                                     for _ in range(layers)])
        self.ln_f = nn.LayerNorm(dim, eps=1e-5)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.tok_emb.weight
        self.apply(lambda m: nn.init.normal_(m.weight, 0, 0.02)
                   if isinstance(m, (nn.Linear, nn.Embedding)) else None)
        for name, p in self.named_parameters():
            if name.endswith(("out.weight", "w2.weight")):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * layers))
        self._cos = self._sin = None
        self._rope_len = 0

    def forward(self, idx: torch.Tensor,
                targets: Optional[torch.Tensor] = None):
        B, L = idx.shape
        if self._rope_len < L or self._cos is None \
                or self._cos.device != idx.device:
            self._cos, self._sin = _rope_tables(L, self.tok_emb.embedding_dim
                                                // self.blocks[0].heads,
                                                idx.device)
            self._rope_len = L
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x, self._cos, self._sin)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                   targets.reshape(-1), ignore_index=-100)
        return logits, loss

    def non_embedding_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters()
                   if not n.startswith("tok_emb") and not n.startswith("head"))


# ---------------------------------------------------------------------------
# 参数对齐
# ---------------------------------------------------------------------------
def scg_non_embedding_params(cfg: SimplCoreConfig) -> int:
    from ..model.config import analytic_params
    return analytic_params(cfg) - cfg.vocab_size * cfg.dim


def match_reference_ffn(sc_non_embed: int, dim: int, layers: int) -> int:
    """解出参考臂的 ffn 宽度，使每层参数与 SimplCore 相同（取 8 的倍数）。"""
    per_layer = sc_non_embed / layers
    f = (per_layer - 4 * dim * dim) / (3 * dim)
    # 向上取整到 8 的倍数：保证参考臂参数**不少于** SimplCore。向下取整会让
    # 闸门在"参考臂更小"的情况下变成 false，那等于给 SGC 送参数优势。
    return max(8, int(math.ceil(f / 8)) * 8)


# ---------------------------------------------------------------------------
# 训练 / 评测
# ---------------------------------------------------------------------------
def _build_arm(name: str, vocab: int, dim: int, layers: int, heads: int,
               ffn: int, shift: int = 0) -> nn.Module:
    if name == "ref":
        return ReferenceLM(vocab, dim, layers, heads, ffn)
    cfg = SimplCoreConfig.from_dict({
        "vocab_size": vocab, "dim": dim, "num_layers": layers,
        "num_bases": min(32, dim), "mixer": name,
        "sgc_delta_heads": heads, "sgc_delta_chunk": 32,
        "sgc_delta_shift": shift,
        "sgc_init_mode": "linear", "sgc_kernel_norm": "analytic_l2",
    })
    cfg.validate()
    return SimplCoreModel(cfg)


def train_arm(name: str, *, pairs: int, filler: int, vocab: int, dim: int,
              layers: int, heads: int, steps: int, batch: int, lr: float,
              seed: int, device, ffn: int, shift: int = 0,
              curriculum: bool = False, log_every: int = 100,
              ) -> Dict[str, float]:
    torch.manual_seed(seed)
    model = _build_arm(name, vocab, dim, layers, heads, ffn, shift).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                            weight_decay=0.01)
    warm, tail = 20, 0.25

    def _sched(s: int) -> float:
        # 线性 warmup → 恒定 → 末 25% 余弦退火。恒定段是必要的：MQAR 这类
        # 联想任务的学习是"相变式"的（先学到 ln G 的捷径下限，再突然学会绑定），
        # 全程 cosine 会在相变点之前就把步长压到学不动。
        if s < warm:
            return (s + 1) / warm
        frac = (s - warm) / max(1, steps - warm)
        if frac < 1.0 - tail:
            return 1.0
        return 0.5 * (1 + math.cos(math.pi * (frac - (1.0 - tail)) / tail))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _sched)
    # 独立的数据流：训练 seed 与初始化 seed 分开，避免数据-初始化耦合
    gen = torch.Generator().manual_seed(seed + 1000)
    t0 = time.time()
    tokens_seen = 0
    # 配对数量课程（可选，三臂**同一**调度）：G=4 直接开训时，SGC 的长程平均
    # 通路已经能从上下文里读出"这批 value 是哪几个"，ln G 是个很深的局部最优
    # （实测停在 loss≈ln4=1.386、acc≈0.27）。纯 delta 记忆没有这条捷径，
    # 400 步内就把 MQAR-4 训到 0（见 docs/MQAR.md 的分解实验）。所以先用
    # G=1→2→3→4 让绑定先学出来，再上满负载——这不是给谁放水，三臂同调度。
    cur_start = 1 if curriculum else pairs

    def _pairs_at(step: int) -> int:
        if not curriculum:
            return pairs
        frac = step / max(1, steps)
        if frac < 0.30:
            return cur_start
        if frac < 0.65:
            return min(pairs, cur_start + 1)
        return pairs

    for step in range(1, steps + 1):
        cur_pairs = _pairs_at(step)
        b = make_mqar_batch(batch, cur_pairs, vocab, filler, device, gen)
        logits, loss = model(b.tokens, b.targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        tokens_seen += b.tokens.numel()
        if log_every and step % log_every == 0:
            print(f"  [{name}] step {step:4d} G={cur_pairs} "
                  f"loss {float(loss):.3f}")
    # 评测：新数据流、更大 batch
    model.eval()
    eval_gen = torch.Generator().manual_seed(seed + 9999)
    with torch.no_grad():
        b = make_mqar_batch(512, pairs, vocab, filler, device, eval_gen)
        out = model(b.tokens, None)
        logits = out[0] if isinstance(out, tuple) else out
        pred = logits[:, b.answer_pos].argmax(-1)
        acc = (pred == b.targets[:, b.answer_pos]).float().mean().item()
    n_params = sum(p.numel() for p in model.parameters())
    if name == "ref":
        non_embed = model.non_embedding_params()
    else:
        non_embed = model.num_params(non_embedding=True)
    return {"arm": name, "acc": acc, "params": n_params,
            "non_embed": int(non_embed), "tokens": tokens_seen,
            "wall_s": time.time() - t0}


def run(arms: Sequence[str], *, pairs: int, filler: int, vocab: int,
        dim: int, layers: int, heads: int, steps: int, batch: int,
        lr: float, seeds: int, device: str = "cpu", shift: int = 0,
        curriculum: bool = False, out: Optional[str] = None) -> Dict:
    dev = torch.device(device)
    # 参考臂的 ffn 按**参与对照的每个臂**里最大的非嵌入参数解出（取上界，
    # 保证参考臂不吃参数亏）。早先只按裸 ``sgc`` 探测，sgc-d 会多出
    # 3D²+DH+3 每层，闸门于是永远 false——那等于默认给 SGC 送优势。
    sc_ne, who = 0, ""
    for arm in arms:
        if arm == "ref":
            continue
        probe_cfg = SimplCoreConfig.from_dict({
            "vocab_size": vocab, "dim": dim, "num_layers": layers,
            "num_bases": min(32, dim), "mixer": arm,
            "sgc_delta_heads": heads, "sgc_delta_chunk": 32,
            "sgc_delta_shift": shift,
            "sgc_init_mode": "linear", "sgc_kernel_norm": "analytic_l2"})
        ne = scg_non_embedding_params(probe_cfg)
        if ne > sc_ne:
            sc_ne, who = ne, arm
    ffn = match_reference_ffn(sc_ne, dim, layers)
    print(f"protocol X-mqar | pairs={pairs} filler={filler} vocab={vocab} "
          f"dim={dim} layers={layers} steps={steps} batch={batch} seeds={seeds}")
    print(f"非嵌入参数对齐：{who}={sc_ne:,} → ref ffn={ffn}")

    results: Dict[str, List[Dict[str, float]]] = {}
    for arm in arms:
        runs = []
        for s in range(seeds):
            r = train_arm(arm, pairs=pairs, filler=filler, vocab=vocab,
                          dim=dim, layers=layers, heads=heads, steps=steps,
                          batch=batch, lr=lr, seed=s, device=dev, ffn=ffn,
                          shift=shift, curriculum=curriculum)
            runs.append(r)
            print(f"  {arm} seed{s}: acc={r['acc']:.3f} "
                  f"params={r['params']:,} non_embed={r['non_embed']:,}")
        results[arm] = runs

    # 闸门
    mean_ne = {a: sum(r["non_embed"] for r in rs) / len(rs)
               for a, rs in results.items()}
    gates = {}
    base = mean_ne.get("sgc") or min(mean_ne.values())
    gates["X-param-budget"] = all(abs(v - base) / base <= 0.05
                                  for v in mean_ne.values())
    gates["X-above-chance"] = all(
        sum(r["acc"] for r in rs) / len(rs) > 1.0 / (vocab // 2) + 0.10
        for a, rs in results.items() if a != "sgc")
    report = {
        "protocol": "X-mqar",
        "task": {"pairs": pairs, "filler": filler, "vocab": vocab,
                 "chance": 1.0 / (vocab // 2)},
        "config": {"dim": dim, "layers": layers, "heads": heads,
                   "ref_ffn": ffn, "steps": steps, "batch": batch,
                   "lr": lr, "seeds": seeds, "delta_shift": shift,
                   "pairs_curriculum": curriculum},
        "results": {a: [{"seed": i, **r} for i, r in enumerate(rs)]
                    for a, rs in results.items()},
        "gates": gates,
    }
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
        print("report:", out)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="X-mqar 内容寻址评测")
    ap.add_argument("--arms", default="sgc,sgc-d,ref")
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--filler", type=int, default=0)
    ap.add_argument("--vocab", type=int, default=32)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--delta-shift", type=int, default=1,
                    help="delta 记忆的 key 移位；必须与简化配置默认值 (1) 一致，0 会让 k/v 互相污染")
    ap.add_argument("--pairs-curriculum", action="store_true",
                    help="配对数量课程 1→2→…→--pairs（三臂同一调度）")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    run(a.arms.split(","), pairs=a.pairs, filler=a.filler, vocab=a.vocab,
        dim=a.dim, layers=a.layers, heads=a.heads, steps=a.steps,
        batch=a.batch, lr=a.lr, seeds=a.seeds, device=a.device,
        shift=a.delta_shift, curriculum=a.pairs_curriculum, out=a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
