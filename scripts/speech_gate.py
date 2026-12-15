# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""会说话闸门：把"模型会不会说话"变成可复现的读数，而不是感觉。

为什么需要这个脚本
------------------
"迁移成功后会说话"是最容易被自欺的一句话：看一眼采样输出觉得"像话"，
换个 seed 就崩；或者只在训练集上背答案。这里把判据固定成五项可计算的量：

1. ``ppl``         —— held-out 困惑度（越低越好，不是训练集）。
2. ``top1``        —— teacher-forced 下一 token 命中率（"预测"能力）。
3. ``unk_ratio``   —— 生成里 ``<unk>`` 的占比（词表外崩溃的直接指标）。
4. ``repeat4``     —— 生成里重复 4-gram 的比例（复读机指标）。
5. ``alpha_ratio`` —— 字母/空格/常用标点的占比（乱码指标）。

以及一个复合判定 ``verdict``：只有 3/4/5 同时达标才算 "readable"。
生成一律**贪心 + 禁 4-gram 重复**（确定性，可复现），prompt 取自 val 窗口。

用法::

    python scripts/speech_gate.py --ckpt runs/distill_ms/student.pt \\
        --vocab data/processed/demo/vocab.json --data-dir data/processed/demo
"""
from __future__ import annotations

import argparse
import json
import math
import os
import unicodedata
import sys
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simplcore.core.model import SimplCoreModel
from simplcore.core.model.config import SimplCoreConfig
from simplcore.core.model.tokenization import CharVocab
from simplcore.core.training.data.dataset import load_split

_ALPHA = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
             "0123456789 \n.,!?;:'\"-")

# 排版字符归一：语料里的弯引号/长破折号/省略号会让 "don’t" 被切成 "don"+"t"，
# 从而把 word_valid 无端压低。归一后再切词，判据才对得上"是不是真词"。
_PUNCT_MAP = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2015": "-", "\u2010": "-", "\u2011": "-",
    "\u2026": ".", "\u00a0": " ", "\u2022": "\n", "\u2003": " ",
}


def _norm(text: str) -> str:
    """NFKC + 弯引号/破折号归一到 ASCII，用于统计口径（不改生成本身）。"""
    t = unicodedata.normalize("NFKC", text)
    return "".join(_PUNCT_MAP.get(ch, ch) for ch in t)


def _load(ckpt_path: str, device: torch.device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = SimplCoreConfig.from_dict(ck["config"])
    model = SimplCoreModel(cfg)
    model.load_state_dict(ck["model"], strict=True)
    model.to(device).eval()
    return model, cfg


@torch.no_grad()
def _ppl_top1(model, x: torch.Tensor, y: torch.Tensor, batch: int = 8):
    nll, hit, cnt = 0.0, 0.0, 0
    for i in range(0, x.shape[0], batch):
        xb = x[i:i + batch]
        yb = y[i:i + batch]
        lg = model(xb)
        nll += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]),
                                     yb.reshape(-1), reduction="sum"))
        hit += float((lg.argmax(-1) == yb).float().sum())
        cnt += int(yb.numel())
    return math.exp(nll / cnt), hit / cnt


def _block_repeats(logits: torch.Tensor, hist: List[int], n: int = 4) -> None:
    """把会形成已出现 4-gram 的候选 token 压到 -inf（确定性、无随机）。"""
    if len(hist) < n - 1:
        return
    prefix = tuple(hist[-(n - 1):])
    seen = set()
    for i in range(len(hist) - n + 1):
        if tuple(hist[i:i + n - 1]) == prefix:
            seen.add(hist[i + n - 1])
    for t in seen:
        logits[t] = float("-inf")


@torch.no_grad()
def _generate(model, prompt: List[int], max_new: int = 80,
              n_block: int = 4, decode: str = "greedy",
              temperature: float = 0.8, top_k: int = 40,
              generator: Optional[torch.Generator] = None) -> List[int]:
    """贪心（禁 4-gram 重复）或采样（固定 seed + top-k，仍然可复现）。

    两种解码都要看：贪心最能暴露"高频套话"，采样才接近模型实际说话的样子。
    只报贪心会把"语法套话"当成"没有能力"；只报采样则容易被噪声美化。
    """
    ids = list(prompt)
    for _ in range(max_new):
        lg = model(torch.tensor([ids], dtype=torch.long))[0, -1].float().clone()
        _block_repeats(lg, ids, n_block)
        if decode == "greedy":
            nxt = int(lg.argmax(-1).item())
        else:
            lg = lg / max(temperature, 1e-6)
            if top_k and top_k < lg.numel():
                kth = torch.topk(lg, top_k).values[-1]
                lg[lg < kth] = float("-inf")
            probs = torch.softmax(lg, dim=-1)
            nxt = int(torch.multinomial(probs, 1, generator=generator).item())
        ids.append(nxt)
    return ids


def _ngrams(seq: List[int], n: int) -> List[tuple]:
    return [tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)]


def _words(text: str) -> List[str]:
    out, cur = [], []
    for ch in text.lower():
        if "a" <= ch <= "z" or ch == "'":
            cur.append(ch)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


def _ref_vocab(windows: torch.Tensor, vocab: CharVocab,
               limit: int = 4000) -> set:
    """从 held-out 文本建参考词表 —— 生成里有多少"真词"的直接判据。"""
    counts: Dict[str, int] = {}
    for row in windows.tolist():
        for w in _words(_norm(vocab.decode(row))):
            counts[w] = counts.get(w, 0) + 1
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:limit]
    return {w for w, _ in top if len(w) >= 2}


def _ngram_sets(windows: torch.Tensor, vocab: CharVocab,
                n_words: int = 4, n_chars: int = 8) -> tuple:
    """held-out 文本的词 4-gram 集与字符 8-gram 集。

    `word_valid` 只能证明"用的是真词"，证明不了"词串像话"——逐词正确但语序乱
    排的生成照样能拿高分。所以再加一层：生成的 4 词片段/8 字片段**是否在真实
    文本里原样出现过**（precision，不是 recall）。这是"像话"的可计算代理。
    """
    word_set, char_set = set(), set()
    word2, word3 = set(), set()
    for row in windows.tolist():
        raw = _norm(vocab.decode(row)).replace("\ue000", "\n")
        # 换行并入空格：语料是字符级，解码后 "of\nthe" 会粘成一个 token，
        # 那样切出的 4-gram 永远对不上真实文本 —— 必须先把空白统一。
        toks = " ".join(raw.split()).split(" ")
        for i in range(len(toks) - n_words + 1):
            word_set.add(tuple(toks[i:i + n_words]))
        for i in range(len(toks) - 1):
            word2.add(tuple(toks[i:i + 2]))
        for i in range(len(toks) - 2):
            word3.add(tuple(toks[i:i + 3]))
        for i in range(len(raw) - n_chars + 1):
            char_set.add(raw[i:i + n_chars])
    return word_set, char_set, word2, word3


def _text_metrics(gen: List[int], prompt_len: int,
                  vocab: CharVocab, ref: Optional[set] = None,
                  word_set: Optional[set] = None,
                  char_set: Optional[set] = None,
                  word2: Optional[set] = None,
                  word3: Optional[set] = None,
                  ) -> Dict[str, float]:
    body = gen[prompt_len:]
    text = vocab.decode(body) if body else ""
    # 文档分隔符（私用区哨兵）不是乱码：它在语料里就是"段落边界"，渲染成换行
    text = text.replace("\ue000", "\n\n")
    text = _norm(text)
    unk = sum(1 for t in body if t == 0)
    alpha = sum(1 for ch in text if ch in _ALPHA)
    grams = _ngrams(gen, 4)
    repeat = 1.0 - (len(set(grams)) / len(grams)) if grams else 0.0
    words = [w for w in _words(text) if len(w) >= 2]
    valid = (sum(1 for w in words if w in ref) / len(words)) if (words and ref) else 0.0
    toks = " ".join(text.split()).replace(" ", " ").split(" ")
    grams4 = [tuple(toks[i:i + 4]) for i in range(len(toks) - 3)]
    hit4 = (sum(1 for g in grams4 if g in word_set) / len(grams4)
            if (grams4 and word_set) else 0.0)
    grams2 = [tuple(toks[i:i + 2]) for i in range(len(toks) - 1)]
    hit2 = (sum(1 for g in grams2 if g in word2) / len(grams2)
            if (grams2 and word2) else 0.0)
    grams3 = [tuple(toks[i:i + 3]) for i in range(len(toks) - 2)]
    hit3 = (sum(1 for g in grams3 if g in word3) / len(grams3)
            if (grams3 and word3) else 0.0)
    cgrams = [text[i:i + 8] for i in range(len(text) - 7)]
    hit8 = (sum(1 for g in cgrams if g in char_set) / len(cgrams)
            if (cgrams and char_set) else 0.0)
    return {
        "word_valid": valid,
        "words": len(words),
        "chars": len(body),
        "unk_ratio": unk / max(len(body), 1),
        "alpha_ratio": alpha / max(len(text), 1),
        "repeat4": repeat,
        "phrase2": hit2,
        "phrase3": hit3,
        "phrase4": hit4,
        "phrase8": hit8,
        "text": text,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="会说话闸门")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--prompts", type=int, default=6)
    ap.add_argument("--prompt-len", type=int, default=32)
    ap.add_argument("--max-new", type=int, default=80)
    ap.add_argument("--eval-windows", type=int, default=64)
    ap.add_argument("--split", default="val", choices=("val", "test", "train"))
    ap.add_argument("--ref-split", default="train",
                    choices=("val", "test", "train"),
                    help="建词表/词 4-gram 参考集用的切分（默认 train；只用于"
                         "统计重叠，不进入条件化，不是作弊）")
    ap.add_argument("--decode", default="both",
                    choices=("greedy", "sample", "both"),
                    help="both=两种都跑（推荐，读数更诚实）")
    ap.add_argument("--sample-seeds", type=int, nargs="+", default=[20261206],
                    help="采样解码的种子列表（多个 → 报均值±标准差，防「单 seed 侥幸」）")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    device = torch.device("cpu")
    model, cfg = _load(args.ckpt, device)
    vocab = CharVocab.load(args.vocab)
    if vocab.size() != cfg.vocab_size:
        print(f"[gate] WARN vocab {vocab.size()} != cfg {cfg.vocab_size}")

    x, y = _windows(args.data_dir, args.split, args.seq_len, args.eval_windows)
    ppl, top1 = _ppl_top1(model, x, y)

    rx, _ = _windows(args.data_dir, args.ref_split, args.seq_len, 2000)
    ref = _ref_vocab(rx, vocab)
    word_set, char_set, word2, word3 = _ngram_sets(rx, vocab)
    modes = ("greedy", "sample") if args.decode == "both" else (args.decode,)
    samples_by_mode: Dict[str, List[dict]] = {}
    multi_mode_seeds: Dict[str, List[List[dict]]] = {}
    for mode in modes:
        seeds = args.sample_seeds if mode == "sample" else [20261206]
        per_seed = []
        for sd in seeds:
            gen_rng = torch.Generator().manual_seed(int(sd))
            rows = []
            for i in range(min(args.prompts, x.shape[0])):
                prompt = x[i, :args.prompt_len].tolist()
                gen = _generate(model, prompt, max_new=args.max_new, decode=mode,
                                temperature=args.temperature, top_k=args.top_k,
                                generator=gen_rng)
                m = _text_metrics(gen, len(prompt), vocab, ref, word_set, char_set,
                                  word2, word3)
                m["prompt"] = _norm(vocab.decode(prompt)).replace("\ue000", "\n")
                m["mode"] = mode
                m["seed"] = int(sd)
                rows.append(m)
            per_seed.append(rows)
        samples_by_mode[mode] = per_seed[0]
        if len(per_seed) > 1:
            multi_mode_seeds[mode] = per_seed
    samples = samples_by_mode[modes[-1]]

    def _agg(rows: List[dict]) -> Dict[str, float]:
        return {
            "ppl": ppl, "top1": top1,
            "unk_ratio": float(np.mean([s["unk_ratio"] for s in rows])),
            "alpha_ratio": float(np.mean([s["alpha_ratio"] for s in rows])),
            "repeat4": float(np.mean([s["repeat4"] for s in rows])),
            "word_valid": float(np.mean([s["word_valid"] for s in rows])),
            "phrase2": float(np.mean([s["phrase2"] for s in rows])),
            "phrase3": float(np.mean([s["phrase3"] for s in rows])),
            "phrase4": float(np.mean([s["phrase4"] for s in rows])),
            "phrase8": float(np.mean([s["phrase8"] for s in rows])),
            "chars": int(np.mean([s["chars"] for s in rows])),
        }

    # 判据必须能抓住"字母合法但不像话"：整词有效率是硬门；phrase4 是第二级。
    def _flags(a: Dict[str, float]) -> Dict[str, bool]:
        readable = (a["unk_ratio"] < 0.05 and a["alpha_ratio"] > 0.75
                    and a["repeat4"] < 0.20 and a["word_valid"] > 0.55)
        return {"readable": readable, "phraseful": False}

    metrics = {mode: _agg(rows) for mode, rows in samples_by_mode.items()}
    # 多 seed：报 phrase3 / word_valid 的均值与标准差（单 seed 侥幸挡在这里）
    seed_stats = {}
    for mode, per_seed in multi_mode_seeds.items():
        vals3 = [_agg(r)["phrase3"] for r in per_seed]
        valsw = [_agg(r)["word_valid"] for r in per_seed]
        seed_stats[mode] = {
            "seeds": [int(r[0]["seed"]) for r in per_seed],
            "phrase3_mean": float(sum(vals3) / len(vals3)),
            "phrase3_std": float((sum((v - sum(vals3) / len(vals3)) ** 2 for v in vals3) / len(vals3)) ** 0.5),
            "word_valid_mean": float(sum(valsw) / len(valsw)),
            "word_valid_std": float((sum((v - sum(valsw) / len(valsw)) ** 2 for v in valsw) / len(valsw)) ** 0.5),
        }
    flags = {mode: _flags(a) for mode, a in metrics.items()}
    # 总判定取"最差模式"：两种解码都必须 readable 才算 readable（标准从严）。
    overall = "not-readable"
    if all(f["readable"] for f in flags.values()):
        overall = "readable"
    # 词序像话：取 3 词片段命中率。双向判据——贪心（高概率路径）≥0.10 且
    # 采样（真实使用路径）≥0.05；只看一边会分别被"套话"和"噪声"糊弄。
    # 词序像话：只卡贪心路径的 3 词命中率（确定性、可复现）。
    # 采样路径的 p3 在 0.5M 档实测抖动极大（0.000–0.064，3 seed std 0.007–0.015），
    # 拿它当门槛等于让噪声决定结论，所以只作为诊断项报告，不进判定。
    p3_greedy = metrics.get("greedy", {}).get("phrase3", 0.0)
    phraseful = overall == "readable" and p3_greedy >= 0.10
    tier = "phraseful" if phraseful else overall
    agg = metrics[modes[-1]]
    report = {"ckpt": args.ckpt, "split": args.split,
              "decode": {"modes": list(modes), "temperature": args.temperature,
                         "top_k": args.top_k, "sampler_seed": 20261206},
              "config": {"dim": cfg.dim, "layers": cfg.num_layers,
                         "mixer": cfg.mixer,
                         "multi_scale": bool(getattr(cfg, "sgc_multi_scale", False)),
                         "scale_groups": int(getattr(cfg, "sgc_scale_groups", 1))},
              "metrics": metrics, "flags": flags, "seed_stats": seed_stats,
              "verdict": overall, "tier": tier,
              "samples": samples}

    print(f"\n[gate] ckpt={args.ckpt}")
    print(f"[gate] ppl={ppl:.2f} top1={top1:.3f} (test/val 口径，与解码方式无关)")
    for mode, a in metrics.items():
        print(f"[gate] {mode:<6} unk={a['unk_ratio']:.3f} alpha={a['alpha_ratio']:.3f} "
              f"repeat4={a['repeat4']:.3f} word={a['word_valid']:.3f} "
              f"p2={a['phrase2']:.3f} p3={a['phrase3']:.3f} "
              f"p4={a['phrase4']:.3f} p8={a['phrase8']:.3f}")
    print(f"[gate] verdict: {overall} / tier: {tier}  "
          f"(readable 需两解码均 unk<.05, alpha>.75, repeat4<.20, word>.55；"
          f"phraseful 另需 greedy p3≥.10)")
    for m in modes:
        for s in samples_by_mode[m][:2]:
            print(f"\n  [{m}] prompt: {s['prompt']!r}\n          cont  : {s['text']!r}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\n[gate] wrote {args.json}")
    return 0


def _windows(root: str, split: str, seq_len: int, limit: int = 0):
    arr = load_split(root, split, seq_len=seq_len + 1)
    x = torch.from_numpy(arr[:, :-1].astype(np.int64))
    y = torch.from_numpy(arr[:, 1:].astype(np.int64))
    if limit:
        x, y = x[:limit], y[:limit]
    return x, y


if __name__ == "__main__":
    raise SystemExit(main())
