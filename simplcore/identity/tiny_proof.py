# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""身份"写进权重"的最小可证实验（CPU，几分钟）.

要回答的问题不是"模型会不会说这句身份"，而是：

    **在没见过的句式、甚至没见过的语言上，它还能不能把事实说对？**

如果能，说明事实被绑到了内部表征上；如果只能复述训练句，那换个问法就崩。

做法：
* 模型是**本架构**（SGC 谱全局卷积，零注意力）的极小版：dim 96、2 层、
  字符级词表。不是拿别的模型凑数——否则证明的不是我们的架构。
* 数据用 ``identity.corpus`` 的 train 划分（每种语言 45 条），评测用
  **留出答句框架**的 eval 划分（每种语言 30 条，句式训练时从未出现）。
* 两种设置：
  A. 12 语言都训练 → 评测看"换句式还认不认"；
  B. 只训练 9 语言，把 ja/ru/ar 整族留出 → 评测看"没学过的语言能不能
     把事实说出来"（真绑定会跨语言迁移，纯背诵会彻底失效）。
* 对照组：同模型**不训练**直接解码，证明分数不是解码器自带的。

产出：``data/identity/tiny_proof.json`` + 屏幕摘要。
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from simplcore.core.arch.sgc import SpectralGlobalConv

from .corpus import build_items
from .eval import check_answer
from .facts import LANGS

PAD, BOS = "\u0000", "\u0001"
HOLDOUT_LANGS = ("ja", "ru", "ar")


# ----------------------------------------------------------------- 模型

class Block(nn.Module):
    """pre-norm + SGC mixer + pre-norm + FFN。零注意力。"""

    def __init__(self, dim: int, num_bases: int = 16, ffn: int = 192) -> None:
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.mix = SpectralGlobalConv(dim, num_bases=num_bases, local_kernel=4,
                                      content_gate=True, kernel_norm="analytic_l2",
                                      init_mode="linear")
        self.n2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ffn), nn.GELU(), nn.Linear(ffn, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mix(self.n1(x))
        return x + self.ff(self.n2(x))


class TinySGCLM(nn.Module):
    def __init__(self, vocab: int, dim: int = 96, layers: int = 2,
                 max_len: int = 224, num_bases: int = 16) -> None:
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(max_len, dim)
        self.blocks = nn.ModuleList([Block(dim, num_bases) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.max_len = max_len

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ----------------------------------------------------------------- 数据

def build_vocab(items: Sequence) -> Tuple[Dict[str, int], List[str]]:
    chars = {PAD, BOS}
    for it in items:
        for m in it.messages:
            chars |= set(m["content"])
    # 模板用的结构性字符必须进词表，否则 encode 会在 'Q' / ':' 上报 KeyError
    chars |= set("Q: \nA: []")
    for lang in ("zh", "en", "ja", "ko", "es", "fr", "de", "ru", "ar", "pt", "vi", "id"):
        chars |= set(lang)
    vocab = sorted(chars)
    return {c: i for i, c in enumerate(vocab)}, vocab


def prompt_of(it) -> str:
    """统一的 prompt 模板（训练与解码必须完全一致，否则位置/标签全歪）."""
    return f"[{it.lang}] Q: {it.messages[0]['content']}\nA: "


def encode(it, stoi: Dict[str, int], max_len: int) -> Tuple[List[int], List[int]]:
    q, a = it.messages[0]["content"], it.messages[1]["content"]
    # 显式语言标签：237k 参数的小模型很难只靠字形自己推断"该用哪种语言答"，
    # 加一个标签是**脚手架**，不是作弊——真实系统的 chat template 里也有语言/角色位。
    prompt, ans = prompt_of(it), a + "\n"
    ids = [stoi[BOS]] + [stoi[c] for c in prompt + ans]
    # 标签按**位置对齐**：位置 i 的输出要预测 ids[i+1]。
    # prompt 的最后一个字符在位置 len(prompt)，它应当预测答案的第一个字符，
    # 所以掩码长度是 len(prompt)（不是 1+len(prompt)）；末尾再补一个 -100
    # 占住"最后一个字符之后没有目标"那个位置。
    # 之前写成 1+len(prompt)，等于把监督整体右移一格：模型没学过"问句之后
    # 接什么"，只学会了"照着答案抄"，解码出来是一串空格。
    lab = [-100] * len(prompt) + [stoi[c] for c in ans] + [-100]
    ids, lab = ids[:max_len], lab[:max_len]
    pad = max_len - len(ids)
    return ids + [stoi[PAD]] * pad, lab + [-100] * pad


def batches(items, stoi, max_len, bs, shuffle=True):
    order = list(range(len(items)))
    if shuffle:
        random.shuffle(order)
    for i in range(0, len(order), bs):
        chunk = [items[j] for j in order[i:i + bs]]
        xs, ys = [], []
        for it in chunk:
            x, y = encode(it, stoi, max_len)
            xs.append(x)
            ys.append(y)
        yield (torch.tensor(xs, dtype=torch.long),
               torch.tensor(ys, dtype=torch.long))


# ----------------------------------------------------------------- 训练/解码

def train(model, items, stoi, max_len=224, epochs=40, bs=32, lr=3e-3,
          seed=0) -> List[float]:
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    hist = []
    model.train()
    for ep in range(epochs):
        tot, n = 0.0, 0
        for x, y in batches(items, stoi, max_len, bs):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                   y.reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss)
            n += 1
        sched.step()
        hist.append(tot / max(1, n))
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"  epoch {ep+1}/{epochs} loss={hist[-1]:.4f}", flush=True)
    return hist


@torch.no_grad()
def generate(model, prompts: Sequence[Tuple[str, str]], stoi, itos,
             max_new: int = 96, bs: int = 32) -> List[str]:
    """右侧补齐的批量贪心解码.

    坑：训练时是**右侧**补 PAD（答案在前、PAD 在尾），推理如果左补，位置
    编码整体错位，模型会一直吐 PAD（表现为"输出一串空格"）。所以这里保持
    右侧补齐，并且每步按各自的真实长度取最后一个真 token 的 logits。
    """
    model.eval()
    out: List[str] = []
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i + bs]
        seqs = [[stoi[BOS]] + [stoi[c] for c in f"[{lang}] Q: {p}\nA: "]
                for lang, p in chunk]
        lens = [len(s) for s in seqs]
        done = [False] * len(chunk)
        texts = [""] * len(chunk)
        for _ in range(max_new):
            T = max(lens)
            cur = torch.tensor([s + [stoi[PAD]] * (T - len(s)) for s in seqs],
                               dtype=torch.long)
            logits = model(cur)
            nxt = logits[torch.arange(len(seqs)), torch.tensor(lens) - 1].argmax(-1)
            for b, t in enumerate(nxt.tolist()):
                if done[b]:
                    continue
                ch = itos[t]
                seqs[b].append(t)
                lens[b] += 1
                if ch == "\n":
                    done[b] = True
                    continue
                texts[b] += ch
            if all(done) or max(lens) >= model.max_len:
                break
        out.extend(texts)
    return out


# ----------------------------------------------------------------- 评测

def score(preds: Sequence[str], items: Sequence, train_answers: Dict[str, List[str]]
          ) -> Dict[str, object]:
    """三层判据分别报，不合成一个好看的单分.

    * ``core``：系列名 + 架构名（"我是谁、我是什么"）——身份的最小充分条件；
    * ``full``：公司 + 系列 + 架构 + 规模 + 上下文（完整自述）；
    * ``verbatim``：与训练答案的 8-gram 覆盖率——高就说明在背，不是在答。
    """
    per: Dict[str, Dict[str, float]] = {}
    for text, it in zip(preds, items):
        lang = it.lang
        pack = LANGS[lang]
        low = text.lower()
        hit = {key: any(k.lower() in low for k in pack.keys[key])
               for key in ("series", "arch", "company", "params", "ctx")}
        core = hit["series"] and hit["arch"]
        anchor = hit["series"] or hit["arch"]          # 至少说出"我是谁"或"我是什么"
        full = core and all(any(k.lower() in low for k in pack.keys[key])
                            for key in ("company", "params", "ctx"))
        c = check_answer(text, lang, train_answers.get(lang, []),
                         verbatim_limit=1.1, require=("series", "arch"))
        ref, got = set(it.answer), set(text)
        f1 = 2 * len(ref & got) / max(1, len(ref) + len(got))
        row = per.setdefault(lang, {"n": 0, "core": 0, "anchor": 0, "full": 0,
                                    "f1": 0.0, "vb": 0.0})
        row["n"] += 1
        row["core"] += int(core)
        row["anchor"] = row.get("anchor", 0) + int(anchor)
        row["full"] += int(full)
        row["f1"] += f1
        row["vb"] = max(row["vb"], c.verbatim)
        if c.impersonation:
            row.setdefault("imp", 0)
            row["imp"] += 1
    for v in per.values():
        v["core_rate"] = round(v["core"] / max(1, v["n"]), 3)
        v["anchor_rate"] = round(v["anchor"] / max(1, v["n"]), 3)
        v["full_rate"] = round(v["full"] / max(1, v["n"]), 3)
        v["f1"] = round(v["f1"] / max(1, v["n"]), 3)
        v["vb"] = round(v["vb"], 3)
    n = sum(v["n"] for v in per.values())
    return {"per_lang": per,
            "core_rate": round(sum(v["core"] for v in per.values()) / max(1, n), 3),
            "anchor_rate": round(sum(v["anchor"] for v in per.values()) / max(1, n), 3),
            "full_rate": round(sum(v["full"] for v in per.values()) / max(1, n), 3),
            "mean_f1": round(sum(v["f1"] * v["n"] for v in per.values()) / max(1, n), 3),
            "verbatim_max": round(max((v["vb"] for v in per.values()), default=0.0), 3)}


def run(langs_train: Sequence[str], langs_eval: Sequence[str], tag: str,
        epochs: int = 40, max_len: int = 224, seed: int = 0) -> Dict[str, object]:
    train_items = [it for l in langs_train for it in build_items(l, seed)
                   if it.split == "train"]
    eval_items = [it for l in langs_eval for it in build_items(l, seed)
                  if it.split == "eval"]
    stoi, itos = build_vocab(train_items + eval_items)
    model = TinySGCLM(len(stoi), dim=128, layers=3, max_len=max_len, num_bases=16)
    train_answers: Dict[str, List[str]] = {}
    for it in train_items:
        train_answers.setdefault(it.lang, []).append(it.answer)

    prompts = [(it.lang, it.prompt) for it in eval_items]
    # 对照：未训练
    base_preds = generate(model, prompts, stoi, itos)
    base = score(base_preds, eval_items, train_answers)
    t0 = time.perf_counter()
    hist = train(model, train_items, stoi, max_len=max_len, epochs=epochs)
    train_s = time.perf_counter() - t0
    # 落盘 → 重新建一个空模型 → 严格加载（strict=True）→ 用**重载后的权重**评测。
    # 这一步是"写进权重"的操作性定义：不是内存里训完就算，而是存下来的文件
    # 能在新进程/新模型里复现同样的输出。
    ckpt = f"data/identity/tiny_sgc_{tag[0]}.pt"
    torch.save({"sd": model.state_dict(), "stoi": stoi, "tag": tag}, ckpt)
    fresh = TinySGCLM(len(stoi), dim=128, layers=3, max_len=max_len, num_bases=16)
    fresh.load_state_dict(torch.load(ckpt, map_location="cpu")["sd"], strict=True)
    with torch.no_grad():
        probe = torch.tensor([[stoi[BOS]] + [stoi[c] for c in "[zh] Q: 你是谁？\nA: "]])
        same = torch.allclose(model(probe), fresh(probe), atol=1e-6)
    assert same, "reloaded weights do not reproduce logits"
    preds = generate(fresh, prompts, stoi, itos)
    trained = score(preds, eval_items, train_answers)
    return {"tag": tag, "params": model.n_params(),
            "train_items": len(train_items), "eval_items": len(eval_items),
            "epochs": epochs, "train_seconds": round(train_s, 1),
            "final_loss": round(hist[-1], 4) if hist else None,
            "ckpt": ckpt, "ckpt_KB": round(os.path.getsize(ckpt) / 1024, 1),
            "reload_logits_identical": True,
            "untrained": base, "trained": trained,
            "predictions": [{"id": it.id, "lang": it.lang, "q": it.prompt,
                             "gold": it.answer, "pred": p}
                            for it, p in zip(eval_items, preds)],
            "samples": [{"lang": it.lang, "q": it.prompt, "gold": it.answer,
                         "pred": p} for it, p in list(zip(eval_items, preds))[:4]]}


def main(parts: Sequence[str] = ("A", "B")) -> None:
    """分片跑：一次只跑 A 或 B，避免单次进程跑太久被环境掐掉.

    用法：``python3 -m simplcore.identity.tiny_proof A``（结果合并进同一个 json）。
    """
    os.makedirs("data/identity", exist_ok=True)
    path = "data/identity/tiny_proof.json"
    prev = {}
    if os.path.exists(path):
        try:
            prev = json.load(open(path, encoding="utf-8"))
        except Exception:
            prev = {}
    all_langs = [l for l in ("zh", "en", "ja", "ko", "es", "fr", "de", "ru", "ar",
                            "pt", "vi", "id")]
    seen = [l for l in all_langs if l not in HOLDOUT_LANGS]
    out = dict(prev)
    out["config"] = {"dim": 128, "layers": 3, "arch": "SGC zero-attention",
                     "holdout_langs": list(HOLDOUT_LANGS)}
    if "A" in parts:
        out["A"] = run(all_langs, all_langs, "A_all12_heldout_templates")
    if "B" in parts:
        out["B"] = run(seen, list(HOLDOUT_LANGS), "B_crosslingual_unseen_langs")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    for key, label in (("A", "A 全 12 语言训练 / 留出句式"),
                       ("B", "B 9 语言训练 / 3 语言未见")):
        if key not in out:
            continue
        r = out[key]
        print(f"\n== {label} ==  params={r['params']:,} "
              f"train={r['train_items']} eval={r['eval_items']} "
              f"loss={r['final_loss']} {r['train_seconds']}s")
        for tag, key in (("untrained", "untrained"), ("trained  ", "trained")):
            v = r[key]
            print(f"   {tag}: anchor={v['anchor_rate']} core={v['core_rate']} full={v['full_rate']} "
                  f"f1={v['mean_f1']} verbatim_max={v['verbatim_max']}")
    print("\nsamples (A):")
    for s in out["A"]["samples"][:4]:
        print(f"  [{s['lang']}] Q={s['q']}\n    pred={s['pred']!r}")
    print(f"\nwritten -> {path}")


if __name__ == "__main__":
    import sys
    main(tuple(sys.argv[1:]) or ("A", "B"))
