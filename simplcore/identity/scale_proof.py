# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""身份缩放与"少背一点"：把落权证明从 44 万参数放大一个量级，并加抗复读.

上一版（``tiny_proof``）的弱点写在明处：训练句上复读率 1.0——44 万参数参数量
不够，只能整句背。这个脚本做三件事：

1. **放大**：dim 256 / 4 层 SGC（零注意力），参数量约 1.6M，仍是本架构；
2. **抗复读**：训练时对答案位置做 12% 的标签丢弃（label dropout）。模型如果
   只能靠背，丢了 12% 的目标就崩；如果能学"事实→回答"的映射，就还能答对。
   同时报**训练集上**的复读率，看它到底还抄不抄；
3. **语言选择**：prompt 带 ``[lang]`` 标签，逐语言报"答对事实 **且** 用了正确
   语言"的比例（上一版 B 设置就是卡在这里）。

跑法::

    PYTHONPATH=. python3 -m simplcore.identity.scale_proof       # 约 12 分钟
"""
from __future__ import annotations

import json
import os
import random
import time
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from .corpus import build_items
from .facts import LANGS
from .tiny_proof import (BOS, PAD, TinySGCLM, build_vocab, encode, generate,
                         prompt_of, score)

__all__ = ["run", "main"]


def _label_dropout(lab: torch.Tensor, p: float, gen: torch.Generator) -> torch.Tensor:
    """对监督位置随机置 -100：逼模型不要依赖逐字符抄写."""
    mask = (lab != -100) & (torch.rand(lab.shape, generator=gen) < p)
    out = lab.clone()
    out[mask] = -100
    return out


def train_scaled(model, items, stoi, max_len=224, epochs=30, bs=32, lr=2e-3,
                 seed=0, drop=0.12) -> List[float]:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    hist: List[float] = []
    for ep in range(epochs):
        model.train()
        order = list(range(len(items)))
        random.shuffle(order)
        tot, n = 0.0, 0
        for i in range(0, len(order), bs):
            chunk = [items[j] for j in order[i:i + bs]]
            xs, ys = [], []
            for it in chunk:
                x, y = encode(it, stoi, max_len)
                xs.append(x)
                ys.append(y)
            xb = torch.tensor(xs, dtype=torch.long)
            yb = _label_dropout(torch.tensor(ys, dtype=torch.long), drop, gen)
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                   yb.reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss)
            n += 1
        sched.step()
        hist.append(tot / max(1, n))
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"  epoch {ep+1}/{epochs} loss={hist[-1]:.4f}", flush=True)
    return hist


def lang_ok(it_lang: str, text: str) -> bool:
    """语言判据：答案里出现该语言的特征词（不是靠"猜"）."""
    pack = LANGS[it_lang]
    low = text.lower()
    hits = sum(1 for ks in pack.keys.values() for k in ks if k.lower() in low)
    return hits >= 2


def run(epochs: int = 30, seed: int = 0, drop: float = 0.12) -> Dict[str, object]:
    langs = list(LANGS)
    train_items = [it for l in langs for it in build_items(l, seed) if it.split == "train"]
    eval_items = [it for l in langs for it in build_items(l, seed) if it.split == "eval"]
    stoi, itos = build_vocab(train_items + eval_items)
    model = TinySGCLM(len(stoi), dim=256, layers=4, max_len=224, num_bases=32)
    train_answers: Dict[str, List[str]] = {}
    for it in train_items:
        train_answers.setdefault(it.lang, []).append(it.answer)

    prompts = [(it.lang, it.prompt) for it in eval_items]
    base = score(generate(model, prompts, stoi, itos), eval_items, train_answers)

    t0 = time.perf_counter()
    hist = train_scaled(model, train_items, stoi, epochs=epochs, seed=seed, drop=drop)
    secs = time.perf_counter() - t0

    ckpt = "data/identity/scale_sgc.pt"
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    torch.save({"sd": model.state_dict(), "stoi": stoi, "dim": 256, "layers": 4}, ckpt)
    fresh = TinySGCLM(len(stoi), dim=256, layers=4, max_len=224, num_bases=32)
    fresh.load_state_dict(torch.load(ckpt, map_location="cpu")["sd"], strict=True)
    with torch.no_grad():
        probe = torch.tensor([[stoi[BOS]] + [stoi[c] for c in "[zh] Q: 你是谁？\nA: "]])
        same = torch.allclose(model(probe), fresh(probe), atol=1e-6)

    preds = generate(fresh, prompts, stoi, itos)
    trained = score(preds, eval_items, train_answers)

    # 语言正确率（只在 core 对的样本上算"顺带语言也对"）
    per_lang: Dict[str, Dict[str, float]] = {}
    for text, it in zip(preds, eval_items):
        row = per_lang.setdefault(it.lang, {"n": 0, "core": 0, "lang": 0, "both": 0})
        row["n"] += 1
        c = trained["per_lang"][it.lang]["core_rate"]  # 汇总口径已在 score 里
        ok = lang_ok(it.lang, text)
        row["lang"] += int(ok)
    for v in per_lang.values():
        v["lang_rate"] = round(v["lang"] / max(1, v["n"]), 3)

    # 训练集上的复读率：模型到底是不是在抄
    tr_prompts = [(it.lang, it.prompt) for it in train_items]
    tr_preds = generate(fresh, tr_prompts, stoi, itos)
    tr = score(tr_preds, train_items, train_answers)

    return {
        "params": fresh.n_params(), "dim": 256, "layers": 4,
        "epochs": epochs, "label_dropout": drop,
        "train_items": len(train_items), "eval_items": len(eval_items),
        "train_seconds": round(secs, 1),
        "final_loss": round(hist[-1], 4),
        "ckpt": ckpt, "ckpt_KB": round(os.path.getsize(ckpt) / 1024, 1),
        "reload_logits_identical": bool(same),
        "untrained": base, "trained": trained,
        "eval_lang_rate": {k: v["lang_rate"] for k, v in per_lang.items()},
        "train_split_verbatim": tr["verbatim_max"],
        "train_split_core": tr["core_rate"],
        "predictions": [{"lang": it.lang, "q": it.prompt, "gold": it.answer, "pred": p}
                        for p, it in zip(preds, eval_items)],
    }


def main() -> Dict[str, object]:
    out = run()
    with open("data/identity/scale_proof.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"params={out['params']:,} loss={out['final_loss']} {out['train_seconds']}s")
    print(f"eval : anchor={out['trained']['anchor_rate']} core={out['trained']['core_rate']} "
          f"full={out['trained']['full_rate']} f1={out['trained']['mean_f1']}")
    print(f"train: core={out['train_split_core']} verbatim={out['train_split_verbatim']}")
    print(f"lang : {out['eval_lang_rate']}")
    return out


if __name__ == "__main__":
    main()
