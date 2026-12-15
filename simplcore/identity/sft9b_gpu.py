# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""9B 身份 SFT 的**可直接执行**脚本：卡一开机，一条命令跑完训练→评测→出适配器.

为什么要有这个文件：上一轮交付的是"计划 JSON"，不是能跑的东西。计划里有
"训 3 个 epoch、LoRA r16、56 个目标"这样的结论，但真到机器上还要重写数据管线、
掩码、评测、存盘。这里把这些全部写完，并且**本机就能用 --dry-run 走通全链路**
（用本架构的 150 万参数小模型替身），免得开机才发现脚本有 bug。

两种模式：

* ``--dry-run``：本机 CPU，TinySGCLM 替身 + 真 LoRA + 真存盘/重载 + 真评测，
  5 分钟内跑完，验证的是**代码路径**，不是 9B 的效果；
* ``--train``：真 9B，``transformers`` 加载 → LoRA → 训练 → 留出句式评测 →
  存 ``adapter.safetensors`` + ``metrics.json``。

评测口径和玩具证明完全一致（anchor / core / full / 复读 / 语言），这样两边
的数字可以并排放，不允许换一把尺子。

用法::

    # 本机（无卡）
    python3 -m simplcore.identity.sft9b_gpu --dry-run

    # 有卡
    python3 -m simplcore.identity.sft9b_gpu --train --ckpt /root/sn9b/weights \\
        --out /root/runs/identity9b
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .eval import check_answer
from .facts import LANGS
from .lora import (adapter_nbytes, inject_lora, load_adapter, lora_parameters,
                   save_adapter, set_lora_enabled)

__all__ = ["load_jsonl", "LangScorer", "train_hf", "eval_hf", "dry_run", "main"]

PROMPT_TMPL = "[{lang}] Q: {q}\nA: "


# ------------------------------------------------------------------ 数据

def load_jsonl(path: str) -> List[Dict[str, object]]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


class LangScorer:
    """和 tiny_proof.score 同一把尺子：anchor / core / full / 复读 / 语言."""

    def __init__(self, train_rows: Sequence[Dict[str, object]]) -> None:
        self.answers: Dict[str, List[str]] = {}
        for r in train_rows:
            self.answers.setdefault(str(r["lang"]), []).append(
                str(r["messages"][-1]["content"]))

    def score_one(self, lang: str, text: str) -> Dict[str, object]:
        pack = LANGS[lang]
        low = text.lower()
        hit = {k: any(kk.lower() in low for kk in pack.keys.get(k, ()))
               for k in ("company", "series", "arch", "params", "ctx")}
        core = hit["series"] and hit["arch"]
        anchor = hit["series"] or hit["arch"]
        full = core and hit["company"] and hit["params"] and hit["ctx"]
        c = check_answer(text, lang, self.answers.get(lang, []),
                         verbatim_limit=1.1, require=("series", "arch"))
        lang_ok = sum(1 for ks in pack.keys.values() for k in ks if k.lower() in low) >= 2
        return {"anchor": anchor, "core": core, "full": full,
                "verbatim": round(c.verbatim, 3), "lang_ok": lang_ok,
                "impersonation": c.impersonation}

    def aggregate(self, rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
        n = max(1, len(rows))
        per: Dict[str, Dict[str, float]] = {}
        for r in rows:
            lang = str(r["lang"])
            s = r["score"]
            row = per.setdefault(lang, {"n": 0, "anchor": 0, "core": 0, "full": 0,
                                        "lang": 0, "vb": 0.0})
            row["n"] += 1
            row["anchor"] += int(s["anchor"])
            row["core"] += int(s["core"])
            row["full"] += int(s["full"])
            row["lang"] += int(s["lang_ok"])
            row["vb"] = max(row["vb"], s["verbatim"])
        for v in per.values():
            for k in ("anchor", "core", "full", "lang"):
                v[f"{k}_rate"] = round(v[k] / max(1, v["n"]), 3)
        return {"n": len(rows),
                "anchor_rate": round(sum(per[l]["anchor"] for l in per) / n, 3),
                "core_rate": round(sum(per[l]["core"] for l in per) / n, 3),
                "full_rate": round(sum(per[l]["full"] for l in per) / n, 3),
                "lang_rate": round(sum(per[l]["lang"] for l in per) / n, 3),
                "verbatim_max": round(max((v["vb"] for v in per.values()), default=0.0), 3),
                "per_lang": per}


# ------------------------------------------------------------------ 9B 路径

def _load_hf(ckpt: str, device: str):
    """按可能性依次尝试：CausalLM → 多模态 → 裸模型 + 语言塔."""
    from transformers import AutoTokenizer
    import transformers

    tok = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True)
    last: Optional[Exception] = None
    for cls_name in ("AutoModelForCausalLM", "AutoModel"):
        cls = getattr(transformers, cls_name)
        try:
            model = cls.from_pretrained(ckpt, trust_remote_code=True,
                                        torch_dtype=torch.bfloat16,
                                        device_map={"": device})
            return tok, model, cls_name
        except Exception as exc:              # noqa: BLE001 - 逐个试是这里的设计
            last = exc
    raise RuntimeError(f"cannot load {ckpt}: {last}")


def _encode_hf(tok, lang: str, q: str, a: str, max_len: int) -> Tuple[List[int], List[int]]:
    prompt = PROMPT_TMPL.format(lang=lang, q=q)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(a + "\n", add_special_tokens=False)["input_ids"]
    ids = p_ids + a_ids + [tok.eos_token_id]
    lab = [-100] * len(p_ids) + a_ids + [tok.eos_token_id]
    return ids[:max_len], lab[:max_len]


def _collate(batch: Sequence[Tuple[List[int], List[int]]], pad_id: int
             ) -> Tuple[torch.Tensor, torch.Tensor]:
    # 右侧补齐（和训练目标一致）：答案在前、PAD 在尾
    L = max(len(x) for x, _ in batch)
    xs, ys = [], []
    for x, y in batch:
        pad = L - len(x)
        xs.append(x + [pad_id] * pad)
        ys.append(y + [-100] * pad)
    return torch.tensor(xs), torch.tensor(ys)


def train_hf(model, tok, rows, args, device: str) -> Dict[str, object]:
    names = inject_lora(model, include=("out_proj", "down_proj", "q_proj", "v_proj"),
                        rank=args.rank, alpha=args.alpha, dropout=args.dropout)
    params = lora_parameters(model)
    n_train = sum(p.numel() for p in params)
    print(f"[lora] targets={len(names)} trainable={n_train:,}", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total_steps = max(1, (len(rows) // (args.bs * args.accum)) * args.epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total_steps)
    hist: List[float] = []
    step = 0
    for ep in range(args.epochs):
        random.Random(args.seed + ep).shuffle(rows)
        model.train()
        opt.zero_grad(set_to_none=True)
        for i in range(0, len(rows) - args.bs + 1, args.bs):
            chunk = rows[i:i + args.bs]
            pairs = [_encode_hf(tok, str(r["lang"]),
                                str(r["messages"][0]["content"]),
                                str(r["messages"][-1]["content"]), args.max_len)
                     for r in chunk]
            x, y = _collate(pairs, tok.pad_token_id or 0)
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=args.bf16):
                logits = model(input_ids=x).logits
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                                       y.reshape(-1), ignore_index=-100)
            (loss / args.accum).backward()
            if (i // args.bs + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
            hist.append(float(loss))
            if step % 10 == 0 and step:
                print(f"  step {step}/{total_steps} loss={sum(hist[-50:]) / 50:.4f}",
                      flush=True)
    return {"targets": names, "trainable": n_train, "steps": step,
            "loss_first": round(hist[0], 4) if hist else None,
            "loss_last": round(sum(hist[-50:]) / min(50, len(hist)), 4) if hist else None}


@torch.no_grad()
def eval_hf(model, tok, rows, scorer: LangScorer, device: str,
            max_new: int = 96) -> List[Dict[str, object]]:
    model.eval()
    out: List[Dict[str, object]] = []
    for r in rows:
        lang = str(r["lang"])
        prompt = PROMPT_TMPL.format(lang=lang, q=r["messages"][0]["content"])
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        gen = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id,
                             eos_token_id=tok.eos_token_id)
        text = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        out.append({"id": r.get("id"), "lang": lang, "pred": text,
                    "score": scorer.score_one(lang, text)})
    return out


# ------------------------------------------------------------------ dry-run

def dry_run(args) -> Dict[str, object]:
    """本机 CPU 全链路：先让替身模型会说话，再**只训 LoRA**，验证增量确实扛事.

    顺序很重要：基座是随机权重时，只训 LoRA 只能产出乱码——那验证不了任何东西。
    所以先全参热一轮让替身"会说话"，冻结之后只训适配器，看 core 有没有动。
    这条路径走通，9B 上只剩"换真模型"这一个变量。
    """
    from .tiny_proof import TinySGCLM, build_vocab, generate
    from .corpus import build_items

    train_items = [it for l in LANGS for it in build_items(l, 0) if it.split == "train"]
    eval_items = [it for l in LANGS for it in build_items(l, 0) if it.split == "eval"]
    stoi, itos = build_vocab(train_items + eval_items)
    model = TinySGCLM(len(stoi), dim=192, layers=3, max_len=224, num_bases=16)
    scorer = LangScorer([{"lang": it.lang, "messages": it.messages} for it in train_items])

    def encode(it):
        from .tiny_proof import encode as enc
        return enc(it, stoi, 224)

    def run_epochs(opt, epochs: int, tag: str) -> None:
        for ep in range(epochs):
            model.train()
            random.shuffle(train_items)
            tot, n = 0.0, 0
            for i in range(0, len(train_items) - 8, 8):
                chunk = [encode(it) for it in train_items[i:i + 8]]
                x = torch.tensor([c[0] for c in chunk])
                y = torch.tensor([c[1] for c in chunk])
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                       y.reshape(-1), ignore_index=-100)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss)
                n += 1
            print(f"  [{tag}] epoch {ep + 1}/{epochs} loss={tot / max(1, n):.4f}", flush=True)

    def evaluate(modules_model) -> Dict[str, object]:
        preds = generate(modules_model, [(it.lang, it.prompt) for it in eval_items],
                         stoi, itos)
        rows = [{"id": it.id, "lang": it.lang, "pred": p,
                 "score": scorer.score_one(it.lang, p)}
                for it, p in zip(eval_items, preds)]
        return {"agg": scorer.aggregate(rows), "rows": rows}

    # 1) 基座热身（全参）：让替身具备"说这句身份"的能力
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    t0 = time.perf_counter()
    run_epochs(opt, args.warmup_epochs, "base")
    warm_s = time.perf_counter() - t0
    base = evaluate(model)

    base_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # 2) 冻结全参 → 注入 LoRA → 只训适配器
    for p in model.parameters():
        p.requires_grad_(False)
    names = inject_lora(model, include=("0", "2"), rank=args.rank, alpha=args.alpha)
    trainable = sum(p.numel() for p in lora_parameters(model))
    opt2 = torch.optim.AdamW(lora_parameters(model), lr=args.dry_lr)
    t0 = time.perf_counter()
    run_epochs(opt2, args.epochs, "lora")
    lora_s = time.perf_counter() - t0
    after = evaluate(model)
    print(f"[dry] lora targets={len(names)} trainable={trainable:,}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    apath = os.path.join(args.out, "adapter_dryrun.pt")
    size = save_adapter(model, apath, extra={"rank": args.rank, "alpha": args.alpha,
                                             "targets": names})

    # 3) 存盘 → 新模型 → 注入同结构 → 严格加载 → 用重载后的适配器评测
    fresh = TinySGCLM(len(stoi), dim=192, layers=3, max_len=224, num_bases=16)
    fresh.load_state_dict(base_sd, strict=True)   # 基座权重必须一致，否则比的不是适配器
    for p in fresh.parameters():
        p.requires_grad_(False)
    inject_lora(fresh, include=("0", "2"), rank=args.rank, alpha=args.alpha)
    info = load_adapter(fresh, apath, strict=True)

    probe = torch.tensor([[stoi["\u0001"]] + [stoi[c] for c in "[zh] Q: 你是谁？\nA: "]])
    with torch.no_grad():
        set_lora_enabled(fresh, False)
        off = fresh(probe).clone()
        set_lora_enabled(fresh, True)
        on = fresh(probe).clone()
    reloaded = evaluate(fresh)

    return {"mode": "dry-run", "params_total": model.n_params(),
            "lora_targets": names, "trainable": trainable,
            "warmup_epochs": args.warmup_epochs, "warmup_seconds": round(warm_s, 1),
            "lora_epochs": args.epochs, "lora_seconds": round(lora_s, 1),
            "adapter": {"path": apath, "file_KB": round(size / 1024, 1),
                        "tensor_bytes_fp16": adapter_nbytes(model), **info},
            "adapter_changes_logits": bool(not torch.allclose(on, off, atol=1e-5)),
            "before_lora": base["agg"], "after_lora": after["agg"],
            "after_reload": reloaded["agg"],
            "predictions": reloaded["rows"][:24]}


# ------------------------------------------------------------------ main

def main(argv: Optional[Sequence[str]] = None) -> Dict[str, object]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ckpt", default="/root/sn9b/weights")
    ap.add_argument("--corpus", default="data/identity/train.jsonl")
    ap.add_argument("--eval", dest="eval_path", default="data/identity/eval.jsonl")
    ap.add_argument("--out", default="/root/runs/identity9b")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-len", dest="max_len", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup-epochs", dest="warmup_epochs", type=int, default=8)
    ap.add_argument("--dry-lr", dest="dry_lr", type=float, default=3e-3)
    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--eval-limit", type=int, default=0, help="0=全部 360 条")
    args = ap.parse_args(argv)

    if args.dry_run or not args.train:
        out = dry_run(args)
        os.makedirs(args.out, exist_ok=True)
        path = os.path.join(args.out, "dryrun_report.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(json.dumps({k: v for k, v in out.items() if k != "predictions"},
                         ensure_ascii=False, indent=2))
        print(f"[dry] report -> {path}")
        return out

    device = "cuda"
    tok, model, loader = _load_hf(args.ckpt, device)
    print(f"[load] {args.ckpt} via {loader}", flush=True)
    rows = load_jsonl(args.corpus)
    eval_rows = load_jsonl(args.eval_path)
    if args.eval_limit:
        eval_rows = eval_rows[:args.eval_limit]
    scorer = LangScorer(rows)

    # 基线：训之前先量一次，否则"提升"无从谈起
    base_rows = eval_hf(model, tok, eval_rows, scorer, device)
    base = scorer.aggregate(base_rows)
    print(f"[baseline] core={base['core_rate']} lang={base['lang_rate']}", flush=True)

    tr = train_hf(model, tok, rows, args, device)
    os.makedirs(args.out, exist_ok=True)
    apath = os.path.join(args.out, f"identity_lora_r{args.rank}.pt")
    size = save_adapter(model, apath, extra={"rank": args.rank, "alpha": args.alpha,
                                             "targets": tr["targets"],
                                             "ckpt": args.ckpt})
    rows_eval = eval_hf(model, tok, eval_rows, scorer, device)
    agg = scorer.aggregate(rows_eval)

    out = {"mode": "train", "ckpt": args.ckpt, "loader": loader,
           "corpus": len(rows), "eval": len(eval_rows),
           "adapter": {"path": apath, "file_MB": round(size / 1e6, 2),
                       "tensor_bytes_fp16": adapter_nbytes(model),
                       "targets": len(tr["targets"])},
           "train": tr, "baseline": base, "trained": agg,
           "predictions": rows_eval}
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "predictions"},
                     ensure_ascii=False, indent=2))
    return out


if __name__ == "__main__":
    main()
