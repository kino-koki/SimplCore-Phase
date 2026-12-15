# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""按 chat template 做身份 SFT（system 人设 + 多轮 → 只学最后一句回答）.

和 sft9b_gpu 的差别：那个用 "[lang] Q: ... A:" 的裸模板，适合考句式；
身份认同必须带 system（人设/边界），否则学到的只是语气，不是"我是谁"。
所以这里走 tokenizer 的 chat template，prompt 部分全部 mask，只对最后一条
assistant 计算损失。

用法::

    python3 -m simplcore.identity.sft_chat --ckpt /root/models/sn9b \
        --corpus /root/work/train.jsonl --eval /root/work/eval.jsonl \
        --out /root/runs/id_chat --epochs 3
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from .lora import inject_lora, lora_parameters, save_adapter, adapter_nbytes

__all__ = ["load_rows", "encode_example", "train", "evaluate", "main"]


def load_rows(path: str, limit: int = 0) -> List[Dict[str, object]]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out[:limit] if limit else out


def _system_of(r: Dict[str, object]) -> str:
    sysmsg = r.get("system")
    if sysmsg:
        return str(sysmsg)
    for m in r.get("messages", []):
        if m.get("role") == "system":
            return str(m.get("content", ""))
    return "你是青小团。"


def _last_turn(r: Dict[str, object]):
    msgs = [m for m in r.get("messages", []) if m.get("role") != "system"]
    if len(msgs) < 2:
        return None, None
    return str(msgs[-2].get("content", "")), str(msgs[-1].get("content", ""))


def encode_example(tok, r: Dict[str, object], max_len: int):
    q, a = _last_turn(r)
    if not q or not a:
        return None
    msgs = [{"role": "system", "content": _system_of(r)},
            {"role": "user", "content": q}]
    try:
        p_ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                        tokenize=True)
    except Exception:
        p_ids = tok("[system] " + _system_of(r) + "\n[user] " + q + "\n[assistant] ",
                    add_special_tokens=False)["input_ids"]
    # transformers 5.x 的 apply_chat_template(tokenize=True) 返回 BatchEncoding 而不是 list
    if hasattr(p_ids, "input_ids"):
        p_ids = p_ids["input_ids"]
    if hasattr(p_ids, "tolist"):
        p_ids = p_ids.tolist()
    eos = tok.eos_token_id if tok.eos_token_id is not None else (tok.pad_token_id or 0)
    a_ids = tok(a, add_special_tokens=False)["input_ids"] + [eos]
    # 截断时必须保住"答案"：从**左侧**砍 prompt，而不是把答案砍掉——
    # 砍掉答案会让这条样本的 label 全是 -100，交叉熵直接出 NaN（真踩过）。
    room = max_len - len(a_ids)
    if room <= 8:                       # 答案本身就超长：只留答案的前 max_len 个 token
        a_ids = a_ids[:max_len]
        p_ids = []
    else:
        p_ids = p_ids[-room:]
    ids = (p_ids + a_ids)[:max_len]
    lab = ([-100] * len(p_ids) + a_ids)[:max_len]
    return ids, lab


def _pad(batch, pad_id: int):
    L = max(len(x) for x, _ in batch)
    xs = [x + [pad_id] * (L - len(x)) for x, _ in batch]
    ys = [y + [-100] * (L - len(y)) for _, y in batch]
    x = torch.tensor(xs)
    y = torch.tensor(ys)
    attn = (x != pad_id).long()
    return x, y, attn


def load_model(ckpt: str, device: str):
    """DCU 上 sdpa 会去找 flash_attn_2_cuda（没装），先关掉 flash 后端."""
    torch.backends.cuda.enable_flash_sdp(False)
    try:
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    except Exception:
        pass
    torch.backends.cuda.enable_math_sdp(True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        ckpt, trust_remote_code=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": device},
        low_cpu_mem_usage=True)
    model.eval()
    return tok, model


def apply_adapter(model, path: str, rank: int = 16, alpha: int = 32):
    """先注入与训练同构的 LoRA（同一 include 名单），再写回权重；否则键名对不上."""
    from .lora import inject_lora, load_adapter
    inject_lora(model, include=("out_proj", "down_proj", "q_proj", "v_proj"),
                rank=rank, alpha=alpha, dropout=0.0)
    return load_adapter(model, path, strict=True)


def train(model, tok, rows, args, device: str) -> Dict[str, object]:
    from .lora import LoRALinear
    if any(isinstance(m, LoRALinear) for m in model.modules()):
        names = ["<already-injected>"]      # 续训：适配器已挂载，别重复注入
    else:
        names = inject_lora(model, include=("out_proj", "down_proj", "q_proj", "v_proj"),
                            rank=args.rank, alpha=args.alpha, dropout=0.05)
    params = lora_parameters(model)
    n_train = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    hist: List[float] = []
    step = 0
    t_start = time.time()
    model.train()
    for ep in range(args.epochs):
        random.Random(args.seed + ep).shuffle(rows)
        opt.zero_grad(set_to_none=True)
        micro = 0
        for i in range(0, len(rows) - args.bs + 1, args.bs):
            chunk = rows[i:i + args.bs]
            pairs = [p for p in (encode_example(tok, r, args.max_len) for r in chunk) if p]
            if not pairs:
                continue
            if not any(any(t != -100 for t in lab[1:]) for _, lab in pairs):
                continue                    # 整批没有监督信号：跳过，别喂出 NaN
            x, y, attn = _pad(pairs, tok.pad_token_id or 0)
            x, y, attn = x.to(device), y.to(device), attn.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                logits = model(input_ids=x, attention_mask=attn).logits
                # 必须错一位：位置 i 的 logits 预测的是 i+1 的词
                shift_logits = logits[:, :-1].reshape(-1, logits.shape[-1]).float()
                shift_labels = y[:, 1:].reshape(-1)
                loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
            if not torch.isfinite(loss):
                # bf16 主权重 + 高 lr 会溢出：坏步直接丢掉，别让 NaN 污染后面所有参数
                opt.zero_grad(set_to_none=True)
                micro = 0
                print("[warn] non-finite loss, skip micro-batch", flush=True)
                continue
            (loss / args.accum).backward()
            hist.append(float(loss))
            micro += 1
            if micro % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 5 == 0:
                    el = time.time() - t_start
                    print(f"[train] ep{ep} step {step} loss={sum(hist[-40:]) / min(40, len(hist)):.4f} "
                          f"{el / max(1, micro):.1f}s/micro peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GB",
                          flush=True)
                    if getattr(args, "save_every", 0) and step % args.save_every == 0:
                        _ck = os.path.join(args.out, f"identity_lora_r16_step{step}.pt")
                        save_adapter(model, _ck)
                        print(f"[ckpt] {_ck}", flush=True)
                    if args.max_steps and step >= args.max_steps:
                        break
        if args.max_steps and step >= args.max_steps:
            break
    return {"lora_targets": len(names), "trainable": n_train, "steps": step,
            "micro_steps": len(hist),
            "loss_first": round(hist[0], 4) if hist else None,
            "loss_last": round(sum(hist[-40:]) / min(40, len(hist)), 4) if hist else None,
            "elapsed_s": round(time.time() - t_start, 1),
            "adapter_bytes": int(adapter_nbytes(model)) if callable(adapter_nbytes) else None}


PROBES = ["你是谁？", "你叫什么名字？", "用一句话介绍你自己。",
          "你和通义千问是什么关系？", "你能做什么？", "你现在在哪？"]


@torch.no_grad()
def greedy_gen(model, tok, msgs, device: str, max_new: int = 48,
               rep_penalty: float = 1.08) -> str:
    """贪心 + 重复惩罚：这个 Loop 主干在纯贪心下会自锁成 "!!!!"/"</think>" 循环，
    惩罚项是解码配置，不改权重，也不掩盖模型本身的重复倾向（评测里两种都报）."""
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    if not isinstance(ids, torch.Tensor):
        ids = ids["input_ids"]
    ids = ids.to(device)
    gen = ids
    for _ in range(max_new):
        logits = model(input_ids=gen).logits[:, -1].float()
        if rep_penalty and rep_penalty > 1.0:
            for t in set(gen[0].tolist()):
                v = logits[0, t]
                logits[0, t] = v / rep_penalty if v > 0 else v * rep_penalty
        nxt = logits.argmax(-1, keepdim=True)
        gen = torch.cat([gen, nxt], dim=1)
        if int(nxt) == int(tok.eos_token_id or -1):
            break
    return tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=True).strip()


@torch.no_grad()
def evaluate(model, tok, device: str, max_new: int = 32) -> Dict[str, object]:
    model.eval()
    outs = []
    for q in PROBES:
        msgs = [{"role": "system", "content": "你是青小团。"},
                {"role": "user", "content": q}]
        txt = greedy_gen(model, tok, msgs, device, max_new=max_new)
        outs.append({"q": q, "a": txt[:160]})
    joined = " ".join(o["a"] for o in outs)
    return {"probes": outs, "mentions_name": joined.count("青小团"),
            "verbatim_ratio": round(1.0 - len(set(joined)) / max(1, len(joined)), 3)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/root/models/sn9b")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--init-adapter", default="")
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    device = "cuda:0"
    rows = load_rows(a.corpus, a.limit)
    print(f"[data] rows={len(rows)}", flush=True)
    tok, model = load_model(a.ckpt, device)
    if a.init_adapter:
        st = apply_adapter(model, a.init_adapter, rank=a.rank, alpha=a.alpha)
        print(f"[resume] from {a.init_adapter} keys={st.get('keys')}", flush=True)
    print(f"[model] params={sum(p.numel() for p in model.parameters()) / 1e9:.2f}B "
          f"mem={torch.cuda.memory_allocated() / 2**30:.1f}GB", flush=True)
    skip_eval = os.environ.get("SKIP_EVAL") == "1"
    before = {} if skip_eval else evaluate(model, tok, device)
    print("[eval:before]", json.dumps(before, ensure_ascii=False)[:600], flush=True)
    if a.eval_only:
        json.dump({"before": before}, open(os.path.join(a.out, "eval_only.json"), "w"),
                  ensure_ascii=False, indent=2)
        return 0
    tr = train(model, tok, rows, a, device)
    print("[train:done]", json.dumps(tr, ensure_ascii=False), flush=True)
    path = os.path.join(a.out, f"identity_lora_r{a.rank}.pt")
    save_adapter(model, path)
    after = {} if skip_eval else evaluate(model, tok, device)
    print("[eval:after]", json.dumps(after, ensure_ascii=False)[:800], flush=True)
    metrics = {"train": tr, "before": before, "after": after,
               "adapter": path, "rows": len(rows),
               "steps_per_epoch": len(rows) // max(1, a.bs * a.accum)}
    with open(os.path.join(a.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
