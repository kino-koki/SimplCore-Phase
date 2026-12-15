# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""SGC 蜂的流式运行时：逐 token 走一遍，金字塔状态自己往前滚.

为什么必须单独写一个生成循环
----------------------------
HF 的 `generate` 靠 KV cache 复用前缀。谱卷积层**没有 KV**，它的状态是
`MultiScaleFIR` 的 6 级金字塔（每级 L×r + EMA + 累计均值）。所以：
* 想要 10M 上下文，就必须让状态真的滚起来 → 一次只喂 1 个 token；
* 一次喂 1 个 token 时，HF 的 KV cache 帮不上忙（也没有 KV 可缓存）。

代价（实测口径）：每 token 一次全模型前向（与普通解码同阶），
但预填也要逐 token 走（512 token 预填 = 512 次单 token 前向）。
所以本运行时适合"边看边答"的流式，不适合超长文档一次性 prefill。
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

__all__ = ["reset_stream", "stream_generate", "load_patch", "build_stream_model"]


def reset_stream(model) -> int:
    """把每层的金字塔状态清零；新会话/新序列前必须调一次."""
    n = 0
    layers = getattr(getattr(model, "model", model), "layers", [])
    for l in layers:
        mix = getattr(l, "self_attn", None) or getattr(l, "attn", None)
        if hasattr(mix, "reset_stream"):
            mix.reset_stream()
            n += 1
    return n


def load_patch(dir_: str | Path) -> dict:
    from migration.qwen4_sgc import load_payload
    return load_payload(Path(dir_) / "sgc" / "sgc_filters.pt")


def build_stream_model(weights: str, sgc_dir: str, gpu_gb: float = 58.0,
                       scales: int = 6, factor: int = 16, device: str | None = None):
    """加载 fp8 权重 + 打谱核补丁 + 开流式模式."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from migration.nb43_migrate import load_model
    from migration.qwen4_sgc import patch_model
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok, model = load_model(weights, gpu_gb, device=device)
    n = patch_model(model, load_patch(sgc_dir), arity=2, verbose=False,
                    scales=scales, factor=factor)
    layers = getattr(getattr(model, "model", model), "layers", [])
    for l in layers:                                        # 开流式：forward 走 step
        mix = getattr(l, "self_attn", None) or getattr(l, "attn", None)
        if hasattr(mix, "_stream_mode"):
            mix._stream_mode = True
    return tok, model, n


@torch.no_grad()
def stream_generate(model, tok, prompt: str, max_new: int = 48,
                    device: str | None = None, stop_on_eos: bool = True,
                    trace: bool = False) -> dict:
    """逐 token 生成。返回 {text, tokens, steps, stopped}."""
    device = device or next(model.parameters()).device
    ids = tok(prompt).input_ids
    reset_stream(model)
    out, stopped, steps = [], False, 0
    last = torch.tensor([[ids[-1]]], device=device)
    for i in range(len(ids) - 1):                            # 预填：逐 token 滚状态
        model(input_ids=torch.tensor([[ids[i]]], device=device), use_cache=False)
        steps += 1
    eos = tok.eos_token_id
    for _ in range(max_new):
        logits = model(input_ids=last, use_cache=False).logits[0, -1].float()
        nxt = int(torch.argmax(logits))
        steps += 1
        if stop_on_eos and eos is not None and nxt == eos:
            stopped = True
            break
        out.append(nxt)
        last = torch.tensor([[nxt]], device=device)
    return {"text": tok.decode(out, skip_special_tokens=True).strip(),
            "tokens": out, "steps": steps, "stopped": stopped}
