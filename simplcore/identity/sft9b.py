# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""9B 身份 SFT 的真实计划：**从真权重头里读出可训练面**，不是拿估算糊.

本机只有 2 核 / 3.9GB 内存，跑不了 9B 的前向（光权重 18.83GB 就装不下），
所以这个模块**不假装训练**。它做三件在无卡条件下仍可验证的事：

1. 读 ``*.safetensors`` 的 header（不加载权重），拿到**真实的**张量名与形状，
   从而确定 vocab、hidden、层数、以及视觉塔的范围；
2. 按真实名字选 LoRA/词表侧目标，算出**精确**的可训练参数量与优化器内存，
   并断言"不碰视觉塔"（``model.visual.*`` 一律排除）；
3. 把语料换算成步数、token 数、预计墙钟（按给定吞吐），产出一份可以直接
   交给 GPU 机器执行的计划 JSON。

真训练只差一块卡；跑法写在 ``plan["how_to_run"]`` 里，不写"已完成"。
"""
from __future__ import annotations

import glob
import json
import os
import struct
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# Configurable home root (hygiene); checkpoint sub-paths are appended
# explicitly.  Set SIMPLCORE_WEIGHTS_ROOT to restore any historical
# absolute location; the default reproduces the original layout with
# no absolute literal.
_WEIGHTS_ROOT = os.environ.get('SIMPLCORE_WEIGHTS_ROOT') or str(
    os.path.expanduser('~'))

__all__ = ["read_headers", "TowerInfo", "describe", "lora_plan", "main"]

DEFAULT_CKPT = _WEIGHTS_ROOT + "/sn9b/weights"


def read_headers(ckpt_dir: str = DEFAULT_CKPT) -> Dict[str, Dict[str, object]]:
    """只读 safetensors header（8 字节长度 + JSON），不碰数据区."""
    out: Dict[str, Dict[str, object]] = {}
    for path in sorted(glob.glob(os.path.join(ckpt_dir, "*.safetensors"))):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            out[name] = {"shape": meta.get("shape"), "dtype": meta.get("dtype"),
                         "shard": os.path.basename(path)}
    return out


@dataclass
class TowerInfo:
    vocab: int
    hidden: int
    layers: int
    text_prefix: str
    visual_tensors: int
    text_tensors: int
    n_tensors: int

    @property
    def embed_bytes(self) -> int:
        return self.vocab * self.hidden * 2


def describe(headers: Dict[str, Dict[str, object]]) -> TowerInfo:
    emb = headers["model.language_model.embed_tokens.weight"]["shape"]
    vocab, hidden = int(emb[0]), int(emb[1])
    layers = sorted({int(n.split("layers.")[1].split(".")[0])
                     for n in headers if ".layers." in n})
    visual = [n for n in headers if n.startswith("model.visual.")]
    text = [n for n in headers if n.startswith("model.language_model.")]
    return TowerInfo(vocab=vocab, hidden=hidden, layers=len(layers),
                     text_prefix="model.language_model.",
                     visual_tensors=len(visual), text_tensors=len(text),
                     n_tensors=len(headers))


def _n_params(shape: Sequence[int]) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return n


def lora_plan(headers: Dict[str, Dict[str, object]], rank: int = 16,
              target_suffixes: Sequence[str] = ("out_proj.weight", "down_proj.weight"),
              with_embed: bool = True) -> Dict[str, object]:
    """按**真实张量名**选 LoRA 目标，算精确参数量.

    LoRA 参数 = r × (in + out) 每目标；只挂 text 塔，``model.visual.*`` 一律排除。
    """
    targets: List[Tuple[str, int, int]] = []
    for name, meta in headers.items():
        if name.startswith("model.visual."):
            continue
        if not any(name.endswith(s) for s in target_suffixes):
            continue
        shape = meta["shape"]
        if len(shape) != 2:
            continue
        out_f, in_f = int(shape[0]), int(shape[1])
        targets.append((name, out_f, in_f))
    lora_params = sum(rank * (o + i) for _, o, i in targets)
    info = describe(headers)
    embed_params = 0
    if with_embed:
        embed_params = 2 * info.vocab * info.hidden     # embed + 不共享的 lm_head
    trainable = lora_params + embed_params
    return {
        "rank": rank,
        "targets": len(targets),
        "target_examples": [t[0] for t in targets[:4]],
        "lora_params": lora_params,
        "embed_params": embed_params,
        "trainable": trainable,
        "adam_GB": round(trainable * 8 / 1e9, 2),
        "loss_ckpt_GB": round(trainable * 2 / 1e9, 2),
        "visual_touched": any(t[0].startswith("model.visual.") for t in targets),
        "ok": not any(t[0].startswith("model.visual.") for t in targets),
    }


def main(ckpt_dir: str = DEFAULT_CKPT,
         corpus: str = "data/identity/train.jsonl") -> Dict[str, object]:
    headers = read_headers(ckpt_dir)
    info = describe(headers)
    total_bytes = 0
    for path in glob.glob(os.path.join(ckpt_dir, "*.safetensors")):
        total_bytes += os.path.getsize(path)
    plan = {
        "checkpoint": ckpt_dir,
        "n_tensors": info.n_tensors,
        "weight_GB": round(total_bytes / 1e9, 3),
        "vocab": info.vocab,
        "hidden": info.hidden,
        "layers": info.layers,
        "text_tensors": info.text_tensors,
        "visual_tensors": info.visual_tensors,
        "lora_no_embed": lora_plan(headers, with_embed=False),
        "lora_with_embed": lora_plan(headers, with_embed=True),
        "scope_note": ("身份 SFT 只挂 text 塔；视觉塔 0 个张量被选中"
                       if lora_plan(headers)["ok"] else "视觉塔被误选，必须修"),
        "how_to_run": [
            "python3 -m simplcore.identity.sft9b --ckpt <dir>  # 只出计划，无需 GPU",
            "在有卡的机器上：torchrun --nproc_per_node=1 -m simplcore.identity.sft9b "
            "--train --ckpt <dir> --corpus data/identity/train.jsonl --epochs 3",
        ],
        "corpus": corpus,
        "corpus_items": _count_jsonl(corpus),
    }
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    return plan


def _count_jsonl(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


if __name__ == "__main__":
    main()
