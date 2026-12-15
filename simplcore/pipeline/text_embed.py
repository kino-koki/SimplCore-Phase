# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""文本 → 向量：给"选图/看片"打分一个可比的语言侧锚点.

为什么不用 CLIP 文本塔：那要再拉一份权重，且和 Loop 的 4096 维空间对不上。
这里用 **字符 n-gram 哈希 + 固定随机投影**（feature hashing），好处是：
  * 完全确定性、零依赖、可在 CPU 上跑；
  * 维度直接对齐 Loop 的 ``llm_dim``，余弦相似度可比；
  * 每个 n-gram 的映射是固定种子，换机器也一致。
它的语义分辨力弱于训练过的文本塔——**这是结构验证用的代理**，真分要等权重训好换掉。
"""
from __future__ import annotations

import hashlib
from typing import List

import torch


class HashTextEmbedder:
    """``embed(text) -> (dim,)`` 单位向量；同文本永远同结果."""

    def __init__(self, dim: int = 4096, ngram: int = 2, seed: int = 20261203) -> None:
        self.dim = int(dim)
        self.ngram = max(1, int(ngram))
        g = torch.Generator().manual_seed(seed)
        # 固定投影：每个桶一个方向；不训练、不随进程变
        self.table = torch.randn(self.dim, self.dim, generator=g) / self.dim ** 0.5

    # ---------------------------------------------------------------- 内部
    def _grams(self, text: str) -> List[str]:
        s = "".join(text.split()).lower()
        if len(s) <= self.ngram:
            return [s or "<empty>"]
        return [s[i:i + self.ngram] for i in range(len(s) - self.ngram + 1)]

    def bag(self, text: str) -> torch.Tensor:
        v = torch.zeros(self.dim)
        for g in self._grams(text):
            h = int(hashlib.blake2b(g.encode("utf-8"), digest_size=8).hexdigest(), 16)
            v[h % self.dim] += 1.0
        return v

    def embed(self, text: str) -> torch.Tensor:
        v = self.bag(text) @ self.table
        n = v.norm()
        return v / n if float(n) > 0 else v

    def similarity(self, a: str, b: str) -> float:
        return float(torch.dot(self.embed(a), self.embed(b)))
