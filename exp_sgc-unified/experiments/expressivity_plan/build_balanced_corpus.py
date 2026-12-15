#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""温度采样配比语料构造（α=0：6 语种等量），保留**完全相同**的 val split。

目的：把「数据配比是多语言公平性最大杠杆」变成可证伪实验，而不是叙事。
做法：
  * 从 6 个语种源文档各取等量 N 篇（α=0 温度采样 ⇒ 语种先验均匀），
    文档级轮转交错（不是按语种分块），避免「先学完高资源再顺带学别的」；
  * 复用原语料的 char 词表与 eos_id ⇒ token 语义逐位不变，可比；
  * val / test 分片**原样复制**自原语料，并保留 index.json 里的 sha256，
    因此原语料与均衡语料的 held-out 内容逐字节相同 ⇒ 配对 diff 可直接比较；
  * 只替换 train 分片并如实更新其 n_docs/tokens/windows/bytes/sha256。

输出: /data/workspace/runs/real_multilang_bal
"""
from __future__ import annotations
import hashlib, json, shutil, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from simplcore.core.model.tokenization import CharVocab                    # noqa: E402

SRC = Path("/data/workspace/runs/real_multilang_src")
BASE = Path("/data/workspace/runs/real_multilang")
OUT = Path("/data/workspace/runs/real_multilang_bal")
LANGS = ("en", "fr", "hi", "zh", "ar", "ja")
SEQ = 256


def docs(lang):
    raw = (SRC / f"{lang}.txt").read_text(encoding="utf-8")
    return [d.strip() for d in raw.split("\n\n") if d.strip()]


def main():
    vocab = CharVocab.load(str(BASE / "vocab.json"))
    idx = json.loads((BASE / "index.json").read_text(encoding="utf-8"))
    eos = int(idx["eos_id"])
    by_lang = {l: docs(l) for l in LANGS}
    n = min(len(d) for d in by_lang.values())
    print("docs/lang", {l: len(d) for d in [by_lang[l] for l in LANGS] for l in [l]} if False
          else {l: len(by_lang[l]) for l in LANGS}, "-> equal N =", n, flush=True)
    # α=0 温度采样 + 文档级轮转交错
    stream = []
    for i in range(n):
        for l in LANGS:
            stream.append((l, by_lang[l][i]))
    print("interleaved docs", len(stream), flush=True)
    ids = []
    for _, d in stream:
        ids.extend(vocab.encode(d))
        ids.append(eos)
    a = np.asarray(ids[: (len(ids) // SEQ) * SEQ], dtype="<u4")
    w = a.reshape(-1, SEQ)
    OUT.mkdir(parents=True, exist_ok=True)
    tp = OUT / "train-00001.bin"
    tp.write_bytes(w.tobytes())
    sha = hashlib.sha256(tp.read_bytes()).hexdigest()
    for f in ("vocab.json",):
        shutil.copyfile(BASE / f, OUT / f)
    # 原样复制所有非 train 分片，保持 val/test 内容逐字节一致
    for split in ("val", "test"):
        for row in idx["splits"][split]["files"]:
            shutil.copyfile(BASE / row["path"], OUT / row["path"])
    meta = dict(idx)
    meta["splits"] = json.loads(json.dumps(idx["splits"]))
    meta["packing"] = dict(idx["packing"])
    meta["packing"]["temperature_sampling_alpha"] = 0.0
    meta["packing"]["mixture"] = "equal docs per language, round-robin interleaved"
    tr = meta["splits"]["train"]
    tr["n_docs"] = len(stream)
    tr["n_tokens"] = int(w.size)
    tr["n_tokens_encoded"] = int(w.size)
    tr["n_windows"] = int(w.shape[0])
    tr["remainder_tokens"] = 0
    tr["bytes"] = int(tp.stat().st_size)
    tr["files"] = [{"path": tp.name, "n_tokens": int(w.size),
                    "windows": int(w.shape[0]), "bytes": int(tp.stat().st_size),
                    "sha256": sha}]
    meta["documents"] = dict(idx["documents"])
    meta["documents"]["mixture_note"] = (
        "train replaced by alpha=0 temperature-sampled equal-per-language "
        "round-robin documents; val/test untouched (same sha256)")
    (OUT / "index.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    print("train windows", w.shape[0], "tokens", w.size, "sha", sha[:12], flush=True)
    print("val identical:", all(
        hashlib.sha256((OUT / r["path"]).read_bytes()).hexdigest() == r["sha256"]
        for r in idx["splits"]["val"]["files"]), flush=True)


if __name__ == "__main__":
    main()
