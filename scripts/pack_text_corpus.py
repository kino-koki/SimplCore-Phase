# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""把本地文本打成训练目录 —— 打通"原始文本 → 可训练分片"这一段。

训练入口只认 ``--data-dir`` 下的 ``index.json`` + ``*.bin``；这个脚本负责
从最常见的两种输入生成它：

* ``.txt``：整个文件是一篇文档（或用 ``--doc-sep`` 指定的分隔串切分）；
* ``.jsonl``：每行 ``{"text": "..."}``（也接受 ``{"content": ...}``）；
* 目录：递归上面两种后缀。

流程：收集文档 → 统计字符词表（``CharVocab``）→ 清洗 + 按文档切 split +
定长切窗 → 落盘 ``*.bin`` + ``index.json`` + ``vocab.json``。

用法::

    python scripts/pack_text_corpus.py --src corpus.txt --out data/processed/demo \\
        --seq-len 128
    # 之后
    python -m simplcore.core.train --config configs/ci/tiny.yaml --data-dir data/processed/demo \\
        --seq-len 128 --max-steps 200

词表大小由语料决定（脚本会打印），训练时 manifest 里的 ``vocab_size`` 会覆盖
预设里的值，所以不必手改配置。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterator, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def iter_docs(path: Path, doc_sep: str | None) -> Iterator[str]:
    """把输入路径展开成文档流（.txt / .jsonl / 目录）。"""
    if path.is_dir():
        for child in sorted(path.rglob("*")):
            if child.suffix.lower() in (".txt", ".jsonl", ".json"):
                yield from iter_docs(child, doc_sep)
        return
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                text = obj.get("text") or obj.get("content") or ""
                if text:
                    yield text
    elif suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        items = obj if isinstance(obj, list) else [obj]
        for it in items:
            text = (it.get("text") or it.get("content") or "") if isinstance(it, dict) else str(it)
            if text:
                yield text
    elif suffix == ".txt":
        raw = path.read_text(encoding="utf-8", errors="replace")
        if doc_sep:
            chunks = raw.split(doc_sep)
        else:
            # 默认按空行切段；整篇没有空行时退回按行切，避免单文档超长被清洗丢弃
            chunks = [c for c in raw.split("\n\n") if c.strip()] or raw.splitlines()
        for c in chunks:
            if c.strip():
                yield c
    else:
        raise ValueError(f"unsupported input type: {path}")


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="文本 → SimplCore 训练目录")
    ap.add_argument("--src", required=True, help=".txt/.jsonl/.json 文件或目录")
    ap.add_argument("--out", required=True, help="输出目录（含 index.json）")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--val-frac", type=float, default=0.01)
    ap.add_argument("--test-frac", type=float, default=0.01)
    ap.add_argument("--min-freq", type=int, default=2, help="字符词表出现次数下限")
    ap.add_argument("--vocab-size", type=int, default=None, help="字符词表上限")
    ap.add_argument("--doc-sep", default=None, help=".txt 内的文档分隔串")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args(argv)

    from simplcore.core.model.tokenization import CharVocab
    from simplcore.core.training.data.pack import pack_documents

    docs = list(iter_docs(Path(args.src), args.doc_sep))
    if not docs:
        print("没有读到任何文档", file=sys.stderr)
        return 1

    # 文档分隔用私用区哨兵字符：语料里不会出现，不会与正文冲突
    sentinel = "\ue000"
    vocab = CharVocab.train(docs, min_freq=args.min_freq,
                            max_size=args.vocab_size, extra_chars=sentinel)
    eos_id = vocab.encode(sentinel)[0]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab.save(out_dir / "vocab.json")

    result = pack_documents(
        docs, vocab, seq_len=args.seq_len, out_dir=out_dir,
        val_frac=args.val_frac, test_frac=args.test_frac, seed=args.seed,
        eos_id=eos_id,
        tokenizer_info={"kind": "char", "vocab_file": "vocab.json",
                        "eos_id": eos_id, "vocab_size": vocab.size()})

    print(f"文档 {len(docs)} 篇 | 字符词表 {vocab.size()} | seq_len {args.seq_len}")
    print(f"输出: {out_dir}")
    print(f"训练: python -m simplcore.core.train --config configs/ci/tiny.yaml "
          f"--data-dir {out_dir} --seq-len {args.seq_len} --max-steps 200")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
