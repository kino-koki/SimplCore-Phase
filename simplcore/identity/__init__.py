# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""身份层：多语言身份事实、语料生成、评测与（可选）训练配方.

设计原则：**事实单点定义**（`facts.FACTS`）、**语料由模板交叉派生**、
**评测按留出模板**。任何"身份"相关的改动只应改 facts / corpus，
不应该在训练脚本里硬编码字符串。
"""
from .facts import FACTS, LANGS, LangPack, FORBIDDEN
from .corpus import TONES, build_items, write_corpus, consistency_pairs, corpus_stats
from .eval import (AnswerCheck, check_answer, train_overlap, evaluate_rows,
                  heldout_report, load_jsonl)

__all__ = ["FACTS", "LANGS", "LangPack", "FORBIDDEN", "TONES", "build_items",
           "write_corpus", "consistency_pairs", "corpus_stats", "AnswerCheck",
           "check_answer", "train_overlap", "evaluate_rows", "heldout_report",
           "load_jsonl"]
