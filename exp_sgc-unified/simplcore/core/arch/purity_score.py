# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""100 分制纯度评分（按**当前启用路径**的语义口径），与 ``purity.py`` 互补。

为什么需要
----------
``purity.py`` 是全有全无的二元防火墙（禁用标识符 / 类名 / 源码 AST），
命中即 FAIL，但给不出"少量 attention 语义特征"的程度。想回答「理念融入
有没有降纯度」，需要一个能给出 0~100 的语义口径。

关键：**评分按当前配置实际启用的算子路径**，不是整个目录；启用文件靠文件头
``# purity: sgc-native`` 声明自动识别，不硬编码文件名。这样"理念用 SGC 原生
通路实现"和"理念用 Q/K/V + softmax + KV 缓冲实现"会给出不同的分数，
而不是被二元守卫一律判 PURE 就糊过去。

扣分项（100 起扣，每项可 AST 核验）
-----------------------------------
qkv_proj −8 / pairwise_scoring −12 / local_window_kv −6 /
growing_kv_cache −20 / rope_or_position_table −8 / global_pairwise −15 /
attention_module_name −10 / purity_guard_failure −10

原生三理念实现（``sgc_u.py``）不命中任何一项 ⇒ **100/100**：
理念落在输入投影 / readout 侧，没有成对打分，也不需要 KV 缓冲。
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, List

from . import purity as _p

__all__ = ["MIN_SCORE", "purity_score", "assert_purity_score"]

MIN_SCORE = 67
_ARCH_DIR = Path(__file__).resolve().parent
_CACHE_SYMBOLS = frozenset({"past_key_value", "past_key_values", "k_cache",
                            "v_cache", "cache_k", "cache_v"})
_ROPE_SYMBOLS = frozenset({"rotary_emb", "apply_rotary_pos_emb", "rope",
                           "position_embeddings", "pos_emb"})
_QKV_NAMES = frozenset({"q_proj", "k_proj", "v_proj", "qkv_proj",
                        "wq", "wk", "wv", "key_w", "qry_w", "val_w"})
_WEIGHTS = {"qkv_proj": 8, "pairwise_scoring": 12, "local_window_kv": 6,
            "growing_kv_cache": 20, "rope_or_position_table": 8,
            "global_pairwise": 15}


def _arch_files() -> List[Path]:
    return sorted(p for p in _ARCH_DIR.glob("*.py")
                  if p.name not in ("purity.py", "purity_score.py")
                  and not any(x in p.parts for x in ("tests", "__pycache__",
                                                     ".trash", ".archive")))


def _native_files() -> List[Path]:
    """带 ``purity: sgc-native`` 声明的原生通路实现（自动收集）。"""
    out = []
    for p in _arch_files():
        try:
            if "# purity: sgc-native" in p.read_text(encoding="utf-8")[:1500]:
                out.append(p)
        except OSError:
            continue
    return out


def _features(path: Path) -> Dict[str, bool]:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    f = {k: False for k in _WEIGHTS}
    names: List[str] = []
    calls: List[str] = []
    has_softmax = has_score_op = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            calls.append(node.func.attr)
            if node.func.attr == "softmax": has_softmax = True
            if node.func.attr == "einsum": has_score_op = True
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
                and node.value.id == "self":
            names.append(node.attr)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            has_score_op = True
    f["qkv_proj"] = any(n in _QKV_NAMES for n in names)
    f["pairwise_scoring"] = has_softmax and has_score_op
    f["growing_kv_cache"] = any(n in _CACHE_SYMBOLS for n in names + calls)
    f["rope_or_position_table"] = any(n in _ROPE_SYMBOLS for n in names + calls)
    f["local_window_kv"] = ("window" in src and ("% self.window" in src
                            or "self.window" in src)
                            and ("kbuf" in src or "k_buf" in src or "ring" in src))
    f["global_pairwise"] = f["pairwise_scoring"] and not f["local_window_kv"]
    return f


def purity_score(model: Any = None, cfg: Any = None,
                 min_score: int = MIN_SCORE) -> Dict[str, Any]:
    """返回 ``{"score","passed","deductions","features","by_file","basis"}``。"""
    agg = {k: False for k in _WEIGHTS}
    knobs = cfg is not None and (
        bool(getattr(cfg, "sgc_u_trapezoid", False)) or
        bool(getattr(cfg, "sgc_u_phase", False)) or
        int(getattr(cfg, "sgc_u_mimo_rank", 1)) > 1)
    by_file = {}
    for p in (_native_files() if knobs else []):
        f = _features(p)
        by_file[p.name] = f
        for k in agg: agg[k] = agg[k] or f[k]
    deductions = {k: _WEIGHTS[k] for k, v in agg.items() if v}
    if model is not None and _p.attention_like_modules(model):
        deductions["attention_module_name"] = 10
    guard_ok = True
    try:
        if cfg is not None: _p.assert_pure_config(cfg)
        _p.assert_registry_pure()
        _p.assert_source_attention_free()
    except Exception:
        guard_ok = False
    if not guard_ok:
        deductions["purity_guard_failure"] = 10
    score = 100 - sum(deductions.values())
    return {"score": score, "passed": score >= min_score,
            "min_score": min_score, "deductions": deductions,
            "features": agg, "by_file": by_file, "knobs_enabled": bool(knobs),
            "basis": "100 分制；按当前启用路径的语义级 AST + 实例类名 + 二元守卫"}


def assert_purity_score(model: Any = None, cfg: Any = None,
                        min_score: int = MIN_SCORE) -> Dict[str, Any]:
    rep = purity_score(model=model, cfg=cfg, min_score=min_score)
    if not rep["passed"]:
        raise AssertionError(
            f"purity score {rep['score']}/100 < {min_score}; "
            f"deductions={rep['deductions']}")
    return rep
