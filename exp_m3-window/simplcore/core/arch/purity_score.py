# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""100 分制纯度评分（配额守卫），与 ``purity.py`` 的二元守卫互补。

为什么要两个口径
----------------
``purity.py`` 是**全有全无**的回归防火墙：按禁用标识符 / 类名口径扫描，
命中即 FAIL。它对「允许少量 attention 特征」的新架构无法给出程度。
本模块按**语义**口径给 0~100 的分数，用来约束「破纯度」的配额：
不改 O(1) 契约的前提下，允许降到 ``MIN_SCORE=67`` 以上。

两个口径都保留、都写进文档，互不冒充：AST 标识符守卫仍全绿不代表
语义上是 100 分；评分扣分也不等于守卫失败。

扣分项（从 100 起扣，每项附可核验依据）
---------------------------------------
| 项 | 扣分 | 判据 |
|---|---|---|
| qkv_proj | −8 | 定义了 Q/K/V 线性投影 |
| pairwise_scoring | −12 | 同文件内 softmax 归一化 + 打分 matmul/einsum |
| local_window_kv | −6 | 定长窗口 KV 缓冲（不是全历史 cache） |
| growing_kv_cache | −20 | 定义级出现随 L 增长的 cache 标识符 |
| rope_or_position_table | −8 | RoPE / 位置嵌入表标识符 |
| global_pairwise | −15 | 有 softmax 打分但无窗口上限 |
| attention_module_name | −10 | 实例中出现 *Attention*/*attn* 模块 |
| purity_guard_failure | −10 | 三层二元守卫未通过 |

固定窗口 NoPE 寻址 ⇒ 扣 8+12+6 = 26 ⇒ **74/100**；默认纯 SGC = **100/100**。
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, List

from . import purity as _p

__all__ = ["MIN_SCORE", "purity_score", "assert_purity_score"]

MIN_SCORE = 67
_ARCH_DIR = Path(__file__).resolve().parent

_SCAN_EXCLUDE = ("tests", "__pycache__", ".trash", ".archive")
_CACHE_SYMBOLS = frozenset({"past_key_value", "past_key_values", "k_cache",
                            "v_cache", "cache_k", "cache_v"})
_ROPE_SYMBOLS = frozenset({"rotary_emb", "apply_rotary_pos_emb", "rope",
                           "position_embeddings", "pos_emb"})
_QKV_NAMES = frozenset({"q_proj", "k_proj", "v_proj", "qkv_proj",
                        "wq", "wk", "wv", "key_w", "qry_w", "val_w"})


def _arch_files() -> List[Path]:
    return sorted(p for p in _ARCH_DIR.glob("*.py")
                  if p.name != "purity_score.py" and p.name != "purity.py"
                  and not any(x in p.parts for x in _SCAN_EXCLUDE))


def _quota_files() -> List[Path]:
    """带 ``purity: quota-window-attn`` 声明的配额算子文件（自动收集）。"""
    out = []
    for p in _arch_files():
        try:
            head = p.read_text(encoding="utf-8")[:1200]
        except OSError:
            continue
        if "# purity: quota-window-attn" in head:
            out.append(p)
    return out


def _file_features(path: Path) -> Dict[str, bool]:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    feats = {"qkv_proj": False, "pairwise_scoring": False,
             "local_window_kv": False, "growing_kv_cache": False,
             "rope_or_position_table": False, "global_pairwise": False}
    names: List[str] = []
    calls: List[str] = []
    has_softmax = False
    has_scoring_matmul = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            calls.append(node.func.attr)
            if node.func.attr == "softmax":
                has_softmax = True
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
                and node.value.id == "self":
            names.append(node.attr)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == "einsum":
            has_scoring_matmul = True
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            has_scoring_matmul = True
    feats["qkv_proj"] = any(n in _QKV_NAMES for n in names)
    feats["pairwise_scoring"] = has_softmax and has_scoring_matmul
    feats["growing_kv_cache"] = any(n in _CACHE_SYMBOLS for n in names + calls)
    feats["rope_or_position_table"] = any(n in _ROPE_SYMBOLS for n in names + calls)
    # 定长窗口：源码里同时声明 window 参数并做环形取模 / 定长缓冲
    feats["local_window_kv"] = (
        "window" in src and ("% self.window" in src or "self.window" in src)
        and ("kbuf" in src or "k_buf" in src or "ring" in src))
    feats["global_pairwise"] = feats["pairwise_scoring"] and not feats["local_window_kv"]
    return feats


def purity_score(model: Any = None, cfg: Any = None,
                 min_score: int = MIN_SCORE) -> Dict[str, Any]:
    """返回 ``{"score", "passed", "deductions", "features", "basis"}``。"""
    agg = {k: False for k in ("qkv_proj", "pairwise_scoring", "local_window_kv",
                              "growing_kv_cache", "rope_or_position_table",
                              "global_pairwise")}
    # 评分按「当前配置实际启用的算子路径」，不是全目录（全目录是 purity.py
    # 二元守卫的职责）。配额文件靠文件头声明自动识别，不硬编码文件名。
    enabled = bool(cfg is not None and (
        getattr(cfg, "sgc_window_every", 0) > 0 or
        getattr(cfg, "mixer", "sgc") == "sgc-wa"))
    by_file = {}
    for p in (_quota_files() if enabled else []):
        f = _file_features(p)
        by_file[p.name] = f
        for k in agg:
            agg[k] = agg[k] or f[k]
    weights = {"qkv_proj": 8, "pairwise_scoring": 12, "local_window_kv": 6,
               "growing_kv_cache": 20, "rope_or_position_table": 8,
               "global_pairwise": 15}
    deductions = {k: weights[k] for k, v in agg.items() if v}
    # 实例级：类名含 attention/attn
    if model is not None and _p.attention_like_modules(model):
        deductions["attention_module_name"] = 10
    # 二元守卫（按当前配置）
    guard_ok = True
    try:
        if cfg is not None:
            _p.assert_pure_config(cfg)
        _p.assert_registry_pure()
        _p.assert_source_attention_free()
    except Exception:
        guard_ok = False
    if not guard_ok:
        deductions["purity_guard_failure"] = 10
    score = 100 - sum(deductions.values())
    return {"score": score, "passed": score >= min_score,
            "min_score": min_score, "deductions": deductions,
            "features": agg, "by_file": by_file,
            "basis": "100 分制；语义级 AST + 实例级类名 + 二元守卫，逐项扣分见模块 docstring"}


def assert_purity_score(model: Any = None, cfg: Any = None,
                        min_score: int = MIN_SCORE) -> Dict[str, Any]:
    rep = purity_score(model=model, cfg=cfg, min_score=min_score)
    if not rep["passed"]:
        raise AssertionError(
            f"purity score {rep['score']}/100 < min_score {min_score}; "
            f"deductions={rep['deductions']}")
    return rep
