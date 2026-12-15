# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""a：cpu_ref **数值规格层**的逐位探针（零借壳、零上游权重）。

为什么这轮能真跑
----------------
既有实验 把整条 既有实验 挂「须目标机设备二进制」，但
``simplcore/core/backend/backend_contract.py::backend_acceptance_plan``
自己把 ``cpu_ref`` 标为 ``local_verifiable: True``，其 base 清单第四项
原文是「FFT↔IIR 双形式、分块状态携带、回滚逐位恢复」。
本模块在**本仓纯 NumPy fp64 参考层**上真跑这三项，不改主干一行。

三项结论（都不冒充设备后端）
----------------------------
* **D1** 双形式逐位 = **False**（15 组 seed×rho 全 False，ULP 34–17377）；
  归因显示是 einsum 优化路径 + pow/递归加权 + 读出收缩的**组合差异**，
  构造「同序规范候选」亦失败 —— 真负面结果，不包装。
* **D2** 分块状态携带逐位 = **True**（4 种切分、0 ULP、含最终状态）；
* **D3** 回滚逐位恢复 = **True**（5 个回滚点、0 ULP、含最终状态）；
* 恒真对照（同一段代码跑两次）逐位 True，但显式标
  ``health_gate_informative: false`` —— **不提供区分力**。

判定用 ``tobytes()`` 而非 ``np.array_equal``（后者放过 ``-0.0``）。
**不是 RSI**，不是设备二进制验收，不是 既有实验 的 1B 权重 oracle；
既有实验 整体仍不销账（既有实验-b 编译层 / 既有实验-c 设备层仍 BLOCKED）。

加载方式同 既有实验–既有实验（父包 ``__init__`` 依赖 torch）::

    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("g8", PATH)
    m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m
    spec.loader.exec_module(m)
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence

import numpy as np

__all__ = [
    "PROBE_FORMAT", "PROBE_VERSION", "DEFAULT_CONFIG", "DEFAULT_TOKENS",
    "DEFAULT_BOUNDARIES", "DEFAULT_ROLLBACK_POINTS", "DEFAULT_SWEEP",
    "sha", "digest", "bitwise_equal", "ulp_report", "load_backbone",
    "d1_dual_form", "d1_attribution", "d1_sweep",
    "d2_chunked_carry", "d3_rollback", "trivial_control",
    "run_probe", "build_witness",
]

PROBE_FORMAT = "simplcore.g8_cpu_ref.probe"
PROBE_VERSION = 1

DEFAULT_CONFIG: Dict[str, Any] = {
    "V": 32, "d": 16, "R": 2, "K": 3, "n_layers": 2,
    "rho": 0.90, "seed": 7,
}
DEFAULT_TOKENS: tuple = (
    (1, 5, 9, 3, 7, 2, 8, 4),
    (4, 8, 2, 7, 3, 9, 5, 1),
)
DEFAULT_BOUNDARIES: tuple = (
    (2,), (3, 6), (1, 3, 5, 7), (1, 2, 3, 4, 5, 6, 7),
)
DEFAULT_ROLLBACK_POINTS: tuple = (1, 3, 5, 6, 7)
DEFAULT_SWEEP: Dict[str, tuple] = {"seeds": (0, 1, 7, 13, 42),
                                   "rhos": (0.7, 0.9, 0.95)}

_KEYS = {"format", "version", "config", "tokens", "boundaries",
         "rollback_points", "checksum"}
_FORBIDDEN = ("confidence", "score", "verdict", "weight", "selector",
              "g8_cleared", "device_verified", "safetensors", "self_attn",
              "bitwise", "ulp", "passed", "d1", "d2", "d3")


def sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def digest(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    return hashlib.sha256(
        (str(a.dtype) + "|" + str(a.shape) + "|").encode("utf-8")
        + a.tobytes()).hexdigest()


def bitwise_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """``tobytes()`` 全字节相等；shape / dtype / 有限性先过闸。"""
    a = np.asarray(a); b = np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return False
    return (np.ascontiguousarray(a).tobytes()
            == np.ascontiguousarray(b).tobytes())


def ulp_report(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
    b = np.ascontiguousarray(np.asarray(b, dtype=np.float64))
    if a.shape != b.shape:
        return {"comparable": False, "reason": "shape 不一致"}
    ia, ib = a.view(np.int64), b.view(np.int64)
    nz = int(np.count_nonzero(ia != ib))
    return {
        "comparable": True, "bitwise": bool(nz == 0),
        "max_ulp": int(np.max(np.abs(ia - ib))) if nz else 0,
        "n_unequal": nz, "n_elements": int(ia.size),
        "max_abs_err": float(np.max(np.abs(a - b))),
        "max_rel_err": float(np.max(np.abs(a - b)) /
                             (np.max(np.abs(b)) + 1e-12)),
    }


def _load_root_module(name: str, filename: str):
    if name in sys.modules:
        return sys.modules[name]
    p = Path(__file__).resolve().parents[3] / filename
    spec = importlib.util.spec_from_file_location(name, str(p))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def load_backbone(config: Dict[str, Any] | None = None):
    NL = _load_root_module("simplcore_numpy_lm_g8", "numpy_lm.py")
    cfg = dict(DEFAULT_CONFIG if config is None else config)
    return NL.SimplCoreV7(**cfg), NL


def _tok(tokens) -> np.ndarray:
    return np.asarray(list(tokens), dtype=np.int64)


# ---------------------------------------------------------------------------
# D1 双形式 + 归因 + 多组合扫描
# ---------------------------------------------------------------------------
def d1_dual_form(m, NL, tok: np.ndarray) -> Dict[str, Any]:
    """稠密 Toeplitz（optimize=True） ↔ stream_step 递推，逐位判定。"""
    L = tok.shape[1]
    m.forward(tok)
    c0 = m.cache["blocks"][0]
    ds = m.ds
    C = NL._toeplitz(L, m.rho)
    Sd = np.einsum("tu,buri,burj->btrij", C, c0["k"], c0["v"],
                   optimize=True)
    ysd = np.einsum("btrij,btrj->btri", Sd, c0["q"],
                    optimize=True) / math.sqrt(ds)
    dense = np.ascontiguousarray(
        ysd.reshape(tok.shape[0], L, m.d) * c0["wg"])
    S = None; rec = []
    for t in range(L):
        y, S = m.stream_step(tok[:, t], S, 0)
        rec.append(y / c0["a"])
    stream = np.ascontiguousarray(np.stack(rec, axis=1))
    rep = ulp_report(dense, stream)
    return {
        "bitwise": bitwise_equal(dense, stream),
        "max_ulp": rep["max_ulp"], "n_unequal": rep["n_unequal"],
        "n_elements": rep["n_elements"],
        "max_abs_err": rep["max_abs_err"], "max_rel_err": rep["max_rel_err"],
        "tolerance_pass": bool(rep["max_rel_err"] < 1e-9),
        "dense_digest": digest(dense), "stream_digest": digest(stream),
        "state_bytes": int(S.nbytes),
    }


def d1_attribution(m, NL, tok: np.ndarray) -> Dict[str, Any]:
    """把 D1 偏差拆成三条可核对来源；并构造「同序规范候选」看能否修复。"""
    L = tok.shape[1]; B = tok.shape[0]
    m.forward(tok); c0 = m.cache["blocks"][0]; ds = m.ds
    k, v, q, wg = c0["k"], c0["v"], c0["q"], c0["wg"]
    C = NL._toeplitz(L, m.rho); rho = m.rho

    S_opt = np.einsum("tu,buri,burj->btrij", C, k, v, optimize=True)
    S_noopt = np.einsum("tu,buri,burj->btrij", C, k, v, optimize=False)
    S_stream = np.zeros_like(S_opt); prev = None
    for t in range(L):
        upd = k[:, t, :, :, None] * v[:, t, :, None, :]
        prev = upd if prev is None else rho * prev + upd
        S_stream[:, t] = prev
    # pow 展开：按 u 升序，C[t,u] 直接加权（不递归）
    S_pow = np.zeros_like(S_opt)
    for t in range(L):
        acc = np.zeros((B, m.R, ds, ds))
        for u in range(t + 1):
            acc += C[t, u] * (k[:, u, :, :, None] * v[:, u, :, None, :])
        S_pow[:, t] = acc

    ys_opt = np.einsum("btrij,btrj->btri", S_opt, q,
                       optimize=True) / math.sqrt(ds)
    ys_noopt = np.einsum("btrij,btrj->btri", S_opt, q,
                         optimize=False) / math.sqrt(ds)
    ys_stream = np.einsum("btrij,btrj->btri", S_stream, q,
                          optimize=False) / math.sqrt(ds)
    ys_pow = np.einsum("btrij,btrj->btri", S_pow, q,
                       optimize=False) / math.sqrt(ds)

    def pair(a, b):
        r = ulp_report(a, b)
        return {"bitwise": r["bitwise"], "max_ulp": r["max_ulp"],
                "n_unequal": r["n_unequal"]}

    return {
        "einsum_opt_vs_noopt_S": pair(S_opt, S_noopt),
        "dense_opt_vs_stream_S": pair(S_opt, S_stream),
        "pow_vs_recursive_S": pair(S_pow, S_stream),
        "ys_opt_vs_noopt_same_S": pair(ys_opt, ys_noopt),
        "ys_dense_vs_stream": pair(ys_opt, ys_stream),
        # ★ 同序规范候选（pow 展开 + 无 optimize）仍不等于流式
        "canonical_same_order_candidate": pair(ys_pow, ys_stream),
        "candidate_repairs_bitwise": bool(bitwise_equal(ys_pow, ys_stream)),
        "rho_pow_vs_iterative_example": {
            "value_pow": float(rho ** 3),
            "value_iterative": float(rho * rho * rho),
            "bitwise": bitwise_equal(np.array([rho ** 3]),
                                    np.array([rho * rho * rho])),
        },
        "conclusion": "多路径浮点组合差异，非单一求和顺序；同序候选亦失败",
    }


def d1_sweep(NL, tok: np.ndarray,
             seeds: Iterable[int] | None = None,
             rhos: Iterable[float] | None = None) -> Dict[str, Any]:
    """15 组合复核 D1，报 ULP 范围（34 不是普适常数）。"""
    seeds = tuple(DEFAULT_SWEEP["seeds"] if seeds is None else seeds)
    rhos = tuple(DEFAULT_SWEEP["rhos"] if rhos is None else rhos)
    rows = []
    for sd in seeds:
        for rr in rhos:
            cfg = dict(DEFAULT_CONFIG); cfg["seed"] = sd; cfg["rho"] = rr
            mm = NL.SimplCoreV7(**cfg)
            r = d1_dual_form(mm, NL, tok)
            rows.append({"seed": sd, "rho": rr,
                         "bitwise": r["bitwise"], "max_ulp": r["max_ulp"],
                         "n_unequal": r["n_unequal"]})
    ulps = [r["max_ulp"] for r in rows]
    return {
        "n_combinations": len(rows),
        "all_false": all(not r["bitwise"] for r in rows),
        "ulp_min": min(ulps), "ulp_max": max(ulps),
        "rows": rows,
        "note": "R52 的 34 ULP 是 seed=7/rho=0.9 单点值，不是普适常数",
    }


# ---------------------------------------------------------------------------
# D2 分块状态携带 / D3 回滚逐位恢复 / 恒真对照
# ---------------------------------------------------------------------------
def _run_stream(m, tok: np.ndarray, boundaries=()):
    S = None; out = []; snaps = {}
    for t in range(tok.shape[1]):
        if t in boundaries and S is not None:
            snaps[t] = S.copy()      # 模拟序列化→反序列化
            S = snaps[t]
        y, S = m.stream_step(tok[:, t], S, 0)
        out.append(y)
    return np.ascontiguousarray(np.stack(out, axis=1)), S, snaps


def d2_chunked_carry(m, tok: np.ndarray,
                     boundaries_list: Sequence[Sequence[int]] | None = None
                     ) -> Dict[str, Any]:
    full, S_full, _ = _run_stream(m, tok)
    bl = list(DEFAULT_BOUNDARIES if boundaries_list is None else boundaries_list)
    rows = []
    for bd in bl:
        ch, S_ch, snaps = _run_stream(m, tok, set(bd))
        rows.append({
            "boundaries": sorted(bd),
            "y_bitwise": bitwise_equal(full, ch),
            "y_ulp": ulp_report(full, ch)["max_ulp"],
            "final_state_bitwise": bitwise_equal(S_full, S_ch),
            "final_state_ulp": ulp_report(S_full, S_ch)["max_ulp"],
            "n_snapshots": len(snaps),
            "snapshot_bytes": int(sum(s.nbytes for s in snaps.values())),
        })
    return {
        "all_bitwise": all(r["y_bitwise"] and r["final_state_bitwise"]
                           for r in rows),
        "n_splits": len(rows), "rows": rows,
        "cross_path": True,
        "note": "整段 vs 快照/恢复后继续，是不同执行路径，非恒真自比较",
    }


def d3_rollback(m, tok: np.ndarray,
                points: Sequence[int] | None = None) -> Dict[str, Any]:
    L = tok.shape[1]
    pts = list(DEFAULT_ROLLBACK_POINTS if points is None else points)
    rows = []
    for cut in pts:
        S = None; tail = []; snap = None
        for t in range(L):
            y, S = m.stream_step(tok[:, t], S, 0)
            if t == cut:
                snap = S.copy()
            elif t > cut:
                tail.append(y)
        S2 = snap.copy(); tail2 = []
        for t in range(cut + 1, L):
            y2, S2 = m.stream_step(tok[:, t], S2, 0)
            tail2.append(y2)
        t1 = np.stack(tail, axis=1) if tail else None
        t2 = np.stack(tail2, axis=1) if tail2 else None
        tail_eq = (bitwise_equal(t1, t2) if t1 is not None and t2 is not None
                   else True)
        tail_ulp = (ulp_report(t1, t2)["max_ulp"]
                    if t1 is not None and t2 is not None else 0)
        rows.append({
            "rollback_point": cut,
            "tail_bitwise": tail_eq, "tail_ulp": tail_ulp,
            "final_state_bitwise": bitwise_equal(S, S2),
            "final_state_ulp": ulp_report(S, S2)["max_ulp"],
        })
    return {
        "all_bitwise": all(r["tail_bitwise"] and r["final_state_bitwise"]
                           for r in rows),
        "n_points": len(rows), "rows": rows, "cross_path": True,
    }


def trivial_control(m, NL, tok: np.ndarray) -> Dict[str, Any]:
    """恒真对照：同一段代码同序跑两次必然逐位一致 —— 显式标无区分力。"""
    a, _, _ = _run_stream(m, tok)
    b, _, _ = _run_stream(m, tok)
    m.forward(tok); c0 = m.cache["blocks"][0]; L = tok.shape[1]
    C = NL._toeplitz(L, m.rho)
    sd = np.einsum("tu,buri,burj->btrij", C, c0["k"], c0["v"],
                   optimize=True)
    e1 = np.einsum("btrij,btrj->btri", sd, c0["q"], optimize=True)
    e2 = np.einsum("btrij,btrj->btri", sd, c0["q"], optimize=True)
    return {
        "same_code_twice_bitwise": bitwise_equal(a, b),
        "same_dense_expr_twice_bitwise": bitwise_equal(e1, e2),
        "health_gate_informative": False,
        "note": "代数自洽故恒真，不提供区分力；区分力来自 D1 真负面与 D2/D3 跨路径",
    }


def run_probe(config=None, tokens=None, boundaries_list=None,
              points=None, sweep=None, do_sweep: bool = True) -> Dict[str, Any]:
    """跑完整 既有实验-a，返回**实测**（含 D1 真负面），不产生自报分数。"""
    m, NL = load_backbone(config)
    tok = _tok(DEFAULT_TOKENS if tokens is None else tokens)
    if tok.ndim != 2:
        raise ValueError("tokens 必须是 (B, L) 二维")
    with np.errstate(over="ignore"):
        d1 = d1_dual_form(m, NL, tok)
        attr = d1_attribution(m, NL, tok)
        d2 = d2_chunked_carry(m, tok, boundaries_list)
        d3 = d3_rollback(m, tok, points)
        trivial = trivial_control(m, NL, tok)
    sw = d1_sweep(NL, tok, **(sweep or {})) if do_sweep else {
        "n_combinations": 0, "all_false": None, "skipped": True}
    cfg = dict(DEFAULT_CONFIG if config is None else config)
    return {
        "format": PROBE_FORMAT, "version": PROBE_VERSION,
        "config": cfg, "tokens": [list(map(int, r)) for r in tok],
        "d1_dual_form": d1, "d1_attribution": attr, "d1_sweep": sw,
        "d2_chunked_carry": d2, "d3_rollback": d3,
        "trivial_control": trivial,
        "g8": {
            "g8a_cpu_ref_numeric": "PARTIAL",
            "g8b_cpu_ref_compile": "BLOCKED",
            "g8b_reason": "csrc/sc_ref_backend.c 在当前 main 不存在",
            "g8c_device_binary": "BLOCKED",
            "g8c_reason": "backend_contract.py 自标 local_verifiable=False",
            "g8_cleared": False,
            "status": "PARTIAL_CPU_REF_ONLY",
        },
        "health_gate_informative": trivial["health_gate_informative"],
        "boundaries": {
            "not_rsi": True, "not_device_binary": True,
            "not_g3_1b_oracle": True, "not_real_task_gain": True,
            "strict_rsi": "NOT_ACHIEVED",
            "bf16_fp32_device": "UNVERIFIED",
        },
    }


def build_witness(config=None, tokens=None, boundaries_list=None,
                  points=None) -> Dict[str, Any]:
    """只含**原始输入**；不含任何自报结论 / digest / 判定字段。"""
    d = {
        "format": PROBE_FORMAT, "version": PROBE_VERSION,
        "config": dict(DEFAULT_CONFIG if config is None else config),
        "tokens": [list(map(int, r)) for r in
                   (DEFAULT_TOKENS if tokens is None else tokens)],
        "boundaries": [sorted(b) for b in
                       (DEFAULT_BOUNDARIES if boundaries_list is None
                        else boundaries_list)],
        "rollback_points": list(DEFAULT_ROLLBACK_POINTS if points is None
                                else points),
    }
    d["checksum"] = sha({k: d[k] for k in sorted(_KEYS - {"checksum"})})
    return d
