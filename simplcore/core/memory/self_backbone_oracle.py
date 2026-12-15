# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""M3：本仓**自研主干**的 fp64 logits 逐位 oracle（零借壳、零上游权重）。

为什么这轮能真跑
----------------
既有实验 把 M3 判成「须目标机」是因为框架里默认了上游 1B attention teacher
（既有实验 协议：torch + safetensors + 2.013 GiB）。但 M3 的定义是「SimplCore
**自己**的主干」：本仓 ``numpy_lm.py`` 的 ``SimplCoreV7`` 是纯 NumPy
fp64、无 ``N×N`` attention、无 KV cache、带稠密 Toeplitz ↔ O(1)
streaming 双形式 —— 沙盒 ``numpy`` 可用，所以 E3 可以**真跑**。

三类证据严格分开（契约 §1）
--------------------------
* **E3a** 完整 logits 两次前向 ``tobytes()`` 逐位一致（确定性）；
* **E3b** 稠密 Toeplitz ↔ O(1) streaming 双形式**逐位**判定 —— 实测
  **不成立**（求和顺序不同，最大 34 ULP / 150 不等元素），如实登记为
  真负面结果，不把 ``max_rel_err < 1e-9`` 的容差通过包装成逐位通过；
* **E3c** SGC 分支 gate 关闭 → ``y == local`` 结构律逐位一致，
  且 gate 开/关 logits 确实不同（防恒等假胜）。

判定器用 ``tobytes()`` 而非 ``np.array_equal``（后者放过 ``-0.0``）。
本模块**不产生**真实任务收益、不改进任何改进器、不触碰注意力文件；
**不是 RSI，也不是 既有实验 的 1B 权重 oracle**。

加载方式同 既有实验（父包 ``__init__`` 依赖 torch）::

    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("sbo", PATH)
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
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

__all__ = [
    "ORACLE_FORMAT", "ORACLE_VERSION", "DEFAULT_CONFIG", "DEFAULT_TOKENS",
    "sha", "digest", "load_backbone", "logits_of", "forward_gate_off",
    "bitwise_equal", "ulp_report", "dense_vs_stream", "zero_contribution",
    "run_oracle", "build_oracle_witness",
]

ORACLE_FORMAT = "simplcore.self_backbone.oracle"
ORACLE_VERSION = 1

# 固定合成规格（不是训练权重、不是上游 1B）
DEFAULT_CONFIG: Dict[str, Any] = {
    "V": 32, "d": 16, "R": 2, "K": 3, "n_layers": 2,
    "rho": 0.90, "seed": 7,
}
DEFAULT_TOKENS: Tuple[Tuple[int, ...], ...] = (
    (1, 5, 9, 3, 7, 2, 8, 4),
    (4, 8, 2, 7, 3, 9, 5, 1),
)

_WITNESS_KEYS = {"format", "version", "config", "tokens", "checksum"}
_FORBIDDEN = ("confidence", "score", "verdict", "weight", "selector",
              "safetensors", "self_attn", "logits_digest", "ulp", "passed")


def sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def digest(a: np.ndarray) -> str:
    """fp64 数组的逐位 sha256（含 ``-0.0``、shape、dtype）。"""
    a = np.ascontiguousarray(a)
    return hashlib.sha256(
        (str(a.dtype) + "|" + str(a.shape) + "|").encode("utf-8")
        + a.tobytes()).hexdigest()


def _load_root_module(name: str, filename: str):
    """从仓库根加载本仓冻结数值规格（不依赖包路径）。"""
    if name in sys.modules:
        return sys.modules[name]
    p = Path(__file__).resolve().parents[3] / filename
    spec = importlib.util.spec_from_file_location(name, str(p))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def load_backbone(config: Dict[str, Any] | None = None):
    NL = _load_root_module("simplcore_numpy_lm_oracle", "numpy_lm.py")
    cfg = dict(DEFAULT_CONFIG if config is None else config)
    return NL.SimplCoreV7(**cfg), NL


# ---------------------------------------------------------------------------
# 判定器：逐位，不是容差
# ---------------------------------------------------------------------------
def bitwise_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """``tobytes()`` 全字节相等；shape / dtype / 有限性先过闸。

    刻意不用 ``np.array_equal``：它把 ``-0.0`` 与 ``0.0``、以及某些
    NaN 位型判为相等。NaN / Inf 一律拒（logits 不该出现）。
    """
    a = np.asarray(a); b = np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return False
    return (np.ascontiguousarray(a).tobytes()
            == np.ascontiguousarray(b).tobytes())


def ulp_report(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    """整数 ULP 偏差（float64 位型视为 int64）+ 不等元素数 + 绝对误差。"""
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
    b = np.ascontiguousarray(np.asarray(b, dtype=np.float64))
    if a.shape != b.shape:
        return {"comparable": False, "reason": "shape 不一致"}
    ia, ib = a.view(np.int64), b.view(np.int64)
    nz = int(np.count_nonzero(ia != ib))
    return {
        "comparable": True,
        "bitwise": bool(nz == 0),
        "max_ulp": int(np.max(np.abs(ia - ib))) if nz else 0,
        "n_unequal": nz,
        "n_elements": int(ia.size),
        "max_abs_err": float(np.max(np.abs(a - b))),
        "max_rel_err": float(np.max(np.abs(a - b)) /
                             (np.max(np.abs(b)) + 1e-12)),
    }


# ---------------------------------------------------------------------------
# 本仓主干的真实 fp64 logits（不是上游权重）
# ---------------------------------------------------------------------------
def logits_of(m, tok: np.ndarray) -> np.ndarray:
    """调本仓 ``SimplCoreV7.forward`` 取 softmax **之前**的 logits。

    ``forward`` 缓存 ``xf``（最后 RMSNorm 输出），logits = ``xf @ E.T``。
    """
    m.forward(np.asarray(tok, dtype=np.int64))
    return np.ascontiguousarray(m.cache["xf"] @ m.P["E"].T, dtype=np.float64)


def forward_gate_off(m, NL, tok: np.ndarray) -> np.ndarray:
    """**独立第二实现**：SGC 分支 gate 关闭（``y = local``）时的完整 logits。

    逐层复刻 ``_block_forward`` 的局部卷积 / 门控 / FFN 结构，但
    **不调用** ``_block_forward``，也不构造 Toeplitz 状态 —— 因为
    gate 关闭时 SGC 分支按构造零贡献。用于与「把 alpha 强制 0 的主路径」
    逐位交叉验证，不是同一段代码自比较。
    """
    tok = np.asarray(tok, dtype=np.int64)
    B, L = tok.shape
    x = m.P["E"][tok]
    for l in range(m.n_layers):
        p = f"L{l}."
        h, _ = NL._rms_forward(x, m.P[p + "g1"])
        u = np.zeros_like(h)
        for j in range(m.K):
            if j == 0:
                u += m.P[p + "Wc"][j][None, None, :] * h
            else:
                u[:, j:, :] += m.P[p + "Wc"][j][None, None, :] * h[:, :-j, :]
        pre_g = h @ m.P[p + "Wg"]
        g = 1.0 / (1.0 + np.exp(-np.clip(pre_g, -30, 30)))
        local = u * g
        y = local                       # ★ gate 关闭：SGC 分支零贡献
        x2 = x + y
        h2, _ = NL._rms_forward(x2, m.P[p + "g2"])
        z1 = h2 @ m.P[p + "W1"]
        z2 = h2 @ m.P[p + "W2"]
        ff = (NL._silu(z1) * z2) @ m.P[p + "W3"]
        x = x2 + ff
    xf, _ = NL._rms_forward(x, m.P["gf"])
    return np.ascontiguousarray(xf @ m.P["E"].T, dtype=np.float64)


def dense_vs_stream(m, tok: np.ndarray) -> Dict[str, Any]:
    """E3b：第 0 层 SGC 稠密 Toeplitz ↔ O(1) streaming 的**逐位**对照。

    与本仓 ``check_stream_equivalence()`` 同口径（同层、同量），
    但判据从 ``max_rel_err < 1e-9`` 收紧为 ``tobytes()`` 逐位。
    """
    tok = np.asarray(tok, dtype=np.int64)
    m.forward(tok)
    B, L = tok.shape
    c0 = m.cache["blocks"][0]
    raw_dense = np.ascontiguousarray(c0["ys_flat"] * c0["wg"])
    S = None
    rec = []
    for t in range(L):
        y, S = m.stream_step(tok[:, t], S, 0)
        rec.append(y / c0["a"])
    rec = np.ascontiguousarray(np.stack(rec, axis=1))
    rep = ulp_report(raw_dense, rec)
    rep["bitwise_equal"] = bitwise_equal(raw_dense, rec)
    rep["tolerance_pass"] = bool(rep["max_rel_err"] < 1e-9)
    rep["state_bytes"] = int(S.nbytes)
    rep["layer"] = 0
    return rep


def zero_contribution(m, NL, tok: np.ndarray) -> Dict[str, Any]:
    """E3c：gate 关闭 → 独立第二实现与主路径逐位一致 + 开关确实不同。"""
    tok = np.asarray(tok, dtype=np.int64)
    on = logits_of(m, tok)
    off_independent = forward_gate_off(m, NL, tok)

    # 主路径把两层 alpha 强制为 0（exp 上溢只是 warning，不影响 a=0）
    saved = [m.P[f"L{l}.alpha"] for l in range(m.n_layers)]
    try:
        with np.errstate(over="ignore"):
            for l in range(m.n_layers):
                m.P[f"L{l}.alpha"] = np.float64(-1e9)
            off_mainpath = logits_of(m, tok)
            m.forward(tok)
            a_vals = [float(m.cache["blocks"][l]["a"])
                      for l in range(m.n_layers)]
            local_eq = [bitwise_equal(m.cache["blocks"][l]["y"],
                                      m.cache["blocks"][l]["local"])
                        for l in range(m.n_layers)]
    finally:
        for l, v in enumerate(saved):
            m.P[f"L{l}.alpha"] = v

    return {
        "a_values": a_vals,
        "y_equals_local_bitwise": all(local_eq),
        "per_layer": local_eq,
        "independent_vs_mainpath_bitwise": bitwise_equal(off_independent,
                                                        off_mainpath),
        "independent_vs_mainpath_ulp": ulp_report(off_independent,
                                                  off_mainpath),
        "gate_on_vs_off_differs": not bitwise_equal(on, off_independent),
        "max_abs_delta": float(np.max(np.abs(on - off_independent))),
        "logits_on_digest": digest(on),
        "logits_off_digest": digest(off_independent),
    }


def run_oracle(config: Dict[str, Any] | None = None,
               tokens: Sequence[Sequence[int]] | None = None
               ) -> Dict[str, Any]:
    """跑完整 E3a/E3b/E3c，返回**实测**（含负面结果），不产生自报分数。"""
    m, NL = load_backbone(config)
    tok = np.asarray(list(DEFAULT_TOKENS if tokens is None else tokens),
                     dtype=np.int64)
    if tok.ndim != 2:
        raise ValueError("tokens 必须是 (B, L) 二维")
    with np.errstate(over="ignore"):
        a = logits_of(m, tok)
        b = logits_of(m, tok)
    e3a = {
        "bitwise": bitwise_equal(a, b),
        "digest": digest(a),
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "finite": bool(np.isfinite(a).all()),
    }
    e3b = dense_vs_stream(m, tok)
    e3c = zero_contribution(m, NL, tok)
    cfg = dict(DEFAULT_CONFIG if config is None else config)
    return {
        "format": ORACLE_FORMAT, "version": ORACLE_VERSION,
        "config": cfg, "tokens": [list(map(int, r)) for r in tok],
        "e3a_determinism": e3a,
        "e3b_dual_form": e3b,
        "e3c_zero_contribution": e3c,
        "verdict": {
            "e3a": bool(e3a["bitwise"] and e3a["finite"]),
            "e3b": bool(e3b["bitwise_equal"]),          # 实测为 False
            "e3c": bool(e3c["y_equals_local_bitwise"]
                        and e3c["independent_vs_mainpath_bitwise"]
                        and e3c["gate_on_vs_off_differs"]),
            # 真值由三项实测合取，不硬编码；E3b 为 False 时它就是 False
            "all_bitwise": bool(e3a["bitwise"] and e3a["finite"]
                                and e3b["bitwise_equal"]
                                and e3c["y_equals_local_bitwise"]
                                and e3c["independent_vs_mainpath_bitwise"]
                                and e3c["gate_on_vs_off_differs"]),
        },
        "boundaries": {
            "not_g3_1b_oracle": True,
            "not_real_task_gain": True,
            "not_improved_capability": True,
            "strict_rsi": "NOT_ACHIEVED",
            "device_backend_bf16_fp32": "UNVERIFIED",
        },
    }


def build_oracle_witness(config: Dict[str, Any] | None = None,
                         tokens: Sequence[Sequence[int]] | None = None
                         ) -> Dict[str, Any]:
    """只含**原始输入**的 witness；不含任何自报结论/权重/digest。"""
    d = {
        "format": ORACLE_FORMAT, "version": ORACLE_VERSION,
        "config": dict(DEFAULT_CONFIG if config is None else config),
        "tokens": [list(map(int, r)) for r in
                   (DEFAULT_TOKENS if tokens is None else tokens)],
    }
    d["checksum"] = sha({k: d[k] for k in sorted(_WITNESS_KEYS - {"checksum"})})
    return d
