# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""成本对账：新视觉算子必须**和 SGC 一样便宜**，否则不配上生产.

对账三条（都是硬指标，不是"感觉差不多"）：
1. **参数**：每层混合器参数量与 SGC 同级（波场核只多一个 ``coef``）；
2. **每 token 计算**：都是"三个线性投影 + 一趟 FFT 卷积"，与序列长度
   无关的那部分（``D²``）占大头，长序列项是 ``D·log N``，同阶；
3. **实测量**：同一网格、同一 dim 的墙钟时间比值必须在可接受区间内
   （本机 CPU、单线程，只作为形状级证据；GPU 上另测）。

注意口径：SGC 的 3D 视觉版本是**三轴可分离**（三次 1D 卷积），波场核是
**一次 3D 频域乘法**。所以视频这个网格上波场核常常更快，不是因为偷工，
是因为少了两次 FFT 往返。
"""
from __future__ import annotations

import time
from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn

__all__ = ["mixer_params", "per_token_flops", "benchmark_mixers", "cost_table"]


def mixer_params(dim: int, kind: str, bases: int = 8, sgc_bases: int = 64,
                 local: int = 3) -> int:
    """单层混合器参数量（不含 FFN/adaLN，那部分两者相同）。"""
    if kind == "attention":
        return 4 * dim * dim + 4 * dim              # q/k/v/o + bias
    if kind == "sgc":
        return 3 * dim * dim + sgc_bases * dim + local * dim + dim
    if kind == "wave":
        return 3 * dim * dim + bases * dim + local * dim + dim
    raise ValueError(f"unknown kind {kind!r}")


def per_token_flops(dim: int, kind: str, ctx: int, bases: int = 8,
                    sgc_bases: int = 64, local: int = 3,
                    bases_used: int = 0) -> float:
    """每 token 前向乘加数（粗口径，用于同阶比较，不做逐算子精算）。"""
    proj = 3 * 2 * dim * dim                        # in/gate/out 三个投影
    if kind == "attention":
        # 每 token 与全部 ctx 个 token 打分 + 加权
        return proj + 4 * ctx * dim
    fft = 5 * 2 * dim * (ctx.bit_length())          # 一趟 FFT 正逆 + 乘
    if kind == "sgc":
        return proj + fft + 3 * 2 * dim * local + 2 * sgc_bases * dim
    if kind == "wave":
        # bases_used>0 表示推理期基裁剪（只累加 k 项，省的是"乘传递函数+累加"那段）
        k = bases_used if bases_used > 0 else bases
        return proj + fft + 3 * 2 * dim * local + 2 * k * dim
    raise ValueError(f"unknown kind {kind!r}")


def _timeit(fn, iters: int = 8) -> float:
    with torch.no_grad():
        fn()
        t0 = time.time()
        for _ in range(iters):
            fn()
    return (time.time() - t0) / iters * 1000        # ms


def benchmark_mixers(dim: int = 64, grid: Tuple[int, int, int] = (8, 16, 16),
                     bases: int = 8, sgc_bases: int = 64,
                     wave_topk: int = 0) -> Dict[str, Dict[str, float]]:
    """同一网格上 SGC-3D 与波场-3D 的参数/时间/FLOPs 对账。"""
    from .bidir import SpectralConv3D
    from .wave import SharedWaveBases, WaveFieldMixer

    sg = SpectralConv3D(dim, num_bases=sgc_bases, decay_max=(64.0, 64.0, 64.0),
                        local_kernel=3, norm="rmsnorm", eps=1e-6, residual=False)
    wv = WaveFieldMixer(dim, num_bases=bases, axes=3, bases=SharedWaveBases(bases, 3),
                        local_kernel=3, norm="rmsnorm", eps=1e-6, residual=False,
                        basis_topk=wave_topk)
    x = torch.randn((1,) + grid + (dim,))
    # SGC-3D 吃的是 (B, N, D) + grid；波场核吃 (B, *grid, D)。口径不同，必须分开传，
    # 否则会把 5 维张量喂给 1D 卷积路径，报"grid 不匹配 8 tokens"（踩过一次）。
    x_flat = x.reshape(1, -1, dim)

    n_tok = grid[0] * grid[1] * grid[2]
    wv.eval()                    # 基裁剪只在 eval 生效
    out = {}
    for name, mod, kind in (("sgc3d", sg, "sgc"), ("wave3d", wv, "wave")):
        call = ((lambda m=mod: m(x, grid)) if kind == "wave"
                else (lambda m=mod: m(x_flat, grid)))
        out[name] = {
            "params_m": sum(p.numel() for p in mod.parameters()) / 1e6,
            "ms": _timeit(call),
            "flops_per_token_k": per_token_flops(dim, kind, n_tok, bases,
                                                 sgc_bases,
                                                 bases_used=wv.active_bases()
                                                 if kind == "wave" else 0) / 1e3,
        }
    return out


def cost_table(dim: int = 64, ctx: int = 4096) -> Dict[str, Dict[str, float]]:
    """三种混合器在给定 dim/上下文下的成本表（参数 + 每 token FLOPs）。"""
    rows = {}
    for kind in ("attention", "sgc", "wave"):
        rows[kind] = {"params_m": mixer_params(dim, kind) / 1e6,
                      "flops_per_token_k": per_token_flops(dim, kind, ctx) / 1e3}
    return rows
