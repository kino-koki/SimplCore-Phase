# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""核 → 波基分解：TS2SC 迁移视觉/生成模型时，怎么把教师的卷积核装进波场核.

为什么需要它
------------
语言侧迁移可以逐位搬矩阵（q/k/v → in_proj），因为双方都是同一残差流上的
线性映射。视觉/扩散侧的教师是**卷积/注意力混着 adaLN**，搬矩阵只能得到一个
"看起来对"的线性层。波场核要的不是矩阵，是 ``(d, ρ, φ, s)`` 四个数一组的
波基参数——**没有对应的教师张量**。所以必须先把教师算子变成核，再把核分解
成波基：

1. 探针求核：给教师模块喂冲激/随机探针，取响应，得到一维（或二维）核；
2. 贪心分解：先取绝对值最大的若干**抽头（tap）**，把稀疏延迟吃掉；
   剩下的残差用**行波（reso）**基去拟合——扫描速度 ``d``、拟合衰减 ``ρ``、
   幅度 ``s``，谁降残差最多就选谁，迭代 ``num_reso`` 轮；
3. 报告 ``traveling_fraction``：残差里有多少能量是"**真的在动**"。
   这个数就是"该不该给这一层上波场核"的判据——文本层应当很低，
   视频层应当很高。

已知边界：整数抽头精确，非整数延迟只做相邻两格线性分摊；
一个 reso 基是一条无限回波梳，表达不了"单点远程查表"（那正是 tap 的活）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch

__all__ = ["WaveFit", "fit_taps", "fit_reso", "decompose_kernel",
           "traveling_fraction", "probe_kernel_1d"]


@dataclass
class WaveFit:
    taps: List[Tuple[int, float]] = field(default_factory=list)          # (lag, amp)
    reso: List[Tuple[float, float, float]] = field(default_factory=list)  # (speed, rho, amp)
    residual_energy: float = 0.0
    total_energy: float = 0.0
    traveling_energy: float = 0.0

    @property
    def traveling_fraction(self) -> float:
        return self.traveling_energy / self.total_energy if self.total_energy else 0.0

    @property
    def explained(self) -> float:
        if not self.total_energy:
            return 0.0
        return 1.0 - self.residual_energy / self.total_energy

    def describe(self) -> str:
        taps = ", ".join(f"{lag}:{amp:+.3f}" for lag, amp in self.taps) or "-"
        reso = ", ".join(f"d={d:.2f}/ρ={r:.2f}/s={a:+.3f}" for d, r, a in self.reso) or "-"
        return (f"explained={self.explained:.3f} traveling={self.traveling_fraction:.3f} "
                f"| taps[{taps}] | reso[{reso}]")


def fit_taps(kernel: torch.Tensor, k: int = 4) -> List[Tuple[int, float]]:
    """取绝对值最大的 k 个整数滞后当抽头（贪心，互不重叠）。"""
    if k <= 0:
        return []
    work = kernel.clone()
    taps: List[Tuple[int, float]] = []
    for _ in range(k):
        idx = int(work.abs().argmax())
        amp = float(work[idx])
        if abs(amp) < 1e-8:
            break
        taps.append((idx, amp))
        work[idx] = 0.0
    return taps


def _comb_column(speed: float, rho: float, n_max: int, length: int,
                 device, dtype) -> torch.Tensor:
    """一条 reso 基在滞后域的列：位置 d·n，幅度 ρ^n，带小数落格分摊。"""
    col = torch.zeros(length, device=device, dtype=dtype)
    n = torch.arange(n_max, device=device, dtype=dtype)
    pos = speed * n
    amp = rho ** n
    lo = torch.floor(pos).long()
    frac = pos - lo.float()
    keep = (pos >= 0) & (pos <= length - 1)
    col.scatter_add_(0, lo.clamp(0, length - 1), amp * (1 - frac) * keep)
    keep2 = (pos + 1 <= length - 1)
    col.scatter_add_(0, (lo + 1).clamp(0, length - 1), amp * frac * keep2)
    return col


def fit_reso(kernel: torch.Tensor, rho_grid: Sequence[float] = (0.2, 0.4, 0.6, 0.8, 0.9, 0.95),
             speed_grid: Optional[Sequence[float]] = None, length: Optional[int] = None,
             min_speed: float = 0.05, max_speed: float = 4.0, steps: int = 80
             ) -> Tuple[float, float, float]:
    """在给定核里找**最能解释它**的一条行波：返回 (speed, rho, amp)。"""
    L = length or kernel.numel()
    speed_grid = speed_grid or [min_speed + i * (max_speed - min_speed) / steps
                                for i in range(steps + 1)]
    best = (0.0, 0.0, 0.0, -1.0)          # speed, rho, amp, reduction
    for s in speed_grid:
        for rho in rho_grid:
            col = _comb_column(s, rho, n_max=min(L, int(L / max(s, 1e-3)) + 2),
                               length=L, device=kernel.device, dtype=kernel.dtype)
            denom = float((col * col).sum())
            if denom < 1e-9:
                continue
            amp = float((col * kernel).sum()) / denom
            resid = float(((amp * col - kernel) ** 2).sum())
            gain = float((kernel ** 2).sum()) - resid
            if gain > best[3]:
                best = (s, rho, amp, gain)
    return best[0], best[1], best[2]


def decompose_kernel(kernel: torch.Tensor, num_taps: int = 4, num_reso: int = 3,
                     **reso_kw) -> WaveFit:
    """贪心：先抽头、再逐条行波，直到用完配额或残差不再下降。"""
    kernel = kernel.reshape(-1).to(torch.float32)
    fit = WaveFit(total_energy=float((kernel ** 2).sum()))
    work = kernel.clone()

    for lag, amp in fit_taps(work, num_taps):
        work[lag] = 0.0
        fit.taps.append((lag, amp))

    for _ in range(num_reso):
        s, rho, amp = fit_reso(work, **reso_kw)
        if abs(amp) < 1e-6:
            break
        col = _comb_column(s, rho, n_max=min(work.numel(), int(work.numel() / max(s, 1e-3)) + 2),
                           length=work.numel(), device=work.device, dtype=work.dtype)
        before = float((work ** 2).sum())
        work = work - amp * col
        after = float((work ** 2).sum())
        fit.reso.append((s, rho, amp))
        fit.traveling_energy += max(0.0, before - after)
        if before - after < 1e-6 * max(1.0, fit.total_energy):
            fit.reso.pop()
            break

    fit.residual_energy = float((work ** 2).sum())
    return fit


def traveling_fraction(kernel: torch.Tensor, **kw) -> float:
    return decompose_kernel(kernel, **kw).traveling_fraction


@torch.no_grad()
def probe_kernel_1d(module, dim: int, length: int, lag_cut: Optional[int] = None,
                    seed: int = 0) -> torch.Tensor:
    """冲激探针求一维核：第 0 通道第一个 token 给 1，读输出的时序响应.

    只对**残差外、逐通道可行**的算子有意义（谱核 / 卷积 / 波场核）。
    注意力不是移不变的，探针得到的是"这一层的平均响应"，只能当参考，
    不能当核搬运——这一点在报告里必须说明。
    """
    gen = torch.Generator().manual_seed(seed)
    x = torch.zeros(1, length, dim)
    x[0, 0, 0] = 1.0
    y = module(x)
    h = y[0, :, 0] - x[0, :, 0]
    if lag_cut:
        h = h[:lag_cut]
    # 归一化到单位能量，便于跨层比较
    n = h.norm().clamp_min(1e-8)
    return h / n
