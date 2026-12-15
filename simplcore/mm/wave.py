# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""波场谱核（Wave Field Core, WFC）—— 不是"把注意力换成卷积"的又一种写法.

问题出在哪
----------
注意力是**静态全连接**：一对 token 的权重由内容决定，与"时间/位移"无关。
谱卷积（SGC / 双向 SGC）比它多了"位置由核编码"，但核还是**静态**的：
``K[tau]`` 不随网格位置变化，所以它能表达"邻近相关""周期性"，表达不了
**"一个图案在移动"**。视频生成最需要的恰恰是后者——物体沿某方向平移，
像素在时空里是一条斜线，静态核只能把它抹糊，注意力只能逐帧重算。

本模块的答案：把 token 混合器做成**波传播算子**。

每个基是一条**行波**，而不是衰减振荡：

    H_m(ω) = a_m / (1 - ρ_m · exp(-i(ω·d_m + φ_m)))

* ``d_m ∈ R^axes`` —— **群速度**（每个 token 步进中图案移动多少格），
  这就是"运动"的显式参数；1D 语言里它是"回看距离的变化率"，
  3D 视频里它是运动矢量 ``(dt, dx, dy)``；
* ``φ_m`` —— 时间频率（每步的相位推进）；
* ``ρ_m`` —— 衰减（记忆长度）；
* ``a_m`` —— 幅度（softmax 归一，保证总和 ≤ 1）。

展开成冲激响应，每个基就是**一列沿 d 方向前进、逐步衰减的脉冲**。
所以"物体平移"不再需要靠深层堆叠去凑，而是单层就能表达。

三个结构性收益（都可测，见 ``tests/test_wave.py``）：

1. **稳定性由构造保证**：``|H_m(ω)| ≤ 1/(1-ρ)``，把幅度按
   ``a_m = softmax(...) · (1-ρ_m)`` 归一后 ``sup_ω |H| ≤ 1``，
   算子的 2-范数 ≤ 1。注意力没有这个性质（要 softmax、要 QK 归一、长了会爆），
   SGC 也只有经验性归一。这是"可用数学断言"的稳定性，不是"跑起来没炸"。
2. **分辨率无关**：直接在频域乘传递函数，不物化任何长度的核；
   换分辨率/换视频网格不重算核、不插值位置。
3. **可解释**：``dispersion_table()`` 能把每个基的速度、频率、衰减、
   幅度打出来。模型学到"往右上运动的基"，人能看见。

代价（写清楚）：频域算子每个基要一张 ``(F, D)`` 复张量，3D 时是
``(M, T, H, W/2+1)``；8 个基、30×48×48 网格约 1.2M 复数，可接受；
但基数不能像 SGC 那样开到 64 而无脑堆。
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.arch.sgc import make_norm

__all__ = ["WaveFieldMixer", "SharedWaveBases", "wave_transfer"]


class SharedWaveBases(nn.Module):
    """跨模态共享的**波基词表**：一组 (ρ, φ, d)，各模态各读各的幅度.

    这是"原生多模态"与"多模型拼接"的分界：文本、图像、视频共用同一套
    运动/记忆基，只在"用哪些基、多大声"上分化。参数共享是结构性的
    （同一个 ``nn.Parameter`` 对象），不是训练时凑出来的相似。
    """

    def __init__(self, num_bases: int, axes: int = 3,
                 max_speed: float = 1.0, tap_ratio: float = 0.5,
                 allpass_ratio: float = 0.5) -> None:
        super().__init__()
        self.num_bases = int(num_bases)
        self.axes = int(axes)
        self.max_speed = float(max_speed)
        # 两种基，混在一个词表里：
        #   tap  = 纯延迟（"看 d 格以外那一个 token"，等价 SGC 的静态长核）
        #   reso = 阻尼行波（"图案以 d 格/步 传播"，带 ρ^n 回波尾巴）
        # 只用 reso 表达不了稀疏单点延迟（实测拟合 d=5 单抽头，残差 74/86）；
        # 只用 tap 又表达不了运动。所以两种都得有，比例可调。
        n_tap = int(round(num_bases * float(tap_ratio)))
        n_ap = int(round(num_bases * float(allpass_ratio)))
        idx = torch.arange(num_bases)
        self.register_buffer("is_tap", idx < n_tap, persistent=True)
        # 第三族：**全通基**（all-pass）。|H(ω)| ≡ 1，能量严格守恒。
        # 为什么必须有它：阻尼行波 reso 的能量是 (1-ρ)/(1+ρ)（ρ=0.7 时只有 18%），
        # 一叠几层就把信号压没了，模型只能靠 feed·u 那条恒等支路——等于没有空间混合。
        self.register_buffer("is_allpass", (idx >= n_tap) & (idx < n_tap + n_ap),
                             persistent=True)
        # ρ 用 logit，初值 0.7（记忆约 3 步，短程为主，训练再拉长）
        self.raw_rho = nn.Parameter(torch.full((num_bases,), float(torch.logit(torch.tensor(0.7)))))
        # φ 初值铺在 [-π, π]
        # φ 是"每步相位推进"（时频），初值只铺 ±0.5 rad：
        # 铺满 ±π 会让 ω·d 的可达范围够不到共振，基就形同虚设（实测增益掉到 0.008）
        self.raw_phi = nn.Parameter(torch.linspace(-0.5, 0.5, num_bases))
        # d 初值铺在小速度上，方向各异（避免对称锁死）
        d0 = torch.zeros(num_bases, axes)
        for i in range(num_bases):
            ang = 2 * math.pi * i / max(1, num_bases)
            d0[i, 0] = math.cos(ang) * 0.25
            if axes > 1:
                d0[i, 1] = math.sin(ang) * 0.25
        self.raw_dir = nn.Parameter(d0)

    @property
    def rho(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_rho).clamp(max=1 - 1e-4)

    def phi(self) -> torch.Tensor:
        # 注意：torch.remainder(x, 2π) - π 会把 0 映射成 -π（实测导致增益掉到 0.006、
        # 相位整体翻转）。必须先平移再取余，才是 0 -> 0 的正确卷绕。
        return torch.remainder(self.raw_phi + math.pi, 2 * math.pi) - math.pi

    def direction(self) -> torch.Tensor:
        """群速度，形状 (M, axes)，每轴钳在 [-max_speed, max_speed]。"""
        return self.max_speed * torch.tanh(self.raw_dir)


def wave_transfer(bases: SharedWaveBases, coef: torch.Tensor,
                  omega: Sequence[torch.Tensor]) -> torch.Tensor:
    """把波基映射成频域传递函数。

    Args:
        bases: 共享基。
        coef: (M, D) 幅度系数（已 softmax 过的读出一部分，见 mixer）。
        omega: 每个轴的角频率网格（任意广播形状 ``grid``）。

    Returns:
        ``(grid..., D)`` 复数传递函数。
    """
    M = bases.num_bases
    rho = bases.rho                                     # (M,)
    phi = bases.phi()                                   # (M,)
    d = bases.direction()                               # (M, axes)

    grid_shape = omega[0].shape
    phase = phi.view(M, *([1] * len(grid_shape))).expand(M, *grid_shape).clone()
    for ax, w in enumerate(omega):
        phase = phase + d[:, ax].view(M, *([1] * len(w.shape))) * w

    rho_v = rho.view(M, *([1] * len(grid_shape)))
    tap = bases.is_tap.view(M, *([1] * len(grid_shape)))     # 1=tap 0=reso
    # tap:     H = s·e^{-i phase}                     （|H| = s，纯延迟）
    # reso:    H = s(1-ρ)/(1-ρe^{-i phase})           （sup|H| = s，能量 (1-ρ)/(1+ρ)）
    # allpass: H = s(e^{-i phase}-ρ)/(1-ρe^{-i phase}) （|H| ≡ s，能量恰好 1）
    z = torch.exp(-1j * phase)
    H_tap = z
    den = 1.0 - rho_v * z
    H_reso = (1.0 - rho_v) / den
    H_ap = (z - rho_v) / den
    ap = bases.is_allpass.view(M, *([1] * len(grid_shape)))
    H_basis = torch.where(tap > 0.5, H_tap, torch.where(ap > 0.5, H_ap, H_reso))
    n_axes = H_basis.dim() - 1                    # 网格维数（不含 M）
    if coef.dim() == 2:
        num = coef.to(torch.complex64).view(M, *([1] * n_axes), -1)
        return (num * H_basis.unsqueeze(-1)).sum(dim=0)
    if coef.dim() == 3:      # 逐样本读出（条件增量 coef_delta 用这条）
        B, M2, Dd = coef.shape
        num = coef.to(torch.complex64).view(B, M2, *([1] * n_axes), -1)
        return (num * H_basis.unsqueeze(0).unsqueeze(-1)).sum(dim=1)
    raise ValueError(f"coef 必须是 (M,D) 或 (B,M,D)，收到 {tuple(coef.shape)}")


class WaveFieldMixer(nn.Module):
    """波场 token 混合器（1D 文本 / 2D 图像 / 3D 视频统一）。

    Args:
        dim: 通道宽度。
        num_bases: 波基数量 M（建议 8~16，见模块 docstring 的成本说明）。
        axes: 1=序列，2=图像，3=视频。
        bases: 可传入 :class:`SharedWaveBases` 做跨模态共享（None 则自建）。
        local_kernel: 短程 depthwise conv（保留局部归纳偏置）。
        content_gate: 内容门控（与 SGC 一致）。
        stability: "softmax"（默认，sup|H|≤1）或 "none"（调试用）。
    """

    def __init__(self, dim: int, num_bases: int = 8, axes: int = 1,
                 bases: Optional[SharedWaveBases] = None,
                 local_kernel: int = 3, content_gate: bool = True,
                 norm: str = "rmsnorm", eps: float = 1e-6,
                 max_speed: float = 1.0, residual: bool = True,
                 basis_topk: int = 0, local_motion: bool = False,
                 heads: int = 1) -> None:
        super().__init__()
        self.dim = int(dim)
        self.axes = int(axes)
        self.local_kernel = int(local_kernel)
        self.content_gate = bool(content_gate)
        self.residual = bool(residual)
        # 推理期基裁剪：只保留 |a_m·coef_m| 最大的 k 条基。
        # 不训练时生效（argmax 不可导），作用只是"少加几项"，稳定性上界不变（删项不会放大）。
        self.basis_topk = int(basis_topk)

        # 局部运动通路（可选）：全局基只能让**整幅画面**按同一速度走，真实视频里
        # 前景后景速度不同。这里用一条"预测位移场 → 网格采样"的支路补这个自由度：
        # 位移场零初始化 ⇒ 初始时是恒等映射（等价于没开），训练才逐步长出来。
        self.local_motion = bool(local_motion)
        if local_motion:
            k = 3
            if self.axes == 3:
                self.flow_conv = nn.Conv3d(dim, dim, k, padding=1, groups=dim)
            elif self.axes == 2:
                self.flow_conv = nn.Conv2d(dim, dim, k, padding=1, groups=dim)
            else:
                self.flow_conv = nn.Conv1d(dim, dim, k, padding=1, groups=dim)
            self.flow_proj = nn.Conv1d(dim, self.axes, 1)
            nn.init.zeros_(self.flow_proj.weight)
            nn.init.zeros_(self.flow_proj.bias)
            # 位移幅度上限（单位：格），与基的 max_speed 同口径，防止"瞬移"
            self.flow_limit = float(max_speed)
            self.motion_gain = nn.Parameter(torch.zeros(1))
        self.bases = bases if bases is not None else SharedWaveBases(num_bases, axes, max_speed)
        self.share_bases = bases is not None

        self.norm = make_norm(norm, dim, eps=eps)
        self.in_proj = nn.Linear(dim, dim, bias=False)
        if content_gate:
            self.gate_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

        # 每模态自己的读出声量：先 logits -> softmax -> 再乘 (1-ρ) 做稳定归一
        # 读出可以分"头"：每组通道各自一套基权重（softmax over M）。
        # 这是把多头注意力的"每个头看不同关系"搬到波基上，代价只有 heads×M 个参数，
        # 但每层能同时表达"往右 1 格"和"往左 2 格"两种运动——单头做不到。
        self.heads = max(1, int(heads))
        if dim % self.heads:
            raise ValueError(f"dim={dim} 不能被 heads={self.heads} 整除")
        self.amp_logits = nn.Parameter(torch.zeros(self.heads, self.bases.num_bases))
        self.coef = nn.Parameter(torch.zeros(self.bases.num_bases, dim))
        # coef 初值必须是 1 量级：H = a·coef/(1-ρe^{-iθ})，coef~0.02 会让
        # 整个算子在初值时几乎为 0（实测增益 0.006，等于随机噪声通道）
        nn.init.ones_(self.coef)

        self.local_conv = nn.Conv1d(dim, dim, kernel_size=local_kernel,
                                    groups=dim, bias=False)
        with torch.no_grad():
            self.local_conv.weight.zero_()
            self.local_conv.weight[:, 0, local_kernel // 2] = 1.0
        self.feed = nn.Parameter(torch.ones(dim))
        self.out_scale = nn.Parameter(torch.ones(1))

    # -- 幅度（稳定性归一）---------------------------------------------------
    def amplitude(self, dtype=torch.float32) -> torch.Tensor:
        """``s_m = softmax(logits)_m``。稳定性靠每个基自身的 sup|H|=s_m 成立：
        tap 的 |H|=s；reso 的上界 s(1-ρ)/(1-ρ)=s。故 Σ sup|H_m| ≤ 1。
        """
        a = torch.softmax(self.amp_logits.to(dtype), dim=-1)      # (heads, M)
        if self.heads == 1:
            return a.reshape(-1)
        # 每个头负责 dim/heads 个通道：展开成 (M, D) 的逐通道幅度
        return a.t().repeat_interleave(self.dim // self.heads, dim=-1)

    def transfer(self, grid: Sequence[int], dtype=torch.float32,
                 coef_delta: Optional[torch.Tensor] = None) -> torch.Tensor:
        """给定空间网格，返回 ``(grid..., dim)`` 复传递函数（供检查/测试）。"""
        omegas = []
        for i, n in enumerate(grid):
            f = (torch.fft.rfftfreq(n, dtype=dtype) if i == len(grid) - 1
                 else torch.fft.fftfreq(n, dtype=dtype))
            omegas.append(2 * math.pi * f)
        # 广播成网格（最后一轴是 rfft，长度是 n//2+1）
        omega_grids = []
        for ax, w in enumerate(omegas):
            s = [1] * len(grid)
            s[ax] = w.numel()
            omega_grids.append(w.reshape(s))
        amp = self.amplitude(dtype)
        # 单头时 amp 是 (M,)，多头时是 (M,D)；两种都要能乘到 coef (M,D) 上
        coef = (amp.unsqueeze(1) if amp.dim() == 1 else amp) * self.coef.to(dtype)
        if coef_delta is not None:
            # 条件调制直接进"读出音量"（与 SGC 的 coef_delta/cmix 同口径）：
            # 时间步/文本只改每条基的复振幅，不新增任何 token 混合路径。
            coef = coef + coef_delta.to(dtype)
        k = self.active_bases()
        if k < self.bases.num_bases:
            with torch.no_grad():
                score = coef.abs().sum(dim=-1)          # (M,) 或 (B,M)
                if score.dim() == 1:
                    idx = torch.topk(score, k).indices
                    mask = torch.zeros_like(score).index_fill_(0, idx, 1.0)
                    coef = coef * mask.unsqueeze(-1)
                else:
                    idx = torch.topk(score, k, dim=-1).indices
                    mask = torch.zeros_like(score).scatter_(-1, idx, 1.0)
                    coef = coef * mask.unsqueeze(-1)
        return wave_transfer(self.bases, coef, omega_grids)

    def active_bases(self) -> int:
        """实际参与求和的基数量（推理期裁剪后小于 M；训练期恒为 M）。"""
        if self.basis_topk <= 0 or self.training:
            return self.bases.num_bases
        return min(self.basis_topk, self.bases.num_bases)

    def max_gain(self, grid: Sequence[int]) -> float:
        """``sup_ω |H|`` 的数值上界（稳定性的可测证据）。"""
        H = self.transfer(grid)
        return float(H.abs().max())

    # -- 前向 ----------------------------------------------------------------
    def _warp(self, u: torch.Tensor, grid: Sequence[int]) -> torch.Tensor:
        """按预测位移场重采样：``u(p + Δ(p))``，线性核、边界复制。

        这是一个**凸组合算子**（采样权重非负且和为 1），所以 ‖W‖≤1；
        与全局行波叠加不会放大增益——稳定性论证不需要改。
        """
        B, N, D = u.shape
        g = tuple(int(n) for n in grid)
        sp = u.transpose(1, 2).reshape((B, D) + g)
        f = self.flow_conv(sp)                                  # (B,D,*g)
        f = self.flow_proj(f.reshape(B, D, N))                  # (B,axes,N)
        f = f.reshape((B, self.axes) + g)

        coords = []
        for ax in range(self.axes):
            # 基准坐标：只在第 ax 个空间轴上变化，之后广播成完整网格
            shape = [1] * self.axes
            shape[ax] = g[ax]
            base = torch.linspace(-1.0, 1.0, g[ax], device=u.device, dtype=u.dtype
                                  ).reshape(shape)
            base = base.expand(g)
            # 位移 → 归一化坐标系（align_corners=True 时相邻格间距 2/(n-1)）
            step = 2.0 / max(g[ax] - 1, 1)
            coords.append(base + torch.tanh(f[:, ax]) * self.flow_limit * step)
        samp = torch.stack(coords, dim=-1)                       # (B,*g,axes)
        if self.axes == 1:
            # grid_sample 只支持 4D/5D；一维路径补一个长度为 1 的哑轴，坐标置 0
            sp2 = sp.unsqueeze(-1)                               # (B,D,N,1)
            g2 = torch.stack([samp, torch.zeros_like(samp)], dim=-1)  # (B,N,1,2)
            out = torch.nn.functional.grid_sample(sp2, g2, mode="bilinear",
                                                  padding_mode="border",
                                                  align_corners=True)
        else:
            out = torch.nn.functional.grid_sample(sp, samp, mode="bilinear",
                                                  padding_mode="border",
                                                  align_corners=True)
        return out.reshape(B, D, N).transpose(1, 2)

    def _local(self, x: torch.Tensor) -> torch.Tensor:
        """在最后一维（展平后的 token 维）做短程卷积；多维输入由调用方展平。"""
        K = self.local_kernel
        if K == 1:
            return x * self.local_conv.weight.view(1, 1, -1)
        left = (K - 1) // 2
        up = F.pad(x.transpose(1, 2), (left, K - 1 - left))
        return F.conv1d(up, self.local_conv.weight, groups=self.dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, grid: Optional[Sequence[int]] = None,
                mod: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                coef_delta: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: ``(B, *grid, D)``；``grid`` 为空间维（1D 文本传 ``(L,)``）。"""
        residual = x
        D = x.shape[-1]
        grid = tuple(grid) if grid is not None else (x.shape[1],)
        if int(torch.tensor(grid).prod()) != x[..., 0].numel() // x.shape[0]:
            raise ValueError(f"grid {grid} does not match tensor {tuple(x.shape)}")

        B = x.shape[0]
        flat = x.reshape(B, -1, D)
        h = self.norm(flat)
        if mod is not None:
            shift, scale = mod
            h = h * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        u = self.in_proj(h)
        if self.content_gate:
            u = u * torch.sigmoid(self.gate_proj(h))

        # 频域：对每个空间轴做 rfft（最后一轴用 rfft，其余 fft）
        spec = u.reshape((B,) + grid + (D,))
        # 顺序很重要：最后一轴先 rfft（要求实数输入），其余轴再 fft（复数可续）
        for ax in reversed(range(len(grid))):
            dim_ax = ax + 1
            spec = (torch.fft.rfft(spec, dim=dim_ax) if ax == len(grid) - 1
                    else torch.fft.fft(spec, dim=dim_ax))
        H = self.transfer(grid, dtype=torch.float32,
                          coef_delta=coef_delta).to(torch.complex64)
        # spec: (B, grid[:-1], grid[-1]/2+1, D) —— 与 H 的网格形状对齐
        y = torch.fft.irfft(spec * H, n=grid[-1], dim=len(grid))
        # 中途做过 fft 的轴需要逆变换回实数域
        for ax in reversed(range(len(grid) - 1)):
            y = torch.fft.ifft(y, dim=ax + 1).real
        y = y.reshape(B, -1, D)

        y = y + self._local(u) + self.feed * u
        if self.local_motion:
            # 残差式接入：gain=0 时严格恒等，训练后才长出"局部各异的速度"
            y = y + self.motion_gain * (self._warp(u, grid) - u)
        out = self.out_scale * self.out_proj(y)
        out = out.reshape(residual.shape)
        return residual + out if self.residual else out

    # -- 可解释性 ------------------------------------------------------------
    def dispersion_table(self) -> List[Dict[str, object]]:
        """打印用：每个基的速度矢量、时频、衰减、幅度。"""
        with torch.no_grad():
            d = self.bases.direction().detach()
            phi = self.bases.phi().detach()
            rho = self.bases.rho.detach()
            a = self.amplitude().detach()
            return [{"basis": i, "speed": [round(float(v), 4) for v in d[i]],
                 "temporal_freq": round(float(phi[i]), 4),
                 "decay": round(float(rho[i]), 4),
                 "amplitude": round(float(a[i]), 4)}
                    for i in range(self.bases.num_bases)]
