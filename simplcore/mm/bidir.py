# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""双向（非因果）谱卷积 —— 扩散 / 视觉塔 / 视频 DiT 的 token 混合器.

为什么需要它
------------
``simplcore.core.arch.sgc`` 的核是**单边因果**的：
``K[tau] = sum_m coef[m,d] * rho^tau * sin((tau+1) theta)``，只允许 ``tau >= 0``。
因果性是自回归语言模型的硬约束，但以下三类模型**不是自回归**的：

* 视频 / 图像扩散 DiT（MiniMax-H3、SenseNova-U1.6）：一个 latent 网格内
  所有 token 同时被去噪，必须能看左右两边；
* 视觉编码器（ViT 塔）：图像 patch 之间没有先后；
* 原生多模态文本模型里的**视觉段**：图像 token 之间要双向，文本段仍要因果。

本模块给出同一套振荡基参数化的**双边**版本：

    K[tau] = sum_m coef[m,d] * rho^|tau| * sin((|tau|+1) theta),   tau in [-(L-1), L-1]

三个必须守住的等式（单测 ``tests/test_mm.py`` 逐条核对）：

1. **精确性**：``fft_full_conv`` 与朴素 O(L^2) 双边卷积在 float64 下相对误差 < 1e-12；
2. **长度无关归一化**：双边核的无限长能量有闭式
   ``E_two = 2*E_causal - sin^2(theta)``，归一化后注入幅度不随 L 膨胀
   （与因果版 ``_psi_l2_inv`` 同一纪律）；
3. **分段隔离**：``SegmentBidirectionalConv`` 在段边界硬切，视觉段的双向
   感受野**不跨进**文本段（否则等于偷看未来 token）。

复杂度：训练 O(L log L)（FFT 线性卷积，零填充到 ``>= 3L-2`` 消除环绕）；
扩散没有流式需求，因此**不提供** IIR 递推形式 —— 这是与因果 SGC 的唯一能力差异，
写在这里以免被误认为"双向也能 O(1) 流式"。
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.arch.sgc import make_norm

__all__ = [
    "fft_full_conv",
    "sym_kernel_energy",
    "SpectralBidirectionalConv",
    "SegmentBidirectionalConv",
    "SpectralConv3D",
]


# ----------------------------------------------------------------------------
# FFT helpers
# ----------------------------------------------------------------------------
def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def fft_full_conv(u: torch.Tensor, kernel: torch.Tensor,
                  fft_dtype: Optional[torch.dtype] = torch.float32) -> torch.Tensor:
    """双边（full / non-causal）深度卷积，``O(L log L)``，无截断。

    ``y[b, t, d] = sum_{tau=-(L-1)}^{L-1} kernel[tau + L - 1, d] * u[b, t - tau, d]``
    越界位置按零处理（与 ``F.conv1d(padding=L-1)`` 同语义）。

    Args:
        u: (B, L, D) 输入。
        kernel: (2L-1, D) 核，第 j 行对应 lag ``j - (L-1)``。
        fft_dtype: 变换精度；默认 float32（bf16 直接做 FFT 会丢有效位）。

    对齐细节（这里错过一次，写清楚）：FFT 做的是**循环**卷积，
    ``y[i] = sum_j u[j] k[(i-j) mod n]``。核数组是从 lag ``-(L-1)`` 开始的，
    必须把它"绕回"到缓冲区尾部（负 lag 放在 ``[n-(L-1), n-1]``），
    才能让 ``y[:L]`` 直接就是 t=0..L-1 的正确输出。
    """
    B, L, D = u.shape
    if kernel.shape[0] != 2 * L - 1:
        raise ValueError(f"kernel must be (2L-1, D) = ({2 * L - 1}, D), "
                         f"got {tuple(kernel.shape)}")
    work = fft_dtype if fft_dtype is not None else torch.float32
    n = _next_pow2(3 * L - 2)
    kw = kernel.to(work)
    kpad = torch.zeros(n, kw.shape[-1], device=kw.device, dtype=kw.dtype)
    kpad[:L] = kw[L - 1:]                     # lag 0..L-1
    if L > 1:
        kpad[n - (L - 1):] = kw[:L - 1]       # lag -(L-1)..-1
    cX = torch.fft.rfft(u.to(work), n=n, dim=1)          # (B, n//2+1, D)
    cK = torch.fft.rfft(kpad, n=n, dim=0).unsqueeze(0)   # (1, n//2+1, D)
    if cK.shape[-1] != D:                                # 允许 (2L-1, 1) 广播
        cK = cK.expand(-1, -1, D)
    y = torch.fft.irfft(cX * cK, n=n, dim=1)[:, :L, :]
    return y.to(u.dtype)


def sym_kernel_energy(rho: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """双边核单基的无限长 L2 能量（闭式，与 L 无关），shape (M,)。

    因果单边能量（``sgc._psi_l2_inv`` 用同一式子）::

        E_c[theta] = 1/2/(1-z) - 1/2 (cos2θ - z)/(1 - 2 z cos2θ + z^2),  z = rho^2

    双边把 ``tau >= 0`` 的部分镜像到 ``tau < 0``，唯 ``tau = 0`` 不重复::

        E_two = sin^2(theta) + 2 * (E_c - sin^2(theta)) = 2 E_c - sin^2(theta)

    这个闭式让双边核也能"单位能量归一"——否则慢基在长网格上注入幅度随 L 膨胀，
    扩散训练会直接发散（因果版踩过同一个坑，见 ``kernel_norm`` 参数注释）。
    """
    z = (rho * rho).clamp(max=1.0 - 1e-7)
    c2 = torch.cos(2.0 * theta)
    denom = (1.0 - 2.0 * z * c2 + z * z).clamp_min(1e-12)
    e_c = 0.5 / (1.0 - z) - 0.5 * (c2 - z) / denom
    return (2.0 * e_c - torch.sin(theta) ** 2).clamp_min(1e-8)


# ----------------------------------------------------------------------------
# Bidirectional mixer
# ----------------------------------------------------------------------------
class SpectralBidirectionalConv(nn.Module):
    """双向谱卷积 mixer：``x + out_scale * out_proj(long + local + inst)``.

    与因果 SGC 的差别只有三处，其余（内容门控、短程 depthwise conv、
    瞬时对角项、残差、归一化）逐项对齐，便于迁移时一一映射：

    ==============  =====================  =====================
    位置             因果 SGC               双向（本类）
    ==============  =====================  =====================
    核支撑           tau >= 0               tau in [-(L-1), L-1]
    核形状           rho^tau                rho^|tau|
    能量归一         单边闭式               双边闭式（sym_kernel_energy）
    ==============  =====================  =====================

    Args:
        dim: 通道宽度 D。
        num_bases: 振荡基数量 M。
        decay_max: 最慢基的衰减尺度（rho 初始化用）。
        local_kernel: 短程 depthwise conv 宽度 K（双边 padding=K//2）。
        content_gate: 输入相关门控 ``u = W_in h * sigmoid(W_g h)``。
        kernel_norm: "analytic_l2"（默认，推荐）或 "none"。
        norm: "rmsnorm" / "layernorm"。
    """

    def __init__(
        self,
        dim: int,
        num_bases: int = 64,
        decay_max: float = 4096.0,
        local_kernel: int = 4,
        content_gate: bool = True,
        kernel_norm: str = "analytic_l2",
        norm: str = "rmsnorm",
        eps: float = 1e-6,
        fft_dtype: Optional[torch.dtype] = torch.float32,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_bases = int(num_bases)
        self.decay_max = float(decay_max)
        self.local_kernel = int(local_kernel)
        self.content_gate = bool(content_gate)
        self.kernel_norm = str(kernel_norm)
        self.fft_dtype = fft_dtype
        self.eps = float(eps)
        self.residual = bool(residual)

        self.norm = make_norm(norm, dim, eps=eps)
        self.in_proj = nn.Linear(dim, dim, bias=False)
        if content_gate:
            self.gate_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

        # 振荡基参数化：与 SGC 同构（rho 走 sigmoid，theta 走 sigmoid*pi），
        # 只是初始化时 theta 覆盖 [π/decay_max, π] 的 log 频率网格（最慢基
        # 的周期与 decay_max 配对），这样迁移时可与因果 checkpoint 共用网格。
        self.raw_rho = nn.Parameter(torch.zeros(num_bases))
        self.raw_theta = nn.Parameter(torch.zeros(num_bases))
        self.coef = nn.Parameter(torch.zeros(num_bases, dim))
        self._theta_floor = min(1e-3, math.pi / max(float(decay_max), 1.0))
        self._init_grid()

        self.local_conv = nn.Conv1d(dim, dim, kernel_size=local_kernel,
                                    groups=dim, bias=False)
        with torch.no_grad():
            self.local_conv.weight.zero_()
            self.local_conv.weight[:, 0, local_kernel // 2] = 1.0   # 恒等起步
        self.feed = nn.Parameter(torch.ones(dim))
        self.out_scale = nn.Parameter(torch.ones(1))

    def _init_grid(self) -> None:
        """log 频率网格 + 衰减配对：theta_m 由慢到快，rho_m 与周期同尺度。"""
        with torch.no_grad():
            m = self.num_bases
            idx = torch.arange(m, dtype=torch.float32)
            theta = math.pi / self.decay_max * (self.decay_max ** (idx / max(m - 1, 1)))
            theta = theta.clamp(self._theta_floor + 1e-6, math.pi - 1e-3)
            # sigmoid 反函数初始化 raw_theta：theta = sigmoid(raw)*pi
            self.raw_theta.copy_(torch.logit((theta / math.pi).clamp(1e-4, 1 - 1e-4)))
            # 慢基（theta 小）配长衰减：rho = exp(-theta)
            rho = torch.exp(-theta).clamp(1e-6, 1.0 - 1e-6)
            self.raw_rho.copy_(torch.logit(rho.clamp(1e-4, 1 - 1e-4)))
            # coef 小随机（零初始化会让 long 分支起步全零、对称性锁死）
            self.coef.normal_(0.0, 0.02)

    # -- parameters ----------------------------------------------------------
    def oscillator_params(self) -> Tuple[torch.Tensor, torch.Tensor]:
        rho = torch.sigmoid(self.raw_rho).clamp(max=1.0 - 1e-6)
        theta = (torch.sigmoid(self.raw_theta) * math.pi).clamp(
            self._theta_floor, math.pi - 1e-3)
        return rho, theta

    def _coef_eff(self, dtype) -> torch.Tensor:
        c = self.coef.to(dtype)
        if self.kernel_norm == "none":
            return c
        rho, theta = self.oscillator_params()
        inv = torch.rsqrt(sym_kernel_energy(rho.to(dtype), theta.to(dtype)))
        return c * inv.unsqueeze(1)

    def build_kernel(self, length: int, device=None, dtype=None) -> torch.Tensor:
        """双边核 ``(2L-1, D)``，第 j 行 = lag ``j-(L-1)``。"""
        rho, theta = self.oscillator_params()
        device = device or self.coef.device
        dtype = dtype or self.coef.dtype
        lag = torch.arange(-(length - 1), length, device=device,
                           dtype=dtype).unsqueeze(0)                  # (1, 2L-1)
        psi = (torch.exp(torch.log(rho.to(dtype)).unsqueeze(1) * lag.abs())
               * torch.sin((lag.abs() + 1.0) * theta.to(dtype).unsqueeze(1)))
        return (self._coef_eff(dtype).t() @ psi).t().contiguous()      # (2L-1, D)

    # -- forward -------------------------------------------------------------
    def _local(self, u: torch.Tensor) -> torch.Tensor:
        K = self.local_kernel
        if K == 1:
            return u * self.local_conv.weight.view(1, 1, -1)
        left = (K - 1) // 2                 # 总 padding = K-1 才保持长度 L
        right = K - 1 - left
        up = F.pad(u.transpose(1, 2), (left, right))
        return F.conv1d(up, self.local_conv.weight, groups=self.dim).transpose(1, 2)

    def forward(self, x: torch.Tensor,
                coef_delta: Optional[torch.Tensor] = None,
                mod: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        """x: (B, L, D) → (B, L, D)。

        ``coef_delta``（可选, (M, D) 或 (B, M, D)）是**条件调制的核读出偏移**：
        文本/时间步条件由此进入卷积核本身，而不是走 QKV 打分——这是
        SGC 原生替代 cross-attention 的接口（见 ``modulation.SpectralCondMixer``）。
        """
        residual = x
        B, L, D = x.shape
        h = self.norm(x)
        if mod is not None:
            shift, scale = mod
            h = h * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        u = self.in_proj(h)
        if self.content_gate:
            u = u * torch.sigmoid(self.gate_proj(h))

        kernel = self.build_kernel(L, device=u.device, dtype=u.dtype)
        if coef_delta is not None:
            rho, theta = self.oscillator_params()
            lag = torch.arange(-(L - 1), L, device=u.device, dtype=u.dtype).unsqueeze(0)
            psi = (torch.exp(torch.log(rho.to(u.dtype)).unsqueeze(1) * lag.abs())
                   * torch.sin((lag.abs() + 1.0) * theta.to(u.dtype).unsqueeze(1)))
            if coef_delta.dim() != 2:
                raise ValueError("coef_delta must be (M, D); per-sample conditioning "
                                 "goes through SpectralCondMixer, not this path")
            kernel = kernel + (coef_delta.to(u.dtype).t() @ psi).t()
        long = fft_full_conv(u, kernel, self.fft_dtype)
        local = self._local(u)
        y = long + local + self.feed * u
        out = self.out_scale * self.out_proj(y)
        return residual + out if self.residual else out

    def extra_repr(self) -> str:
        return (f"dim={self.dim}, M={self.num_bases}, K={self.local_kernel}, "
                f"norm={self.kernel_norm}, gate={self.content_gate}")


class SegmentBidirectionalConv(SpectralBidirectionalConv):
    """**分段**双向谱卷积：每段内部双向，段间严格隔离。

    用于原生多模态文本模型：图像 / 视频 token 段内部双向（看得见整张图），
    但视觉段的感受野**不能跨进**后面的文本段，否则自回归 LM 在预训练时就
    偷看了未来答案。实现是"按段切 -> 段内双向 -> 拼回"，段长度不齐时逐段做。

    ``segments`` 形如 ``[(start, end), ...]``（左闭右开，覆盖整条序列）；段内
    双向卷积的核按**段长**物化，因此长短段各自精确，不做任何截断。
    """

    def forward(self, x: torch.Tensor,
                segments: Optional[Sequence[Tuple[int, int]]] = None) -> torch.Tensor:
        B, L, D = x.shape
        if not segments:
            segments = [(0, L)]
        out = torch.empty_like(x)
        for start, end in segments:
            if end <= start:
                continue
            out[:, start:end] = super().forward(x[:, start:end])
        return out


class SpectralConv3D(nn.Module):
    """三维**可分离**谱卷积：沿 T / H / W 三个轴各做一次双边一维谱卷积再相加。

    为什么这样替代 3D 注意力（MiniMax-H3 用 3D MM-RoPE + 全注意力）
    ---------------------------------------------------------------
    全注意力在 ``T·H·W`` 个 latent token 上是 O(N^2)，2K/15s 的视频网格
    直接不可行（这也是 H3 必须上 8 路序列并行的原因）。SGC 的替代方案不是
    "把 3D 注意力近似成一个大卷积"，而是**轴分解**：三个轴各自一条长核

        y[t,h,w] = conv_t(u)[t,h,w] + conv_h(u)[t,h,w] + conv_w(u)[t,h,w]

    这与 SGC 的"位置由核编码、无位置表"完全一致：轴的先后顺序由各自的
    kernel 相位表达，不需要 MM-RoPE。复杂度 O(N log max(T,H,W))，
    参数只有 O((M_t+M_h+M_w)·D)。

    诚实边界：轴分解表达不了"联合的时空斜向依赖"（例如物体沿对角线运动），
    这类依赖要靠堆叠层数 + FFN 的通道混合间接表达。文档里写明，不吹成等价。
    """

    def __init__(
        self,
        dim: int,
        num_bases: int = 32,
        decay_max: Tuple[float, float, float] = (64.0, 64.0, 64.0),
        local_kernel: int = 3,
        content_gate: bool = True,
        kernel_norm: str = "analytic_l2",
        norm: str = "rmsnorm",
        eps: float = 1e-6,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.residual = bool(residual)
        self.norm = make_norm(norm, dim, eps=eps)
        self.in_proj = nn.Linear(dim, dim, bias=False)
        self.gate_proj = nn.Linear(dim, dim, bias=False) if content_gate else None
        self.out_proj = nn.Linear(dim, dim, bias=False)
        # 三个轴各一套独立核（共享投影，省参数）
        self.axes = nn.ModuleList([
            _AxisSpectralConv(dim, num_bases, decay_max[i], local_kernel,
                              kernel_norm)
            for i in range(3)
        ])
        self.feed = nn.Parameter(torch.ones(dim))
        self.out_scale = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor, grid: Tuple[int, int, int],
                mod: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        """x: (B, T*H*W, D)；``grid = (T, H, W)``。"""
        residual = x
        T, H, W = grid
        if T * H * W != x.shape[1]:
            raise ValueError(f"grid {grid} does not match {x.shape[1]} tokens")
        h = self.norm(x)
        if mod is not None:
            shift, scale = mod
            h = h * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        u = self.in_proj(h)
        if self.gate_proj is not None:
            u = u * torch.sigmoid(self.gate_proj(h))
        y = self.feed * u
        y = y + self.axes[0](u, grid, axis=0)
        y = y + self.axes[1](u, grid, axis=1)
        y = y + self.axes[2](u, grid, axis=2)
        out = self.out_scale * self.out_proj(y)
        return residual + out if self.residual else out


class _AxisSpectralConv(nn.Module):
    """单轴双边谱卷积（内部件）：核沿该轴物化，其余轴展平成通道。"""

    def __init__(self, dim: int, num_bases: int, decay_max: float,
                 local_kernel: int, kernel_norm: str) -> None:
        super().__init__()
        self.dim = dim
        self.local_kernel = local_kernel
        self.kernel_norm = kernel_norm
        std = 0.02
        self.raw_rho = nn.Parameter(torch.zeros(num_bases))
        self.raw_theta = nn.Parameter(torch.zeros(num_bases))
        self.coef = nn.Parameter(torch.zeros(num_bases, dim))
        self.local_conv = nn.Conv1d(dim, dim, kernel_size=local_kernel,
                                    groups=dim, bias=False)
        with torch.no_grad():
            m = num_bases
            idx = torch.arange(m, dtype=torch.float32)
            theta = math.pi / decay_max * (decay_max ** (idx / max(m - 1, 1)))
            theta = theta.clamp(1e-3, math.pi - 1e-3)
            self.raw_theta.copy_(torch.logit((theta / math.pi).clamp(1e-4, 1 - 1e-4)))
            rho = torch.exp(-theta).clamp(1e-6, 1 - 1e-6)
            self.raw_rho.copy_(torch.logit(rho.clamp(1e-4, 1 - 1e-4)))
            self.coef.normal_(0.0, std)
            self.local_conv.weight.zero_()
            self.local_conv.weight[:, 0, local_kernel // 2] = 1.0
        self._theta_floor = 1e-3

    def _kernel(self, length: int, dtype) -> torch.Tensor:
        rho = torch.sigmoid(self.raw_rho).clamp(max=1.0 - 1e-6).to(dtype)
        theta = (torch.sigmoid(self.raw_theta) * math.pi).clamp(
            self._theta_floor, math.pi - 1e-3).to(dtype)
        c = self.coef.to(dtype)
        if self.kernel_norm != "none":
            c = c * torch.rsqrt(sym_kernel_energy(rho, theta)).unsqueeze(1)
        lag = torch.arange(-(length - 1), length, device=c.device, dtype=dtype).unsqueeze(0)
        psi = (torch.exp(torch.log(rho).unsqueeze(1) * lag.abs())
               * torch.sin((lag.abs() + 1.0) * theta.unsqueeze(1)))
        return (c.t() @ psi).t()

    def forward(self, u: torch.Tensor, grid: Tuple[int, int, int], axis: int) -> torch.Tensor:
        T, H, W = grid
        shape = (u.shape[0], T, H, W, u.shape[-1])
        v = u.reshape(shape)
        # 把目标轴移到 dim=1，其余轴并入"通道组"
        v = v.movedim(axis + 1, 1)
        L = v.shape[1]
        rest = v.shape[2] * v.shape[3]
        vv = v.reshape(v.shape[0], L, rest * self.dim)
        kernel = self._kernel(L, vv.dtype)                      # (2L-1, dim)
        kernel = kernel.unsqueeze(1).expand(-1, rest, -1).reshape(2 * L - 1, rest * self.dim)
        y = fft_full_conv(vv, kernel, torch.float32)
        # 短程项（同轴 depthwise）：权重按通道组复制，保持逐通道语义
        left = (self.local_kernel - 1) // 2
        w = self.local_conv.weight.repeat(rest, 1, 1)
        yl = F.conv1d(F.pad(vv.transpose(1, 2),
                            (left, self.local_kernel - 1 - left)), w,
                      groups=rest * self.dim).transpose(1, 2)
        y = y + yl
        y = y.reshape(v.shape[0], L, v.shape[2], v.shape[3], self.dim).movedim(1, axis + 1)
        return y.reshape(u.shape)
