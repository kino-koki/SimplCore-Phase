# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""波场核（WFC）守护测试：运动可测、稳定可证、可解释、跨模态共享.

每条都对应 ``wave.py`` docstring 里的断言，不许口头成立。
"""
from __future__ import annotations

import math

import torch

from simplcore.mm.wave import SharedWaveBases, WaveFieldMixer


def _pure_mixer(axes=1, speed=(), rho=0.85, dim=8, tap_ratio=0.0):
    """只有 1 个基、无门控/无短程/无瞬时项的纯波场算子（可解析检验）。

    ``tap_ratio=0`` 强制用 reso 基（阻尼行波），才能看到"运动"。"""
    bases = SharedWaveBases(1, axes=axes, max_speed=4.0, tap_ratio=tap_ratio)
    with torch.no_grad():
        bases.raw_rho.fill_(float(torch.logit(torch.tensor(rho))))
        bases.raw_phi.zero_()
        bases.raw_dir.zero_()
        for i, v in enumerate(speed):
            bases.raw_dir[0, i] = math.atanh(min(0.99, v / 4.0))
    m = WaveFieldMixer(dim, num_bases=1, axes=axes, bases=bases, local_kernel=1,
                       content_gate=False, residual=False)
    with torch.no_grad():
        m.coef.zero_(); m.coef[:, 0] = 1.0
        m.amp_logits.zero_()
        m.feed.zero_(); m.local_conv.weight.zero_()
        m.in_proj.weight.copy_(torch.eye(dim)); m.out_proj.weight.copy_(torch.eye(dim))
        m.out_scale.fill_(1.0)
    return m


def test_group_velocity_shows_up_as_comb_spacing():
    """d=2 ⇒ 冲激响应是间隔 2 的脉冲串（"物体每步走 2 格"的离散证据）。"""
    m = _pure_mixer(speed=(2.0,), rho=0.85)
    x = torch.zeros(1, 32, 8); x[0, 0, 0] = 1.0
    y = m(x, grid=(32,))[0, :, 0]
    assert y[1].abs() < y[2].abs() / 5, (float(y[1]), float(y[2]))
    assert y[2].abs() > 0.05 and y[4].abs() > 0.02 and y[6].abs() > 0.005
    # 奇数位应几乎为零（能量只落在 d 的整数倍上）
    odd = sum(float(y[i].abs()) for i in (1, 3, 5, 7))
    even = sum(float(y[i].abs()) for i in (2, 4, 6, 8))
    assert odd < 0.2 * even, (odd, even)


def test_phase_slope_equals_group_delay():
    """传递函数相位斜率（群延迟）随 d 变号/变大小 —— d 是传播参数，不是滤波器增益。"""
    def slope(d):
        m = _pure_mixer(speed=(d,), rho=0.7)
        with torch.no_grad():
            H = m.transfer((256,))[:, 0]
            w = 2 * math.pi * torch.fft.rfftfreq(256)
            ph = torch.angle(H[:8])                       # 低频段，无卷绕
            dw = (w[1:8] - w[0]).clamp_min(1e-9)
            return float(torch.median(-(ph[1:8] - ph[0]) / dw))
    s_pos = slope(1.0)
    s_neg = slope(-1.0)
    assert s_pos > 1.0 and s_neg < -1.0, (s_pos, s_neg)
    assert abs(abs(s_pos) - abs(s_neg)) < 1e-3


def test_stability_bound_is_one():
    """sup_ω |H| ≤ 1：幅度按 softmax·(1-ρ) 归一后的解析结论，数值验证。"""
    torch.manual_seed(0)
    m = WaveFieldMixer(8, num_bases=6, axes=1)
    for grid in [(16,), (64,), (256,)]:
        g = m.max_gain(grid)
        assert g <= 1.0 + 1e-5, (grid, g)
    # 单基时共振点增益上限恰为 1（幅度=a/(1-ρ)=softmax=1），证明不是靠"压成 0"
    assert WaveFieldMixer(8, num_bases=1, axes=1).max_gain((512,)) > 0.9
    with torch.no_grad():
        m.amp_logits.add_(3.0)             # 强行放大，性质仍成立
    assert m.max_gain((64,)) <= 1.0 + 1e-5


def test_long_horizon_energy_does_not_explode():
    torch.manual_seed(1)
    m = WaveFieldMixer(8, num_bases=6, axes=1)
    x = torch.randn(1, 32, 8); e0 = x.norm()
    for _ in range(20):
        x = m(x, grid=(32,))
    assert torch.isfinite(x).all() and x.norm() < e0 * 25


def test_3d_wave_moves_along_h_axis():
    """视频里 d=(0,2,0) ⇒ 冲激沿 H 轴按 2 格一档前进（运动的 3D 证据）。"""
    m = _pure_mixer(axes=3, speed=(0.0, 2.0, 0.0), rho=0.85)
    T, H, W = 8, 16, 4
    x = torch.zeros(1, T, H, W, 8); x[0, 0, 0, 0, 0] = 1.0
    y = m(x, grid=(T, H, W))[0, :, :, 0, 0]
    assert y[0, 1].abs() < y[0, 2].abs() / 5
    assert y[0, 2].abs() > 0.05 and y[0, 4].abs() > 0.02


def test_tap_basis_is_a_pure_delay():
    """tap 基必须是"整条只有一个抽头"，位置=距离，且不产生回波."""
    m = _pure_mixer(speed=(3.0,), rho=0.5, tap_ratio=1.0)   # max_speed=4
    x = torch.zeros(1, 32, 8); x[0, 3, 0] = 1.0
    y = m(x, grid=(32,))[0, :, 0]
    holes = torch.nonzero(y.abs() > 1e-4).flatten().tolist()
    assert holes == [6], holes      # 3+3，且只有一处（tap 不回波）


def test_dispersion_table_is_inspectable():
    m = WaveFieldMixer(8, num_bases=4, axes=3)
    rows = m.dispersion_table()
    assert len(rows) == 4
    assert all(set(r) == {"basis", "speed", "temporal_freq", "decay", "amplitude"}
               for r in rows)


def test_shared_bases_are_really_shared():
    """跨模态共享是同一个 Parameter 对象，不是"训出来相似"。"""
    bases = SharedWaveBases(4, axes=3)
    a = WaveFieldMixer(8, num_bases=4, axes=1, bases=bases)
    b = WaveFieldMixer(8, num_bases=4, axes=3, bases=bases)
    assert a.bases is b.bases and a.bases.raw_rho is b.bases.raw_rho
    assert a.coef is not b.coef


def test_gradients_flow_to_speed_and_decay():
    torch.manual_seed(3)
    m = WaveFieldMixer(8, num_bases=4, axes=1)
    with torch.no_grad():
        m.bases.raw_dir.normal_(std=0.5)   # 全零方向下梯度会对称抵消，不是 bug
    # 网格要够密：16 点只有 9 个 rfft bin，相位差太小，梯度会被对称抵消成 0
    m(torch.randn(1, 256, 8), grid=(256,)).pow(2).sum().backward()
    for name in ("raw_dir", "raw_rho"):
        g = getattr(m.bases, name).grad
        assert g is not None and torch.isfinite(g).all()
    assert m.bases.raw_dir.grad.abs().sum() > 0
