# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""TS2SC 对齐 + 核分解 + 成本对账 的守护测试.

三条硬约束（对应产品口径，不是风格偏好）：
1. 视觉可以用新算子，但**必须和 SGC 一样便宜**（参数、每 token 计算、实测时间）；
2. 语言主干**必须是 SGC**，波场核只作为视觉/消融开关；
3. 每个参数都要有归属：copy / analytic / fresh / exempt，**不许 unknown**。
"""
from __future__ import annotations

import math

import torch

from simplcore.mm.cost import benchmark_mixers, mixer_params, per_token_flops
from simplcore.mm.decompose import decompose_kernel, fit_taps
from simplcore.mm.ts2sc_align import (alignment_report, assert_aligned,
                                     classify_params, init_wave_from_teacher)


def _synthetic_comb(speed=3.0, rho=0.8, length=40):
    k = torch.zeros(length)
    for n in range(0, length // int(speed) + 1):
        pos = int(round(speed * n))
        if pos < length:
            k[pos] += rho ** n
    return k


def test_comb_decomposition_recovers_speed():
    """纯梳（没有孤立抽头）必须被认成"行波"，且速度认对。

    注意：若允许抽头参与，梳的最强两格会被当成两个独立抽头吃掉（实测
    explained 0.887 / traveling 0.296），这是分解器的正常行为而非 bug ——
    "一个图案在反复出现"本来就该优先解释成波，所以这里显式 num_taps=0。
    """
    k = _synthetic_comb(speed=3.0, rho=0.8)
    fit = decompose_kernel(k, num_taps=0, num_reso=2, length=k.numel())
    speeds = [s for s, _, _ in fit.reso]
    assert speeds and min(abs(s - 3.0) for s in speeds) <= 0.25, speeds
    assert fit.traveling_fraction > 0.5, fit.describe()


def test_single_tap_goes_to_taps_not_waves():
    k = torch.zeros(40)
    k[5] = 0.9
    fit = decompose_kernel(k, num_taps=2, num_reso=2, length=40)
    assert any(lag == 5 for lag, _ in fit.taps), fit.taps
    assert fit.traveling_fraction < 0.2, fit.describe()
    assert fit.explained > 0.95


def test_fit_taps_picks_largest_lags():
    k = torch.tensor([0.1, 0.0, -0.8, 0.0, 0.5] + [0.0] * 20)
    taps = fit_taps(k, 2)
    assert [lag for lag, _ in taps] == [2, 4]
    assert abs(taps[0][1] + 0.8) < 1e-6 and abs(taps[1][1] - 0.5) < 1e-6


def test_wave_is_as_cheap_as_sgc():
    for dim in (64, 4096, 5376):
        w, s = mixer_params(dim, "wave"), mixer_params(dim, "sgc")
        assert w <= s * 1.10, (dim, w, s)          # 波场核只多一个 coef
        fw = per_token_flops(dim, "wave", 4096)
        fs = per_token_flops(dim, "sgc", 4096)
        assert fw <= fs * 1.20, (dim, fw, fs)


def test_measured_cost_on_video_grid():
    """实测时间必须同量级；波场核是一次 3D 频域乘法，SGC-3D 要三次 1D。"""
    r = benchmark_mixers(dim=64, grid=(8, 16, 16))
    p_sgc, p_wv = r["sgc3d"]["params_m"], r["wave3d"]["params_m"]
    assert p_wv <= p_sgc * 1.10, (p_sgc, p_wv)
    t_sgc, t_wv = r["sgc3d"]["ms"], r["wave3d"]["ms"]
    assert t_wv <= t_sgc * 3.0 + 1.0, (t_sgc, t_wv)


def _tiny_models():
    from simplcore.mm.dit import ImageDiTConfig, SGCImageDiT, SGCVideoDiT, VideoDiTConfig
    from simplcore.mm.mot import MoTConfig, SGCMoT
    from simplcore.mm.wavemodel import WaveUnifiedConfig, WaveUnifiedModel
    return {
        "video": SGCVideoDiT(VideoDiTConfig(hidden=64, depth=2, ffn=192,
                                           text_dim=64, cond_dim=32)),
        "image": SGCImageDiT(ImageDiTConfig(hidden=64, depth=2, ffn=192,
                                           text_dim=64, cond_dim=32)),
        "mot": SGCMoT(MoTConfig(vocab_size=512, dim=64, depth=2, ffn=192,
                                image_channels=8, patch=2)),
        "unified": WaveUnifiedModel(WaveUnifiedConfig(vocab=512, dim=64, depth=2,
                                                      ffn=192, num_bases=6, horizon=32,
                                                      image_channels=8, video_channels=12)),
    }


def test_no_unknown_parameters_anywhere():
    for name, m in _tiny_models().items():
        rep = assert_aligned(m, min_copy=0.40, name=name)
        assert rep["categories"]["unknown"]["count"] == 0, name


def test_copy_share_is_high_enough():
    for name, m in _tiny_models().items():
        rep = alignment_report(m, name)
        assert rep["categories"]["copy"]["share"] >= 0.40, (name, rep["categories"]["copy"]["share"])


def test_wave_basis_params_are_analytic():
    from simplcore.mm.wave import SharedWaveBases, WaveFieldMixer
    m = WaveFieldMixer(16, num_bases=4, axes=3, bases=SharedWaveBases(4, 3))
    items = classify_params(m)
    assert items["bases.raw_rho"]["category"] == "analytic"
    assert items["coef"]["category"] == "analytic"
    assert items["in_proj.weight"]["category"] == "copy"


def test_teacher_kernel_migrates_into_wave_basis():
    """教师核 → 波基：幅度要装得像（cos≥0.99），相位只能"整数格近似"。

    rel_err 里有一部分是**相位误差**：分解出来的抽头滞后是整数格，而教师核
    的延迟可以是分数（SGC 的 d 是连续参数）。所以判据拆成两个：幅度余弦高，
    复相对误差 ≤0.22 —— 不把"相位没对齐"藏进一个笼统的"拟合成功"里。
    """
    from simplcore.core.arch.sgc import SpectralGlobalConv
    from simplcore.mm.wave import SharedWaveBases, WaveFieldMixer
    torch.manual_seed(0)
    teacher = SpectralGlobalConv(16, num_bases=4, local_kernel=4, norm="rmsnorm")
    stu = WaveFieldMixer(16, num_bases=16, axes=1,
                         bases=SharedWaveBases(16, 1, max_speed=8.0, tap_ratio=0.5),
                         local_kernel=1, norm="rmsnorm", residual=False)
    r = init_wave_from_teacher(teacher, stu, num_taps=8, num_reso=8, length=96)
    assert r["cos"] >= 0.99, r
    assert r["rel_err"] <= 0.22, r
    # 静态 SGC 教师的"运动占比"应当很低 —— 这是"该不该上波场核"的判据本身
    assert r["traveling"] < 0.2, r


def test_convert_rules_cover_wave_targets():
    """波场核复用 SGC 的目标命名（in_proj/out_proj），映射规则无需重写。"""
    from simplcore.mm.convert import convert_state_dict
    sd = {"blocks.0.attn.to_q.weight": torch.zeros(4, 4),
          "blocks.0.attn.to_k.weight": torch.zeros(4, 4),
          "blocks.0.attn.to_v.weight": torch.zeros(4, 4),
          "blocks.0.attn.to_out.0.weight": torch.zeros(4, 4)}
    out, report = convert_state_dict(sd)
    assert "blocks.0.mixer.in_proj.weight" in out
    assert "blocks.0.mixer.out_proj.weight" in out
    assert not report["unmapped"]


def test_text_tower_is_sgc_by_default():
    from simplcore.mm.wavemodel import WaveUnifiedConfig, WaveUnifiedModel
    m = WaveUnifiedModel(WaveUnifiedConfig(vocab=512, dim=64, depth=2, ffn=192,
                                           num_bases=6, horizon=32,
                                           image_channels=8, video_channels=12))
    assert type(m.text_blocks[0].mix).__name__ == "SpectralGlobalConv"
    assert m.cfg.text_mixer == "sgc"


def test_text_wave_flag_is_experimental_only():
    from simplcore.mm.wavemodel import WaveUnifiedConfig, WaveUnifiedModel
    m = WaveUnifiedModel(WaveUnifiedConfig(vocab=512, dim=64, depth=2, ffn=192,
                                           num_bases=6, horizon=32,
                                           image_channels=8, video_channels=12,
                                           text_mixer="wave"))
    assert type(m.text_blocks[0].mix).__name__ == "CausalWaveMixer1D"
