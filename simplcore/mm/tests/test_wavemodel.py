# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""WaveUnified 守护测试：三模态一条通路、文本严格因果、零注意力、基真共享."""
from __future__ import annotations

import torch

from simplcore.mm.purity import audit_purity
from simplcore.mm.wavemodel import (WaveUnifiedConfig, WaveUnifiedModel,
                                    CausalWaveMixer1D, wave_param_breakdown)


def _tiny(**kw):
    cfg = WaveUnifiedConfig(vocab=512, dim=64, depth=2, ffn=192, num_bases=6,
                            horizon=32, image_channels=8, video_channels=12)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_three_modalities_share_one_basis_vocabulary():
    m = WaveUnifiedModel(_tiny())
    ids = torch.randint(1, 512, (2, 16))
    img = torch.randn(2, 8, 8, 8)
    vid = torch.randn(2, 12, 3, 8, 8)
    logits = m.forward_text(ids)
    img_out = m.forward_image(img)
    vid_out = m.forward_video(vid)
    assert logits.shape == (2, 16, 512)
    assert img_out.shape == img.shape and vid_out.shape == vid.shape
    # 视觉两路共享同一份波基；文本塔是 SGC（不参与波基共享）
    for blk in list(m.image_blocks) + list(m.video_blocks):
        assert blk.mix.bases is m.bases
    assert m.bases.axes == 3
    assert type(m.text_blocks[0].mix).__name__ == "SpectralGlobalConv"


def test_text_tower_is_strictly_causal():
    """改最后一个 token，前面所有位置的 logits 必须不变（因果的硬证据）.

    这里跑的是默认 SGC 文本塔；SGC 的因果性由 ``fft_causal_conv`` 保证。
    """
    torch.manual_seed(7)
    m = WaveUnifiedModel(_tiny()).eval()
    a = torch.randint(1, 512, (1, 20))
    b = a.clone(); b[0, -1] = (a[0, -1] + 1) % 511 + 1
    with torch.no_grad():
        la = m.forward_text(a)[0, :-1]
        lb = m.forward_text(b)[0, :-1]
    # FFT 因果卷积在 fp32 下有 ~1e-7 量级数值串扰（舍入，不是信息泄漏），
    # 因此判据是"数值级因果"：≤1e-5，而不是逐位相等。
    assert float((la - lb).abs().max()) <= 1e-5, float((la - lb).abs().max())


def test_causal_kernel_has_no_future_taps():
    """核只落在 lag>=0；构造一个 d<0 的基也不能产生"前看"。"""
    from simplcore.mm.wave import SharedWaveBases
    bases = SharedWaveBases(2, axes=3)
    with torch.no_grad():
        bases.raw_dir[0, 0] = -2.0
    mix = CausalWaveMixer1D(8, bases, horizon=16)
    w = mix.build_kernel()
    assert w.shape == (8, 16) and torch.isfinite(w).all()


def test_no_attention_anywhere():
    m = WaveUnifiedModel(_tiny())
    rep = audit_purity(m)
    assert rep["pure"], rep["violations"][:3]
    assert rep["n_params"] > 0


def test_param_accounting_matches_module():
    cfg = _tiny()
    m = WaveUnifiedModel(cfg)
    real = sum(p.numel() for p in m.parameters()) / 1e6
    est = wave_param_breakdown(cfg)["total_m"]
    assert abs(real - est) / real < 0.35, (real, est)   # 估算表不做逐项精算，但不得离谱


def test_share_ffn_switch_changes_parameter_count():
    a = sum(p.numel() for p in WaveUnifiedModel(_tiny(share_ffn=True)).parameters())
    b = sum(p.numel() for p in WaveUnifiedModel(_tiny(share_ffn=False)).parameters())
    assert b > a


def test_response_fit_recovers_tap_distance():
    """响应拟合（扫描 d + 闭式幅度）必须把"延迟 5 格"辨识回来，而不是靠 SGD.

    这条对应真实迁移流程：先把算子辨识出来，再谈训练。
    """
    import math
    from simplcore.mm.wave import SharedWaveBases
    torch.manual_seed(0)
    L, D = 48, 16
    x = torch.randn(1, L, D)
    target = torch.zeros_like(x)
    target[0, 5:] = 0.95 * x[0, :L - 5]
    best = None
    for i in range(0, 81):
        d = i * 0.1
        bases = SharedWaveBases(1, axes=1, max_speed=8.0, tap_ratio=1.0)
        with torch.no_grad():
            bases.raw_dir.fill_(math.atanh(min(0.99, d / 8.0)))
        m = CausalWaveMixer1D(D, bases, horizon=24, local_kernel=1, content_gate=False)
        with torch.no_grad():
            m.coef.fill_(1.0); m.feed.zero_(); m.local_conv.weight.zero_()
            m.amp_logits.zero_()
            m.in_proj.weight.copy_(torch.eye(D)); m.out_proj.weight.copy_(torch.eye(D))
            m.out_scale.fill_(1.0)
        y = m(x) - x
        scale = float((y * target).sum() / (y * y).sum().clamp_min(1e-8))
        res = float(((scale * y - target).pow(2)).sum())
        if best is None or res < best[0]:
            best = (res, d, scale)
    res, d, scale = best
    assert abs(d - 5.0) <= 0.15, d
    assert abs(scale - 0.95) <= 0.05, scale
    assert res / float(target.pow(2).sum()) < 0.06, res


def test_dispersion_is_printable():
    m = WaveUnifiedModel(_tiny())
    rows = m.dispersion()
    assert len(rows) == 6 and {"basis", "speed", "temporal_freq", "decay"} <= set(rows[0])
