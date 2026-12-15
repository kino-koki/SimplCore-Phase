# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""波场视觉塔的 flow-matching 通路测试（生成侧：图 / 视频）.

守的是四件事：
1. 速度头形状与输入对齐（图/视频各自）；
2. 条件真的进得去（adaLN 零初始化时"没影响"是设计，不是 bug——要手动
   打破零初始化再验条件生效）；
3. CFG 的引导强度确实改变速度；
4. 梯度真的能穿过"波基 + 读出音量 + 调制头"把 loss 降下来（不是只有前向）。
"""
from __future__ import annotations

import torch

from simplcore.mm.flow_wave import (euler_wave, guided_velocity, heun_wave,
                                    sample_timesteps, wave_flow_loss,
                                    wave_flow_train_step)
from simplcore.mm.wavemodel import WaveUnifiedConfig, WaveUnifiedModel


def _flow_model(depth=1, dim=32, flow=True, cond_coef=True):
    cfg = WaveUnifiedConfig(vocab=256, dim=dim, depth=depth, ffn=dim * 3,
                            num_bases=4, horizon=16, image_channels=4,
                            video_channels=4, video_patch=(1, 2, 2), flow=flow,
                            cond_coef=cond_coef)
    return WaveUnifiedModel(cfg)


def test_timestep_sampling_schemes():
    for scheme in ("uniform", "logit_normal"):
        t = sample_timesteps(64, torch.device("cpu"), scheme)
        assert t.shape == (64,) and float(t.min()) >= 0.0 and float(t.max()) <= 1.0


def test_velocity_shapes_image_and_video():
    m = _flow_model()
    ids = torch.randint(1, 256, (2, 5))
    t = torch.rand(2)
    vi = m.forward_flow_image(torch.randn(2, 4, 8, 8), t, ids)
    vv = m.forward_flow_video(torch.randn(2, 4, 4, 8, 8), t, ids)
    assert vi.shape == (2, 4, 8, 8)
    assert vv.shape == (2, 4, 4, 8, 8)


def test_flow_flag_is_required():
    m = _flow_model(flow=False)
    try:
        m.forward_flow_image(torch.randn(1, 4, 8, 8), torch.rand(1), None)
    except RuntimeError as e:
        assert "flow" in str(e)
    else:
        raise AssertionError("未开 flow 却跑通了速度头")


def test_conditioning_takes_effect_after_breaking_zero_init():
    """adaLN 零初始化 ⇒ 初始时条件无效（DiT 的标准做法）；打破后才应有差异。

    这条测试同时防止"看起来有条件、其实条件被丢弃"——那种 bug 在零初始化
    下永远不会被发现，因为输出本来就与条件无关。
    """
    torch.manual_seed(0)
    m = _flow_model().eval()
    x = torch.randn(2, 4, 8, 8)
    t = torch.rand(2)
    ids = torch.randint(1, 256, (2, 5))
    with torch.no_grad():
        a = m.forward_flow_image(x, t, ids)
        b = m.forward_flow_image(x, t, None)
        # 零初始化：初始输出与条件无关（允许浮点级差异）
        assert float((a - b).abs().max()) < 1e-5
        # 手动打破零初始化（模拟训练后）
        for blk in m.image_blocks:
            torch.nn.init.normal_(blk.mod[1].weight, std=0.05)
            torch.nn.init.normal_(blk.mod[1].bias, std=0.05)
        c = m.forward_flow_image(x, t, ids)
        d = m.forward_flow_image(x, t, None)
    assert float((c - d).abs().max()) > 1e-3


def test_cfg_changes_velocity():
    torch.manual_seed(1)
    m = _flow_model().eval()
    for blk in m.image_blocks:
        torch.nn.init.normal_(blk.mod[1].weight, std=0.05)
    x = torch.randn(2, 4, 8, 8)
    t = torch.rand(2)
    ids = torch.randint(1, 256, (2, 5))
    with torch.no_grad():
        v1 = guided_velocity(m, x, t, ids, guidance=1.0)
        v3 = guided_velocity(m, x, t, ids, guidance=3.0)
    assert torch.isfinite(v3).all()
    assert float((v1 - v3).abs().max()) > 1e-4


def test_loss_and_train_step_reduce_loss():
    torch.manual_seed(2)
    m = _flow_model()
    opt = torch.optim.Adam(m.parameters(), lr=6e-3)
    x0 = torch.randn(2, 4, 8, 8)
    ids = torch.randint(1, 256, (2, 5))
    g = torch.Generator().manual_seed(7)
    losses = []
    for _ in range(40):
        # 固定 batch/种子，只换时间步：这是一个"可过拟合"的确定性目标
        st = wave_flow_loss(m, x0, ids, modality="image", cfg_drop=0.0,
                            generator=torch.Generator().manual_seed(11))
        opt.zero_grad(set_to_none=True)
        st["loss"].backward()
        opt.step()
        losses.append(float(st["loss_value"]))
    assert losses[-1] < losses[0] * 0.5, (losses[0], losses[-1])


def test_train_step_helper_runs():
    torch.manual_seed(3)
    m = _flow_model()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x0 = torch.randn(2, 4, 4, 8, 8)
    ids = torch.randint(1, 256, (2, 5))
    stats = wave_flow_train_step(m, opt, x0, ids, modality="video")
    assert stats["loss"] == stats["loss"] and stats["loss"] >= 0.0


def test_euler_and_heun_sampling_are_finite():
    torch.manual_seed(4)
    m = _flow_model().eval()
    ids = torch.randint(1, 256, (1, 5))
    with torch.no_grad():
        a = euler_wave(m, (1, 4, 8, 8), ids, steps=4, guidance=2.0)
        b = heun_wave(m, (1, 4, 8, 8), ids, steps=4, guidance=1.0)
        c = euler_wave(m, (1, 4, 4, 8, 8), ids, steps=4, modality="video")
    assert a.shape == (1, 4, 8, 8) and torch.isfinite(a).all()
    assert b.shape == (1, 4, 8, 8) and torch.isfinite(b).all()
    assert c.shape == (1, 4, 4, 8, 8) and torch.isfinite(c).all()


def test_gradients_reach_every_wave_component():
    """反向必须同时打到：共享波基、读出音量、调制头 —— 三者任一断链都是"假训练"。"""
    torch.manual_seed(5)
    m = _flow_model()
    st = wave_flow_loss(m, torch.randn(2, 4, 8, 8),
                        torch.randint(1, 256, (2, 5)), modality="image", cfg_drop=0.0)
    st["loss"].backward()
    assert m.bases.raw_dir.grad is not None and float(m.bases.raw_dir.grad.abs().max()) > 0
    assert m.image_blocks[0].mix.coef.grad is not None \
        and float(m.image_blocks[0].mix.coef.grad.abs().max()) > 0
    assert m.image_blocks[0].mod[1].weight.grad is not None \
        and float(m.image_blocks[0].mod[1].weight.grad.abs().max()) > 0


def test_cond_coef_switch_changes_parameter_count():
    """条件→波基读出是可开关的：关掉每块省 M·D² 参数，但会丢掉一部分拟合力。

    这里只验"开关真的生效"（参数账 + 前向），拟合力的差别由 demo_flow 的数字说话。
    """
    on = _flow_model(cond_coef=True)
    off = _flow_model(cond_coef=False)
    n_on = sum(p.numel() for p in on.parameters())
    n_off = sum(p.numel() for p in off.parameters())
    # 2 个视觉块（图像/视频各 1），每块 M·D² + M·D（Linear 带 bias）
    per_block = 4 * 32 * 32 + 4 * 32
    assert n_on - n_off == 2 * per_block, (n_on, n_off)
    assert off.image_blocks[0].cond_coef is None
    x = torch.randn(1, 4, 8, 8)
    t = torch.rand(1)
    assert off.forward_flow_image(x, t, None).shape == (1, 4, 8, 8)
