# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""波场核的可复核数字：参数对账 / 增益上界 / 群速度可学性.

用法：``python3 -m simplcore.mm.demo_wave``
所有打印出来的数都是本机实算，不是估值。
"""
from __future__ import annotations

import math
import time

import torch

from .wavemodel import CausalWaveMixer1D
from .wave import SharedWaveBases, WaveFieldMixer
from .wavemodel import WaveUnifiedConfig, WaveUnifiedModel, wave_param_breakdown


def param_table() -> None:
    print("=== 单层 token 混合器参数对账（M=8 基） ===")
    print(f"{'模型':<12}{'hidden':>8}{'attention':>14}{'SGC':>14}{'wave':>14}{'省':>8}")
    for name, d in (("H3", 5376), ("U1.6", 4096), ("Loop-9B", 4096), ("Qwen-27B", 5120)):
        attn = 4 * d * d
        sgc = 3 * d * d + 64 * d             # SGC 默认 64 基
        wave = 3 * d * d + 8 * d + 3 * d     # 8 基 + depthwise local
        print(f"{name:<12}{d:>8}{attn/1e6:>13.1f}M{sgc/1e6:>13.1f}M"
              f"{wave/1e6:>13.1f}M{(attn-wave)/attn*100:>7.1f}%")


def gain_table() -> None:
    print("\n=== 传递函数上界 sup_ω |H|（稳定性可测证据，必须 ≤ 1） ===")
    torch.manual_seed(0)
    for axes, grid in ((1, (256,)), (1, (2048,)), (2, (32, 32)), (3, (8, 16, 16))):
        m = WaveFieldMixer(64, num_bases=8, axes=axes)
        t0 = time.time()
        g = m.max_gain(grid)
        x = torch.randn((1,) + tuple(grid) + (64,))
        y = m(x, grid=grid)
        print(f"  axes={axes} grid={grid} sup|H|={g:.4f}  forward "
              f"{(time.time() - t0) * 1000:.1f}ms  out={tuple(y.shape)}")
        assert g <= 1.0 + 1e-5


def learn_speed_demo() -> None:
    """用**响应拟合**辨识位移参数：扫描 d + 闭式最小二乘定幅度.

    为什么不直接 SGD：实测 SGD 会把输出整体压向 0（因为"输出全零"的 MSE
    比"移位错了但幅度正确"更低），300 步后 d 卡在 1.5~2.6，余弦 0.1。
    这跟 9B 迁移里"频域辨识失败、只有响应拟合能用"是同一个教训：
    **先辨识，再微调**。
    """
    print("\n=== 位移参数辨识：拟合「延迟 5 格」的教师算子（响应拟合，非 SGD） ===")
    L = 96
    torch.manual_seed(0)
    x = torch.randn(1, L, 16)
    target = torch.zeros_like(x)
    target[0, 5:] = 0.95 * x[0, :L - 5]

    best = None
    for i in range(0, 161):
        d = i * 0.05
        bases = SharedWaveBases(1, axes=1, max_speed=8.0, tap_ratio=1.0)
        with torch.no_grad():
            bases.raw_dir.fill_(math.atanh(min(0.99, d / 8.0)))
        m = CausalWaveMixer1D(16, bases, horizon=32, local_kernel=1, content_gate=False)
        with torch.no_grad():
            m.coef.fill_(1.0); m.feed.zero_(); m.local_conv.weight.zero_()
            m.amp_logits.zero_()
            m.in_proj.weight.copy_(torch.eye(16)); m.out_proj.weight.copy_(torch.eye(16))
            m.out_scale.fill_(1.0)
        y = m(x) - x
        scale = float((y * target).sum() / (y * y).sum().clamp_min(1e-8))
        res = float(((scale * y - target).pow(2)).sum())
        if best is None or res < best[0]:
            best = (res, d, scale)
    res, d, scale = best
    print(f"  辨识结果 d={d:.2f}（真值 5.00），幅度 scale={scale:.3f}（真值 0.95）")
    print(f"  残差 {res:.2f} / 目标能量 {float(target.pow(2).sum()):.2f}")
    return d, scale


def unified_table() -> None:
    print("\n=== WaveUnified 三模态共用一份波基（本机小尺寸实建） ===")
    cfg = WaveUnifiedConfig(vocab=512, dim=64, depth=2, ffn=192, num_bases=6,
                            horizon=32, image_channels=8, video_channels=12)
    m = WaveUnifiedModel(cfg)
    print("  估算：", {k: round(v, 3) for k, v in wave_param_breakdown(cfg).items()})
    print("  实建参数:", round(sum(p.numel() for p in m.parameters()) / 1e6, 3), "M")
    ids = torch.randint(1, 512, (1, 20))
    img = torch.randn(1, 8, 8, 8)
    vid = torch.randn(1, 12, 3, 8, 8)
    t0 = time.time(); m.forward_text(ids); t_text = time.time() - t0
    t0 = time.time(); m.forward_image(img); t_img = time.time() - t0
    t0 = time.time(); m.forward_video(vid); t_vid = time.time() - t0
    print(f"  文本 {t_text*1000:.1f}ms / 图像 {t_img*1000:.1f}ms / 视频 {t_vid*1000:.1f}ms (CPU)")
    for i, row in enumerate(m.dispersion()[:4]):
        print(f"  基{i}: 速度={row['speed']} 时频={row['temporal_freq']} 衰减={row['decay']}")


def main() -> None:
    param_table()
    gain_table()
    learn_speed_demo()
    unified_table()


if __name__ == "__main__":
    main()
