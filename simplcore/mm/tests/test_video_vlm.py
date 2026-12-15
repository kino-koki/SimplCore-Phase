# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""SenseNova-Loop 原生看视频：形状、纯度、拼接、确定性四类守护.

测试用**小塔**（dim 128 / 2 层 / llm_dim 64）跑形状，真尺寸只数参数（meta 设备），
否则本机 3.9 GB 内存光造 0.54B 视觉塔就会把沙箱压趴——这条踩过。
"""
import functools

import torch

from simplcore.mm.purity import audit_purity
from simplcore.mm.video_vlm import (VideoVLMConfig, LoopVideoVLM,
                                   LoopVisionAdapter, cost_report)

SMALL = VideoVLMConfig(vision_dim=128, vision_depth=2, vision_ffn=256,
                       patch=14, image_size=378, llm_dim=64, frames=3, pool=2)


@functools.lru_cache(maxsize=1)
def model():
    return LoopVideoVLM(SMALL).eval()


def test_image_tokens_are_one_per_patch():
    with torch.no_grad():
        out = model()(torch.randn(1, 3, 378, 378))
    assert out["tokens_per_frame"] == 27 * 27 == 729
    assert out["embeds"].shape == (1, 729, 64)


def test_video_tokens_pooled_and_temporal_mixed():
    with torch.no_grad():
        out = model()(torch.randn(1, 3, 3, 378, 378))
    assert out["grid"] == (3, 13, 13), out["grid"]
    assert out["embeds"].shape == (1, 3 * 169, 64)
    assert out["tokens_per_frame"] == 169          # 视频靠池化省 token


def test_zero_attention():
    rep = audit_purity(model())
    assert rep["pure"], rep["violations"][:3]


def test_adapter_splice_in_order():
    B, L = 1, 12
    emb = torch.zeros(B, L, 8)
    vis = torch.arange(B * 4 * 8, dtype=torch.float32).reshape(B, 4, 8)
    mask = torch.zeros(B, L, dtype=torch.bool)
    mask[0, [2, 3, 4, 5]] = True
    out = LoopVisionAdapter().splice(emb, vis, mask)
    assert torch.equal(out[0, 2:6], vis[0])
    assert out[0, 0].abs().sum() == 0
    bad = torch.zeros(B, L, dtype=torch.bool)
    bad[0, [0, 1]] = True
    try:
        LoopVisionAdapter().splice(emb, vis, bad)
    except ValueError:
        pass
    else:
        raise AssertionError("占位与视觉 token 数量不一致时必须报错")


def test_deterministic_and_default_cost():
    x = torch.randn(1, 3, 378, 378)
    with torch.no_grad():
        a, b = model()(x)["embeds"], model()(x)["embeds"]
    assert torch.equal(a, b)
    rep = cost_report(VideoVLMConfig())          # 真尺寸，meta 设备只数参数
    assert 0.4 < rep["vision_params_b"] < 0.8, rep
    assert rep["tokens_image"] == 729 and rep["tokens_video_8f"] == 8 * 169
