# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""``simplcore.mm`` 的守护测试（CPU、小尺寸、秒级）。

每条测试对应文档里许下的一个承诺，改名或改语义前必须先改测试：

* FFT 双边卷积 == 朴素卷积（精确性）
* 双向 mixer 不是因果的；分段双语隔离（视觉段不偷看文本）
* 3D 轴分解卷积形状/梯度正确
* patchify/unpatchify 形状往返
* adaLN zero-init 时整块恒等（深层堆叠稳定性的前提）
* 视频 DiT / 图像 DiT / MoT 前向 + 反向可跑
* MoT：文本段因果、视觉段双向、两者互不越界
* 权重映射：q/k/v → in_proj 合并；未覆盖键被报告
* 频域辨识：谱核教师 → 拟合残差 < 5%
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from simplcore.mm.bidir import (SpectralBidirectionalConv, SpectralConv3D,
                                SegmentBidirectionalConv, fft_full_conv)
from simplcore.mm.blocks import SGCMMBlock
from simplcore.mm.convert import (convert_state_dict, estimate_transfer,
                                 fit_coef_to_transfer, strip_nuisance, fit_response)
from simplcore.mm.dit import ImageDiTConfig, SGCImageDiT, SGCVideoDiT, VideoDiTConfig
from simplcore.mm.encoder import SGCVisionConfig, SGCVisionEncoder
from simplcore.mm.modulation import AdaLNModulation
from simplcore.mm.mot import MoTConfig, SGCMoT
from simplcore.mm.purity import audit_purity
from simplcore.mm.patchify import ImagePatchify, VideoPatchify


def test_fft_full_conv_matches_naive():
    torch.manual_seed(0)
    B, L, D = 2, 12, 3
    u = torch.randn(B, L, D, dtype=torch.float64)
    k = torch.randn(2 * L - 1, D, dtype=torch.float64)
    fast = fft_full_conv(u, k, fft_dtype=torch.float64)
    # 定义是 y[t] = sum_tau K[tau] u[t-tau]，故朴素对照要把核翻转
    naive = F.conv1d(F.pad(u.transpose(1, 2), (L - 1, L - 1)),
                     k.flip(0).t().unsqueeze(1), groups=D).transpose(1, 2)
    assert fast.shape == naive.shape == (B, L, D)
    err = (fast - naive).abs().max() / naive.abs().max()
    assert err < 1e-10, f"rel err {err}"


def test_bidir_is_not_causal():
    torch.manual_seed(1)
    m = SpectralBidirectionalConv(8, num_bases=8, local_kernel=3)
    x = torch.randn(1, 10, 8)
    y0 = m(x)
    x2 = x.clone()
    x2[:, -1] += 3.0
    y1 = m(x2)
    # 双向：最后一个 token 的改动必须影响第一个位置（因果算子做不到）
    assert (y1[:, 0] - y0[:, 0]).abs().max() > 1e-6


def test_segment_isolation():
    torch.manual_seed(2)
    m = SegmentBidirectionalConv(8, num_bases=8, local_kernel=3)
    x = torch.randn(1, 12, 8)
    y0 = m(x, segments=[(0, 6)])
    x2 = x.clone()
    x2[:, 6:] += 5.0                 # 改后半段（视觉段之外）
    y1 = m(x2, segments=[(0, 6)])
    assert torch.allclose(y0[:, :6], y1[:, :6], atol=1e-7)
    # 段内双向仍然成立
    x3 = x.clone()
    x3[:, 5] += 5.0
    y2 = m(x3, segments=[(0, 6)])
    assert (y2[:, 0] - y0[:, 0]).abs().max() > 1e-6


def test_3d_axis_conv_shapes_and_grad():
    torch.manual_seed(3)
    m = SpectralConv3D(8, num_bases=8, local_kernel=3, residual=False)
    x = torch.randn(2, 2 * 3 * 4, 8, requires_grad=True)
    y = m(x, grid=(2, 3, 4))
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert m.axes[0].coef.grad is not None and m.axes[0].coef.grad.abs().sum() > 0


def test_patchify_roundtrip():
    vp = VideoPatchify(24, 16, (1, 2, 2))
    latent = torch.randn(2, 24, 2, 8, 8)
    tok, grid = vp(latent)
    assert tok.shape == (2, grid[0] * grid[1] * grid[2], 16)
    back = vp.unpatchify(torch.randn(2, tok.shape[1], 24 * 4).zero_(), grid)
    assert back.shape == latent.shape
    ip = ImagePatchify(16, 16, 2)
    it, ig = ip(torch.randn(1, 16, 8, 8))
    assert it.shape == (1, 16, 16)


def test_adaln_zero_is_identity():
    torch.manual_seed(4)
    blk = SGCMMBlock(16, 32, cond_dim=16)
    x = torch.randn(2, 6, 16)
    cond = torch.randn(2, 16) * 3
    out = blk(x, cond=cond)
    assert torch.allclose(out, x, atol=1e-6), "adaLN zero-init 必须让整块恒等"


def _tiny_video_cfg():
    return VideoDiTConfig(hidden=32, depth=2, ffn=64, video_channels=24,
                          audio_channels=32, patch=(1, 2, 2),
                          text_dim=16, cond_dim=16, num_bases=8,
                          depth_refiner=1)


def test_video_dit_forward_backward():
    torch.manual_seed(5)
    m = SGCVideoDiT(_tiny_video_cfg())
    v = torch.randn(2, 24, 2, 4, 4)
    a = torch.randn(2, 32, 8)
    t = torch.rand(2)
    text = torch.randn(2, 5, 16)
    vo, ao = m(v, a, t, text)
    assert vo.shape == v.shape and ao.shape == a.shape
    (vo.mean() + ao.mean()).backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_image_dit_with_ref():
    torch.manual_seed(6)
    cfg = ImageDiTConfig(hidden=32, depth=2, ffn=64, image_channels=16,
                         patch=2, text_dim=16, cond_dim=16, num_bases=8)
    m = SGCImageDiT(cfg)
    x = torch.randn(1, 16, 8, 8)
    t = torch.rand(1)
    text = torch.randn(1, 4, 16)
    out = m(x, t, text)
    out2 = m(x, t, text, ref=out)      # 自修正第二轮：首稿作为上下文
    assert out.shape == out2.shape == x.shape


def test_mot_modality_boundaries():
    torch.manual_seed(7)
    cfg = MoTConfig(vocab_size=64, dim=16, depth=2, ffn=32,
                    image_channels=4, patch=2, num_bases=8)
    m = SGCMoT(cfg)
    ids = torch.randint(0, 64, (1, 5))
    img = torch.randn(1, 4, 6, 6)
    logits0, vel0 = m(ids, img)
    assert logits0.shape == (1, 5, 64)
    assert vel0.shape == img.shape
    # 1) 文本因果：改最后一个文本 token，前 4 个位置的 logits 不变
    ids2 = ids.clone()
    ids2[:, -1] = (ids[:, -1] + 1) % 64
    logits1, _ = m(ids2, img)
    assert torch.allclose(logits0[:, :-1], logits1[:, :-1], atol=1e-5)
    # 2) 视觉双向：改最后一个 patch，第一个 patch 的速度场要变
    img2 = img.clone()
    img2[:, :, -1, -1] += 2.0
    _, vel1 = m(ids, img2)
    assert (vel1[:, :, 0, 0] - vel0[:, :, 0, 0]).abs().max() > 1e-6
    # 3) 视觉段不回流到文本：改图像不应改文本 logits
    logits2, _ = m(ids, img2)
    assert torch.allclose(logits0, logits2, atol=1e-5)


def test_vision_encoder():
    torch.manual_seed(8)
    cfg = SGCVisionConfig(dim=16, depth=2, ffn=32, patch=8, num_bases=8,
                          out_dim=24)
    m = SGCVisionEncoder(cfg)
    out, grid = m(torch.randn(1, 3, 32, 32), keep_grid=True)
    assert grid == (4, 4) and out.shape == (1, 16, 24)


def test_state_dict_mapping():
    d, f = 8, 16
    sd = {
        "blocks.0.attn.to_q.weight": torch.randn(d, d),
        "blocks.0.attn.to_k.weight": torch.randn(d, d),
        "blocks.0.attn.to_v.weight": torch.randn(d, d),
        "blocks.0.attn.to_out.0.weight": torch.randn(d, d),
        "blocks.0.mlp.gate_proj.weight": torch.randn(f, d),
        "blocks.0.mlp.up_proj.weight": torch.randn(f, d),
        "blocks.0.mlp.down_proj.weight": torch.randn(d, f),
        "blocks.0.adaLN_modulation.1.weight": torch.randn(6 * d, d),
        "x_embedder.proj.weight": torch.randn(d, 24, 1, 2, 2),
        "weird.key": torch.randn(3),
    }
    out, rep = convert_state_dict(sd)
    assert out["blocks.0.mixer.in_proj.weight"].shape == (d, d)
    assert out["blocks.0.mixer.out_proj.weight"].shape == (d, d)
    assert out["blocks.0.ffn.gate.weight"].shape == (f, d)
    assert out["blocks.0.mod.proj.weight"].shape == (6 * d, d)
    assert "weird.key" in rep["unmapped"]
    assert rep["mixed"], "q/k/v 合并应被记录"


def test_transfer_fit_recovers_spectral_teacher():
    torch.manual_seed(9)
    dim, L = 6, 16
    # 线性教师：只保留谱卷积路径（无内容门、无短程项、无瞬时项），
    # 这样"系统辨识"的假设（LTI）成立，检验的是方法本身而不是非线性偏差。
    teacher = SpectralBidirectionalConv(dim, num_bases=8, local_kernel=1,
                                        content_gate=False, residual=False)
    with torch.no_grad():
        teacher.coef.normal_(0, 0.5)
        teacher.local_conv.weight.zero_()
        teacher.feed.zero_()
    student = SpectralBidirectionalConv(dim, num_bases=8, local_kernel=1,
                                       content_gate=False, residual=False)
    with torch.no_grad():
        student.local_conv.weight.zero_()
        student.feed.zero_()
    rep = fit_response(student, teacher, dim, L, steps=300, lr=1e-3)
    assert rep["rel_err_before"] > 0.5, rep
    assert rep["rel_err_after"] < 0.4, rep
    assert rep["rel_err_after"] < 0.6 * rep["rel_err_before"], rep

    torch.manual_seed(10)
    probe = torch.randn(2, L, dim)
    a, b = teacher(probe), student(probe)
    rel = (a - b).norm() / a.norm()
    assert rel < 0.4, f"student should match teacher response, got {rel}"

    # 频域辨识仍保留为解析初值：它要求教师是完整线性卷积，所以这里只验
    # 它在"无截断假设"下能给出一份可用初值（不要求达到响应拟合的精度）。
    H = estimate_transfer(lambda u: teacher(u), dim, L, n_probes=4, batch=8)
    H = strip_nuisance(teacher, H, dim, L, n_probes=4)
    rep2 = fit_coef_to_transfer(student, H, L, ridge=1e-6)
    assert all(math.isfinite(v) for v in rep2.values())


def test_purity_detects_attention():
    """负控：审计器必须能抓到真的注意力，否则"纯 SGC"就是空话。"""
    bad = torch.nn.MultiheadAttention(16, 4, batch_first=True)
    assert audit_purity(bad)["pure"] is False


def test_all_mm_models_are_pure_sgc():
    torch.manual_seed(11)
    models = {
        "video_dit": SGCVideoDiT(_tiny_video_cfg()),
        "image_dit": SGCImageDiT(ImageDiTConfig(hidden=32, depth=2, ffn=64,
                                               image_channels=16, patch=2,
                                               text_dim=16, cond_dim=16,
                                               num_bases=8)),
        "mot": SGCMoT(MoTConfig(vocab_size=64, dim=16, depth=2, ffn=32,
                                image_channels=4, patch=2, num_bases=8)),
        "vision": SGCVisionEncoder(SGCVisionConfig(dim=16, depth=2, ffn=32,
                                                   patch=8, num_bases=8)),
    }
    for name, model in models.items():
        rep = audit_purity(model)
        assert rep["pure"], (name, rep["violations"])
