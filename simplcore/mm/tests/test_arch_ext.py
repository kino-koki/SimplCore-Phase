# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""架构硬化三件套的守护测试：推理裁剪 / 局部运动 / 交付与微调边界.

每条测试对应一条"生产上会出事"的具体故障：
* 基裁剪把增益搞过 1 → 训练发散；
* 局部运动支路一开就改变初始输出 → 迁移权重瞬间失效；
* 共享基被存成多份 → 加载后"共享"名存实亡；
* 微调顺手解冻文本塔 → 语言能力被洗掉。
"""
from __future__ import annotations

import os
import tempfile
import warnings

import torch

from simplcore.mm.export import (arch_tag, load_model, read_manifest,
                                 save_model, verify_model)
from simplcore.mm.flow_wave import chunked_video_sample, euler_wave
from simplcore.mm.recipe import (FinetuneScope, apply_scope, assert_scope,
                                 param_groups, scope_report)
from simplcore.mm.wave import SharedWaveBases, WaveFieldMixer
from simplcore.mm.wavemodel import WaveUnifiedConfig, WaveUnifiedModel

warnings.filterwarnings("ignore")


def _mixer(axes=3, grid=(4, 8, 8), dim=16, **kw):
    m = WaveFieldMixer(dim, num_bases=6, axes=axes,
                       bases=SharedWaveBases(6, axes, max_speed=1.0),
                       local_kernel=3, norm="rmsnorm", residual=False, **kw)
    return m, grid


def _flow_cfg(**kw):
    base = dict(vocab=256, dim=64, depth=1, ffn=128, num_bases=4, horizon=8,
                image_channels=4, video_channels=4, video_patch=(1, 2, 2),
                flow=True)
    base.update(kw)
    return WaveUnifiedConfig(**base)


# ---------------------------------------------------------------- 推理期基裁剪
def test_topk_is_m_active_in_train_and_k_in_eval():
    m, grid = _mixer(basis_topk=2)
    m.train()
    assert m.active_bases() == 6
    m.eval()
    assert m.active_bases() == 2


def test_topk_keeps_gain_bounded():
    """删项只会让增益变小，绝不会放大；这是"稳定性由构造保证"的直接推论。"""
    m, grid = _mixer(basis_topk=2)
    m.eval()
    g = m.max_gain(grid)
    assert g <= 1.0 + 1e-5, g


def test_topk_output_finite_and_reduced_terms():
    m, grid = _mixer(basis_topk=3)
    x = torch.randn((2,) + grid + (16,))
    m.eval()
    y = m(x, grid)
    assert y.shape == x.shape and torch.isfinite(y).all()
    # 参与求和的基被裁到 3 条：把非 top3 的 coef 清零应得到同一结果
    with torch.no_grad():
        coef = m.amplitude().unsqueeze(1) * m.coef
        score = coef.abs().sum(-1)
        keep = torch.topk(score, 3).indices
        mask = torch.zeros_like(score).index_fill_(0, keep, 1.0)
    c0 = m.coef.detach().clone()
    with torch.no_grad():
        m.coef.copy_(c0 * mask.unsqueeze(-1))
    m.eval()
    y2 = m(x, grid)
    assert float((y - y2).abs().max()) < 1e-5


# ---------------------------------------------------------------- 局部运动支路
def test_local_motion_is_identity_at_init():
    """零位移 + 零 gain ⇒ 与不开这条支路逐位一致（迁移权重不会被打扰）。"""
    torch.manual_seed(0)
    a, grid = _mixer(local_motion=False)
    torch.manual_seed(0)
    b, _ = _mixer(local_motion=True)
    b.load_state_dict(a.state_dict(), strict=False)
    x = torch.randn((2,) + grid + (16,))
    a.eval(); b.eval()
    ya, yb = a(x, grid), b(x, grid)
    assert float((ya - yb).abs().max()) < 1e-6


def test_local_motion_acts_once_flow_is_nonzero():
    torch.manual_seed(0)
    m, grid = _mixer(local_motion=True)
    m.eval()
    x = torch.randn((2,) + grid + (16,))
    y0 = m(x, grid)
    with torch.no_grad():
        m.flow_proj.weight.normal_(0, 0.5)
        m.motion_gain.fill_(1.0)
    y1 = m(x, grid)
    assert float((y0 - y1).abs().max()) > 1e-4


def test_local_motion_warp_is_convex():
    """重采样是凸组合（权重非负、和为 1），所以 |warp(u)| ≤ max|u|。"""
    torch.manual_seed(1)
    m, grid = _mixer(local_motion=True)
    m.eval()
    with torch.no_grad():
        m.flow_proj.weight.normal_(0, 2.0)          # 把位移推到饱和
    u = torch.randn((2,) + grid + (16,)).reshape(2, -1, 16)   # _warp 吃展平输入
    w = m._warp(u, grid)
    assert float(w.abs().max()) <= float(u.abs().max()) + 1e-5
    assert w.shape == u.shape


def test_local_motion_gradients_flow():
    m, grid = _mixer(local_motion=True)
    m.train()
    with torch.no_grad():
        m.flow_proj.weight.normal_(0, 0.3)
        m.motion_gain.fill_(1.0)
    x = torch.randn((2,) + grid + (16,), requires_grad=False)
    m(x, grid).sum().backward()
    assert m.flow_proj.weight.grad is not None
    assert float(m.flow_proj.weight.grad.abs().max()) > 0
    assert m.motion_gain.grad is not None


# ---------------------------------------------------------------- 交付清单
def test_export_roundtrip_keeps_shared_bases():
    m = WaveUnifiedModel(_flow_cfg())
    d = tempfile.mkdtemp()
    p = os.path.join(d, "wm.safetensors")
    man = save_model(m, p)
    assert man["num_tensors"] < len(m.state_dict())        # 有别名被去重
    assert man["aliases"]
    assert man["num_params"] < man["num_params_shared"]    # 逻辑参数 > 唯一张量
    m2 = load_model(None, p)
    assert m2.image_blocks[0].mix.bases is m2.bases        # 加载后仍是同一份
    for (k, a), (k2, b) in zip(m.state_dict().items(), m2.state_dict().items()):
        assert k == k2
        assert torch.equal(a, b), k


def test_manifest_verify_detects_tamper():
    m = WaveUnifiedModel(_flow_cfg())
    p = os.path.join(tempfile.mkdtemp(), "wm.safetensors")
    save_model(m, p)
    assert verify_model(p)["ok"]
    with open(p, "r+b") as f:                              # 翻一个数据字节
        f.seek(os.path.getsize(p) - 8)
        f.write(b"\x01\x02\x03\x04")
    r = verify_model(p)
    assert not r["ok"] and not r["checks"]["sha256"]


def test_manifest_records_arch_and_cfg():
    m = WaveUnifiedModel(_flow_cfg())
    p = os.path.join(tempfile.mkdtemp(), "wm.safetensors")
    save_model(m, p)
    man = read_manifest(p)
    assert "wave-unified" in man["arch"] and "text-sgc" in man["arch"]
    assert man["cfg"]["text_mixer"] == "sgc"
    assert man["num_params"] > 0
    assert arch_tag(m) == man["arch"]


# ---------------------------------------------------------------- 微调边界
def test_default_scope_freezes_whole_text_tower():
    m = WaveUnifiedModel(_flow_cfg())
    sc = FinetuneScope()
    apply_scope(m, sc)
    assert_scope(m, sc)
    text_params = [p for n, p in m.named_parameters()
                   if "text_blocks." in n or n.startswith("text_embed")
                   or n.startswith("lm_head") or n.startswith("text_head")]
    assert text_params and not any(p.requires_grad for p in text_params)


def test_assert_scope_catches_text_unfreeze():
    m = WaveUnifiedModel(_flow_cfg())
    sc = FinetuneScope()
    apply_scope(m, sc)
    next(iter(m.text_blocks[0].parameters())).requires_grad_(True)
    try:
        assert_scope(m, sc)
    except AssertionError as e:
        assert "文本主干" in str(e)
    else:
        raise AssertionError("文本被解冻却没报错")


def test_param_groups_are_disjoint_and_basis_has_smaller_lr():
    m = WaveUnifiedModel(_flow_cfg())
    sc = FinetuneScope()
    apply_scope(m, sc)
    groups = param_groups(m, lr_main=2e-4, lr_basis=2e-5)
    names = [g["name"] for g in groups]
    assert "wave_bases" in names and "readout_mod" in names
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids))                     # 无参数被分进两组
    lrs = {g["name"]: g["lr"] for g in groups}
    assert lrs["wave_bases"] < lrs["readout_mod"]
    rep = scope_report(m, sc)
    assert 0.0 < rep["ratio"] < 1.0


def test_scope_can_train_text_when_explicitly_allowed():
    m = WaveUnifiedModel(_flow_cfg())
    sc = FinetuneScope(freeze_text=False, train_mixer_io=False, train_ffn=False)
    apply_scope(m, sc)
    assert_scope(m, sc)
    assert any(p.requires_grad for n, p in m.named_parameters()
               if "text_blocks." in n)


# ---------------------------------------------------------------- 长视频分块
def test_chunked_length_and_finiteness_odd_T():
    m = WaveUnifiedModel(_flow_cfg()).eval()
    ids = torch.randint(1, 256, (2, 4))
    for T, ct, halo in ((7, 4, 1), (7, 3, 0), (5, 8, 1)):
        o = chunked_video_sample(m, (2, 4, T, 8, 8), ids, chunk_t=ct, halo=halo,
                                 steps=3, generator=torch.Generator().manual_seed(0))
        assert o.shape == (2, 4, T, 8, 8), (T, ct, halo)
        assert torch.isfinite(o).all()


def test_single_chunk_equals_euler():
    """块数=1 时必须与整段采样逐位一致，否则说明分块逻辑偷偷改了轨迹。"""
    m = WaveUnifiedModel(_flow_cfg()).eval()
    ids = torch.randint(1, 256, (2, 4))
    a = chunked_video_sample(m, (2, 4, 5, 8, 8), ids, chunk_t=99, halo=0, steps=4,
                             generator=torch.Generator().manual_seed(0))
    b = euler_wave(m, (2, 4, 5, 8, 8), ids, steps=4, modality="video",
                   generator=torch.Generator().manual_seed(0))
    assert float((a - b).abs().max()) < 1e-6


def test_chunked_is_deterministic_with_seed():
    m = WaveUnifiedModel(_flow_cfg()).eval()
    ids = torch.randint(1, 256, (1, 4))
    a = chunked_video_sample(m, (1, 4, 6, 8, 8), ids, chunk_t=3, halo=1, steps=3,
                             generator=torch.Generator().manual_seed(3))
    b = chunked_video_sample(m, (1, 4, 6, 8, 8), ids, chunk_t=3, halo=1, steps=3,
                             generator=torch.Generator().manual_seed(3))
    assert float((a - b).abs().max()) == 0.0


def test_chunked_rejects_non_video_shape():
    m = WaveUnifiedModel(_flow_cfg()).eval()
    try:
        chunked_video_sample(m, (1, 4, 8), None, steps=2)
    except ValueError as e:
        assert "视频形状" in str(e)
    else:
        raise AssertionError("非 5 维输入没被拒绝")
