# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""``sgc-phase`` 守护测试：三形式对偶 / O(1) 状态 / 因果 / 纯度 / 核带宽。

与 ``test_mixer_math.py`` / ``test_gates_selective.py`` 同口径（fp32 CPU，
atol=1e-4）。全部在 CPU 上可跑，不依赖外部权重或数据集。
"""
from __future__ import annotations

import math

import pytest
import torch

from simplcore.core.arch.sgc_phase import PhaseBoundSGC, PhaseSpectrumMemory
from simplcore.core.arch.purity import attention_like_modules, assert_source_attention_free
from simplcore.core.arch.registry import get_mixer_spec
from simplcore.core.model.config import SimplCoreConfig, analytic_params


def _cfg(**kw):
    d = dict(vocab_size=64, dim=32, num_layers=1, num_bases=8,
             decay_max=64, local_kernel=4, mixer="sgc-phase",
             sgc_phase_bases=32, sgc_phase_chunk=8,
             sgc_phase_alpha=20.0, num_heads=4)
    d.update(kw)
    return SimplCoreConfig(**d)


def _mixer(**kw):
    torch.manual_seed(0)
    return PhaseBoundSGC(dim=32, num_bases=8, decay_max=64, local_kernel=4,
                         phase_bases=32, phase_chunk=8, phase_alpha=20.0, **kw)


def test_registry_and_config():
    spec = get_mixer_spec("sgc-phase")
    assert spec.family == "sgc"
    cfg = _cfg().validate()
    assert cfg.mixer == "sgc-phase"
    assert analytic_params(cfg) > 0
    with pytest.raises(ValueError):
        _cfg(sgc_phase_bases=0).validate()
    with pytest.raises(ValueError):
        _cfg(sgc_phase_rho=1.5).validate()


def test_purity_three_layers():
    from simplcore.core.arch.purity import assert_pure_config, assert_registry_pure
    assert_pure_config(_cfg().validate())
    assert_registry_pure()
    assert attention_like_modules(_mixer()) == []
    assert_source_attention_free()


def test_phase_memory_triple_form():
    """整段(分块扫描) ↔ 分块 ↔ 流式 三形式逐位一致。"""
    torch.manual_seed(1)
    mem = PhaseSpectrumMemory(dim=16, bases=24, alpha=20.0, chunk=8)
    h = torch.randn(2, 40, 16)
    o_full, _ = mem.forward(h)
    s = mem.init_state(2, h.device, h.dtype)
    chunks = []
    for i in range(0, 40, 8):
        o, s = mem.chunk_forward(h[:, i:i + 8], s)
        chunks.append(o)
    o_chunk = torch.cat(chunks, dim=1)
    assert torch.allclose(o_full, o_chunk, atol=1e-5)
    s2 = mem.init_state(2, h.device, h.dtype)
    steps = []
    for t in range(40):
        o, s2 = mem.step(h[:, t:t + 1], s2)
        steps.append(o)
    o_step = torch.cat(steps, dim=1)
    assert torch.allclose(o_full, o_step, atol=1e-5)


def test_state_bytes_independent_of_length():
    """常驻状态字节与 L 无关；三形式状态形状相同。"""
    m = _mixer()
    b1 = m.streaming_state_bytes(1)
    # 解析式：原 SGC 递推状态 (2·M·D + (K−1)·D + 证据门标量) + 地址谱 P·D 复数
    base = (2 * 8 * 32 + 3 * 32 + (1 if m.evidence_gate else 0)) * 4
    assert m.phase.state_bytes(1) == 32 * 32 * 8
    assert b1 == base + m.phase.state_bytes(1)
    st = m.init_state(1, torch.device("cpu"), torch.float32)
    assert st.delta_state.shape == (1, 32, 32)
    for L in (8, 64, 512):
        x = torch.randn(1, L, 32)
        out = m(x)
        assert out.shape == x.shape
        assert m.streaming_state_bytes(1) == b1


def test_strict_causality():
    torch.manual_seed(2)
    m = _mixer().eval()
    x = torch.randn(1, 24, 32)
    with torch.no_grad():
        a = m(x)
        x2 = x.clone(); x2[:, 12:] += 10.0
        b = m(x2)
    assert torch.allclose(a[:, :12], b[:, :12], atol=1e-6)


def test_kernel_bandwidth_suppresses_neighbors():
    """α 是主干权重：近邻相干 exp(−α²‖Δk‖²/2) 远小于线性点积相似度。"""
    torch.manual_seed(3)
    mem = PhaseSpectrumMemory(dim=64, bases=2048, alpha=60.0)
    k = torch.randn(1, 1, 64); k = k / k.norm(dim=-1, keepdim=True)
    n = (k + 0.05 * torch.randn(1, 1, 64)); n = n / n.norm(dim=-1, keepdim=True)
    dot = float((k * n).sum())
    ph_k, ph_n = mem.phase(k), mem.phase(n)
    coh = float(torch.abs((torch.conj(ph_k) * ph_n).sum(-1)).mean() / mem.bases)
    assert dot > 0.9 and coh < 0.1


def test_gradients_and_aux():
    m = _mixer(phase_learn_omega=True, phase_omega_ortho_aux=True)
    x = torch.randn(2, 16, 32)
    loss = m(x).square().mean()
    loss.backward()
    assert m.phase.omega.grad is not None
    assert m.phase.alpha.grad is not None
    assert m.phase.inject_gate.grad is not None   # 可学注入门参与 out_proj 读出
    aux = m.phase_aux_loss(x)
    assert aux is not None and torch.isfinite(aux)
    assert m.phase.ortho_aux_loss(x).requires_grad


def test_phase_only_isolation():
    m = _mixer(phase_only=True)
    z = m._scale_base(torch.ones(1, 4, 32))
    assert float(z.abs().max()) == 0.0


def test_rho_decay_matches_step():
    """ρ<1 时块内加权 cumsum 与逐 token 递推一致。"""
    torch.manual_seed(4)
    mem = PhaseSpectrumMemory(dim=8, bases=12, alpha=10.0, rho=0.9, chunk=6)
    h = torch.randn(1, 18, 8)
    o_full, _ = mem.forward(h)
    s = mem.init_state(1, h.device, h.dtype)
    steps = []
    for t in range(18):
        o, s = mem.step(h[:, t:t + 1], s)
        steps.append(o)
    assert torch.allclose(o_full, torch.cat(steps, dim=1), atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_low_precision_streaming(dtype):
    """bf16/fp16 流式：相位在 fp32 累计，状态仍是 complex64，不升 complex128。

    调用口径与 ``SimplCoreModel.init_stream`` 一致：init_state 的 dtype 参数
    必须传计算精度，否则 conv_buf 与输入精度不一致（主干原有约束）。
    """
    torch.manual_seed(5)
    m = _mixer().to(dtype).eval()
    x = torch.randn(1, 12, 32, dtype=dtype)
    st = m.init_state(1, x.device, dtype)
    assert st.delta_state.dtype == torch.complex64
    ph = m.phase.phase(x)
    assert ph.dtype == torch.complex64
    with torch.no_grad():
        out = []
        for t in range(12):
            o, st = m.step(x[:, t:t + 1], st)
            out.append(o)
        y = torch.cat(out, dim=1)
        z = m(x)
    assert y.dtype == dtype and torch.isfinite(y.float()).all()
    assert torch.isfinite(z.float()).all()
    assert st.delta_state.dtype == torch.complex64


def test_state_bytes_low_precision_unchanged():
    """低精度不增加常驻状态字节：complex64 与 fp32 一致。"""
    mem = PhaseSpectrumMemory(dim=32, bases=32)
    assert mem.state_bytes(1, torch.float32) == mem.state_bytes(1, torch.bfloat16)
    assert mem.init_state(1, torch.device("cpu"), torch.bfloat16).dtype == torch.complex64


# ---------------------------------------------------------------------------
# 小语料训练暴露的两处真实缺陷：内容读出淹没主干、uint32 语料分片不兼容
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["off", "out_proj", "residual"])
def test_content_modes_forward_backward(mode):
    """三档接法都能前向/反向；off 档完全不计算内容通路。"""
    torch.manual_seed(6)
    m = _mixer(content_mode=mode, gate_init=-4.0)
    x = torch.randn(1, 16, 32)
    y = m(x)
    y.square().mean().backward()
    assert torch.isfinite(y).all()
    assert m.phase.inject_gate.grad is None or torch.isfinite(m.phase.inject_gate.grad)
    if mode == "off":
        assert m._content_branch(m.norm(x)) is None
        assert m._content_step(m.norm(x[:, :1]),
                               m.init_state(1, x.device, torch.float32))[0] is None
    else:
        assert m._content_branch(m.norm(x)) is not None


def test_off_mode_matches_pure_sgc_bitwise():
    """off 档的前向与纯 SGC 逐位一致 —— LM 零回归的守护。"""
    from simplcore.core.arch.sgc import SpectralGlobalConv
    torch.manual_seed(9)
    pure = SpectralGlobalConv(dim=32, num_bases=8, decay_max=64, local_kernel=4).eval()
    torch.manual_seed(9)
    off = PhaseBoundSGC(dim=32, num_bases=8, decay_max=64, local_kernel=4,
                        phase_bases=32, phase_chunk=8, phase_alpha=20.0,
                        content_mode="off").eval()
    x = torch.randn(2, 24, 32)
    with torch.no_grad():
        assert torch.equal(pure(x), off(x))


def test_inject_gate_suppresses_untrained_readout():
    """未训练的相位谱读出 std 约为主干三路的 10 倍；注入门必须能压住它。

    小语料训练实测：内容读出直接进输出时 val_loss 3.398 vs 纯 SGC 2.623。
    gate_init=-4 把差距缩到 0.176，off 档缩到 0.025。
    """
    torch.manual_seed(0)
    m = _mixer(content_mode="out_proj", gate_init=-4.0).eval()
    x = torch.randn(1, 32, 32)
    with torch.no_grad():
        h = m.norm(x)
        raw = m.phase.forward(h)[0]
        gated = m._content_branch(h)
        u = m.in_proj(h) * torch.sigmoid(m.gate_proj(h))
        from simplcore.core.arch.sgc import fft_causal_conv
        y = m._scale_base(fft_causal_conv(u, m.build_kernel(32), m.fft_dtype)
                          + m._local_conv_full(u) + m._instant_term(u))
    assert float(raw.std()) > 5 * float(y.std())
    assert float(gated.std()) < float(raw.std()) * 0.05
    assert abs(float(torch.sigmoid(m.phase.inject_gate)) - 0.018) < 0.002


def test_config_content_mode_validation():
    with pytest.raises(ValueError):
        _cfg(sgc_phase_content_mode="bogus").validate()
    assert _cfg(sgc_phase_content_mode="off").validate().sgc_phase_gate_init == -4.0


def test_uint32_corpus_compat():
    """pack 默认 uint32 落盘；torch.from_numpy 不接受，必须升 int64 且无损。"""
    import numpy as np
    from simplcore.core.training.data.dataset import _torch_compatible_int
    a = np.array([0, 1, 63, 4294967295], dtype=np.uint32)
    out = _torch_compatible_int(a)
    t = torch.from_numpy(out)
    assert t.dtype == torch.int64 and t.tolist() == [0, 1, 63, 4294967295]
    # 已支持的 dtype 逐位不变、不拷贝
    b = np.array([1, 2], dtype=np.int32)
    assert _torch_compatible_int(b) is b


# -- LM 质量杠杆：零初始化通道门 / 幅度归一化 -------------------------------

def test_channel_gate_zero_init_matches_pure_sgc():
    """零门 + base_scale=1：初始前向逐位等于纯 SGC，但梯度可进内容通路。

    标量 sigmoid 注入门在 -8 处梯度约 3e-4，200 步内学不动；线性零门在
    零点梯度为 d(g·o)/dg = o ≠ 0，给相位谱一条真正可学、又不伤 LM 起点的路。
    """
    from simplcore.core.arch.sgc import SpectralGlobalConv
    kw = dict(dim=32, num_bases=8, decay_max=64, local_kernel=4,
              phase_bases=32, phase_chunk=8, phase_alpha=20.0)
    torch.manual_seed(9)
    pure = SpectralGlobalConv(dim=32, num_bases=8, decay_max=64, local_kernel=4).eval()
    x = torch.randn(2, 24, 32)
    for extra in (dict(base_scale_init=1.0, channel_gate=True),
                  dict(base_scale_init=1.0, channel_gate=True, content_norm=True),
                  dict(base_scale_init=1.0, channel_gate=True, gate_init=0.0)):
        # 不能走 _mixer()：它内部 manual_seed(0) 会覆盖这里的 9
        torch.manual_seed(9)
        m = PhaseBoundSGC(**kw, **extra).eval()
        with torch.no_grad():
            assert torch.equal(m(x), pure(x))
        assert m.channel_gate is not None
        assert torch.count_nonzero(m.channel_gate) == 0
        y = m(x)
        y.pow(2).mean().backward()
        assert m.channel_gate.grad is not None
        assert float(m.channel_gate.grad.norm()) > 0
        m.zero_grad()


def test_content_norm_triple_form_duality():
    """归一化是逐位置确定性函数，整段/分块/流式三形式仍逐位对齐。"""
    m = _mixer(content_norm=True, channel_gate=True).eval()
    x = torch.randn(2, 24, 32)
    with torch.no_grad():
        y = m(x)
        st = m.init_state(2, x.device, torch.float32)
        outs = []
        for t in range(x.shape[1]):
            o, st = m.step(x[:, t:t + 1, :], st)
            outs.append(o)
        ys = torch.cat(outs, dim=1)
    assert float((y - ys).abs().max()) < 1e-4
    # 归一化把读出 RMS 对齐到隐状态（通道门为零时主输出不受影响，仅检查函数本身）
    h = m.norm(x)
    raw = m.phase.forward(h)[0]
    post = m._post_content(raw, h)
    assert float(post.std()) < float(raw.std())


def test_lm_lever_param_budget():
    """两个新开关不破坏解析参数账；通道门每层恰增 D 个参数。"""
    from simplcore.core.model.model import SimplCoreModel
    base = _cfg().validate()
    torch.manual_seed(0)
    n0 = SimplCoreModel(base).num_params()
    assert analytic_params(base) == n0
    cfg = _cfg(sgc_phase_channel_gate=True).validate()
    torch.manual_seed(0)
    n1 = SimplCoreModel(cfg).num_params()
    assert analytic_params(cfg) == n1
    assert n1 - n0 == cfg.dim * cfg.num_layers
    # content_norm 是无参数算子，不进参数账
    assert analytic_params(_cfg(sgc_phase_content_norm=True)) == n0
