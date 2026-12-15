# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""多尺度分层记忆（multi_scale）的守护测试。

被守护的契约（任何一条破了就是架构事故，不是"性能选择"）：

1. **默认关 = 逐位等价**：不开启时不创建任何新参数、输出与历史路径逐位相同。
2. **三种形式同算子**：``forward``（FFT 并行）/ ``forward_chunk``（分块）/
   ``step``（IIR 流式）在 fp32 误差内一致 —— 读门 α 只能是当前 token 的
   因果函数，不能偷看未来，也不能依赖"整段才有的统计量"。
3. **O(1) 状态**：``streaming_state_bytes`` 与单尺度**逐字节相同**，
   且不随序列长度增长（分组只切 M 维，不新增状态张量）。
4. **严格因果**：改动未来 token 不影响过去输出。
5. **极点网格不再病态**：多尺度网格 rank 满、cond < 1e6（logfreq 的
   cond≈1e16 是这次改动的直接动机）。
6. **保守热启动**：单尺度 checkpoint 能以 ``strict=True`` 载入多尺度模块。
7. **纯度**：不引入任何注意力算子/参数名。
"""
from __future__ import annotations

import pytest
import torch

from simplcore.core.arch.purity import assert_attention_free
from simplcore.core.arch.sgc import (SpectralGlobalConv,
                                     _grid_rank_condition,
                                     _init_multiscale_grid)
from simplcore.core.model.config import SimplCoreConfig
from simplcore.core.model.model import SimplCoreModel


def _mk(**kw) -> SpectralGlobalConv:
    torch.manual_seed(1234)
    return SpectralGlobalConv(dim=16, num_bases=8, local_kernel=4, **kw)


def test_disabled_is_bit_identical_and_param_free() -> None:
    """默认关：参数表与输出都必须和"根本没有这个特性"时逐位相同。"""
    torch.manual_seed(7)
    base = SpectralGlobalConv(dim=16, num_bases=8)
    torch.manual_seed(7)
    off = SpectralGlobalConv(dim=16, num_bases=8, multi_scale=False,
                             scale_groups=3)
    x = torch.randn(2, 11, 16)
    assert set(base.state_dict()) == set(off.state_dict())
    assert torch.equal(base(x), off(x))


def test_state_bytes_identical_to_single_scale() -> None:
    on = _mk(multi_scale=True, scale_groups=2)
    off = _mk(multi_scale=False)
    for batch in (1, 3):
        assert on.streaming_state_bytes(batch) == off.streaming_state_bytes(batch)
    # 与序列长度无关：state 形状固定
    st = on.init_state(2, torch.device("cpu"), torch.float32)
    assert st.y1.shape == (2, 8, 16)


@pytest.mark.parametrize("length", [8, 64])
def test_fft_iir_duality(length: int) -> None:
    """并行 FFT 形式与逐 token IIR 形式必须逐位接近（fp32 内）。"""
    m = _mk(multi_scale=True, scale_groups=2, evidence_gate=True,
            path_gate=True)
    m.eval()
    x = torch.randn(2, length, 16)
    with torch.no_grad():
        y = m(x)
        st = m.init_state(2, torch.device("cpu"), torch.float32)
        outs = []
        for t in range(length):
            o, st = m.step(x[:, t:t + 1], st)
            outs.append(o)
        seq = torch.cat(outs, dim=1)
    assert (seq - y).abs().max().item() < 2e-5


@pytest.mark.parametrize("chunk", [3, 4, 6])
def test_chunk_parity(chunk: int) -> None:
    m = _mk(multi_scale=True, scale_groups=2, evidence_gate=True,
            path_gate=True, kernel_norm="analytic_l2")
    x = torch.randn(2, 12, 16)
    y = m(x)
    st = m.init_state(2, x.device, x.dtype)
    ys = []
    for c in range(0, 12, chunk):
        o, st = m.forward_chunk(x[:, c:c + chunk], st)
        ys.append(o)
    assert (torch.cat(ys, dim=1) - y).abs().max().item() < 2e-5


def test_strict_causality() -> None:
    """改动第 t 个之后的 token，不得改变 <= t 的输出。"""
    m = _mk(multi_scale=True, scale_groups=3)
    m.eval()
    x = torch.randn(1, 10, 16)
    with torch.no_grad():
        y0 = m(x)
        x2 = x.clone()
        x2[:, 7:] += 5.0
        y1 = m(x2)
    assert (y1[:, :7] - y0[:, :7]).abs().max().item() < 1e-6
    assert (y1[:, 7:] - y0[:, 7:]).abs().max().item() > 1e-3


def test_read_gate_is_normalised_and_content_dependent() -> None:
    m = _mk(multi_scale=True, scale_groups=3)
    h = m.norm(torch.randn(2, 5, 16))
    alpha = m._scale_alpha(h)
    assert alpha.shape == (2, 5, 3)
    assert (alpha.sum(-1) - 1.0).abs().max().item() < 1e-6
    # 不同内容应给出不同路由（初始化已打破对称）
    assert (alpha[0, 0] - alpha[0, 4]).abs().max().item() > 1e-4


def test_all_params_receive_gradient() -> None:
    m = _mk(multi_scale=True, scale_groups=2, evidence_gate=True,
            path_gate=True)
    m(torch.randn(2, 9, 16)).sum().backward()
    for name, p in m.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum().item() > 0, name


@pytest.mark.parametrize("num_bases", [16, 32, 64])
@pytest.mark.parametrize("groups", [2, 3, 4])
def test_multiscale_grid_is_well_conditioned(num_bases: int, groups: int) -> None:
    """多尺度极点网格必须满秩且 cond < 1e6（logfreq 塌缩的反面）。"""
    rho, theta = _init_multiscale_grid(num_bases, 4096.0, groups)
    assert (rho > 0).all() and (rho < 1).all()
    rank, cond = _grid_rank_condition(theta, L=max(512, 4 * num_bases))
    assert rank == num_bases
    assert cond < 1e6


def test_band_lambdas_are_ordered_by_scale() -> None:
    """段 0 必须是最快（最小 λ），段 G-1 最慢 —— 这是"分层记忆"的定义。"""
    m = _mk(multi_scale=True, scale_groups=3)
    rho, _ = m.oscillator_params()
    lam = 1.0 / (1.0 - rho.detach())
    slices = m._band_slices
    band_means = [lam[s].mean().item() for s in slices]
    assert band_means[0] < band_means[1] < band_means[-1]


def test_single_scale_ckpt_warm_starts_strict() -> None:
    off = _mk(multi_scale=False)
    on = _mk(multi_scale=True, scale_groups=2)
    on.load_state_dict(off.state_dict(), strict=True)
    # 读门被补成全零 → 均匀 1/G
    alpha = on._scale_alpha(on.norm(torch.randn(1, 2, 16)))
    assert (alpha - 1.0 / 2).abs().max().item() < 1e-6


def test_config_surface_and_validate() -> None:
    cfg = SimplCoreConfig(vocab_size=32, dim=32, num_layers=1, num_bases=8,
                          local_kernel=4, tie_embeddings=False,
                          mixer="sgc", sgc_multi_scale=True,
                          sgc_scale_groups=2)
    cfg.validate()
    model = SimplCoreModel(cfg)
    mixer = model.blocks[0].mixer
    assert mixer.multi_scale is True
    assert mixer.scale_groups == 2
    assert_attention_free(mixer)
    with pytest.raises(ValueError, match="sgc_scale_groups"):
        SimplCoreConfig(vocab_size=32, dim=32, num_layers=1, num_bases=8,
                        local_kernel=4, sgc_multi_scale=True,
                        sgc_scale_groups=1).validate()
    # MoK 与多尺度共用核轴：算子层必须直接拒绝，而不是静默覆盖语义
    with pytest.raises(ValueError, match="num_kernels"):
        SpectralGlobalConv(dim=32, num_bases=8, multi_scale=True,
                           num_kernels=2)


def test_model_grad_flow_and_purity() -> None:
    cfg = SimplCoreConfig(vocab_size=32, dim=32, num_layers=2, num_bases=8,
                          local_kernel=4, tie_embeddings=False, mixer="sgc",
                          sgc_multi_scale=True, sgc_scale_groups=2,
                          sgc_kernel_norm="analytic_l2")
    cfg.validate()
    model = SimplCoreModel(cfg)
    ids = torch.randint(0, 32, (2, 12))
    logits = model(ids)
    assert logits.shape[:2] == (2, 12)
    logits.float().sum().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
    assert_attention_free(model)
