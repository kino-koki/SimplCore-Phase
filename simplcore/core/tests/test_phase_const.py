# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""CBCA 恒定预算内容寻址守护测试（CPU fp32，与 test_sgc_phase.py 同口径）。"""
from __future__ import annotations

import torch

from simplcore.core.arch.phase_const import ConstantBudgetAddressing as CBCA
from simplcore.core.arch.purity import attention_like_modules, assert_source_attention_free


def _m(**kw):
    torch.manual_seed(0)
    return CBCA(dim=16, bases=32, slots=4, candidates=2, slot_life=4, **kw)


def test_state_and_mac_independent_of_L():
    m = _m()
    sb = [m.state_bytes(1) for _ in (64, 256, 1024, 4096)]
    assert len(set(sb)) == 1
    mac = [m.mac_per_token() for _ in (64, 256, 1024, 4096)]
    assert len(set(mac)) == 1


def test_mac_nearly_independent_of_slots_capacity():
    macs, caps = [], []
    for k in (4, 8, 16, 32):
        torch.manual_seed(0)
        # 真实档比例：P·D 主导项远大于 K·P 打分项
        m = CBCA(dim=64, bases=256, slots=k, candidates=2, slot_life=4)
        macs.append(m.mac_per_token())
        caps.append(k * m.bases * m.dim)
    assert max(macs) / min(macs) <= 1.25          # 预算近常数
    assert caps[-1] / caps[0] >= 4                 # 容量线性增长


def test_triple_form_bitwise_equal():
    m = _m()
    h = torch.randn(2, 29, 16)
    full = m.forward(h)[0]
    st, outs = None, []
    for t in range(h.shape[1]):
        o, st = m.step(h[:, t:t + 1], st)
        outs.append(o)
    assert torch.equal(full, torch.cat(outs, dim=1))
    st, outs = None, []
    for s in range(0, h.shape[1], 6):
        o, st = m.chunk_forward(h[:, s:s + 6], st)
        outs.append(o)
    assert torch.equal(full, torch.cat(outs, dim=1))


def test_strict_causality():
    m = _m()
    h = torch.randn(1, 29, 16)
    h2 = h.clone()
    h2[:, 20:] = torch.randn_like(h[:, 20:])
    a = m.forward(h)[0][:, :20]
    b = m.forward(h2)[0][:, :20]
    assert torch.equal(a, b)


def test_purity():
    assert attention_like_modules(_m()) == []
    assert_source_attention_free()


def test_gradient_reaches_content_path():
    m = _m()
    h = torch.randn(1, 12, 16)
    out = m.forward(h)[0]
    out.pow(2).mean().backward()
    assert m.inject_gate.grad is not None
    assert torch.isfinite(m.inject_gate.grad)
    assert m.alpha.grad is not None


def test_low_precision_streaming():
    for dt in (torch.bfloat16, torch.float16):
        m = _m()
        st = m.init_state(1, torch.device("cpu"), dt)
        assert st[0].dtype == torch.complex64
        h = torch.randn(1, 1, 16).to(dt)
        o, st = m.step(h, st)
        assert torch.isfinite(o).all()
