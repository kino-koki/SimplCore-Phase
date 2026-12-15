# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""``sgc-d``（delta 规则内容寻址）的守护测试。

被守护的契约（任何一条破了都是架构事故）：

1. **三种形式同算子**：整段（分块扫描）/ 逐 token 流式 / 带状态分块训练，
   在 fp32 误差内一致；且与朴素逐步递推逐位一致（数学而非近似）。
2. **严格因果**：改动未来 token 不影响过去输出。
3. **O(1) 状态**：常驻状态字节与序列长度无关，且随开启/关闭精确记账。
4. **读出在写前**：查询词元自己的写入不污染自己的读出（MQAR 的前提）。
5. **全链梯度**：key/val/qry/beta/注入门全部收到非零梯度。
6. **纯度**：不引入任何注意力符号；参数账与实际参数逐位一致。
"""
from __future__ import annotations

import pytest
import torch

from simplcore.core.arch.cad import ContentAddressedSGC
from simplcore.core.arch.delta import DeltaMemory
from simplcore.core.arch.purity import assert_attention_free
from simplcore.core.model.config import SimplCoreConfig, analytic_params
from simplcore.core.model.model import SimplCoreModel


def _mk(**kw) -> ContentAddressedSGC:
    torch.manual_seed(1234)
    base = dict(dim=64, num_bases=16, delta_heads=8, delta_chunk=8)
    base.update(kw)
    return ContentAddressedSGC(**base)


# -- 1. 三种形式同算子 -------------------------------------------------------

@pytest.mark.parametrize("L", [8, 17, 64])
def test_chunk_matches_naive_recurrence(L: int) -> None:
    """块内并行 == 朴素逐步递推（严格，不是"误差内"的口径问题）。"""
    torch.manual_seed(7)
    mem = DeltaMemory(dim=32, heads=4, chunk=8)
    h = torch.randn(2, L, 32)
    with torch.no_grad():
        o, S = mem.forward(h)
        ref_S = mem.init_state(2)
        k, q, v, beta = mem._project(h)
        outs = []
        for t in range(L):
            kt = k[:, :, t].float()
            qt = q[:, :, t].float()
            vt = v[:, :, t].float()
            bt = beta[:, :, t].float()
            outs.append(torch.einsum("bhd,bhde->bhe", qt, ref_S))
            w = bt * (vt - torch.einsum("bhd,bhde->bhe", kt, ref_S))
            ref_S = ref_S + kt.unsqueeze(-1) * w.unsqueeze(-2)
        ref = torch.stack(outs, dim=1).reshape(2, L, 32)
    assert (o - ref).abs().max() < 2e-6
    assert (S - ref_S).abs().max() < 2e-6


def test_step_matches_chunk() -> None:
    torch.manual_seed(11)
    mem = DeltaMemory(dim=32, heads=4, chunk=16)
    h = torch.randn(3, 45, 32)
    with torch.no_grad():
        o_full, S = mem.forward(h)
        st = mem.init_state(3)
        outs = []
        for t in range(45):
            ot, st = mem.step(h[:, t:t + 1], st)
            outs.append(ot)
        o_step = torch.cat(outs, dim=1)
    assert (o_full - o_step).abs().max() < 2e-6
    assert (S - st).abs().max() < 2e-6


def test_read_before_write_is_isolated() -> None:
    """第 0 个 token 的读出必须是 0：它之前没有任何写入。"""
    mem = DeltaMemory(dim=16, heads=2, chunk=4)
    h = torch.randn(2, 3, 16)
    with torch.no_grad():
        o, _ = mem.forward(h)
    assert float(o[:, 0].abs().max()) == 0.0


# -- 2. 模型级三形式 + 因果 ------------------------------------------------

def _model(**kw) -> SimplCoreModel:
    cfg = SimplCoreConfig.from_dict({
        "vocab_size": 64, "dim": 64, "num_layers": 2, "num_bases": 16,
        "mixer": "sgc-d", "sgc_delta_heads": 8, "sgc_delta_chunk": 8, **kw})
    torch.manual_seed(3)
    return SimplCoreModel(cfg).eval()


def test_model_stream_full_chunk_agree() -> None:
    m = _model()
    x = torch.randint(0, 64, (2, 32))
    with torch.no_grad():
        full = m(x)
        st = m.init_stream(2)
        outs = []
        for t in range(32):
            lg, st = m.stream_step(x[:, t], st)
            outs.append(lg.unsqueeze(1))
        stream = torch.cat(outs, dim=1)

        st2 = m.init_stream(2)
        outs = []
        for s in range(0, 32, 8):
            lg, _loss, _n, st2 = m.forward_chunk_step(x[:, s:s + 8], None, st2)
            outs.append(lg)
        chunk = torch.cat(outs, dim=1)
    assert (full - stream).abs().max() < 2e-5
    assert (full - chunk).abs().max() < 2e-5
    assert (full.argmax(-1) == stream.argmax(-1)).float().mean() == 1.0


def test_strict_causality() -> None:
    m = _model()
    x = torch.randint(0, 64, (2, 32))
    x2 = x.clone()
    x2[:, 20:] = (x2[:, 20:] + 1) % 64
    with torch.no_grad():
        a, b = m(x), m(x2)
    assert (a[:, :20] - b[:, :20]).abs().max() < 2e-5
    assert (a[:, 20:] - b[:, 20:]).abs().max() > 1e-4   # 未来确实变了


# -- 3. O(1) 状态 ----------------------------------------------------------

def test_stream_bytes_constant_in_length() -> None:
    m = _model()
    b1 = m.stream_bytes(1)
    with torch.no_grad():
        st = m.init_stream(1)
        for _ in range(200):
            _lg, st = m.stream_step(torch.randint(0, 64, (1,)), st)
    assert m.stream_bytes(1) == b1
    # delta 状态 = H·d²·4 B/层，与 L 无关
    assert b1 > 0
    nbytes = sum(t.numel() * t.element_size()
                 for lay in [st] for t in [lay.layers[0].delta_state])
    assert nbytes == 8 * 8 * 8 * 4


def test_delta_state_aware_bytes() -> None:
    base = SimplCoreModel(SimplCoreConfig.from_dict({
        "vocab_size": 64, "dim": 64, "num_layers": 1, "num_bases": 16,
        "mixer": "sgc"})).eval()
    withdelta = SimplCoreModel(SimplCoreConfig.from_dict({
        "vocab_size": 64, "dim": 64, "num_layers": 1, "num_bases": 16,
        "mixer": "sgc-d", "sgc_delta_heads": 8})).eval()
    assert withdelta.stream_bytes(1) > base.stream_bytes(1)
    assert withdelta.stream_bytes(1) - base.stream_bytes(1) == 1 * 8 * 8 * 8 * 4


# -- 4. 梯度 ---------------------------------------------------------------

def test_all_delta_params_get_gradients() -> None:
    torch.manual_seed(5)
    m = _model()
    x = torch.randint(0, 64, (2, 24))
    logits = m(x)
    logits.float().pow(2).mean().backward()
    for name in ("key_w", "val_w", "qry_w", "beta_w", "mem_gate"):
        grads = [p.grad for n, p in m.named_parameters() if name in n]
        assert grads and all(g is not None and g.abs().sum() > 0 for g in grads), name


# -- 5. 纯度与参数账 -------------------------------------------------------

def test_purity_and_params() -> None:
    m = _model()
    assert_attention_free(m)
    cfg = m.config
    assert analytic_params(cfg) == m.num_params()
    # delta 投影确实存在：3·D² + D·H + 1
    d, heads = cfg.dim, cfg.sgc_delta_heads
    from simplcore.core.arch.registry import build_mixer
    base_cfg = SimplCoreConfig.from_dict({
        "vocab_size": 64, "dim": d, "num_layers": 1, "num_bases": 16,
        "mixer": "sgc"})
    delta_extra = sum(p.numel() for p in m.blocks[0].mixer.delta.parameters())
    assert delta_extra == 3 * d * d + d * heads + 1
    assert build_mixer(cfg) is not None


def test_gate_default_midpoint() -> None:
    m = _mk()
    assert abs(float(m.delta.gate) - 0.5) < 1e-6   # σ(0)，记忆立即可用


# -- 7. 集成层契约（本轮两次"看起来架构不行"的真凶） ------------------------

def _mk_model(**kw):
    cfg = SimplCoreConfig.from_dict({
        "vocab_size": 32, "dim": 64, "num_layers": 1, "num_bases": 16,
        "mixer": "sgc-d", "sgc_delta_heads": 4, "sgc_delta_chunk": 32,
        **kw})
    cfg.validate()
    return SimplCoreModel(cfg)


def test_identity_init_survives_model_construction() -> None:
    """模型级 ``apply(init)`` 不得覆盖 delta 的恒等初始化。

    这是本轮最贵的一个 bug：``SimplCoreModel.__init__`` 把所有 ``nn.Linear``
    重置成 ``N(0, init_std)``，``key_w`` 的对角从 1.0 掉到 0.003，于是
    "同一个 token 的 q·k" 也只有 0.02 的余弦，读出退化成近零向量，MQAR-4
    只能停在 ln G。修复后同结构 300 步到 1.000。
    """
    torch.manual_seed(0)
    model = _mk_model(sgc_delta_shift=1)
    mem = [m for m in model.modules() if isinstance(m, DeltaMemory)][0]
    diag = mem.key_w.weight.diag()
    assert diag.min() > 0.9, f"key_w 对角被覆盖：min={diag.min().item():.3f}"
    assert mem.beta_w.weight.abs().max() == 0.0, "beta 必须零初始化（β=0.5）"


def test_delta_shift_reaches_mixer() -> None:
    """``sgc_delta_shift`` 必须真的透传到 mixer（曾恒为 0）。"""
    for shift in (0, 1, 2):
        model = _mk_model(sgc_delta_shift=shift)
        mem = [m for m in model.modules() if isinstance(m, DeltaMemory)][0]
        assert mem.shift == shift


def test_delta_only_layer_still_uses_three_forms() -> None:
    """``delta_only`` 只关三路基线，不破坏整段/分块/流式的一致性。"""
    torch.manual_seed(3)
    model = _mk_model(sgc_delta_shift=1, sgc_delta_only=True)
    x = torch.randint(0, 32, (2, 12))
    with torch.no_grad():
        full = model(x)
        st = model.init_stream(2)
        outs = []
        for t in range(x.shape[1]):
            lg, st = model.stream_step(x[:, t], st)
            outs.append(lg.unsqueeze(1))
        stream = torch.cat(outs, dim=1)
    assert (full - stream).abs().max() < 1e-5


def test_mqar_recall_is_solved_at_init() -> None:
    """恒等初始化让 MQAR-4 在**第 0 步**就近似可解。

    这不是"训练出来的"，是结构性质：key/query/value 三个投影初始恒等时，
    同一个 token 的余弦=1、不同 token≈0.03，矩阵状态读出直接就是取对应
    value。守护这条是为了防止有人把恒等初始化改回随机初始化（那会让
    MQAR 从 1.000 掉回 ln G）。
    """
    from simplcore.core.eval.mqar import make_mqar_batch

    torch.manual_seed(0)
    model = _mk_model(sgc_delta_shift=1, sgc_delta_only=True)
    b = make_mqar_batch(64, 4, 32, 0, None, torch.Generator().manual_seed(5))
    with torch.no_grad():
        out = model(b.tokens, None)
        logits = out[0] if isinstance(out, tuple) else out
        acc = (logits[:, b.answer_pos].argmax(-1)
               == b.targets[:, b.answer_pos]).float().mean().item()
    assert acc > 0.9, f"MQAR-4 初始化期召回={acc:.3f}，恒等初始化疑似被破坏"
