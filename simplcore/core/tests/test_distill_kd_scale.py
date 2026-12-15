# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""蒸馏损失的尺度回归测试。

背景：``scripts/distill.py`` 曾用 ``F.kl_div(..., reduction="batchmean")`` 计算
在 (B, L, V) 张量上的蒸馏项。batchmean 只按第一维（batch）除，等于把 L 个位置
的 KL 累加却漏除 L —— books（L=256）实测 kd≈520 而 ce≈2.6，α=0.7 实际相当于
α=1，CE 完全不参与，再叠加 grad-clip 就退化成"只沿教师方向走"。

这里把口径钉死：kd 必须与**逐 token 平均 KL**同量级（±10%），且与 batch/L
规模无关。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F

DISTILL = Path(__file__).resolve().parents[3] / "scripts" / "distill.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("distill_under_test", DISTILL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _reference_kd(s_logits: torch.Tensor, t_logits: torch.Tensor, T: float) -> float:
    """逐 token 的 KL（scipy 口径）：mean over (B,L) of Σ p(log p − log q)。"""
    logp = F.log_softmax(s_logits / T, dim=-1)
    p = F.softmax(t_logits / T, dim=-1)
    return float((p * (p.log() - logp)).sum(-1).mean() * (T * T))


def test_kd_matches_per_token_kl():
    torch.manual_seed(0)
    B, L, V, T = 4, 128, 97, 2.0
    s = torch.randn(B, L, V)
    t = torch.randn(B, L, V)
    mod = _load_module()
    got = float(mod.kd_loss(s, t, T))
    want = _reference_kd(s, t, T)
    assert abs(got - want) <= 0.1 * abs(want) + 1e-6, (got, want)


def test_kd_independent_of_batch_and_length():
    """同分布下，换 batch/L 不应让 kd 量级漂移（旧的 batchmean 会差 L 倍）。"""
    torch.manual_seed(1)
    mod = _load_module()
    T = 2.0
    vals = []
    for B, L in ((2, 64), (8, 256)):
        s = torch.randn(B, L, 97)
        t = torch.randn(B, L, 97)
        vals.append(float(mod.kd_loss(s, t, T)))
    ratio = max(vals) / max(min(vals), 1e-9)
    assert ratio < 3.0, vals


def test_kd_zero_when_student_equals_teacher():
    mod = _load_module()
    logits = torch.randn(2, 32, 97)
    assert abs(float(mod.kd_loss(logits, logits.clone(), 2.0))) < 1e-6
