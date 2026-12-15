# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""微调配方：把"文本塔不动、只让视觉新自由度长出来"变成可执行约束.

架构层面已经定了边界（文本 SGC / 视觉波场），但边界很容易在微调时被
"顺手解冻一下"破坏：一个 ``requires_grad=True`` 就够把语言能力洗掉。
所以这里把边界写成 ``FinetuneScope`` + ``assert_scope``，训练脚本先过
断言再开跑，越过就报错，不靠人记。

三条原则：
1. **文本塔默认冻结**（``freeze_text=True``）：SGC 主干是逐位迁移来的资产，
   视觉微调没有理由动它；真要解冻，必须显式写 ``freeze_text=False`` 并在
   记录里说明原因。
2. **只训练新自由度**：波基的 ``d/ρ/φ``（``bases.raw_*``）、每模态读出
   ``coef/amplitude``、调制头、可选的运动支路；主干投影与 FFN 默认冻结。
3. **学习率分组**：波基参数（度数级、敏感）用更小的 lr；读出与调制头用主 lr。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch.nn as nn

__all__ = ["FinetuneScope", "apply_scope", "param_groups", "assert_scope",
           "scope_report"]


@dataclass
class FinetuneScope:
    """一次微调允许动哪些参数。默认 = "视觉侧最小可用配方"。"""
    freeze_text: bool = True          # 文本 SGC 主干 + 词嵌入 + lm_head
    train_bases: bool = True          # 共享波基：d / ρ / φ
    train_readout: bool = True        # 每模态 coef + amp_logits
    train_modulation: bool = True     # 时间/文本调制头（flow 模式）
    train_motion: bool = True         # 局部运动支路（local_motion）
    train_mixer_io: bool = False      # in_proj / out_proj / gate_proj / feed / out_scale
    train_ffn: bool = False           # 视觉 FFN（共享，动了就影响两路）
    train_heads: bool = False         # image_head / video_head


def _name_of(model: nn.Module, p: nn.Parameter) -> str:
    for n, q in model.named_parameters():
        if q is p:
            return n
    return "<unnamed>"


def apply_scope(model: nn.Module, scope: FinetuneScope) -> Dict[str, int]:
    """按 scope 设置 ``requires_grad``；返回 {可训练, 冻结} 参数量。"""
    stats = {"trainable": 0, "frozen": 0, "trainable_names": 0}
    for name, p in model.named_parameters():
        text = ("text_blocks." in name or name.startswith("text_embed")
                or name.startswith("lm_head") or name.startswith("text_head"))
        allow = True
        if text:
            allow = not scope.freeze_text
        elif "bases." in name:                       # 共享波基
            allow = scope.train_bases
        elif name.endswith("coef") or name.endswith("amp_logits"):
            allow = scope.train_readout
        elif ".mod." in name or "cond_coef" in name or name.startswith("t_mlp") \
                or name.startswith("text_cond"):
            allow = scope.train_modulation
        elif "motion_gain" in name or "flow_conv" in name or "flow_proj" in name:
            allow = scope.train_motion
        elif name.endswith(("image_head.weight", "image_head.bias",
                            "video_head.weight", "video_head.bias")):
            allow = scope.train_heads
        elif ".ffn." in name or name.startswith("vis_ffn"):
            allow = scope.train_ffn
        else:                                        # 混合器投影等
            allow = scope.train_mixer_io
        p.requires_grad_(allow)
        if allow:
            stats["trainable"] += p.numel()
            stats["trainable_names"] += 1
        else:
            stats["frozen"] += p.numel()
    return stats


def param_groups(model: nn.Module, lr_main: float = 2e-4,
                 lr_basis: float = 2e-5, weight_decay: float = 0.0
                 ) -> List[Dict[str, object]]:
    """按参数类型分组：波基单独一组（lr 小一个量级），避免把度数洗掉。"""
    basis, main = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (basis if "bases." in name else main).append(p)
    groups = []
    if basis:
        groups.append({"params": basis, "lr": lr_basis, "name": "wave_bases"})
    if main:
        groups.append({"params": main, "lr": lr_main, "name": "readout_mod"})
    return groups


def assert_scope(model: nn.Module, scope: FinetuneScope) -> None:
    """执行前硬校验：边界被破坏就直接抛错，不带病开跑。"""
    bad = []
    for name, p in model.named_parameters():
        is_text = ("text_blocks." in name or name.startswith("text_embed")
                   or name.startswith("lm_head") or name.startswith("text_head"))
        if is_text and scope.freeze_text and p.requires_grad:
            bad.append(name)
    if bad:
        raise AssertionError(f"文本主干被解冻了 {len(bad)} 项（首个：{bad[0]}）；"
                             f"冻结文本是硬约束，若确实要改请显式 freeze_text=False")
    if not any(p.requires_grad for p in model.parameters()):
        raise AssertionError("没有任何可训练参数：scope 把所有东西都冻住了")


def scope_report(model: nn.Module, scope: FinetuneScope) -> Dict[str, object]:
    """给人看的对账：哪些可训、各多少参数、文本是否冻结。"""
    t = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tot = sum(p.numel() for p in model.parameters())
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    return {"trainable": t, "total": tot, "ratio": t / max(tot, 1),
            "n_trainable": len(names),
            "text_frozen": scope.freeze_text,
            "sample": names[:8]}
