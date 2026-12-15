# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""最小 LoRA（只包 nn.Linear），不依赖 peft，能挂在任何 torch 模型上.

为什么要自己写：9B 那边的权重是自定义结构（`linear_attn.out_proj` /
`mlp.down_proj`），peft 的目标名匹配容易漏；而且我们要的是**能算清字节数**
的适配器——`hotswitch` 报的 23.07 MB 必须和真正存盘的文件大小对得上。

约定：
* 适配器只改 ``base(x)`` 之后的增量，``base`` 本身永远冻结；
* 存盘结构 ``{"rank","alpha","targets","sd"}``，``sd`` 的键是
  ``<模块路径>.lora_a`` / ``.lora_b``；
* ``load_adapter(strict=True)`` 会核对键集合与形状，缺一个就报错——
  这一点和"身份写进权重"的验收标准一致：**存下来的东西必须能原样装回去**。
"""
from __future__ import annotations

import os
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn

__all__ = ["LoRALinear", "inject_lora", "lora_parameters", "adapter_state",
           "adapter_nbytes", "save_adapter", "load_adapter", "set_lora_enabled"]


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: int = 32,
                 dropout: float = 0.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_a = nn.Parameter(torch.zeros(rank, base.in_features, device=dev, dtype=dt))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=dt))
        # A 用 Kaiming、B 用零：初始时增量为 0，训练从"原模型"出发，不破坏它
        nn.init.kaiming_uniform_(self.lora_a, a=5 ** 0.5)
        nn.init.zeros_(self.lora_b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = self.drop(x) @ self.lora_a.t() @ self.lora_b.t()
        return out + delta * self.scale


def _iter_parents(model: nn.Module):
    for name, mod in model.named_modules():
        yield name, mod


def inject_lora(model: nn.Module, include: Sequence[str] = ("out_proj", "down_proj"),
                rank: int = 16, alpha: int = 32, dropout: float = 0.0,
                exclude: Sequence[str] = ("visual",),
                ) -> List[str]:
    """按名字片段注入。返回被包住的模块全名列表（排序，便于对账）."""
    hits: List[Tuple[str, str, nn.Linear]] = []
    for parent_name, mod in _iter_parents(model):
        if not isinstance(mod, nn.Linear):
            continue
        full = f"{parent_name}" if parent_name else ""
        if exclude and any(x in full for x in exclude):
            continue
        leaf = full.split(".")[-1]
        if not any(t == leaf or t in full for t in include):
            continue
        parent_path, _, leaf_name = full.rpartition(".")
        hits.append((parent_path, leaf_name, mod))
    for parent_path, leaf_name, lin in hits:
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, leaf_name, LoRALinear(lin, rank=rank, alpha=alpha, dropout=dropout))
    return sorted(f"{p}.{l}" if p else l for p, l, _ in hits)


def lora_parameters(model: nn.Module) -> List[nn.Parameter]:
    return [p for n, p in model.named_parameters() if ".lora_" in n and p.requires_grad]


def adapter_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            out[f"{name}.lora_a"] = mod.lora_a.detach().cpu()
            out[f"{name}.lora_b"] = mod.lora_b.detach().cpu()
    return out


def adapter_nbytes(model: nn.Module) -> int:
    return sum(t.numel() * t.element_size() for t in adapter_state(model).values())


def save_adapter(model: nn.Module, path: str, extra: Dict[str, object] | None = None) -> int:
    sd = adapter_state(model)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {"sd": sd, "n_bytes_fp16": int(sum(t.numel() * 2 for t in sd.values()))}
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    return os.path.getsize(path)


def load_adapter(model: nn.Module, path: str, strict: bool = True,
                 dtype: torch.dtype | None = None) -> Dict[str, object]:
    blob = torch.load(path, map_location="cpu")
    sd: Dict[str, torch.Tensor] = blob["sd"]
    have = set(adapter_state(model).keys())
    if strict and set(sd) != have:
        missing = sorted(have - set(sd))[:3]
        extra = sorted(set(sd) - have)[:3]
        raise KeyError(f"adapter keys mismatch: missing={missing} extra={extra}")
    # 写回：按名字找模块，避免 load_state_dict 的前缀对齐问题
    for key, tensor in sd.items():
        mod_path, _, which = key.rpartition(".")
        mod = model.get_submodule(mod_path)
        if not isinstance(mod, LoRALinear):
            raise TypeError(f"{mod_path} is not LoRALinear")
        param = mod.lora_a if which == "lora_a" else mod.lora_b
        with torch.no_grad():
            param.copy_(tensor.to(param.device, dtype=dtype or param.dtype))
    return {"keys": len(sd), "n_bytes_fp16": blob.get("n_bytes_fp16")}


def set_lora_enabled(model: nn.Module, flag: bool) -> int:
    """临时关掉/恢复适配器（关 = B 置零），用来证明"增量确实在起作用".

    坑：上一版在 `flag=True` 那一支里先把 ``_saved`` 覆盖成 None，再判断它是否
    为 None，于是永远恢复不回来——off/on 两次前向拿到的是同一个被清零的模型，
    于是"适配器改变 logits"被判成 False。恢复必须发生在清空之前。
    """
    n = 0
    for mod in model.modules():
        if not isinstance(mod, LoRALinear):
            continue
        n += 1
        if not flag:
            if getattr(mod, "_saved", None) is None:
                mod._saved = mod.lora_b.detach().clone()
            with torch.no_grad():
                mod.lora_b.zero_()
        elif getattr(mod, "_saved", None) is not None:
            with torch.no_grad():
                mod.lora_b.copy_(mod._saved)
            mod._saved = None
    return n
