# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""扩散侧的 flow-matching 训练/采样循环（SGC DiT 专用）.

与语言侧 ``core/training/trainer.py`` 并列，不共用：扩散目标不是交叉熵，
而是条件速度场回归，且需要 CFG 的 cond 丢弃、bf16 autocast、按步长调度。
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["flow_batch", "flow_matching_loss", "euler_sample", "train_step"]


def flow_batch(x0: torch.Tensor, generator: Optional[torch.Generator] = None
               ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """构造 flow-matching 训练三元组 ``(x_t, t, v_target)``，t ~ U[0,1]。

    采用最简单的线性插值路径 ``x_t = (1-t)x0 + t*eps``，目标速度 ``v = eps-x0``。
    H3 / U1.6 都是 flow matching，但具体 sigma 调度未公开 —— 这里用线性路径
    作为可复现基线，训练脚本里可换成公开的 logit-normal 调度。
    """
    eps = torch.randn_like(x0, generator=generator)
    t = torch.rand(x0.shape[0], device=x0.device, generator=generator)
    t_b = t.reshape(-1, *([1] * (x0.dim() - 1)))
    x_t = (1.0 - t_b) * x0 + t_b * eps
    return x_t, t, eps - x0


def flow_matching_loss(model: nn.Module, video: torch.Tensor,
                       audio: Optional[torch.Tensor], text: Optional[torch.Tensor],
                       cfg_drop: float = 0.1,
                       generator: Optional[torch.Generator] = None) -> Dict[str, torch.Tensor]:
    """视频（+音频）的 flow-matching MSE，含 CFG 的 cond 丢弃。"""
    x_t, t, v = flow_batch(video, generator)
    if audio is not None:
        a_t, _, av = flow_batch(audio, generator)
    else:
        a_t, av = None, None
    if text is not None and cfg_drop > 0:
        mask = (torch.rand(text.shape[0], device=text.device,
                           generator=generator) < cfg_drop).float()
        text = text * (1 - mask).reshape(-1, 1, 1)
    out = model(x_t, a_t, t, text)
    v_hat = out[0] if isinstance(out, tuple) else out
    loss_v = F.mse_loss(v_hat.float(), v.float())
    loss_a = (F.mse_loss(out[1].float(), av.float())
              if (audio is not None and isinstance(out, tuple)) else torch.zeros_like(loss_v))
    total = loss_v + 0.1 * loss_a
    return {"loss": total, "loss_video": loss_v.detach(), "loss_audio": loss_a.detach()}


@torch.no_grad()
def euler_sample(model: nn.Module, shape: Tuple[int, ...], text: torch.Tensor,
                 steps: int = 50, guidance: float = 1.0,
                 device: Optional[torch.device] = None) -> torch.Tensor:
    """从纯噪声积分到 ``t=1``：``x <- x + dt * v``（默认 50 步，与 U1.6 一致）。"""
    device = device or next(model.parameters()).device
    x = torch.randn(shape, device=device)
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((shape[0],), i * dt, device=device)
        v = model(x, t, text)
        v = v[0] if isinstance(v, tuple) else v
        if guidance > 1.0:
            v_uncond = model(x, t, torch.zeros_like(text))
            v_uncond = v_uncond[0] if isinstance(v_uncond, tuple) else v_uncond
            v = v_uncond + guidance * (v - v_uncond)
        x = x + dt * v
    return x


def train_step(model: nn.Module, opt: torch.optim.Optimizer, batch: Dict[str, torch.Tensor],
               dtype: torch.dtype = torch.bfloat16, grad_clip: float = 1.0,
               scaler: Optional[torch.amp.GradScaler] = None) -> Dict[str, float]:
    """一步训练：autocast 前向 + 梯度裁剪。``batch`` 需含 video/text（可选 audio）。"""
    model.train()
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=batch["video"].device.type, dtype=dtype,
                        enabled=dtype != torch.float32):
        stats = flow_matching_loss(model, batch["video"], batch.get("audio"),
                                   batch.get("text"))
        loss = stats["loss"]
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(opt)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
    return {k: float(v) for k, v in stats.items()}
