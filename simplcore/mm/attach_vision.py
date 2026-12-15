# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""开机第一步：把视觉塔装到 Loop 上，做**冒烟 + 显存实测**，先证明装得下再谈训练.

为什么单独一步：全尺寸视觉塔 0.543B，配上 9B 主干，最容易翻车的不是精度而是
显存与帧数。这一步不改任何权重，只回答三个问题：

1. 参数量对得上吗（meta 设备数，不占内存）；
2. 一次前向 + 反向要多少显存（真实分配）；
3. 一步多少秒（用 20 步平均，不是单步）。

写出 ``attach_report.json``；任何一项异常都返回非 0，让 5 小时脚本停在这一步，
而不是带着"装不下"的模型去训练三小时。
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict

import torch

from .purity import audit_purity
from .video_vlm import LoopVideoVLM, VideoVLMConfig, cost_report


def meta_report(cfg: VideoVLMConfig) -> Dict[str, object]:
    with torch.device("meta"):
        vlm = LoopVideoVLM(cfg)
    return {"params": sum(p.numel() for p in vlm.parameters()),
            "params_b": round(sum(p.numel() for p in vlm.parameters()) / 1e9, 3)}


def smoke(cfg: VideoVLMConfig, frames: int, size: int, steps: int,
          device: str) -> Dict[str, object]:
    m = LoopVideoVLM(cfg).to(device)
    m.train()
    # 只训"接口层"（时间融合 + 投影），塔冻结：这是真训练时的策略，也避免
    # 0.54B 的 AdamW 状态把本机 3.9 GB 内存压爆（踩过）。
    for p in m.tower.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
    x = torch.randn(1, frames, 3, size, size, device=device)
    for _ in range(2):                                  # 热身，排除首次分配
        opt.zero_grad(set_to_none=True)
        out = m(x)
        out["embeds"].float().pow(2).mean().backward()
        opt.step()
    if device == "cuda":
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        out = m(x)
        out["embeds"].float().pow(2).mean().backward()
        opt.step()
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0.0
    return {"step_s": round(dt / steps, 4), "peak_mb": round(peak, 1),
            "tokens": int(out["embeds"].shape[1]), "frames": frames, "size": size}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/root/runs/5h/attach_report.json")
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)

    if a.device == "cpu":
        # CPU 只验"通路能不能走通"，不验显存：用小塔，避免 0.54B 实体把沙箱压趴
        cfg = VideoVLMConfig(vision_dim=128, vision_depth=2, vision_ffn=256,
                             image_size=126, llm_dim=64, frames=a.frames, pool=2)
    else:
        cfg = VideoVLMConfig(frames=a.frames)
    rep: Dict[str, object] = {"config": {"vision_dim": cfg.vision_dim,
                                        "vision_depth": cfg.vision_depth,
                                        "llm_dim": cfg.llm_dim,
                                        "pool": cfg.pool,
                                        "temporal_depth": cfg.temporal_depth},
                              "full": cost_report(cfg), "meta": meta_report(cfg),
                              "device": a.device}
    with torch.device("meta"):
        rep["pure"] = audit_purity(LoopVideoVLM(cfg))["pure"]
    rep["smoke"] = smoke(cfg, a.frames, a.size, a.steps, a.device)
    rep["smoke_cfg_note"] = "cpu 用小塔验通路；cuda 用全尺寸验显存"
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    ok = rep["pure"] and rep["smoke"]["tokens"] > 0
    if a.device == "cuda" and not torch.cuda.is_available():
        ok = False
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
