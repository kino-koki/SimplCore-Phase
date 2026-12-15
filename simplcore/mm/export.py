# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""权重落盘与验收清单（manifest）：交付时必须能被独立复核.

为什么不是"存个 state_dict 就完事"：模型一旦交给别人（或交给另一次会话）
加载，最需要回答的是三件事——**这份权重是不是这份代码产出的、参数量对不对、
架构标签是什么**。所以每次保存都同时写一份 manifest：

* ``sha256``：文件指纹，改一个字节就变；
* ``arch``：架构标签（``simplcore-sgc`` / ``simplcore-wave-unified`` / …）；
* ``cfg``：完整配置（加载时直接据此重建，不靠调用方"记得抄参数"）；
* ``num_params`` / ``num_tensors``：参数量与张量数，供对账；
* ``dispersion``：波基的速度/时频/衰减，出一份可读的"学到了什么运动"。

口径：``verify`` 只校验指纹与结构，不校验效果——效果要靠验收门（生成/打分），
两件事不能混。
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import time
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

__all__ = ["arch_tag", "save_model", "load_model", "read_manifest",
           "verify_model", "sha256_file"]


def sha256_file(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def arch_tag(model: nn.Module) -> str:
    """从配置里推出架构标签（不可猜，必须由 model 自己说）。"""
    cfg = getattr(model, "cfg", None)
    if cfg is None:
        return "simplcore-unknown"
    if hasattr(cfg, "text_mixer"):
        vis = "wave" if getattr(cfg, "num_bases", 0) else "none"
        flow = "-flow" if getattr(cfg, "flow", False) else ""
        return f"simplcore-wave-unified/text-{cfg.text_mixer}/vis-{vis}{flow}"
    return "simplcore-sgc"


def _clean(obj: Any) -> Any:
    """把 dataclass/tuple 变成可 JSON 的纯量结构。"""
    if dataclasses.is_dataclass(obj):
        return {k: _clean(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def save_model(model: nn.Module, path: str,
               extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """保存权重 + ``<path>.manifest.json``；返回 manifest 本身。"""
    from safetensors.torch import save_file

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    # 共享张量（同一份波基被图像/视频塔共用、lm_head 与 text_head 别名、
    # 视觉 FFN 跨块共用）在 safetensors 里不能重复写，否则等于把同一条基
    # 存成互不相干的几份，加载后"共享"就名存实亡。这里按存储地址去重，
    # 把别名记进 manifest，加载时据此判定"缺这些不影响"。
    sd, aliases = {}, {}
    seen = {}
    for k, v in model.state_dict().items():
        key = (v.data_ptr(), tuple(v.shape), str(v.dtype))
        if key in seen:
            aliases[k] = seen[key]
            continue
        seen[key] = k
        sd[k] = v.detach().to("cpu").clone().contiguous()
    save_file(sd, path)

    cfg = getattr(model, "cfg", None)
    manifest: Dict[str, Any] = {
        "arch": arch_tag(model),
        "safetensors": os.path.basename(path),
        "sha256": sha256_file(path),
        "num_tensors": len(sd),
        "num_params": int(sum(v.numel() for v in sd.values())),
        # 逻辑参数量：共享基/共享 FFN 按"每个模块各算一次"计（对账论文口径用这个）
        "num_params_shared": int(sum(v.numel() for v in model.state_dict().values())),
        "cfg": _clean(cfg) if cfg is not None else None,
        "dtype": str(next(iter(sd.values())).dtype).replace("torch.", ""),
        "aliases": aliases,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "torch": torch.__version__,
    }
    disp = getattr(model, "dispersion", None)
    if callable(disp):
        try:
            manifest["dispersion"] = disp()
        except Exception as e:                     # 诊断不该阻断保存
            manifest["dispersion_error"] = str(e)
    if extra:
        manifest["extra"] = _clean(extra)
    with open(path + ".manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def read_manifest(path: str) -> Dict[str, Any]:
    with open(path + ".manifest.json", encoding="utf-8") as f:
        return json.load(f)


def verify_model(path: str) -> Dict[str, Any]:
    """独立复核：文件指纹 + 张量数 + 参数量，逐项报 ok/不 ok。"""
    m = read_manifest(path)
    from safetensors import safe_open
    from safetensors.torch import load_file

    actual_sha = sha256_file(path)
    sd = load_file(path)
    checks = {
        "sha256": actual_sha == m["sha256"],
        "num_tensors": len(sd) == m["num_tensors"],
        "num_params": int(sum(v.numel() for v in sd.values())) == m["num_params"],
        "arch": bool(m.get("arch")),
    }
    return {"ok": all(checks.values()), "checks": checks,
            "sha256": actual_sha, "manifest": m}


def load_model(model_cls, path: str, strict: bool = True):
    """按 manifest 里的 cfg 重建模型并加载；``strict`` 时形状不符直接报错。"""
    m = read_manifest(path)
    cfg_dict = m["cfg"]
    if not cfg_dict:
        raise ValueError("manifest 里没有 cfg，无法重建模型")
    from .wavemodel import WaveUnifiedConfig, WaveUnifiedModel
    allowed = {f.name for f in dataclasses.fields(WaveUnifiedConfig)}
    cfg = WaveUnifiedConfig(**{k: v for k, v in cfg_dict.items() if k in allowed})
    if "video_patch" in cfg_dict:
        cfg.video_patch = tuple(cfg_dict["video_patch"])
    model = WaveUnifiedModel(cfg) if model_cls is None else model_cls(cfg)
    from safetensors.torch import load_file
    sd = load_file(path)
    aliases = m.get("aliases", {})
    for k, src in aliases.items():          # 别名在加载时重新指回同一份存储
        if src in sd:
            sd[k] = sd[src]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if strict and (missing or unexpected):
        raise RuntimeError(f"加载不完整：missing={missing[:4]} unexpected={unexpected[:4]}")
    return model
