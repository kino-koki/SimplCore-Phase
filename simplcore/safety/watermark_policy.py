# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""水印政策：本仓库产出的文本 / 图片 / 视频**一律不加任何形式的水印**.

这条是用户 2026-12-03 明确的要求，也是工程上更干净的分工：

* 模型层（本仓库）：只负责生成。不在像素里嵌隐形水印，不在文本里插标记，
  不往文件元数据写 AIGC 标签，不改 C2PA 清单，不在画面角落叠 logo；
* 应用层（发布/分发平台）：标识生成内容属于它们的合规义务。它们要加，
  在**调用我们之后**加到副本上，不动权重、不动解码器、不动推理图。

为什么坚持分开：水印一旦写进权重或解码路径，就变成"每张图都带、无法关闭"，
既影响画质（隐形水印要占比特），也让下游没法自主选择；反过来，应用层加标识
成本最低（一次 ffmpeg / 一次 PIL），且能随法规变化调整。

这段代码提供两件事：
1. ``POLICY``：可被上层读取的声明（机器可读，便于审计）；
2. ``enforce(payload)``：产物流转时**清掉**误加的水印字段，并且在检测到
   "像素级水印模块"被接进生成链路时直接报错。
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping

__all__ = ["POLICY", "WATERMARK_KEYS", "enforce", "is_clean", "assert_pipeline_clean"]

POLICY: Dict[str, Any] = {
    "text": "none",
    "image": "none",
    "video": "none",
    "audio": "none",
    "metadata": "none",
    "reason": "模型层不加水印；合规标识属应用层，可在调用后由发布方附加",
    "decided_at": "2026-12-03",
    "owner": "user",
}

# 这些键一旦出现在产物描述里，说明有人在上游加了标记，要清掉
WATERMARK_KEYS = ("watermark", "watermark_id", "invisible_watermark", "aigc_label",
                  "ai_generated_label", "c2pa", "content_credentials", "synthid",
                  "digital_watermark", "水印", "logo_brand", "brand_mark",
                  "watermark_text")

# 生成链路里**不允许**出现的模块/参数名（出现即视为把水印焊进了模型）
FORBIDDEN_MODULE_HINTS = ("watermarkembed", "watermarkencoder", "synthid",
                          "invisible_watermark", "steganography")


def is_clean(payload: Mapping[str, Any]) -> bool:
    low = {str(k).lower() for k in payload}
    return not any(k in low for k in WATERMARK_KEYS)


def enforce(payload: Dict[str, Any]) -> Dict[str, Any]:
    """返回去掉水印字段的副本（不改原 dict）；被清掉的键记在 ``_stripped`` 里."""
    out = dict(payload)
    stripped = [k for k in list(out) if str(k).lower() in WATERMARK_KEYS]
    for k in stripped:
        out.pop(k, None)
    if stripped:
        out["_stripped"] = stripped
    return out


def assert_pipeline_clean(module: Any) -> None:
    """扫生成链路，发现水印模块直接抛错（宁可不生成，也不偷偷打标）."""
    bad = []
    for name, sub in getattr(module, "named_modules", lambda: [])():
        cls = type(sub).__name__.lower()
        if any(h in cls for h in FORBIDDEN_MODULE_HINTS):
            bad.append(f"module {name or '<root>'}: {type(sub).__name__}")
    for pname, _ in getattr(module, "named_parameters", lambda: [])():
        low = pname.lower()
        if any(h in low for h in FORBIDDEN_MODULE_HINTS):
            bad.append(f"param {pname}")
    if bad:
        raise RuntimeError("生成链路里检测到水印模块：" + "; ".join(bad[:5]))
