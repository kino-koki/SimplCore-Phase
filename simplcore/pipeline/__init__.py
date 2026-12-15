# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""端到端生成流水线：提示词 → 生图多投 → 选优 → 图生视频 → Loop 看片.

这里是"编排"，不是"模型"：每一段都调用 ``simplcore`` 里已有的实现（MoA 路由、
蜂群登记表、SGC 视觉塔、水印政策），自己只负责顺序、重试、打分与留痕。
"""
from .char_flow import CharacterFlow, FlowResult, StageRecord
from .backends import (ImageBackend, ProceduralImageBackend, ProceduralVideoBackend,
                       StaticTextBackend, VideoBackend, TextBackend)
from .judges import HashTextEmbedder, HeuristicJudge, LoopVisionJudge

__all__ = ["CharacterFlow", "FlowResult", "StageRecord",
           "TextBackend", "ImageBackend", "VideoBackend",
           "StaticTextBackend", "ProceduralImageBackend", "ProceduralVideoBackend",
           "HashTextEmbedder", "HeuristicJudge", "LoopVisionJudge"]
