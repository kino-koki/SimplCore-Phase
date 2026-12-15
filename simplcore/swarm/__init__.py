# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""蜂群编排层：产物契约 + 黑板 + 验收门 + 交棒任务图（开会 ≤3 人）."""
from .contracts import Artifact, Gate, GateResult, Node, make_artifact
from .blackboard import Blackboard
from .gates import (code_compiles, default_gates, html_rendered, image_ok, image_dims,
                    json_keys, min_chars, no_repetition, require_all, require_none, video_ok)
from .pipeline import Candidate, NodeRun, Relay, RunReport, TaskGraph

__all__ = ["Artifact", "Gate", "GateResult", "Node", "make_artifact",
           "Blackboard", "TaskGraph", "Relay", "RunReport", "NodeRun", "Candidate",
           "no_repetition", "min_chars", "require_all", "require_none", "json_keys",
           "image_ok", "image_dims", "video_ok", "html_rendered", "code_compiles",
           "default_gates"]
