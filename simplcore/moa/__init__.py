# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""SimplCore 原生 MoA（Mixture of Agents）.

一句话：``SenseNova-Loop-9B`` 负责复杂推理与长链任务，``Qwen3.8-27B``（或其它
通用模型）负责日常问答与表达，二者用**能力路由 + 状态隔离 + 答案仲裁**拼起来。

三个模块各管一件事，互不越界：

* ``router``：需求向量 → 专家打分 → single / draft_verify；
* ``arbiter``：硬约束 → 一致性 → 定序，输出决策与记账；
* ``orchestrator``：预算切分、失败转移、每专家独立状态。

不用注意力、也不用"专家打分器网络"：路由是规则+显式分值，决策可逐项打印。
"""
from __future__ import annotations

from .arbiter import Arbiter, Constraints, Decision, similarity
from .orchestrator import ExpertCall, MoA, MoAReport, StateStore
from .registry import (ExpertRegistry, ExpertResult, ExpertSpec, default_registry,
                       resolve)
from .router import RouteDecision, RoutingPolicy, extract_needs

__all__ = [
    "ExpertSpec", "ExpertResult", "ExpertRegistry", "default_registry", "resolve",
    "RoutingPolicy", "RouteDecision", "extract_needs",
    "Arbiter", "Constraints", "Decision", "similarity",
    "MoA", "MoAReport", "StateStore", "ExpertCall",
]
