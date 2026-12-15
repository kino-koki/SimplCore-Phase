# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""能力路由：把请求的特征拆成可打印的"需求向量"，再按专家能力打分.

为什么不用一个训练好的小分类器：路由错了要能解释、要能改。这里每条
特征都是**可枚举的规则**（正则/长度/中文占比），决策过程能把每一项分值
打出来；出现误派时改一条规则即可，不需要重训。

MoA 的用法分两档：

* ``single``：一个专家直接答（日常问答、写作、翻译）；
* ``draft_verify``：推理专家出稿 → 通用专家复核改写（复杂推理、长链任务）。
  第二档不是"两个模型都答一遍"——那是浪费；复核只针对草稿里的**具体结论**
  做一致性检查与表达修正。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .registry import ExpertRegistry, ExpertSpec

__all__ = ["extract_needs", "RoutingPolicy", "RouteDecision"]

_CODING = re.compile(r"```|def |class |import |报错|traceback|\bbug\b|编译|正则", re.I)
_MATH = re.compile(r"\\(?:frac|sum|int|sqrt|lim)|∫|∑|√|方程|导数|积分|概率|矩阵|证明|求导|极限|"
                   r"拉格朗日|乘子|约束优化|特征值|半正定|对数似然|闭式解|可满足")
_REASON = re.compile(r"为什么|推导|证明|步骤|多步|分析|规划|设计|权衡|比较|归因|拆解|"
                     r"排查|计划|依据|形式化|命题|实验|假设|因果|"
                     r"step by step|chain of thought", re.I)
_TOOL = re.compile(r"调用|工具|搜索一下|查一下|跑一下|执行|API", re.I)
_WRITE = re.compile(r"写一篇|文案|润色|改写|邮件|标题|脚本|README", re.I)
# "这张图里有什么" 这种口语不会说"图片"，只加"图片"会漏派给纯文本专家
# （实测漏了：图 → daisyrose-27b）。这里把日常说法都收进来。
_MM = re.compile(r"图片|图像|照片|截图|截屏|画面|这张图|那张图|这张照片|"
                 r"视频|音频|帧|分辨率|图生|文生图|看一下这|看看这")


def extract_needs(text: str, has_image: bool = False,
                  has_video: bool = False, token_estimate: Optional[int] = None
                  ) -> Dict[str, float]:
    """请求 → 需求向量（0~1；不做归一化到总和为 1，缺项就是 0）。"""
    n = token_estimate if token_estimate is not None else max(1, len(text) // 2)
    # "在 15 万字合同里找违约条款" 这种句子字数少、要处理的东西大：句子里的
    # "N 万字/N 千字" 直接当长度信号，否则 longctx 恒 0，长文档会被派给 131k 的通用专家。
    m = re.search(r"(\d+(?:\.\d+)?)\s*万\s*[字词]", text)
    if m:
        n = max(n, int(float(m.group(1)) * 10000 * 1.55))
    else:
        m = re.search(r"(\d+(?:\.\d+)?)\s*千\s*[字词]", text)
        if m:
            n = max(n, int(float(m.group(1)) * 1000 * 1.55))
    # 长上下文需求按"舒适区以上"归一：32k 以内不额外收费（谁都能干），
    # 到 256k 记满。之前用 n/32768，导致 2 万 token 的普通总结也被加上
    # 0.6 的 longctx 分，白送推理模型，最后贵的那次用在了不需要的地方。
    zh = sum(1 for c in text if "\u4e00" <= c <= "\u9fff") / max(1, len(text))
    needs = {
        "reasoning": 1.0 if _REASON.search(text) else 0.0,
        "math": 1.0 if _MATH.search(text) else 0.0,
        "code": 1.0 if _CODING.search(text) else 0.0,
        "tool": 1.0 if _TOOL.search(text) else 0.0,
        "writing": 1.0 if _WRITE.search(text) else 0.0,
        "zh": zh,
        "longctx": max(0.0, min(1.0, (n - 32768.0) / (262144.0 - 32768.0))),
        "multimodal": 1.0 if (has_image or has_video or _MM.search(text)) else 0.0,
    }
    return needs


@dataclass
class RouteDecision:
    needs: Dict[str, float]
    primary: Optional[ExpertSpec]
    secondary: Optional[ExpertSpec]
    mode: str                      # single / draft_verify
    reasons: List[str] = field(default_factory=list)
    scores: Dict[str, float] = field(default_factory=dict)

    def describe(self) -> str:
        hot = ", ".join(f"{k}={v:.2f}" for k, v in self.needs.items() if v > 0.05)
        return (f"mode={self.mode} primary={getattr(self.primary, 'name', None)} "
                f"secondary={getattr(self.secondary, 'name', None)} needs=[{hot}] "
                f"scores={ {k: round(v, 3) for k, v in self.scores.items()} }")


class RoutingPolicy:
    """按需求向量在注册表里选专家，并决定是单专家还是"出稿+复核"。

    Args:
        cost_lambda: 成本惩罚系数（越大越省）。
        complexity_threshold: ``reasoning + math + 0.5*longctx`` 超过它就走复核。
        gate_keys: 只当**门槛**、不参与加分的需求项。``longctx`` **不能**放进来：
            它一进 gate，长上下文就只剩"过/不过"、不再加分，长文档会被更便宜的
            131k 专家按成本选走（实测：15 万字合同派给 daisyrose）。
        gate_floor: 门槛下限；低于它直接出局（原因可打印）。

    ``gate_keys`` 修的是一个真实错派：``zh`` 是"会不会说中文"，不是"谁更会
    这件事"。之前它按能力分相加，于是任何中文请求都给通用模型白送 0.9 分，
    中文推理题一律被派给 27B，Loop-9B 的推理能力根本没被用上（实测 48 条
    评测里 Loop 类错了 10 条）。改成门槛后：会不会说中文决定"能不能上"，
    会不会推理决定"谁上"。
    """

    def __init__(self, cost_lambda: float = 0.3,
                 complexity_threshold: float = 1.2,
                 gate_keys: tuple = ("zh",),
                 gate_floor: float = 0.5,
                 comfort_factor: float = 0.5) -> None:
        self.cost_lambda = float(cost_lambda)
        self.complexity_threshold = float(complexity_threshold)
        self.gate_keys = tuple(gate_keys)
        self.gate_floor = float(gate_floor)
        # 舒适区：超过 max_ctx 的一半就认为开始吃力，不再派给它
        self.comfort_factor = float(comfort_factor)

    def route(self, needs: Dict[str, float], registry: ExpertRegistry,
              token_estimate: int = 0) -> RouteDecision:
        reasons: List[str] = []
        candidates: List[ExpertSpec] = []
        uncomfortable: List[ExpertSpec] = []
        for spec in registry.all():
            # 路由前端是"决定找谁"的那一层，不是被找的人：它永远不进候选池。
            # 否则它的低延迟/低成本会把它自己选成答案（实测：48 条里 10 条误派给它）。
            if spec.role == "router":
                reasons.append(f"skip {spec.name}: router is the dispatcher, not a candidate")
                continue
            if token_estimate and token_estimate > spec.max_ctx:
                reasons.append(f"skip {spec.name}: ctx {token_estimate} > {spec.max_ctx}")
                continue
            comfort = int(spec.max_ctx * self.comfort_factor)
            if token_estimate and token_estimate > comfort:
                # 舒适区只做"软淘汰"：先记下来，若淘汰后没人接，再放回来
                reasons.append(f"soft-skip {spec.name}: ctx {token_estimate} > comfort {comfort}")
                uncomfortable.append(spec)
                continue
            if needs.get("multimodal", 0) > 0 and spec.capabilities.get("multimodal", 0) <= 0:
                reasons.append(f"skip {spec.name}: no multimodal capability (declared 0)")
                continue
            gated = [k for k in self.gate_keys
                     if needs.get(k, 0) >= 0.5
                     and spec.capabilities.get(k, 0) < self.gate_floor]
            if gated:
                reasons.append(f"skip {spec.name}: gate {gated} below {self.gate_floor}")
                continue
            candidates.append(spec)
        if not candidates and uncomfortable:
            # 全都超出舒适区：宁可慢一点，也不能没人接（None 会让上游重跑）
            candidates = uncomfortable
            reasons.append("all candidates beyond comfort -> fall back to longest-ctx")
            uncomfortable = []
            reasons = [r for r in reasons if not r.startswith("soft-skip")]
        if not candidates:
            return RouteDecision(needs, None, None, "single",
                                 reasons + ["no expert satisfies hard constraints"], {})

        # 门槛项不参与加分（否则等于给"会说中文"发能力补贴）
        scored_needs = {k: v for k, v in needs.items() if k not in self.gate_keys}
        scores = {s.name: s.score(scored_needs, self.cost_lambda) for s in candidates}
        ordered = sorted(candidates, key=lambda s: (-scores[s.name], s.priority, s.name))
        complexity = (needs.get("reasoning", 0) + needs.get("math", 0)
                      + 0.5 * needs.get("longctx", 0))
        primary = ordered[0]
        mode = "single"
        secondary: Optional[ExpertSpec] = None
        if complexity >= self.complexity_threshold and len(ordered) > 1:
            # 复核者优先选 role=general 的（表达/一致性检查强），否则取次优
            general = [s for s in ordered[1:] if s.role == "general"]
            secondary = general[0] if general else ordered[1]
            mode = "draft_verify"
            reasons.append(f"complexity {complexity:.2f} >= {self.complexity_threshold}"
                           f" -> {primary.name} drafts, {secondary.name} verifies")
        else:
            reasons.append(f"complexity {complexity:.2f} -> single expert {primary.name}")
        return RouteDecision(needs, primary, secondary, mode, reasons, scores)
