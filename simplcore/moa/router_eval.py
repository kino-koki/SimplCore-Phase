# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""路由准确率评测 + 拒答/降级校准.

为什么路由要单独评测：蜂群省钱的**全部前提**是"派对了人"。一旦把视觉任务
派给看不见的专家，省下来的显存会以更贵的方式还回去（重跑一遍 + 上下文丢失）。
所以这里不只报准确率，还报三件更关键的事：

1. **veto 违规次数**：硬约束（能力为 0 却接了该任务）必须是 0，这是红线；
2. **误派代价**：派给上下文不够的模型 → 截断，单独计数；
3. **校准曲线**：分差 margin 小于阈值时转"先问一句 / 走通用兜底"，
   用 coverage 换 accuracy。给出一条能选的曲线，而不是一个漂亮的单点。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .registry import ExpertRegistry, swarm_registry, resolve
from .router import RoutingPolicy, extract_needs

__all__ = ["Case", "EVAL_SET", "EvalReport", "evaluate", "calibration_curve",
           "veto_report"]

# 变量名保留（QWEN/WEMM）以便与历史用例逐行对照，指向的模型已换成新队：
# 快速 Agent = DaisyRose-27B；视觉并入 Loop（不再有独立视觉专家）。
LOOP, QWEN, WEMM = "sensenova-loop-9b", "daisyrose-27b", "sensenova-loop-9b"


@dataclass(frozen=True)
class Case:
    """一条评测用例。``alt`` 是"也说得过去"的次优选择.

    为什么要 alt：有些任务两个模型都能干好（30k 检索、SQL 调优），把它们
    判成"错"只是在迁就人工标签。所以同时报 strict（只认 gold）和
    acceptable（gold ∪ alt），后者才是"有没有派给不合适的人"的真实答案。
    """
    text: str
    gold: str                 # 该派给的专家
    note: str = ""
    has_image: bool = False
    has_video: bool = False
    tokens: int = 0           # 估计 token 数（影响 max_ctx 判断）
    alt: tuple = ()


def _c(text: str, gold: str, note: str = "", **kw) -> Case:
    return Case(text, gold, note, **kw)


# 48 条评测用例：6 类 × 8 条。gold 是按"这活谁干最合适"人工标的，
# 不是按模型大小标的（小模型能干好的活不能派给大模型，否则省钱无从谈起）。
EVAL_SET: Tuple[Case, ...] = (
    # —— 多步推理 / 长链，gold = Loop-9B（loop 复用 + 超长上下文）
    _c("为什么这三个方案的成本差异这么大？请一步步推导并比较", LOOP, "multi-step"),
    _c("把这段实验记录拆解成因果链，指出哪个环节最可能出错", LOOP),
    _c("给我一个三步的排查计划，每一步说明依据", LOOP),
    _c("这个结论和前面那次实验矛盾，请归因并给出验证步骤", LOOP),
    _c("比较两种架构在长序列上的权衡，给出取舍理由", LOOP),
    _c("设计一个实验来区分这两种假设", LOOP),
    _c("请分析这 200 页文档的主线并给出结构", LOOP, tokens=180000),
    _c("解释一下这个证明的第三步为什么成立", LOOP),
    # —— 数学 / 形式化
    _c("求这个矩阵的特征值，并证明它半正定", LOOP),
    _c("推导这个积分的闭式解", LOOP),
    _c("证明这个极限存在并求值", LOOP),
    _c("这个概率模型的对数似然怎么化简", LOOP),
    _c("用拉格朗日乘子求这个约束优化", LOOP),
    _c("把这段文字形式化成命题逻辑再判断可满足性", LOOP),
    _c("解释一下导数在这里的几何意义", QWEN, "teaching, not solving", alt=(LOOP,)),
    _c("帮我算一下 17 的平方根近似值，保留三位", QWEN, "trivial arithmetic"),
    # —— 中文写作 / 日常，gold = Qwen3.8-27B
    _c("写一篇关于城市夜色的短文，600 字", QWEN),
    _c("把这段话润色得更正式一些", QWEN),
    _c("帮我写一封请假邮件", QWEN),
    _c("给这个产品起十个名字并说明理由", QWEN),
    _c("把这段英文翻译成地道的中文", QWEN),
    _c("写个 README 的开头段落", QWEN),
    _c("这段文案太啰嗦了，改简洁点", QWEN),
    _c("总结一下这段会议记录，三条要点", QWEN),
    # —— 代码，gold = Qwen3.8-27B（代码能力分更高）
    _c("这段 Python 报错了，traceback 在下面，帮我看看", QWEN),
    _c("写一个正则匹配这种日期格式", QWEN),
    _c("把这个函数改写成不依赖 numpy 的版本", QWEN),
    _c("解释一下这个 bug 为什么只在并发时出现", LOOP, "concurrency reasoning"),
    _c("帮我写个脚本批量重命名文件", QWEN),
    _c("这个 SQL 查询为什么慢", QWEN, alt=(LOOP,)),
    _c("review 一下这段代码的风格问题", QWEN),
    _c("实现一个简单的 LRU 缓存", QWEN),
    # —— 视觉 / 视频，gold = Loop-9B（视觉塔已接在它身上，原生看）
    _c("这张图里有什么？描述一下场景", WEMM, has_image=True),
    _c("这个截图里的报错是什么意思", WEMM, has_image=True),
    _c("对比这两张图的差异", WEMM, has_image=True),
    _c("这段视频第 3 秒发生了什么", WEMM, has_video=True),
    _c("视频里的字幕写了什么", WEMM, has_video=True),
    _c("这张图表说明了什么趋势", WEMM, has_image=True),
    _c("图里的物体是什么颜色的", WEMM, has_image=True),
    _c("帮我看看这张设计稿的排版问题", WEMM, has_image=True),
    # —— 长上下文但要求精确召回，gold = Loop-9B（262k）
    _c("在这份 15 万字的合同里找出所有违约条款", LOOP, tokens=150000),
    _c("把这 8 万 token 的日志按时间线整理", LOOP, tokens=80000),
    _c("前面第 42 页提到的那个数字是多少", LOOP, tokens=120000),
    _c("这份长报告里有哪些自相矛盾的地方", LOOP, tokens=200000),
    _c("在 3 万 token 的对话里找上次说的截止日期", QWEN, tokens=30000, alt=(LOOP,)),
    _c("总结这份 2 万字的访谈", QWEN, tokens=20000),
    _c("把这 5 万 token 的代码库结构讲清楚", LOOP, tokens=50000, alt=(QWEN,)),
    _c("这份文档里第 7 章讲了什么", QWEN, tokens=25000),
)


@dataclass
class EvalReport:
    n: int
    correct: int
    accuracy: float
    confusion: Dict[str, Dict[str, int]]
    veto_violations: List[str]
    ctx_truncations: List[str]
    misroutes: List[Tuple[str, str, str]]     # (text, gold, got)
    per_class: Dict[str, Dict[str, float]] = field(default_factory=dict)
    acceptable: int = 0
    accept_rate: float = 0.0

    def as_dict(self) -> Dict[str, object]:
        return {"n": self.n, "correct": self.correct,
                "accuracy": round(self.accuracy, 4),
                "acceptable": self.acceptable,
                "accept_rate": round(self.accept_rate, 4),
                "confusion": self.confusion,
                "veto_violations": self.veto_violations,
                "ctx_truncations": self.ctx_truncations,
                "misroutes": [{"text": t, "gold": g, "got": p}
                              for t, g, p in self.misroutes],
                "per_class": self.per_class}


def _needs_of(case: Case) -> Dict[str, float]:
    return extract_needs(case.text, case.has_image, case.has_video,
                         token_estimate=case.tokens or None)


def evaluate(cases: Sequence[Case] = EVAL_SET,
             registry: Optional[ExpertRegistry] = None,
             policy: Optional[RoutingPolicy] = None) -> EvalReport:
    registry = registry or swarm_registry()
    policy = policy or RoutingPolicy(cost_lambda=0.35)
    confusion: Dict[str, Dict[str, int]] = {}
    correct, accept, veto, trunc, mis = 0, 0, [], [], []
    per: Dict[str, List[int]] = {}
    for case in cases:
        needs = _needs_of(case)
        d = policy.route(needs, registry, token_estimate=case.tokens)
        got = getattr(d.primary, "name", None)
        confusion.setdefault(case.gold, {}).setdefault(str(got), 0)
        confusion[case.gold][str(got)] += 1
        per.setdefault(case.gold, [0, 0])
        per[case.gold][1] += 1
        if got == case.gold:
            correct += 1
            per[case.gold][0] += 1
        if got in (case.gold, *case.alt):
            accept += 1
        else:
            mis.append((case.text, case.gold, str(got)))
        if got:
            spec = registry.get(got)
            if (case.has_image or case.has_video) and spec.capabilities.get("multimodal", 0) <= 0:
                veto.append(f"{got} cannot see: {case.text[:24]}")
            if case.tokens and case.tokens > spec.max_ctx:
                trunc.append(f"{got} max_ctx {spec.max_ctx} < {case.tokens}: {case.text[:24]}")
    n = len(cases)
    per_class = {g: {"hit": h, "n": t, "rate": round(h / max(1, t), 3)}
                 for g, (h, t) in per.items()}
    return EvalReport(n, correct, correct / max(1, n), confusion, veto, trunc,
                      mis, per_class, accept, accept / max(1, n))


def veto_report(cases: Sequence[Case] = EVAL_SET,
                registry: Optional[ExpertRegistry] = None) -> Dict[str, object]:
    """只看红线：多模态请求有没有被派给看不见的专家。"""
    registry = registry or swarm_registry()
    policy = RoutingPolicy(cost_lambda=0.35)
    seen = [c for c in cases if c.has_image or c.has_video]
    bad = []
    for c in seen:
        d = policy.route(_needs_of(c), registry, token_estimate=c.tokens)
        name = getattr(d.primary, "name", None)
        if not name or registry.get(name).capabilities.get("multimodal", 0) <= 0:
            bad.append({"text": c.text, "routed_to": name})
    return {"multimodal_cases": len(seen), "violations": len(bad), "bad": bad}


def calibration_curve(cases: Sequence[Case] = EVAL_SET,
                      registry: Optional[ExpertRegistry] = None,
                      taus: Sequence[float] = (0.0, 0.05, 0.1, 0.2, 0.35, 0.6)
                      ) -> List[Dict[str, object]]:
    """分差小于 τ 就转"问一句/兜底"，换 accuracy。

    分数用 ``ExpertSpec.score``，margin = 最高分 − 次高分。τ=0 即"永远自己决定"。
    """
    registry = registry or swarm_registry()
    policy = RoutingPolicy(cost_lambda=0.35)
    rows = []
    for tau in taus:
        answered = ok = abstained = 0
        for case in cases:
            d = policy.route(_needs_of(case), registry, token_estimate=case.tokens)
            ordered = sorted(d.scores.values(), reverse=True)
            if not ordered:
                margin = 0.0
            elif len(ordered) == 1:
                margin = float("inf")     # 只有一个候选＝没有竞争，不是"犹豫"
            else:
                margin = ordered[0] - ordered[1]
            if margin < tau:
                abstained += 1
                continue
            answered += 1
            ok += int(getattr(d.primary, "name", None) == case.gold)
        rows.append({"tau": tau, "answered": answered, "abstained": abstained,
                     "coverage": round(answered / max(1, len(cases)), 3),
                     "accuracy": round(ok / max(1, answered), 3),
                     "misroutes_per_100": round(100 * (answered - ok) / max(1, len(cases)), 1)})
    return rows


def audit_capabilities(registry: Optional[ExpertRegistry] = None,
                       needs_keys: Sequence[str] = ("reasoning", "math", "code",
                                                    "writing", "longctx", "multimodal",
                                                    "tool", "video", "zh")) -> List[Dict[str, object]]:
    """能力表体检：哪些格子是"没填"（全 0 或缺失），会静默影响路由."""
    registry = registry or swarm_registry()
    out = []
    for spec in registry.all():
        missing = [k for k in needs_keys if k not in spec.capabilities]
        zeros = [k for k in needs_keys if spec.capabilities.get(k, 0) == 0]
        out.append({"expert": spec.name, "missing": missing, "zeros": zeros,
                    "max_ctx": spec.max_ctx, "cost": spec.cost_per_1k})
    return out
