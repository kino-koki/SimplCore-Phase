# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""单卡驻留调度：一块 64 GB 卡上，谁常驻、谁让位、换一次要几秒.

为什么需要它
------------
新方案五个模型加起来 18 + 31 + 17.5 + 16.8 + 8.9 = **92.2 GB**，一块卡 64 GB
装不下。双卡能装，但双卡额度成本受限，所以**不做"全都驻留"**，
改成"热点常驻 + 冷模型换入"：

* 常驻（hot）：``sensenova-loop-9b``（18）+ ``qwen3.8-27b``（31）= **49 GB**；
* 冷（cold）：``aescode-8b``（17.5）/ ``sophon-realtime-4b``（16.8）/ ``gui-owl-1.5-4b``（8.9）。

换入规则（``plan``）：

1. 要换进来的放得下（残留 ≥ 它 + KV 预留）→ 直接装；
2. 放不下 → 先踢**不在 hot 集**的、最久没用的（LRU）；还不够 → 踢 hot 里
   最久没用的（这是"牺牲主干"的显式决定，日志会写明）；
3. 永远踢不够就返回 ``ok=False`` 并给出"缺多少"，不硬塞 OOM。

时间成本也一起给：``swap_seconds`` 按每次 3.2 GB/s 的读盘吞吐估（NVMe 实测口径），
让人一眼看出"这次换人值不值得"。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .roster import BUDGET_GB, Expert, get, hot_set

__all__ = ["Resident", "plan", "kv_gb", "swap_seconds", "ResidencyPlan"]

READ_GBPS = 3.2          # NVMe 顺序读，实测口径；保守估计


def expert_kv_gb(key: str, ctx: int, kv_ratio: float = 0.06) -> float:
    """优先用登记表里的真实 KV 规格（层/头/头维），没有再回落到通用估算."""
    if not _known(key):
        return 0.0
    e = get(key)
    if e.no_kv:                      # SGC 蜂：迁移后真的没有 KV，不能拿通用公式蒙
        return 0.0
    exact = e.kv_gb(ctx)
    if exact:
        return exact
    return kv_gb(e.params_b, ctx, kv_ratio)


def kv_gb(params_b: float, ctx: int, kv_ratio: float = 0.06) -> float:
    """粗算 KV：按"每 1k token 占 params 的 6%"给，够用来做预算，不假装精确.

    27B / 8k ctx → 27 * 0.06 * 8 ≈ 13 GB；4B / 8k → 1.9 GB。
    真实数字由模型 config 的 (layers, kv_heads, head_dim) 决定，机器上再校准。
    """
    if ctx <= 0:
        return 0.0
    return round(params_b * kv_ratio * (ctx / 1000.0), 2)


def swap_seconds(load_gb: float, from_disk: bool = True) -> float:
    """换入成本：权重从盘读回来的时间（不含初始化/编译）."""
    if not from_disk:
        return 0.0
    return round(load_gb / READ_GBPS, 1)


@dataclass
class Resident:
    key: str
    gb: float
    last_used: int = 0
    hot: bool = False

    @property
    def name(self) -> str:
        return get(self.key).label if _known(self.key) else self.key


def _known(key: str) -> bool:
    try:
        get(key)
        return True
    except KeyError:
        return False


@dataclass
class ResidencyPlan:
    load: List[str] = field(default_factory=list)
    evict: List[str] = field(default_factory=list)
    peak_gb: float = 0.0
    free_after_gb: float = 0.0
    swap_s: float = 0.0
    ok: bool = True
    short_gb: float = 0.0
    notes: List[str] = field(default_factory=list)

    def summary(self) -> str:
        parts = [f"装入 {self.load}", f"踢出 {self.evict or '无'}",
                 f"峰值 {self.peak_gb:.1f}/{BUDGET_GB:.0f} GB",
                 f"换入 {self.swap_s:.1f}s"]
        if not self.ok:
            parts.append(f"缺 {self.short_gb:.1f} GB")
        return " | ".join(parts)


def _state(cur: Sequence[Resident], ctx: int, kv_ratio: float) -> tuple[float, float]:
    """已驻留集合的 (权重和, 最大 KV)。同一时刻只有一个在解码，KV 取最大不叠加."""
    tot = sum(r.gb for r in cur)
    kvm = max((expert_kv_gb(r.key, ctx, kv_ratio) for r in cur), default=0.0)
    return tot, kvm


def plan(current: Sequence[Resident], want: str, *,
         budget_gb: float = BUDGET_GB, ctx: int = 8192,
         kv_ratio: float = 0.06, protect: Optional[Sequence[str]] = None,
         tick: int = 1, allow_hot_evict: bool = False) -> ResidencyPlan:
    """决定"要装 want 时该踢谁".

    不变量：**驻留权重和 + 最大 KV ≤ budget**。驻留者自己也在占 KV，
    所以"已在卡上"这条捷径也要复核整个集合是否已经超了。
    """
    e = get(want)
    hot = set(protect if protect is not None else hot_set())
    cur = list(current)
    res = ResidencyPlan()

    already = any(r.key == want for r in cur)
    tot, kvm = _state(cur, ctx, kv_ratio)

    if already:
        for r in cur:
            if r.key == want:
                r.last_used = tick
        if tot + kvm <= budget_gb:
            res.peak_gb = round(tot + kvm, 2)
            res.free_after_gb = round(budget_gb - res.peak_gb, 1)
            res.notes.append("已在卡上，只刷新 last_used")
            return res
        res.notes.append(f"集合已超预算（{tot + kvm:.1f} GB），{want} 虽在卡上也要腾地方")
    # 循环踢人，直到装得下
    while (not already
           and tot + e.gb() + max(kvm, expert_kv_gb(want, ctx, kv_ratio)) > budget_gb):
        cold = sorted([r for r in cur if r.key not in hot and r.key not in res.evict],
                      key=lambda r: r.last_used)
        if cold:
            victim = cold[0]
        else:
            hots = sorted([r for r in cur if r.key in hot and r.key not in res.evict],
                          key=lambda r: (-r.gb, r.last_used))
            if not hots or not allow_hot_evict:
                break
            victim = hots[0]
            res.notes.append(f"牺牲常驻 {victim.key}（{victim.gb:.1f} GB）："
                             f"换入 {want} 差预算，先踢大的")
        res.evict.append(victim.key)
        cur = [r for r in cur if r.key != victim.key]
        tot, kvm = _state(cur, ctx, kv_ratio)

    need_kv = max(kvm, expert_kv_gb(want, ctx, kv_ratio))
    peak = tot + (0 if already else e.gb()) + need_kv
    res.load = [] if already else [want]
    res.peak_gb = round(peak, 2)
    res.free_after_gb = round(budget_gb - res.peak_gb, 1)
    res.swap_s = 0.0 if already else swap_seconds(e.gb())
    if peak > budget_gb:
        res.ok = False
        res.short_gb = round(peak - budget_gb, 1)
        res.load = []
        res.swap_s = 0.0
        if cur and not allow_hot_evict and all(r.key in hot for r in cur):
            res.notes.append(f"只有常驻成员可踢；{want} 需要让常驻下卡（会失去其能力）。"
                             f"要这么做必须传 allow_hot_evict=True")
        res.notes.append(f"{want} {e.gb():.1f} GB + KV {need_kv:.2f} GB 超 "
                         f"{budget_gb:.0f} GB：换 4-bit/分片，或让它不驻留")
    elif res.load:
        res.notes.append(f"换入 {e.gb():.1f} GB，约 {res.swap_s:.1f}s（{READ_GBPS} GB/s）")
    return res
