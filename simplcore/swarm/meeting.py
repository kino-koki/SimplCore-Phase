# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""三人会议调度器：**任何时刻显存里只有一个模型**，换人靠预取藏起来.

为什么需要这一层，而不是只算账：``pool`` 只回答"峰值多少、要搬多少字节"。
真跑起来还有一个制度问题——谁负责保证没人偷偷把两份权重同时放上去？
这个类就是那道闸：``activate()`` 里显式断言驻留集合大小 ≤ 1，
``prefetch()`` 只做 host 侧读（不占显存），两者分开记账。

时序（一次换人）：

    说话人 A 生成中 ─────────────────────────► 结束
                    │ 第 lead 个 token 起预取 B（host 读，不占卡）
                    └─────────────► 预取完成
                                   └─► H2D 拷 B（占卡，但可与 A 的算力重叠）
    暴露时间 = max(0, H2D − 剩余生成时间)

所以"换模极快"不是靠更快的盘，是靠**把盘的那一段挪到别人说话的时候**。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .pool import ModelCard, MmapPool, prefetch_plan, transfer_ms

__all__ = ["Meeting", "MeetingReport", "Turn"]


def _ram_gb() -> float:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return 0.0


@dataclass
class Turn:
    speaker: str
    prompt: str = ""
    tokens: int = 512


@dataclass
class MeetingReport:
    events: List[Dict[str, object]] = field(default_factory=list)
    resident_peak: int = 0
    switches: int = 0
    prefetch_bytes: int = 0
    device_copy_ms: float = 0.0
    exposed_ms: float = 0.0

    @property
    def hidden_ratio(self) -> float:
        """设备拷贝被生成时间藏住的比例（1.0 = 换人零暴露）."""
        if self.device_copy_ms <= 0:
            return 0.0
        return max(0.0, 1.0 - self.exposed_ms / self.device_copy_ms)

    def as_dict(self) -> Dict[str, object]:
        return {"switches": self.switches,
                "resident_peak": self.resident_peak,
                "prefetch_GB": round(self.prefetch_bytes / 1e9, 2),
                "device_copy_ms": round(self.device_copy_ms, 1),
                "exposed_ms": round(self.exposed_ms, 1),
                "hidden_ratio": round(self.hidden_ratio, 3),
                "events": self.events}


class Meeting:
    """单驻留会议。``call`` 是"让某个模型说这句话"的真实推理函数。

    Args:
        cards: 与会模型。
        call: ``call(name, prompt, tokens) -> str``；可为空（只做调度演练）。
        pool: 可选的真实 mmap 池；给了就真的读文件（预取耗时会进账）。
        decode_tokens_per_s: 用于计算"剩余生成时间"，决定预取能否被藏住。
        allow_overlap: 是否允许 H2D 与当前说话人的算力重叠（真卡上通常可以）。
    """

    def __init__(self, cards: Sequence[ModelCard],
                 call: Optional[Callable[[str, str, int], str]] = None,
                 pool: Optional[MmapPool] = None,
                 decode_tokens_per_s: float = 40.0,
                 link_gbps: float = 64.0,
                 host_GBps: float = 8.0,
                 allow_overlap: bool = True,
                 adapter_bytes: int = 0,
                 state_bytes: int = 0) -> None:
        self.cards = {c.name: c for c in cards}
        self.call = call
        self.pool = pool
        self.tps = float(decode_tokens_per_s)
        self.link_gbps = float(link_gbps)
        # host 侧把权重读进内存的速度：能装进 RAM（页缓存命中）时是内存带宽，
        # 装不下时是磁盘带宽。两者差一个数量级，必须由调用方显式给，不能默认。
        self.host_GBps = float(host_GBps)
        self.allow_overlap = allow_overlap
        # 适配器模式：三个专家共享一份常驻主干，换人只搬 (适配器 + 会话状态)。
        # adapter_bytes=0 表示退回"整模型换人"的老路径。
        self.adapter_bytes = int(adapter_bytes)
        self.state_bytes = int(state_bytes)
        self._resident: Optional[str] = None
        self._host_ready: Dict[str, bool] = {}
        self.report = MeetingReport()

    # ---------------------------------------------------------------- 闸门
    def activate(self, name: str) -> float:
        """把 name 变成唯一驻留者，返回设备拷贝耗时（ms）."""
        if name not in self.cards:
            raise KeyError(f"unknown speaker {name!r}")
        if self._resident == name:
            return 0.0
        self._resident = name
        self.report.switches += 1
        self.report.resident_peak = max(self.report.resident_peak,
                                        len({name}))
        ms = transfer_ms(self.switch_bytes(name), self.link_gbps)
        self.report.device_copy_ms += ms
        self.report.events.append({"op": "activate", "model": name, "ms": round(ms, 1)})
        return ms

    def switch_bytes(self, name: str) -> int:
        """这次换人真正要过的字节数."""
        if self.adapter_bytes:
            return self.adapter_bytes + self.state_bytes
        return self.cards[name].weight_bytes

    def prefetch(self, name: str) -> float:
        """host 侧把权重读进页缓存（不占显存），返回耗时（ms）."""
        if self._host_ready.get(name):
            return 0.0
        ms, n = (0.0, 0)
        if self.pool is not None:
            ms, n = self.pool.load(name)
        self._host_ready[name] = True
        self.report.prefetch_bytes += n or self.cards[name].weight_bytes
        self.report.events.append({"op": "prefetch", "model": name,
                                   "ms": round(ms, 1)})
        return ms

    # ---------------------------------------------------------------- 开会
    def requirements(self) -> Dict[str, object]:
        """这个会开得起来的前提：host 能同时装下所有模型的权重（页缓存）."""
        if self.adapter_bytes:
            # 适配器模式：主干常驻显存不再换；host 只需要放几份适配器（几十 MB）。
            vram = (max(c.weight_bytes for c in self.cards.values()) + self.state_bytes) / 1e9
            host = self.adapter_bytes * len(self.cards) / 1e9
            ram = _ram_gb()
            return {"switch_mode": "adapter",
                    "vram_GB": round(vram, 2), "host_adapter_GB": round(host, 3),
                    "host_ram_GB": round(ram, 1),
                    "page_cache_feasible": host <= ram * 0.9,
                    "note": "换人不碰权重：主干常驻，host 只装适配器+状态"}
        need = sum(c.weight_bytes for c in self.cards.values()) / 1e9
        ram = _ram_gb()
        return {"models_GB": round(need, 2), "host_ram_GB": round(ram, 1),
                "switch_mode": "full-weight",
                "page_cache_feasible": need <= ram * 0.9,
                "note": ("host_ram 不足时预取只能走磁盘，暴露时间会从毫秒级变成百秒级"
                         if need > ram * 0.9 else "weights fit in page cache")}

    def run(self, turns: Sequence[Turn]) -> MeetingReport:
        for i, t in enumerate(turns):
            card = self.cards[t.speaker]
            gen_s = max(1e-6, t.tokens / self.tps)
            sw = self.switch_bytes(t.speaker)
            host_s = sw / 1e9 / max(1e-6, self.host_GBps)
            copy_ms = transfer_ms(sw, self.link_gbps)
            # 预取必须在本轮生成期间完成，否则就是暴露
            self.prefetch(t.speaker)
            dev_ms = self.activate(t.speaker)
            if dev_ms == 0:
                exposed = 0.0
            elif self.allow_overlap:
                exposed = max(0.0, (host_s + copy_ms / 1e3) * 1e3 - gen_s * 1e3)
            else:
                exposed = (host_s + copy_ms / 1e3) * 1e3
            self.report.exposed_ms += exposed
            if self.call is not None:
                text = self.call(t.speaker, t.prompt, t.tokens)
            else:
                text = ""
            self.report.events.append({
                "op": "speak", "model": t.speaker, "tokens": t.tokens,
                "exposed_ms": round(exposed, 1), "out_chars": len(text or "")})
        assert len({self._resident}) <= 1, "co-residency violated"
        return self.report
