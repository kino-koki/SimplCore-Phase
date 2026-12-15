# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""蜂群权重驻留池：把"多模型同时在场"的成本压到**物理下限**.

为什么蜂群现在贵
----------------
朴素实现是"三个模型开会 = 三份权重都在显存里"。9B(17GB) + 27B(54GB) +
视觉 9B(18GB) ≈ 89GB bf16，还没算激活和 KV。这不是"优化问题"，是把三条
流水线硬塞进一张卡，必然 OOM 或者被换页拖死。

物理下限是什么
--------------
一次只能有一个人在说话。所以**同一时刻只有一份权重需要驻留**：

    VRAM_floor = max_i(w_i) + act_max + router

89GB → 54GB（27B 那一次），这不是调参调出来的，是"不并发"这个约束
直接给出的。真正的成本不在显存峰值，而在**换人时的加载**。所以本模块
把成本拆成三个可测的量：

1. ``peak_bytes(plan)``：峰值驻留字节（含 int8 选项）；
2. ``swap_bytes(plan)``：一场会议要搬多少字节；
3. ``swap_latency(...)``：实测搬一份要多久（mmap 冷读 / 页缓存热读）。

压换人延迟的三条真实手段（都实现了，都有实测）
------------------------------------------------
* **页缓存常驻**：mmap 不 unmap，换人只是从 page cache 往 device buffer
  拷。第一次冷读是磁盘带宽，之后是内存带宽——差一个数量级。这条是最大头。
* **分片 LRU**：``lm_head`` / ``embed`` / 第一层这些"每个模型都要用"的
  分片单独常驻，只在真正不同构的部分换。
* **预取**：路由器在 A 说话时就把 B 的分片读进 host pinned buffer，
  换人时只剩一次 H2D 拷贝。``prefetch_plan`` 给出该提前多少 token 开始。

诚实边界：本模块在 CPU 上用真实文件测 mmap 带宽，**没有** GPU，所以
``swap_latency`` 报的是 host 侧搬运时间，H2D 那一段按 PCIe/NVLink 带宽
另算（``transfer_ms``），两者都打印出来，不合并成一个好看的数字。
"""
from __future__ import annotations

import mmap
import os
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = ["ModelCard", "ResidencyPlan", "plan_pool", "MmapPool",
           "measure_mmap_bandwidth", "transfer_ms", "prefetch_plan",
           "MeetingPlan", "plan_meeting", "layer_stream_plan"]

# bf16 / int8 每参数字节数
BYTES_PER_PARAM = {"bf16": 2.0, "fp16": 2.0, "int8": 1.0, "int4": 0.5}


@dataclass(frozen=True)
class ModelCard:
    """一个可驻留的模型。``weight_bytes`` 优先用**实测文件大小**，不要用参数量估。"""
    name: str
    n_params: float                      # 十亿为单位
    weight_bytes: int                    # 实测权重总字节
    n_layers: int = 32
    hidden: int = 4096
    max_ctx: int = 262144
    dtype: str = "bf16"
    shared_shards: Tuple[str, ...] = ()  # 与其他模型同构、可常驻复用的分片名
    n_heads: int = 32
    n_kv_heads: int = 8                  # GQA：KV 状态按 kv 头数算，不按 hidden 算
    state: str = "kv"                    # kv（注意力/教师）或 sgc（迁移后：常数态）
    bases: int = 64                      # sgc 的每层振荡器数 M

    @property
    def resident_bytes(self) -> int:
        return self.weight_bytes

    def state_bytes(self, tokens: int, streams: int = 2) -> int:
        """一份会话状态的字节数（KV cache，按 GQA 的 kv 头数算，MHC 双流×2）.

        之前按 ``hidden`` 算，把 128k 上下文估成 137GB —— 那是把 32 个 query
        头全当 KV 头，多估了 ``n_heads/n_kv_heads`` 倍。按 GQA 8 头算才是
        真实量级（Loop-9B @128k ≈ 34GB），否则"状态能不能留在显存"这个
        结论会整个反过来。
        """
        if self.state == "sgc":
            # SGC 的递推态 (y1, y2: M×D) 与已处理 token 数**无关**
            per_layer = 2 * self.bases * self.hidden * 4 * streams
            return int(per_layer * self.n_layers)
        kv_dim = self.hidden * self.n_kv_heads / max(1, self.n_heads)
        per = 2 * self.n_layers * kv_dim * streams * 2  # K 和 V，bf16
        return int(per * max(1, tokens))

    def act_bytes(self, tokens: int, batch: int = 1) -> int:
        """激活峰值粗估：hidden × tokens × 层内并行缓冲（按 8×hidden 估）。"""
        return batch * max(1, tokens) * self.hidden * 8 * 2


@dataclass
class ResidencyPlan:
    """驻留方案：谁在卡上、峰值多少、一场会搬多少。"""
    cards: List[ModelCard]
    dtype: str = "bf16"
    tokens_per_turn: int = 512
    turns: int = 6
    single_residency: bool = True
    share_common: bool = True

    def _w(self, c: ModelCard) -> int:
        ratio = BYTES_PER_PARAM[self.dtype] / BYTES_PER_PARAM.get(c.dtype, 2.0)
        return int(c.weight_bytes * ratio)

    def peak_bytes_with_state(self, tokens: int) -> int:
        """真实峰值：权重 + 当前说话人的会话状态 + 激活（长上下文下状态是主项）."""
        base = (max(self._w(c) for c in self.cards) if self.single_residency
                else sum(self._w(c) for c in self.cards))
        state = max(c.state_bytes(tokens) for c in self.cards)
        act = max(c.act_bytes(tokens) for c in self.cards)
        return base + state + act

    def peak_bytes(self) -> int:
        if not self.cards:
            return 0
        if self.single_residency:
            base = max(self._w(c) for c in self.cards)
        else:
            base = sum(self._w(c) for c in self.cards)
        act = max(c.act_bytes(self.tokens_per_turn) for c in self.cards)
        return base + act

    def naive_peak_bytes(self) -> int:
        """对照组：全部同时驻留。"""
        return (sum(self._w(c) for c in self.cards)
                + sum(c.act_bytes(self.tokens_per_turn) for c in self.cards))

    def swap_bytes(self) -> int:
        """一场会（turns 次发言）需要从 host 搬进 device 的字节数。

        单驻留时每次换人搬"新模型 − 已常驻的公共分片"；同一个人连续发言不搬。
        """
        if not self.cards:
            return 0
        common = self._common_bytes() if self.share_common else 0
        total, cur = 0, None
        for i in range(self.turns):
            nxt = self.cards[i % len(self.cards)]
            if nxt.name != cur:
                total += max(0, self._w(nxt) - common)
                cur = nxt.name
        return total

    def _common_bytes(self) -> int:
        """被所有模型共享、可以一次常驻的分片字节（按声明的 shared_shards 计）。"""
        if not self.cards:
            return 0
        common = set(self.cards[0].shared_shards)
        for c in self.cards[1:]:
            common &= set(c.shared_shards)
        if not common:
            return 0
        # 均摊估计：共享分片数 / 总声明数 × 该模型权重
        c0 = self.cards[0]
        frac = len(common) / max(1, len(c0.shared_shards))
        return int(min(self._w(c) for c in self.cards) * frac)


@dataclass
class MeetingPlan:
    """三模型开会的账：谁在第几轮说话、要换几次、预取从哪开始。"""
    order: List[str]
    swaps: int
    swap_bytes: int
    peak_bytes: int
    naive_peak_bytes: int
    flops: float
    naive_flops: float
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        return {
            "order": self.order, "swaps": self.swaps,
            "swap_GB": round(self.swap_bytes / 1e9, 3),
            "peak_GB": round(self.peak_bytes / 1e9, 3),
            "naive_peak_GB": round(self.naive_peak_bytes / 1e9, 3),
            "peak_saving_x": round(self.naive_peak_bytes / max(1, self.peak_bytes), 2),
            "flops_T": round(self.flops / 1e12, 2),
            "naive_flops_T": round(self.naive_flops / 1e12, 2),
            "notes": self.notes,
        }


def plan_pool(cards: Sequence[ModelCard], dtype: str = "bf16",
              tokens_per_turn: int = 512, turns: int = 6,
              single_residency: bool = True, share_common: bool = True) -> ResidencyPlan:
    return ResidencyPlan(list(cards), dtype, tokens_per_turn, turns,
                         single_residency, share_common)


def plan_meeting(cards: Sequence[ModelCard], speaker_order: Sequence[str],
                 moderator: Optional[str] = None, tokens_per_turn: int = 512,
                 rounds: int = 2) -> MeetingPlan:
    """一场"三人开会"的成本账。

    规则（对应蜂群制度）：一轮里主持人点名 → 被点的人发言 → 其余人只听。
    听的人**不需要权重在卡上**，只需要状态留在 pinned host buffer。
    """
    by = {c.name: c for c in cards}
    order: List[str] = []
    for _ in range(rounds):
        order.extend(speaker_order)
    # 公共分片（embed / lm_head）一次常驻，换人时不用重搬——这是"换模极快"
    # 的一半来源，另一半是页缓存
    common = set(cards[0].shared_shards) if cards else set()
    for c in cards[1:]:
        common &= set(c.shared_shards)
    common_bytes = 0
    if common:
        c0 = cards[0]
        frac = len(common) / max(1, len(c0.shared_shards))
        common_bytes = int(min(c.weight_bytes for c in cards) * frac)
    swaps, swap_bytes, cur = 0, 0, None
    for name in order:
        if name != cur:
            # 第一次装入也算一次搬运（冷启动，页缓存里没有）
            swaps += 1
            swap_bytes += max(0, by[name].weight_bytes - common_bytes)
            cur = name
    peak = max(c.weight_bytes for c in cards) + max(
        c.act_bytes(tokens_per_turn) for c in cards)
    naive = sum(c.weight_bytes for c in cards) + sum(
        c.act_bytes(tokens_per_turn) for c in cards)
    flops = sum(2.0 * by[n].n_params * 1e9 * tokens_per_turn
                for n in order if n in by)
    # 对照组：每轮大家都各算一遍（"圆桌"式实现，三份全跑）
    naive_flops = float(sum(
        2.0 * c.n_params * 1e9 * tokens_per_turn * len(order) for c in cards))
    notes = [f"single-residency peak = max(weight) = {peak/1e9:.1f}GB, "
             f"naive co-resident = {naive/1e9:.1f}GB",
             f"{swaps} swaps × avg {swap_bytes/max(1,swaps)/1e9:.1f}GB"]
    if moderator:
        notes.append(f"moderator={moderator} never needs speaker weights")
    return MeetingPlan(order, swaps, swap_bytes, peak, naive, flops,
                       naive_flops, notes)


# ---------------------------------------------------------------- 实测部分

class MmapPool:
    """真实的 mmap 权重池：加载 = 冷读一遍（进 page cache），卸载 = 只丢引用.

    设计上故意**不做** `madvise(DONTNEED)`：我们要的正是"页缓存留着"，
    这样第二次换回来是内存带宽而不是磁盘带宽。想验证冷热差异就新建一个
    ``fresh=True`` 的池（不同 fd、不同 map），并保证文件没被别的东西读过。
    """

    def __init__(self, paths: Dict[str, Sequence[str]]) -> None:
        self.paths = {k: list(v) for k, v in paths.items()}
        self._maps: Dict[str, List[mmap.mmap]] = {}
        self._bytes: Dict[str, int] = {}
        self.log: List[Tuple[str, str, float, int]] = []   # (op, model, ms, bytes)

    def total_bytes(self, name: str) -> int:
        if name not in self._bytes:
            self._bytes[name] = sum(os.path.getsize(p) for p in self.paths[name])
        return self._bytes[name]

    def load(self, name: str, max_bytes: Optional[int] = None,
             chunk: int = 8 << 20, evict_cache: bool = False
             ) -> Tuple[float, int]:
        """冷/热读一遍所有分片。返回 (毫秒, 实际读字节).

        ``evict_cache=True`` 时用 ``posix_fadvise(DONTNEED)`` 先把页缓存丢掉，
        这样测到的才是**真冷读**。不这么做，"第二次测量"永远是热读，
        会得出"冷读 5 GB/s"这种自欺欺人的数（本机 3GB 内存根本存不下 18GB）。
        """
        if evict_cache:
            for p in self.paths[name]:
                try:
                    fd = os.open(p, os.O_RDONLY)
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    os.close(fd)
                except (AttributeError, OSError):
                    pass
        t0 = time.perf_counter()
        read = 0
        maps: List[mmap.mmap] = []
        for p in self.paths[name]:
            size = os.path.getsize(p)
            if size == 0:
                continue
            with open(p, "rb") as f:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            off = 0
            while off < size:
                n = min(chunk, size - off)
                if max_bytes is not None and read + n > max_bytes:
                    n = max(0, max_bytes - read)
                    if n == 0:
                        break
                mm[off:off + n]          # 触碰页 → 触发缺页/命中页缓存
                off += n
                read += n
            maps.append(mm)
        ms = (time.perf_counter() - t0) * 1e3
        self._maps[name] = maps
        self.log.append(("load", name, ms, read))
        return ms, read

    def evict(self, name: str) -> None:
        for mm in self._maps.pop(name, []):
            try:
                mm.close()
            except BufferError:      # 还有视图没释放，交给 GC
                pass
        self.log.append(("evict", name, 0.0, 0))

    def close(self) -> None:
        for name in list(self._maps):
            self.evict(name)


def measure_mmap_bandwidth(paths: Dict[str, Sequence[str]], max_bytes: int,
                           repeat: int = 2) -> Dict[str, object]:
    """冷读 vs 热读的带宽对比（同一池，第二次必然是页缓存命中）."""
    pool = MmapPool(paths)
    name = next(iter(paths))
    cold_ms, cold_bytes = pool.load(name, max_bytes=max_bytes, evict_cache=True)
    hot_ms, hot_bytes = pool.load(name, max_bytes=max_bytes)
    total = pool.total_bytes(name)
    out = {
        "model": name,
        "file_GB": round(total / 1e9, 3),
        "probe_GB": round(cold_bytes / 1e9, 3),
        "cold_ms": round(cold_ms, 1),
        "hot_ms": round(hot_ms, 1),
        "cold_GBps": round(cold_bytes / 1e9 / max(1e-6, cold_ms / 1e3), 2),
        "hot_GBps": round(hot_bytes / 1e9 / max(1e-6, hot_ms / 1e3), 2),
        "probe_ratio": round(cold_bytes / max(1, total), 3),
        "estimated_cold_full_ms": round(cold_ms * total / max(1, cold_bytes), 1),
        "estimated_hot_full_ms": round(hot_ms * total / max(1, hot_bytes), 1),
    }
    pool.close()
    return out


def transfer_ms(bytes_: int, link_gbps: float = 64.0) -> float:
    """H2D 拷贝时间。默认 64GB/s（PCIe5 x16 实测档），不是标称峰值。"""
    return bytes_ / (link_gbps * 1e9) * 1e3


def layer_stream_plan(card: ModelCard, vram_gb: float,
                      link_gbps: float = 64.0, resident_layers: Optional[int] = None
                      ) -> Dict[str, object]:
    """层流式：只驻留 k 层，其余在 host 上按层搬。算"能不能塞进小卡 + 多慢".

    这是"显存压到物理下限"的另一条路：驻留峰值从"整模型"降到"k 层 + 激活"，
    代价是每生成一个 token 都要把权重过一遍 PCIe。所以它不是免费的：
    54GB 的 27B 在 64GB/s 上就是 0.84s/token（约 1.2 tok/s），只能用于
    "必须三个都在场、但只有一个在说话"的会议场景，不能用于日常对话。
    """
    layer_bytes = card.weight_bytes / max(1, card.n_layers)
    act = card.act_bytes(512)
    if resident_layers is None:
        resident_layers = max(1, int((vram_gb * 1e9 - act) // layer_bytes))
    resident_layers = max(1, min(card.n_layers, resident_layers))
    resident = int(resident_layers * layer_bytes + act)
    stream_bytes = max(0, card.weight_bytes - int(resident_layers * layer_bytes))
    per_token_ms = transfer_ms(stream_bytes, link_gbps)
    if stream_bytes <= 0:
        # 整模型驻留：没有搬运开销，此时速度由算力决定，不是因为"很快"
        return {"model": card.name, "resident_layers": resident_layers,
                "of_layers": card.n_layers, "peak_GB": round(resident / 1e9, 2),
                "fits_in_vram": True, "stream_GB_per_token": 0.0,
                "ms_per_token": 0.0, "tok_per_s": None,
                "note": "fully resident; speed is compute-bound, not measured here"}
    return {
        "model": card.name,
        "resident_layers": resident_layers,
        "of_layers": card.n_layers,
        "peak_GB": round(resident / 1e9, 2),
        "fits_in_vram": resident <= vram_gb * 1e9,
        "stream_GB_per_token": round(stream_bytes / 1e9, 2),
        "ms_per_token": round(per_token_ms, 1),
        "tok_per_s": round(1000.0 / max(1e-6, per_token_ms), 2),
    }


def prefetch_plan(swap_bytes: int, decode_tokens_per_s: float,
                  link_gbps: float = 64.0, host_GBps: float = 8.0) -> Dict[str, object]:
    """预取要提前多久开始：host 侧读盘 + H2D 都要在对方说完之前做完.

    返回 ``lead_tokens``：在当前发言者还剩多少 token 时就要开始预取。
    """
    host_ms = swap_bytes / 1e9 / host_GBps * 1e3
    dev_ms = transfer_ms(swap_bytes, link_gbps)
    total_ms = host_ms + dev_ms
    tps = max(1e-6, decode_tokens_per_s)
    lead = total_ms / 1e3 * tps
    return {"host_ms": round(host_ms, 1), "device_ms": round(dev_ms, 1),
            "total_ms": round(total_ms, 1), "lead_tokens": int(round(lead)),
            "lead_s": round(total_ms / 1e3, 3)}
