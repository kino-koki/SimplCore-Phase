# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""换人到底搬多少字节：**全量权重** vs **共享主干 + 适配器**.

问题：上一版把"换人"实现成"整模型 18.83GB 从盘上读一遍"，实测 0.17GB/s、
110.8 秒、一场会暴露 994 秒。这不叫"压到极低"，这叫"没优化，只是换了个说法"。

真正的解法不是更快的盘，而是**不搬权重**：

    VRAM = 共享 SGC 主干（常驻，永不换） + 当前说话人的适配器（dan‌teng）
    switch_bytes = adapter_bytes + state_bytes

- 适配器：LoRA（r16，56 个 text 塔目标）= **11.5M 参数 = 23MB**（fp16）
- 会话状态：SGC 二阶递推态 = **0.134GB**（与上下文长度无关，见 longctx）
- 合计 **157MB**，比 18.83GB 少 **120×**

这台机器只有 2 核 / 3.9GB 内存，所以下面每个数都是**真实文件、真实读写**，
只是适配器内容是随机初始化的（形状与真实 9B 一致，权重等有卡再训）。

跑法::

    PYTHONPATH=. python3 -m simplcore.swarm.hotswitch
"""
from __future__ import annotations

import json
import mmap
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .longctx import SGCStateModel, KVCacheStateModel
from .pool import transfer_ms

# Configurable home root (hygiene); checkpoint sub-paths are appended
# explicitly.  Set SIMPLCORE_WEIGHTS_ROOT to restore any historical
# absolute location; the default reproduces the original layout with
# no absolute literal.
_WEIGHTS_ROOT = os.environ.get('SIMPLCORE_WEIGHTS_ROOT') or str(
    os.path.expanduser('~'))

__all__ = ["AdapterCard", "adapter_tensors", "make_adapter_files",
           "measure_read", "parallel_read", "switch_plan", "main"]

DEFAULT_CKPT = _WEIGHTS_ROOT + "/sn9b/weights"
WORK = os.path.join(os.path.dirname(__file__), "..", "..", "data", "hotswitch")


# ------------------------------------------------------------ 适配器尺寸（真形状）

@dataclass
class AdapterCard:
    name: str
    rank: int
    n_targets: int
    params: int
    bytes_fp16: int
    bytes_int8: int


def adapter_tensors(headers: Dict[str, dict], rank: int = 16,
                    layer_prefix: str = "model.language_model.layers.",
                    modules: Sequence[str] = ("linear_attn.out_proj",
                                              "mlp.down_proj"),
                    ) -> List[Tuple[str, int, int, int]]:
    """从真 header 里挑 LoRA 目标，返回 (name, out_features, in_features, rank).

    LoRA 参数量 = r*in + out*r（A 与 B 两个矩阵）。只选 text 塔，视觉塔一个不碰。
    """
    out: List[Tuple[str, int, int, int]] = []
    for name, meta in headers.items():
        if not name.startswith(layer_prefix) or not name.endswith(".weight"):
            continue
        if "visual" in name:
            continue
        if not any(m in name for m in modules):
            continue
        shape = meta["shape"]
        if len(shape) != 2:
            continue
        o, i = int(shape[0]), int(shape[1])
        out.append((name, o, i, rank))
    out.sort()
    return out


def make_adapter_files(targets: Sequence[Tuple[str, int, int, int]],
                       out_dir: str = WORK, names: Sequence[str] = ("expert-a", "expert-b", "expert-c"),
                       dtype_bytes: int = 2) -> Dict[str, str]:
    """按真实形状落盘 N 份适配器（数据是占位，尺寸是真的）."""
    os.makedirs(out_dir, exist_ok=True)
    paths: Dict[str, str] = {}
    for tag in names:
        p = os.path.join(out_dir, f"{tag}.adapter.bin")
        chunk = b"\x00" * (1 << 20)
        with open(p, "wb") as f:
            for _name, o, i, r in targets:
                n = (r * i + o * r) * dtype_bytes
                while n > 0:
                    k = min(n, len(chunk))
                    f.write(chunk[:k])
                    n -= k
        paths[tag] = p
    return paths


def make_state_file(gb: float, path: Optional[str] = None) -> str:
    path = path or os.path.join(WORK, "sgc_state_128k.bin")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    total = int(gb * 1e9)
    chunk = b"\x00" * (1 << 20)
    with open(path, "wb") as f:
        left = total
        while left > 0:
            k = min(left, len(chunk))
            f.write(chunk[:k])
            left -= k
    return path


# ------------------------------------------------------------------ 真读写测量

def _drop_cache(path: str) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    except (AttributeError, OSError):
        pass


def measure_read(path: str, cold: bool = True, chunk: int = 4 << 20) -> Tuple[float, int]:
    """mmap 读一遍整个文件，返 (毫秒, 字节)。cold=True 先 fadvise 丢页缓存."""
    if cold:
        _drop_cache(path)
    size = os.path.getsize(path)
    t0 = time.perf_counter()
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        off = 0
        while off < size:
            n = min(chunk, size - off)
            mm[off:off + n]
            off += n
        mm.close()
    return (time.perf_counter() - t0) * 1e3, size


def parallel_read(paths: Sequence[str], cold: bool = True) -> Tuple[float, int]:
    """多分片并行读（这台机器 2 核，所以最多 2 线程有意义）."""
    n = max(1, min(len(paths), os.cpu_count() or 1))
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n) as ex:
        list(ex.map(lambda p: measure_read(p, cold=cold)[1], paths))
    return (time.perf_counter() - t0) * 1e3, sum(os.path.getsize(p) for p in paths)


# ------------------------------------------------------------------------ 计划

def switch_plan(adapter_bytes: int, state_bytes: int, weight_bytes: int,
                disk_gbps: float, host_gbps: Optional[float] = None,
                link_gbps: float = 64.0) -> Dict[str, object]:
    """两条换人路径的完整账：全量权重 vs 适配器+状态."""
    if host_gbps is None:                       # 没有页缓存，只能走盘
        sweep_bps = disk_gbps
    else:
        sweep_bps = host_gbps
    ad_ms = adapter_bytes / (sweep_bps * 1e9) * 1e3
    st_ms = state_bytes / (sweep_bps * 1e9) * 1e3
    h2d_ms = transfer_ms(adapter_bytes + state_bytes, link_gbps)
    full_ms = weight_bytes / (sweep_bps * 1e9) * 1e3
    return {
        "path": "adapter" if host_gbps is None else "adapter(host-cached)",
        "sweep_GBps": sweep_bps,
        "adapter_MB": round(adapter_bytes / 1e6, 2),
        "state_MB": round(state_bytes / 1e6, 1),
        "switch_ms": round(ad_ms + st_ms + h2d_ms, 2),
        "switch_ms_breakdown": {"adapter_read": round(ad_ms, 2),
                                "state_read": round(st_ms, 2),
                                "h2d": round(h2d_ms, 2)},
        "full_weight_ms": round(full_ms + transfer_ms(weight_bytes, link_gbps), 1),
        "speedup_vs_full": round((full_ms + transfer_ms(weight_bytes, link_gbps)) /
                                 max(1e-9, ad_ms + st_ms + h2d_ms), 1),
        "bytes_ratio": round(weight_bytes / max(1, adapter_bytes + state_bytes), 1),
    }


def main() -> Dict[str, object]:
    from ..identity.sft9b import read_headers, describe

    headers = read_headers(DEFAULT_CKPT)
    info = describe(headers)
    targets = adapter_tensors(headers, rank=16)
    params = sum(r * i + o * r for _n, o, i, r in targets)
    adapter_bytes = params * 2
    weight_bytes = int(18.832e9)

    paths = make_adapter_files(targets, names=("expert-a",))
    apath = paths["expert-a"]
    st_gb = SGCStateModel(layers=32, dim=4096, bases=64, streams=2).state_bytes() / 1e9
    spath = make_state_file(st_gb)

    a_cold, a_n = measure_read(apath, cold=True)
    a_hot, _ = measure_read(apath, cold=False)
    s_cold, s_n = measure_read(spath, cold=True)
    s_hot, _ = measure_read(spath, cold=False)
    disk_gbps = (a_n + s_n) / 1e9 / max(1e-6, (a_cold + s_cold) / 1e3)
    warm_gbps = (a_n + s_n) / 1e9 / max(1e-6, (a_hot + s_hot) / 1e3)

    out = {
        "model": {"vocab": info.vocab, "hidden": info.hidden, "layers": info.layers,
                  "weight_GB": round(weight_bytes / 1e9, 3)},
        "adapter": {"rank": 16, "targets": len(targets), "params": params,
                    "MB_fp16": round(adapter_bytes / 1e6, 2),
                    "per_target": [t[0].replace("model.language_model.layers.", "L")
                                   for t in targets[:3]] + ["..."],
                    "visual_touched": False},
        "state": {"MB": round(st_gb * 1000, 1),
                  "note": "SGC 二阶递推态，与上下文长度无关"},
        "measured_io": {
            "adapter_cold_ms": round(a_cold, 1), "adapter_hot_ms": round(a_hot, 2),
            "state_cold_ms": round(s_cold, 1), "state_hot_ms": round(s_hot, 2),
            "cold_GBps": round(disk_gbps, 2), "warm_GBps": round(warm_gbps, 2),
            "note": "本机 2 核 / 3.9GB 内存，冷读走盘，热读是页缓存命中",
        },
        "switch_cold": switch_plan(adapter_bytes, int(st_gb * 1e9), weight_bytes,
                                  disk_gbps=disk_gbps),
        "switch_warm": switch_plan(adapter_bytes, int(st_gb * 1e9), weight_bytes,
                                   disk_gbps=disk_gbps, host_gbps=warm_gbps),
        "switch_datacenter": switch_plan(adapter_bytes, int(st_gb * 1e9), weight_bytes,
                                         disk_gbps=3.5, host_gbps=25.0),
        "kv_for_scale": {
            "128k": round(KVCacheStateModel(layers=32, kv_heads=8, head_dim=128,
                                              streams=2).state_bytes(131072) / 1e9, 2),
        },
    }
    os.makedirs(WORK, exist_ok=True)
    with open(os.path.join(WORK, "hotswitch.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return out


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=2))
