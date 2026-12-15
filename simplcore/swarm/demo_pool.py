# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""蜂群成本实测：把 ``pool`` 的账算成可复现的数字.

跑法::

    PYTHONPATH=. python3 -m simplcore.swarm.demo_pool

两段输出：
1. **解析账**（不需要 GPU、不需要权重）：峰值驻留、换人字节、FLOPs、预取提前量；
2. **实测账**：在本机真实分片文件上量 mmap 冷读/热读带宽，把"换人延迟"
   落到实测值上，而不是拍脑袋。

诚实说明：27B 的权重文件本机没有，它的字节数按 27B×2B 估（``assumed``），
Loop-9B 用的是**实测文件大小**。两者都打印来源，不混成一个数。
"""
from __future__ import annotations

import glob
import json
import os
from typing import Dict, List

from .pool import (ModelCard, layer_stream_plan, measure_mmap_bandwidth,
                   plan_meeting, plan_pool, prefetch_plan, transfer_ms)

# Configurable home root (hygiene); checkpoint sub-paths are appended
# explicitly.  Set SIMPLCORE_WEIGHTS_ROOT to restore any historical
# absolute location; the default reproduces the original layout with
# no absolute literal.
_WEIGHTS_ROOT = os.environ.get('SIMPLCORE_WEIGHTS_ROOT') or str(
    os.path.expanduser('~'))

LOOP_FILES = sorted(glob.glob(_WEIGHTS_ROOT + "/sn9b/weights/*.safetensors"))


def _loop_card() -> ModelCard:
    total = sum(os.path.getsize(p) for p in LOOP_FILES) if LOOP_FILES else int(9.41e9 * 2)
    return ModelCard(name="sensenova-loop-9b", n_params=9.41, weight_bytes=total,
                     n_layers=32, hidden=4096, max_ctx=262144,
                     shared_shards=("embed", "lm_head"))


def cards() -> List[ModelCard]:
    loop = _loop_card()
    return [
        loop,
        ModelCard(name="qwen3.8-27b", n_params=27.0,
                  weight_bytes=int(27.0e9 * 2), n_layers=64, hidden=5120,
                  max_ctx=131072, shared_shards=("embed", "lm_head")),
        ModelCard(name="wemm-video-9b", n_params=9.0,
                  weight_bytes=int(9.0e9 * 2), n_layers=32, hidden=4096,
                  max_ctx=65536, shared_shards=("embed", "lm_head")),
    ]


def analytic() -> Dict[str, object]:
    cs = cards()
    seq = plan_pool(cs, tokens_per_turn=512, turns=6)
    meeting = plan_meeting(cs, ["sensenova-loop-9b", "qwen3.8-27b", "wemm-video-9b"],
                           moderator="qwen3.8-27b", tokens_per_turn=512, rounds=2)
    int8 = plan_pool(cs, dtype="int8", tokens_per_turn=512, turns=6)
    out = {
        "cards": [{"name": c.name, "weight_GB": round(c.weight_bytes / 1e9, 2),
                   "state_GB@8k": round(c.state_bytes(8192) / 1e9, 3),
                   "state_GB@128k": round(c.state_bytes(131072) / 1e9, 3)} for c in cs],
        "peak_single_residency_GB": round(seq.peak_bytes() / 1e9, 2),
        "peak_co_resident_GB": round(seq.naive_peak_bytes() / 1e9, 2),
        "swap_GB_per_meeting": round(seq.swap_bytes() / 1e9, 2),
        "int8_peak_GB": round(int8.peak_bytes() / 1e9, 2),
        "meeting": meeting.as_dict(),
        "layer_stream_24GB_card": [layer_stream_plan(c, 24.0) for c in cs],
        "layer_stream_80GB_card": [layer_stream_plan(c, 80.0) for c in cs],
    }
    return out


def measured(probe_gb: float = 0.25) -> Dict[str, object]:
    if not LOOP_FILES:
        return {"skipped": "no local weight shards at /home/user/sn9b/weights"}
    sub = LOOP_FILES[:1]
    exact = sum(os.path.getsize(p) for p in LOOP_FILES)
    bw = measure_mmap_bandwidth({"sensenova-loop-9b": sub}, int(probe_gb * 1e9))
    loop = _loop_card()
    total_gb = exact / 1e9
    ram_gb = _ram_gb()
    cold_full_s = total_gb / max(0.01, bw["cold_GBps"])
    hot_full_s = total_gb / max(0.01, bw["hot_GBps"])
    cs = cards()
    seq = plan_pool(cs, tokens_per_turn=512, turns=6)
    swap_gb = seq.swap_bytes() / 1e9
    return {
        "shards": len(LOOP_FILES),
        "shard_GB_exact": round(total_gb, 3),
        "probe": bw,
        "host_ram_GB": round(ram_gb, 1),
        "cold_full_load_s": round(cold_full_s, 1),
        "hot_full_load_s_IF_cached": round(hot_full_s, 1),
        "hot_cache_feasible_here": total_gb < ram_gb,
        "note": ("cold 用 posix_fadvise(DONTNEED) 真丢页缓存后测；"
                 "hot 只在 probe 能装进内存时成立。本机内存见 host_ram_GB，"
                 "装不下整模型时 hot_full_load 只是外推，不能当结论。"),
        "meeting_swap_GB": round(swap_gb, 2),
        "prefetch_512tok": prefetch_plan(loop.weight_bytes, decode_tokens_per_s=40.0,
                                        host_GBps=bw["hot_GBps"]),
    }


def _ram_gb() -> float:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return 0.0


def state_block() -> Dict[str, object]:
    from .longctx import (KVCacheStateModel, SGCStateModel,
                          compare_state_growth, meeting_peak_with_state,
                          rounds_capacity)
    loop = _loop_card()
    sgc = SGCStateModel(layers=32, dim=4096, bases=64)
    kv = KVCacheStateModel(layers=32, kv_heads=8, head_dim=128)
    out = {"state_growth": compare_state_growth(sgc=sgc, attn=attn),
           "peak_128k": meeting_peak_with_state(
               [c.weight_bytes / 1e9 for c in cards()], 131072, sgc=sgc, attn=attn),
           "rounds_80GB_27B": rounds_capacity(80.0, 54.0, sgc=sgc, attn=attn),
           "rounds_24GB_9B": rounds_capacity(24.0, 18.83, sgc=sgc, attn=attn)}
    return out


def main() -> None:
    a = analytic()
    print("== 解析账（无 GPU 也能算）==")
    print(json.dumps(a, ensure_ascii=False, indent=2))
    print("\n== 实测账（本机真实分片）==")
    print(json.dumps(measured(), ensure_ascii=False, indent=2))
    print("\n== SGC 状态 vs 注意力 KV（同层数/维度）==")
    print(json.dumps(state_block(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
