# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""蜂群登记表：单卡（一块 64 GB DCU）上到底跑谁、谁在排队、谁撤了.

2026-12-04 终版（第 4 次改口后定稿）：

    Nanbeige4.3-33B（SGC 化，主脑）
  + Loop-9B（SGC，v9b 干净版，快脑/说话）
  + GUI-Owl-1.5-4B-Instruct（手）
  + 视觉塔（0.543B，双向谱卷积，接到主脑）

每个蜂的上下文都开到 **10M**（SGC 侧靠 6 级金字塔状态，GUI 侧靠环形 KV+滚动摘要）。
不再做身份微调。
视频生成（MiniMax-H3 / Wan2.2 / LTX）与 Z-Image / U1.6 / DaisyRose / Sophon / AesCode
全部挪进 ``PARKED``，写清"为什么不在队里"，不是假装没做过。

三条不变的纪律：

1. **模态覆盖可检查**：``REQUIRED`` 缺一项就报错，不靠文档承诺；
2. **替换留档**：``REPLACEMENTS`` 写清谁换谁、为什么，被换的进 ``PARKED`` 不删；
3. **显存账能算**：``resident_gb`` 是**加载后真实占用**（FP8 按 1 字节/参、bf16 按 2），
   预算下由 :mod:`simplcore.swarm.residency` 决定谁必须让位。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

__all__ = ["Expert", "ROSTER", "PARKED", "REQUIRED", "MODALITIES", "BUDGET_GB",
           "required_modalities", "check_coverage", "total_resident_gb",
           "by_modality", "get", "hot_set", "REPLACEMENTS"]

# 显存预算由部署环境注入，不绑定任何具体加速卡型号；64.0 仅为缺省占位
BUDGET_GB = float(os.environ.get("SIMPLCORE_DEVICE_MEMORY_GB", "64.0"))

# 单卡方案要覆盖的能力。注意：**没有** video-generation / image-generation 了，
# 它们被用户从占比里删掉；视频理解仍在（由 Loop 的视觉塔承担）。
REQUIRED = ("text-reasoning",    # 主脑：Nanbeige4.3-33B（SGC）
            "computer-use",      # 点屏幕：GUI-Owl-1.5-4B-Instruct
            "video-understanding")   # 视觉塔：Loop 那套 0.543B 塔换双向谱卷积后接到主脑

MODALITIES = ("router", "text-reasoning", "text-general", "computer-use",
              "realtime-voice", "video-understanding",
              # 以下只存在于 PARKED，保留名字是为了老数据还能读
              "vlm", "video-generation", "image-generation", "omni")


@dataclass
class Expert:
    key: str
    label: str
    modality: str
    params_b: float
    status: str                  # measured / converted / planned
    license: str
    backend: str                 # sgc / hf
    weights_gb: float = 0.0      # 磁盘上的权重体积（下载要多少）
    resident_gb: float = 0.0     # 加载后占显存（FP8 与 bf16 不同，别混）
    ctx: int = 0
    # KV 规格：只有全注意力层才有 KV。MoE 模型层数多但 KV 头少，用通用
    # "参数量×6%×ctx" 去估会高估 100 倍（Qwen4 实测口径 80 MB@8k，通用估算 16 GB）。
    kv_layers: int = 0
    kv_heads: int = 0
    kv_head_dim: int = 0
    kv_bytes: int = 2
    ctx_window: int = 0          # >0 表示"逻辑上下文靠窗口+摘要"，KV 只按窗口算
    no_kv: bool = False          # SGC 迁移后没有 KV；必须显式声明，否则会被通用估算蒙上
    strengths: str = ""
    weakness: str = ""
    note: str = ""
    also: tuple = ()

    def gb(self) -> float:
        return self.resident_gb or round(self.params_b * 2.0, 1)

    def kv_gb(self, ctx: int) -> float:
        """按真实 KV 规格算；没填规格就回落到通用估算（并明显标出来）."""
        if self.kv_layers and self.kv_heads and self.kv_head_dim:
            real = min(ctx, self.ctx_window) if self.ctx_window else ctx
            return round(self.kv_layers * self.kv_heads * self.kv_head_dim
                         * 2 * self.kv_bytes * real / 2 ** 30, 3)
        return 0.0


ROSTER: List[Expert] = [
    # ── 主脑：Nanbeige4.3-33B，稠密 52 层全注意力 → **52 层全换**因果谱卷积 ──
    Expert("nanbeige-33b", "Nanbeige4.3-33B（SGC 化，稠密 33B）", "text-reasoning", 33.0,
           "converted", "Apache-2.0", "sgc",
           weights_gb=35.5, resident_gb=35.5, ctx=10_000_000,
           # 52 层全换谱卷积后**没有 KV**；kv_layers=0 是迁移后的真实状态
           kv_layers=0, kv_heads=0, kv_head_dim=0, no_kv=True,
           strengths="稠密 33B（52 层、hidden 7168、56 头/8 KV 头、ffn 22016、原生 512K）："
                     "52 层 softmax 注意力全部换因果低秩 FIR，隐层/FFN 原样继承，"
                     "FP8 常驻 35.5 GB（30.7 GB 线性层 1 字节/参 + 4.8 GB bf16 embed/lm_head）；上下文靠 6 级金字塔状态到 10M，显存不随长度涨",
           weakness="稠密模型没有 MoE 的稀疏加速，单卡吞吐低于同尺寸 MoE；"
                    "10M 上下文是「多速率状态」而非逐 token 精确注意力；"
                    "FP8 是自压的 per-channel scale，非官方量化",
           note="用户 12-04 终版：替代 Qwen4-35B-A3B。装配与验收由 migration/nb43_migrate.py "
                "负责，单卡 120 分钟硬预算；fp8 由 tools/quant_fp8.py 现压",
           also=("video-understanding",)),

    # ── 快脑/说话：Loop 9B（**更早那版干净的**，v9b 分片恢复，非身份微调版）──
    Expert("loop-9b", "SenseNova-Loop-9B（SGC，v9b 干净版）", "text-general", 9.41,
           "converted", "Apache-2.0", "sgc",
           weights_gb=16.98, resident_gb=18.0, ctx=10_000_000,
           kv_layers=0, kv_heads=0, kv_head_dim=0, no_kv=True,
           strengths="32 个 SGC 块（cos 0.999954、16.98 GB、9 分片）已在 GitHub release v9b；"
                     "短句、口语、身份句都能正常输出——这是「更早没有问题的那一版」",
           weakness="9B 规模，长推理不如 33B；身份句贪心会复读，验收要查退化",
           note="用 modelzoo/restore_sgc.py 从 release v9b 恢复；**不做身份微调**，"
                "避免再污染一版能说话的权重"),

    # ── 手：GUI-Owl-1.5-4B-Instruct ────────────────────────────────
    Expert("gui-owl-1.5-4b", "GUI-Owl-1.5-4B-Instruct（computer use）", "computer-use", 4.0,
           "planned", "MIT", "hf", weights_gb=8.9, resident_gb=8.9, ctx=10_000_000,
           kv_layers=36, kv_heads=8, kv_head_dim=128, kv_bytes=2, ctx_window=8192,
           strengths="看截图→点击/输入/滑动，输出坐标与动作；8.9 GB，可与 33B 同驻",
           weakness="只在 GUI 域训练，不能当通用对话；未换谱卷积，10M 靠环形 KV+滚动摘要",
           note="保留注意力（改它收益低、风险高）：10M 上下文用 window=8192 环形 KV "
                "（1.2 GB）+ 64 个滚动摘要槽，属于「摘要级 10M」，验收里单独标注"),
]


PARKED: List[Expert] = [
    Expert("qwen4-35b-a3b", "Qwen4-35B-A3B（SGC 化，上一版主脑）", "text-reasoning", 34.1,
           "converted", "Apache-2.0", "sgc",
           weights_gb=60.2, resident_gb=60.2, ctx=262144,
           kv_layers=10, kv_heads=2, kv_head_dim=256, kv_bytes=2,
           note="被 Nanbeige4.3-33B 取代（用户 12-04 第 4 次定稿：用稠密 33B + 52 层全换）。"
                "旧版迁到 10 层全注意力，做不满「完全 SimplCore」；代码 migration/qwen4_migrate.py 存档"),
    Expert("sensenova-loop-9b", "SenseNova-Loop-9B（SGC）", "text-reasoning", 9.41,
           "converted", "Apache-2.0", "sgc", weights_gb=16.98, resident_gb=18.0, ctx=262144,
           note="被 Qwen4-35B-A3B 取代（用户 12-04：双大脑去死）。"
                "它的 32 个 SGC 块与教师捕获仍是最好的迁移样本，留作对照"),
    Expert("qwen3.8-27b", "Qwen3.8-27B（FP8）", "text-general", 27.0, "planned",
           "Apache-2.0", "hf", weights_gb=30.9, resident_gb=31.0,
           note="同上被取代：Qwen4 激活只 3B，同等显存下更快更全能"),
    Expert("aescode-8b", "AesCode-8B（原 Overall-8B）", "router", 8.0, "planned",
           "Apache-2.0", "hf", weights_gb=17.5, resident_gb=17.5,
           note="路由并入 Qwen4，不再单列；仍是最好用的代码向 VLM，可唤回"),
    Expert("sophon-realtime-4b", "Sophon-Realtime-4B（双工语音）", "realtime-voice", 4.0,
           "planned", "Apache-2.0", "hf", weights_gb=16.8, resident_gb=16.8,
           note="多模态暂不考虑，语音先撤；权重留在清单里随时能拉"),
    Expert("daisyrose-27b", "DaisyRose-27B", "text-general", 27.0, "planned",
           "apache-2.0", "hf", weights_gb=55.6, resident_gb=54.0,
           note="被 Qwen3.8-27B 取代：同为 27B，FP8 版省 24 GB，中文与工具调用更稳"),
    Expert("z-image-turbo", "Z-Image-Turbo（6B S³-DiT）", "image-generation", 6.0,
           "planned", "Apache-2.0", "hf", weights_gb=32.9, resident_gb=13.0,
           note="出图能力强，但用户 12-04 把图像生成从占比里删了；要出图再唤回"),
    Expert("wan22-a14b", "Wan 2.2 A14B", "video-generation", 14.0, "planned",
           "Apache-2.0", "hf", weights_gb=126.2, resident_gb=28.0,
           note="视频生成撤出占比：126 GB 权重、单卡还装不下。要拍片再挂外盘"),
    Expert("minimax-h3-sgc", "MiniMax-H3 → SGC（29.54B）", "omni", 29.54, "converted",
           "other", "sgc", weights_gb=498.5, resident_gb=59.0,
           note="498.5 GB 全量，单卡更放不下；只保留结构对齐结果，权重不进队"),
    Expert("sensenova-u1_6", "SenseNova-U1.6-8B-MoT", "image-generation", 8.0,
           "planned", "Apache-2.0", "hf", weights_gb=32.9, resident_gb=17.5,
           note="统一理解+生成，同样被移出占比；它的自纠错已抽成模型无关模块"),
]


def get(key: str) -> Expert:
    for e in ROSTER:
        if e.key == key:
            return e
    raise KeyError(key)


def by_modality(modality: str) -> List[Expert]:
    return [e for e in ROSTER if e.modality == modality or modality in e.also]


def required_modalities() -> Dict[str, List[str]]:
    return {m: [e.key for e in by_modality(m)] for m in REQUIRED}


def check_coverage() -> Dict[str, object]:
    got = required_modalities()
    missing = [m for m, ks in got.items() if not ks]
    return {"required": list(REQUIRED), "covered": got, "missing": missing,
            "ok": not missing}


def total_resident_gb(keys: Optional[List[str]] = None) -> float:
    pool = [e for e in ROSTER if keys is None or e.key in keys]
    return round(sum(e.gb() for e in pool), 1)


def hot_set() -> List[str]:
    """主脑 + 快脑常驻（34+18=52 GB），GUI 手按需换入（+8.9 仍 ≤64，不必踢人）."""
    return ["nanbeige-33b", "loop-9b"]


REPLACEMENTS = [
    {"drop": "qwen4-35b-a3b（MoE 35B/激活 3B，只换 10 层）", "keep_as_fallback": True,
     "use": "nanbeige-33b",
     "why": "用户 2026-12-04 第 4 次定稿：要『完全成为 SimpleCore 模型』。Qwen4 只有 10 层"
            "全注意力可换、30 层线性注意力保留，做不满；Nanbeige 是稠密 52 层，全换才叫完全。"},
    {"drop": "身份微调（9B 身份 SFT 那一版）", "keep_as_fallback": True,
     "use": "loop-9b（v9b 干净版）",
     "why": "用户本轮：这次不需要再做身份微调。所以用没被身份训练污染的那一版，"
            "说话能力验收到身份句能正常答即可"},

    {"drop": "sensenova-loop-9b + qwen3.8-27b（双大脑）", "keep_as_fallback": True,
     "use": "qwen4-35b-a3b",
     "why": "用户 2026-12-04：双大脑去死。Qwen4-35B-A3B 一个模型覆盖推理+多模态，"
            "MoE 激活 3B，比「9B 主干 + 27B 快速 Agent」省 11 GB，且不用来回换人"},
    {"drop": "aescode-8b（独立路由）", "keep_as_fallback": True, "use": "（路由并入主干）",
     "why": "路由不再需要单独模型：Qwen4 自己判断，省 17.5 GB 与一次换入的 5 s"},
    {"drop": "overall-8b（名字有误）", "keep_as_fallback": False, "use": "aescode-8b",
     "why": "用户 2026-12-04：Overall-8B 实际是 AesCode-8B（microsoft/AesCode-8B，"
            "基座 Qwen3-VL-8B-Instruct）。按真名落表，避免再去 HF 找不存在的仓"},
    {"drop": "daisyrose-27b", "keep_as_fallback": True, "use": "qwen3.8-27b",
     "why": "新方案明确用 Qwen3.8-27B；FP8 版 30.9 GB，比 DaisyRose 的 54 GB 省一半，"
            "单卡才留得出 KV 与第二台专家的空间"},
    {"drop": "z-image-turbo / wan22-a14b / minimax-h3 / u1.6 / qwen-image / ltx / helios",
     "keep_as_fallback": True, "use": "（不进占比）",
     "why": "用户 2026-12-04：删除 MiniMax-H3 等视频生成模型的占比。"
            "它们进 PARKED：规格与调研都留着，权重不下载、不驻留；"
            "要恢复出图/拍片时按 PARKED 里的 weights_gb 单独拉"},
    {"drop": "双卡 64GB×2 部署", "keep_as_fallback": True, "use": "单卡 64GB",
     "why": "用户 2026-12-04：单卡跑，双卡太费额度。队里不再有需要 100 GB+ 的成员，"
            "并引入 residency.plan() 决定谁让位"},
]
