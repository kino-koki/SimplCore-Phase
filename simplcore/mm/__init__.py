# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""SimplCore 原生多模态支持（``simplcore.mm``）.

覆盖三类模型，全部是**纯谱卷积**（无 softmax 注意力、无 QKV）：

=================  ==================================  ==========================
模态               对应模块                             替换了什么
=================  ==================================  ==========================
视频生成           ``dit.SGCVideoDiT``                 3D 全注意力 → 3D 可分离谱卷积
图像生成           ``dit.SGCImageDiT``                 2D 全注意力 → 2D 谱卷积
原生多模态文本     ``mot.SGCMoT``                       双专家 → 因果/段双向谱卷积
视觉编码（塔）      ``encoder.SGCVisionEncoder``         ViT 自注意力 → 谱卷积
=================  ==================================  ==========================

配套：``bidir``（双向核与 3D 轴分解）、``patchify``（latent/patch 变换）、
``modulation``（adaLN 与核读出条件）、``convert``（权重映射 + 频域辨识迁移）、
``train``（flow-matching 训练/采样）、``specs``（H3 / U1.6 结构对齐表）。

入口说明：``python -m simplcore.mm.specs`` 打印参数对齐表。
"""
from __future__ import annotations

from .bidir import (SpectralBidirectionalConv, SpectralConv3D,
                    SegmentBidirectionalConv, fft_full_conv)
from .blocks import SGCMMBlock
from .convert import convert_state_dict, estimate_transfer, fit_coef_to_transfer
from .dit import ImageDiTConfig, SGCImageDiT, SGCVideoDiT, VideoDiTConfig
from .encoder import SGCVisionConfig, SGCVisionEncoder
from .modulation import AdaLNModulation, CondPool, SpectralCondMixer, TimestepEmbedding
from .mot import MoTConfig, SGCMoT
from .patchify import AudioPatchify, ImagePatchify, VideoPatchify
from .purity import audit_purity
from .specs import H3_SPEC, LOOP9B_SPEC, U1_6_SPEC, param_breakdown, summary_table
from .train import euler_sample, flow_matching_loss, train_step

__all__ = [
    "SpectralBidirectionalConv", "SpectralConv3D", "SegmentBidirectionalConv",
    "fft_full_conv", "SGCMMBlock", "SGCVideoDiT", "VideoDiTConfig",
    "SGCImageDiT", "ImageDiTConfig", "SGCMoT", "MoTConfig",
    "SGCVisionEncoder", "SGCVisionConfig", "audit_purity",
    "AdaLNModulation", "CondPool", "SpectralCondMixer", "TimestepEmbedding",
    "VideoPatchify", "AudioPatchify", "ImagePatchify",
    "convert_state_dict", "estimate_transfer", "fit_coef_to_transfer",
    "flow_matching_loss", "euler_sample", "train_step",
    "H3_SPEC", "U1_6_SPEC", "LOOP9B_SPEC", "param_breakdown", "summary_table",
    "support_matrix",
]


def support_matrix() -> dict:
    """当前多模态支持矩阵（写成函数而不是常量，防止文档与实际漂移）。"""
    return {
        "video_generation": {
            "class": "SGCVideoDiT",
            "latent": "24ch, patch (1,2,2), 音频 32ch 单流",
            "status": "结构可用 / 权重未迁移",
        },
        "image_generation": {
            "class": "SGCImageDiT",
            "latent": "16ch（U1.6 未公开，按 assumption）, patch 2, 支持自修正二轮",
            "status": "结构可用 / 权重未迁移",
        },
        "native_multimodal_text": {
            "class": "SGCMoT",
            "stream": "文本因果 + 视觉段双向，单残差流",
            "status": "结构可用 / 权重未迁移",
        },
        "vision_encoder": {
            "class": "SGCVisionEncoder",
            "status": "结构可用（可替 SenseNova-Loop-9B 的 0.92B ViT 塔）",
        },
        "attention_remnants": "none (no q_proj/k_proj/v_proj/o_proj/qkv in any mm class)",
    }
