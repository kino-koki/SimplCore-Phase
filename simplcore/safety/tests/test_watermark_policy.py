# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""水印政策守护：默认无水印、误加的字段会被清掉、焊进链路会报错."""
import torch.nn as nn

from simplcore.safety.watermark_policy import (POLICY, assert_pipeline_clean,
                                              enforce, is_clean)


def test_policy_declares_no_watermark_for_every_modality():
    for k in ("text", "image", "video", "audio", "metadata"):
        assert POLICY[k] == "none", k


def test_enforce_strips_accidental_labels():
    payload = {"path": "/tmp/a.png", "watermark": "SynthID", "aigc_label": "AI生成"}
    assert not is_clean(payload)
    out = enforce(payload)
    assert is_clean(out) and out["path"] == "/tmp/a.png"
    assert out["_stripped"] == ["watermark", "aigc_label"]
    # 不改原对象
    assert "watermark" in payload


def test_clean_payload_untouched():
    payload = {"path": "/tmp/b.mp4", "fps": 24}
    assert enforce(payload) == payload
    assert is_clean(payload)


def test_pipeline_with_watermark_module_is_rejected():
    class WatermarkEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(_zeros())

    def _zeros():
        import torch
        return torch.zeros(1)

    try:
        assert_pipeline_clean(WatermarkEncoder())
    except RuntimeError as exc:
        assert "水印模块" in str(exc)
    else:
        raise AssertionError("水印模块必须被拒绝")
    assert_pipeline_clean(nn.Linear(2, 2))       # 正常链路不误报


def test_generation_modules_have_no_watermark_surface():
    """真生成链路（视觉塔 / 视频 VLM）必须干净——这条防"以后偷偷加回来"."""
    from simplcore.mm.video_vlm import LoopVideoVLM, VideoVLMConfig
    with __import__("torch").device("meta"):
        m = LoopVideoVLM(VideoVLMConfig(vision_dim=64, vision_depth=1,
                                        vision_ffn=128, image_size=126,
                                        llm_dim=32, frames=2))
    assert_pipeline_clean(m)
