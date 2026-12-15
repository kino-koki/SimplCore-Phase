# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""整条人物生成流水线：改词 → 多投 → 选优 → 自纠错 → 图生视频 → Loop 看片."""
import json
import os
import tempfile

from simplcore.pipeline import CharacterFlow, ProceduralImageBackend
from simplcore.pipeline.backends import ImageOut

BAD_KEYS = {"watermark", "aigc_label", "c2pa", "synthid", "watermark_id"}


def _dir() -> str:
    root = os.environ.get("LOOP_TMP") or os.path.join(os.getcwd(), ".loop_frames")
    os.makedirs(root, exist_ok=True)
    return tempfile.mkdtemp(prefix="flow_", dir=root)


def _walk_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _walk_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_keys(v)


def test_flow_end_to_end_produces_manifest_and_real_files():
    d = _dir()
    flow = CharacterFlow(d, n_candidates=2, size=160, steps=4, seconds=0.6, fps=8,
                         video_threshold=0.35, video_retries=0)
    res = flow.run("一位穿深色风衣的中年男人，站在雨夜街头，半身")
    assert res.chosen and os.path.exists(res.chosen["path"])
    assert res.video and os.path.exists(res.video["path"])
    assert os.path.getsize(res.video["path"]) > 1000
    assert res.review and res.review["verdict"] in ("accept", "retry")
    names = [s.name for s in res.stages]
    for need in ("refine_prompt", "sample_round_0", "animate_0"):
        assert need in names, names
    assert "self_correct_image" in names


def test_manifest_is_watermark_free_and_records_corrections():
    d = _dir()
    flow = CharacterFlow(d, n_candidates=2, size=160, steps=4, seconds=0.6, fps=8,
                         video_threshold=0.35, video_retries=0)
    flow.run("一位扎马尾的年轻女性，特写")
    with open(os.path.join(d, "manifest.json"), encoding="utf-8") as f:
        m = json.load(f)
    assert m["policy"]["watermark_policy"] == "none"
    assert set(_walk_keys(m)) & BAD_KEYS == set()
    assert m["self_correct"]["enabled"] is True
    assert "image" in m["self_correct"]["corrections"]
    assert m["chosen"]["score"]["total"] > 0


def test_prompt_refiner_fills_missing_fields_and_keeps_subject():
    d = _dir()
    flow = CharacterFlow(d, n_candidates=1, size=128, steps=2, seconds=0.5, fps=8,
                         video_threshold=0.3, video_retries=0)
    res = flow.run("一位老匠人", style="纪实")
    assert "一位老匠人" in res.prompt
    assert "light" in res.prompt and "lens" in res.prompt
    assert res.negative and "水印" in res.negative


class AltImageBackend(ProceduralImageBackend):
    """模拟"第二台生图模型"：画法不同、接口不变——纠错与选优完全不挑模型."""

    name = "alt-image"

    def generate(self, prompt, seed, size=1024, steps=8):
        out = super().generate(prompt, seed + 5, size=size, steps=steps)
        return ImageOut(path=out.path + ".alt.png" if False else out.path,
                        seed=out.seed, prompt=prompt, meta=out.meta)


def test_flow_is_backend_agnostic_second_image_model():
    d = _dir()
    flow = CharacterFlow(d, image=AltImageBackend(d), n_candidates=2, size=160,
                         steps=4, seconds=0.6, fps=8, video_threshold=0.3,
                         video_retries=0)
    res = flow.run("一位短发女性肖像")
    assert res.chosen["backend"] == "alt-image"
    assert os.path.exists(res.video["path"])
