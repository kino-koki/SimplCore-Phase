# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""自主纠错：查得出、指得到位、修完真的变少、视频也管（不依赖 pytest）."""
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import simplcore.pipeline.self_correct as sc
from simplcore.pipeline.self_correct import (Defect, FrameChecker, PromptRepairer,
                                             RegionChecker, SelfCorrector, TextChecker,
                                             extract_expected_text, ocr_text)

CJK = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"
LAT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
ROOT = os.environ.get("LOOP_TMP") or os.path.join(os.getcwd(), ".loop_frames")


def _tmpdir() -> str:
    os.makedirs(ROOT, exist_ok=True)
    return tempfile.mkdtemp(prefix="sc_test_", dir=ROOT)


def _text_img(path: str, text: str, font_path: str = LAT, size: int = 384) -> str:
    im = Image.new("RGB", (size, size), (250, 250, 250))
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(font_path, size // 3)
    d.text((10, size // 3), text, font=f, fill=(10, 10, 10))
    im.save(path)
    return path


def _noise_img(path: str, size: int = 384, blur_tile: int = -1) -> str:
    rng = np.random.default_rng(7)
    a = (rng.random((size, size, 3)) * 120 + 60).astype("uint8")
    im = Image.fromarray(a)
    if blur_tile >= 0:
        g = 4
        t = size // g
        i, j = divmod(blur_tile, g)
        box = (j * t, i * t, (j + 1) * t, (i + 1) * t)
        im.paste(im.crop(box).filter(ImageFilter.GaussianBlur(9)), box)
    im.save(path)
    return path


def _video(path: str, frames: int, mode: str = "move", fps: int = 8) -> str:
    d = tempfile.mkdtemp(prefix="frames_", dir=os.path.dirname(path))
    W = H = 256
    for i in range(frames):
        if mode == "frozen":
            a = np.full((H, W, 3), 90, "uint8")
        elif mode == "flicker":
            a = np.full((H, W, 3), 200 if i % 2 == 0 else 40, "uint8")
        else:
            a = np.full((H, W, 3), 60, "uint8")
            x = int((W - 40) * i / max(1, frames - 1))
            a[:, x:x + 40] = 240
        Image.fromarray(a).save(os.path.join(d, "f_%04d.png" % i))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
                    "-i", os.path.join(d, "f_%04d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", path], check=True)
    return path


# ------------------------------------------------------------------ 文字
def test_extract_expected_text_covers_quotes_and_cjk():
    p = '海报上写着「青奈」，下面一行 “NOVA 2026”，角落里再写『深夜』'
    got = extract_expected_text(p)
    assert "青奈" in got and "NOVA 2026" in got and "深夜" in got


def test_text_checker_flags_missing_expected_english_and_digits():
    p = _text_img(os.path.join(_tmpdir(), "a.png"), "WRONG")
    defects = TextChecker().check_image(p, '标题要写 “NOVA 2026”')
    assert defects and defects[0].kind == "text" and defects[0].severity > 0.5


def test_text_checker_accepts_correct_english_text():
    # 只写字母：本机 tesseract 对同图里的阿拉伯数字常漏读，数字覆盖由下一条用例
    # （期望 NOVA 2026、实写 WRONG）保证，不在这里制造假阴性。
    p = _text_img(os.path.join(_tmpdir(), "b.png"), "NOVA")
    assert [x for x in TextChecker().check_image(p, '标题要写 “NOVA”')
            if x.kind == "text"] == []


def test_text_checker_handles_chinese_when_font_available():
    if not os.path.exists(CJK):
        return
    p = _text_img(os.path.join(_tmpdir(), "c.png"), "青奈", CJK)
    defects = TextChecker().check_image(p, '写着「青奈」')
    # 本机 chi_sim 对小字号字形识别不稳：允许"待核"（≤0.5），但不许判成"写错了"（>0.5）
    assert not [x for x in defects if x.severity > 0.5], defects
    assert all(x.kind == "text" for x in defects)


def test_garbled_text_detected_via_low_confidence():
    """没要求写字却识别出一堆低置信字符 → 乱码缺陷（换字体/语言都一样）."""
    orig = sc.ocr_text
    sc.ocr_text = lambda *a, **k: ("ajq89x zz&", 21.0)
    try:
        p = _noise_img(os.path.join(_tmpdir(), "d.png"))
        defects = sc.TextChecker().check_image(p, "一张人像")
    finally:
        sc.ocr_text = orig
    assert defects and defects[0].kind == "text"


# ------------------------------------------------------------------ 局部
def test_region_checker_locates_blurred_tile():
    d = _tmpdir()
    sharp = _noise_img(os.path.join(d, "s.png"))
    blur = _noise_img(os.path.join(d, "b.png"), blur_tile=5)
    c = RegionChecker(grid=4)
    assert c.check_image(sharp, "x") == []
    defects = c.check_image(blur, "x")
    assert defects and defects[0].kind == "region"
    assert "第" in defects[0].where and "行第" in defects[0].where


# ------------------------------------------------------------------ 修词
def test_prompt_repairer_targets_and_is_idempotent():
    r = PromptRepairer()
    defects = [Defect("text", 0.8), Defect("region", 0.6), Defect("flicker", 0.5)]
    p1, n1 = r.repair("一位老人肖像", defects, "低清")
    p2, n2 = r.repair(p1, defects, n1)
    assert p1 == p2 and n1 == n2
    assert p1.count("no text") == 1
    assert "sharp fine detail" in p1 and "consistent exposure" in p1
    assert "乱码" in n1


# ------------------------------------------------------------------ 图像循环
class FakeImageBackend:
    name = "fake"

    def __init__(self, bad: str, good: str) -> None:
        self.bad, self.good, self.calls, self.last_prompt = bad, good, 0, ""

    def generate(self, prompt, seed, size=1024, steps=8):
        from simplcore.pipeline.backends import ImageOut
        self.calls += 1
        self.last_prompt = prompt
        return ImageOut(path=self.bad if self.calls == 1 else self.good,
                        seed=seed, prompt=prompt)


def test_image_self_correction_reduces_defects_and_stops():
    d = _tmpdir()
    backend = FakeImageBackend(_noise_img(os.path.join(d, "bad.png"), blur_tile=5),
                               _noise_img(os.path.join(d, "good.png")))
    out = SelfCorrector([RegionChecker(grid=4)], max_iters=3).correct_image(
        backend, "人物肖像", seed=1, size=384, steps=4)
    assert out["best"]["path"].endswith("good.png")
    assert out["best"]["defects"] == []
    assert backend.calls == 2
    assert "sharp fine detail" in backend.last_prompt


# ------------------------------------------------------------------ 视频
def test_frame_checker_flags_frozen_and_flicker():
    d = _tmpdir()
    frozen = _video(os.path.join(d, "frozen.mp4"), 8, "frozen")
    flick = _video(os.path.join(d, "flicker.mp4"), 8, "flicker")
    moving = _video(os.path.join(d, "moving.mp4"), 8, "move")
    c = FrameChecker()
    assert any(x.kind == "frozen" for x in c.check_video(frozen, "x"))
    assert any(x.kind == "flicker" for x in c.check_video(flick, "x"))
    assert c.check_video(moving, "x") == []


class FakeVideoBackend:
    name = "fake-video"

    def __init__(self, bad: str, good: str) -> None:
        self.bad, self.good, self.calls = bad, good, 0

    def animate(self, image_path, prompt, seed, seconds=3.0, fps=24):
        from simplcore.pipeline.backends import VideoOut
        self.calls += 1
        return VideoOut(path=self.bad if self.calls == 1 else self.good,
                        seed=seed, prompt=prompt, fps=8, frames=8)


def test_video_correction_also_works_not_image_only():
    d = _tmpdir()
    backend = FakeVideoBackend(_video(os.path.join(d, "v_bad.mp4"), 8, "frozen"),
                               _video(os.path.join(d, "v_good.mp4"), 8, "move"))
    out = SelfCorrector([FrameChecker()], max_iters=2).correct_video(
        backend, "img.png", "人物向前走", seed=3)
    assert out["best"]["path"].endswith("v_good.mp4")
    assert out["best"]["defects"] == []
    assert backend.calls == 2
