# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""流水线的四类后端：文本优化 / 生图 / 图生视频 / 落盘.

设计原则：**接口先定死，实现可以换**。
  * ``StaticTextBackend``：纯规则补全提示词（不联网、不编事实），本地验证用；
  * ``ProceduralImageBackend`` / ``ProceduralVideoBackend``：按种子画确定性图/视频，
    用来验"多投—选优—图生视频—回看"整条流水线与文件链路，**不代表模型画质**；
  * ``ZImageTurboBackend`` / ``WanA14BBackend``：真权重入口（diffusers），权重不在就
    明确报"权重未到位"，绝不假装出了图。

任何后端返回的产物都过一遍 ``watermark_policy.enforce``——这一层是硬约束，
不是可选项。
"""
from __future__ import annotations

import hashlib
import math
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from simplcore.safety.watermark_policy import enforce

__all__ = ["TextBackend", "ImageBackend", "VideoBackend",
           "StaticTextBackend", "ProceduralImageBackend", "ProceduralVideoBackend",
           "ZImageTurboBackend", "WanA14BBackend", "ImageOut", "VideoOut"]


@dataclass
class ImageOut:
    path: str
    seed: int
    prompt: str
    meta: Dict[str, object] = field(default_factory=dict)


@dataclass
class VideoOut:
    path: str
    seed: int
    prompt: str
    fps: int = 24
    frames: int = 0
    meta: Dict[str, object] = field(default_factory=dict)


class TextBackend:
    """把用户的一句话 brief 变成"可投给生图模型"的提示词."""

    name = "text"

    def refine(self, brief: str, style: str = "") -> Dict[str, str]:
        raise NotImplementedError


class ImageBackend:
    """文生图；同一 prompt + 不同 seed = 不同候选."""

    name = "image"

    def generate(self, prompt: str, seed: int, size: int = 1024,
                 steps: int = 8) -> ImageOut:
        raise NotImplementedError

    def revision(self, prompt: str, tried: Sequence[float]) -> str:
        """上一轮都没过线时，怎么改提示词再投。默认原样. """
        return prompt


class VideoBackend:
    """图生视频：拿选中的那张图做首帧."""

    name = "video"

    def animate(self, image_path: str, prompt: str, seed: int,
                seconds: float = 3.0, fps: int = 24) -> VideoOut:
        raise NotImplementedError


# --------------------------------------------------------------------- 文本
_POSES = {
    "全身": "full body, standing, feet visible",
    "半身": "waist-up portrait",
    "特写": "close-up portrait, shoulders",
    "坐": "seated, three-quarter view",
}


class StaticTextBackend(TextBackend):
    """规则补全：把"人物/服饰/场景/光/镜头/画幅"缺的项按默认值补齐并落到结构化串.

    不编具体事实（不写"她是某演员"这种），只补摄影语言。用户写死的词一个不改，
    顺序也保持（提示词里主体越靠前权重越高）。
    """

    name = "static-rules"

    def refine(self, brief: str, style: str = "") -> Dict[str, str]:
        b = (brief or "").strip()
        if not b:
            raise ValueError("brief 不能为空")
        shots = [k for k in _POSES if k in b]
        shot = _POSES[shots[0]] if shots else "medium shot, three-quarter view"
        parts = [b]
        if "光" not in b:
            parts.append("soft key light from camera-left, gentle rim light")
        if "镜" not in b and "mm" not in b:
            parts.append("85mm lens, f/2.0, shallow depth of field")
        parts.append(shot)
        if style:
            parts.append(style)
        parts.append("photorealistic, natural skin texture, no text, no watermark")
        negative = ("低清, 模糊, 多手指, 畸形手, 多余肢体, 脸崩, 塑料皮肤, "
                    "水印, 签名, logo, 文字, 边框")
        return {"prompt": ", ".join(parts), "negative": negative,
                "subject": b, "shot": shot, "backend": self.name}


# --------------------------------------------------------------------- 生图
def _seed_int(*parts: object) -> int:
    h = hashlib.blake2b("|".join(map(str, parts)).encode("utf-8"), digest_size=8)
    return int(h.hexdigest(), 16) % (2 ** 31 - 1)


class ProceduralImageBackend(ImageBackend):
    """确定性"假图"：渐变背景 + 主体椭圆 + 光斑 + 轻噪声.

    只为验证：文件真的生成、宽高/通道正确、不同 seed 有差异、能被视觉塔读、
    能当视频首帧。**它不是 Z-Image，画质没有意义**，命名与文档里都写清。
    """

    name = "procedural"

    def __init__(self, out_dir: str = ".") -> None:
        self.out_dir = out_dir

    def generate(self, prompt: str, seed: int, size: int = 1024,
                 steps: int = 8) -> ImageOut:
        from PIL import Image, ImageDraw, ImageFilter
        import random

        rnd = random.Random(seed)
        h = int(prompt.__hash__() & 0xFFFF) if False else _seed_int(prompt)
        img = Image.new("RGB", (size, size), (18, 20, 28))
        d = ImageDraw.Draw(img)
        # 背景竖向渐变
        for y in range(size):
            t = y / max(1, size - 1)
            c = (int(20 + 40 * t), int(22 + 30 * t), int(34 + 60 * t))
            d.line([(0, y), (size, y)], fill=c)
        # 主体：位置/大小随种子变，模拟"构图不同的多投"
        cx = int(size * (0.42 + 0.16 * rnd.random()))
        cy = int(size * (0.48 + 0.10 * rnd.random()))
        rw = int(size * (0.16 + 0.06 * rnd.random()))
        rh = int(size * (0.28 + 0.08 * rnd.random()))
        skin = (rnd.randint(190, 225), rnd.randint(150, 180), rnd.randint(130, 160))
        d.ellipse([cx - rw, cy - rh, cx + rw, cy + rh], fill=skin)
        d.ellipse([cx - rw // 2, cy - rh - rw // 2,
                   cx + rw // 2, cy - rh + rw // 2], fill=skin)
        # 光斑
        glow = Image.new("RGB", (size, size), (0, 0, 0))
        gd = ImageDraw.Draw(glow)
        gx = int(size * rnd.uniform(0.1, 0.4))
        gd.ellipse([gx, int(size * 0.1), gx + size // 3, int(size * 0.55)],
                   fill=(90, 80, 60))
        glow = glow.filter(ImageFilter.GaussianBlur(size // 12))
        img = Image.blend(img, Image.blend(img, glow, 0.55), 0.5)
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, "cand_%03d.png" % (abs(seed) % 1000))
        meta = enforce({"path": path, "seed": seed, "steps": steps, "size": size,
                        "backend": self.name, "synthetic": True})
        img.save(path)
        return ImageOut(path=path, seed=seed, prompt=prompt, meta=meta)

    def revision(self, prompt: str, tried: Sequence[float]) -> str:
        # 分数一直低：把"构图/光"往更稳的方向拽，而不是重复投同样的词
        if not tried or max(tried) >= 0.5:
            return prompt
        return prompt + ", centered composition, clean background, even lighting"


class ZImageTurboBackend(ImageBackend):
    """真入口：Tongyi-MAI/Z-Image-Turbo（6B S³-DiT，8 NFE，Apache-2.0）.

    权重/依赖不在时明确抛错；不降级成假图（假图会污染"这轮跑通了"的判断）。
    """

    name = "z-image-turbo"
    HF_REPO = "Tongyi-MAI/Z-Image-Turbo"
    PARAMS_B = 6.0
    DEFAULT_STEPS = 8

    def __init__(self, model_dir: Optional[str] = None, device: str = "cuda",
                 dtype: str = "bf16") -> None:
        self.model_dir = model_dir or os.environ.get("ZIMAGE_DIR", "")
        self.device, self.dtype = device, dtype
        self._pipe = None

    def _load(self):
        if self._pipe is not None:
            return self._pipe
        if not self.model_dir or not os.path.isdir(self.model_dir):
            raise RuntimeError(
                "Z-Image-Turbo 权重未到位：设 ZIMAGE_DIR 或先下 %s" % self.HF_REPO)
        try:
            import torch
            from diffusers import DiffusionPipeline
        except Exception as exc:                       # pragma: no cover
            raise RuntimeError("缺 diffusers/torch：%s" % exc)
        pipe = DiffusionPipeline.from_pretrained(
            self.model_dir, torch_dtype=getattr(torch, self.dtype))
        pipe = pipe.to(self.device)
        self._pipe = pipe
        return pipe

    def generate(self, prompt: str, seed: int, size: int = 1024,
                 steps: int = DEFAULT_STEPS) -> ImageOut:   # pragma: no cover
        import torch
        pipe = self._load()
        g = torch.Generator(device=self.device).manual_seed(int(seed))
        out = pipe(prompt=prompt, num_inference_steps=steps, guidance_scale=1.0,
                   height=size, width=size, generator=g).images[0]
        path = os.path.join(os.environ.get("FLOW_OUT", "."), "cand_%03d.png" % (seed % 1000))
        out.save(path)
        return ImageOut(path=path, seed=seed, prompt=prompt,
                        meta=enforce({"path": path, "seed": seed, "steps": steps,
                                      "backend": self.name, "model": self.HF_REPO}))


# --------------------------------------------------------------------- 视频
class ProceduralVideoBackend(VideoBackend):
    """确定性"假视频"：把首帧做缓慢推镜 + 高光扫过，用 ffmpeg 编成真 mp4.

    验的是"首帧真的被用上、帧数/fps/编码可被视觉塔与播放器读"。
    """

    name = "procedural"

    def __init__(self, out_dir: str = ".") -> None:
        self.out_dir = out_dir

    def animate(self, image_path: str, prompt: str, seed: int,
                seconds: float = 3.0, fps: int = 24) -> VideoOut:
        from PIL import Image
        os.makedirs(self.out_dir, exist_ok=True)
        base = Image.open(image_path).convert("RGB")
        W, H = base.size
        W -= W % 2
        H -= H % 2
        n = max(2, int(round(seconds * fps)))
        tmp = os.path.join(self.out_dir, "_frames")
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp, exist_ok=True)
        for i in range(n):
            t = i / max(1, n - 1)
            z = 1.0 + 0.12 * t                       # 3 秒推 12%
            cw, ch = int(W / z), int(H / z)
            cx = int((W - cw) * (0.5 + 0.06 * math.sin(t * math.pi * 2)))
            cy = int((H - ch) * (0.5 - 0.04 * t))
            crop = base.crop((cx, cy, cx + cw, cy + ch)).resize((W, H))
            crop.save(os.path.join(tmp, "f_%04d.png" % i))
        path = os.path.join(self.out_dir, "clip.mp4")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
               "-i", os.path.join(tmp, "f_%04d.png"), "-c:v", "libx264",
               "-pix_fmt", "yuv420p", "-crf", "20", path]
        subprocess.run(cmd, check=True)
        shutil.rmtree(tmp, ignore_errors=True)
        meta = enforce({"path": path, "seed": seed, "fps": fps, "frames": n,
                        "backend": self.name, "synthetic": True,
                        "first_frame": image_path})
        return VideoOut(path=path, seed=seed, prompt=prompt, fps=fps,
                        frames=n, meta=meta)


class WanA14BBackend(VideoBackend):
    """真入口：Wan 2.2 A14B 图生视频（Apache-2.0，bf16 ≈28 GB）."""

    name = "wan22-a14b"
    HF_REPO = "Wan-AI/Wan2.2-I2V-A14B"
    PARAMS_B = 14.0

    def __init__(self, model_dir: Optional[str] = None, device: str = "cuda") -> None:
        self.model_dir = model_dir or os.environ.get("WAN22_DIR", "")
        self.device = device

    def animate(self, image_path: str, prompt: str, seed: int,
                seconds: float = 3.0, fps: int = 24) -> VideoOut:   # pragma: no cover
        if not self.model_dir or not os.path.isdir(self.model_dir):
            raise RuntimeError(
                "Wan 2.2 A14B 权重未到位：设 WAN22_DIR 或先下 %s" % self.HF_REPO)
        raise RuntimeError(
            "Wan 2.2 A14B 的 diffusers 管线尚未接线（权重路径已就绪 %s）；"
            "接线前不产出视频，避免把假片当成模型输出" % self.model_dir)
