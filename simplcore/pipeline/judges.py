# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""选图与看片的判官.

两个判官，分工不同：

* ``HeuristicJudge``：不看语义，只看"这张图能不能用"——清晰度、对比度、主体占比、
  是否整块过曝/死黑。它的好处是零权重、可解释、每张图 10 ms；
* ``LoopVisionJudge``：走 Loop 自己的 SGC 视觉塔，把图和"提示词向量"放同一空间比，
  视频还要看**帧间一致性**（推镜/人物不崩）与**有没有真的动**。

诚实说明：视觉塔现在是随机初始化的小塔（权重还没训），所以 ``align`` 分数**只证明
通路和排序机制在工作，不代表语义判断力**。真分等 Loop 训练完、把权重塞进
``LoopVideoVLM`` 之后自然就有了——接口不用改。
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch

from .text_embed import HashTextEmbedder

__all__ = ["ImageScore", "VideoReview", "HeuristicJudge", "LoopVisionJudge"]


@dataclass
class ImageScore:
    total: float
    align: float = 0.0
    sharp: float = 0.0
    contrast: float = 0.0
    subject: float = 0.0
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        return {"total": round(self.total, 4), "align": round(self.align, 4),
                "sharp": round(self.sharp, 4), "contrast": round(self.contrast, 4),
                "subject": round(self.subject, 4), "notes": list(self.notes)}


@dataclass
class VideoReview:
    total: float
    motion: float
    stability: float
    align: float
    verdict: str                     # accept / retry
    per_frame: List[float] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        return {"total": round(self.total, 4), "motion": round(self.motion, 4),
                "stability": round(self.stability, 4), "align": round(self.align, 4),
                "verdict": self.verdict,
                "per_frame": [round(x, 4) for x in self.per_frame],
                "notes": list(self.notes)}


# ------------------------------------------------------------------ 工具
def _arr(path: str):
    import numpy as np
    from PIL import Image
    im = Image.open(path).convert("RGB")
    return np.asarray(im, dtype="float32") / 255.0


def _gray(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def _laplacian_var(g) -> float:
    import numpy as np
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype="float32")
    pad = np.pad(g, 1, mode="edge")
    out = np.zeros_like(g)
    for i in range(3):
        for j in range(3):
            out += k[i, j] * pad[i:i + g.shape[0], j:j + g.shape[1]]
    return float(out.var())


def _subject_ratio(a) -> float:
    """主体占比的粗估：中心 60% 区域内、与四角背景中位数色差 > 0.12 的像素比例."""
    import numpy as np
    h, w, _ = a.shape
    cy0, cy1 = int(h * 0.2), int(h * 0.8)
    cx0, cx1 = int(w * 0.2), int(w * 0.8)
    center = a[cy0:cy1, cx0:cx1]
    corners = np.concatenate([a[:h // 8, :w // 8].reshape(-1, 3),
                              a[:h // 8, -w // 8:].reshape(-1, 3),
                              a[-h // 8:, :w // 8].reshape(-1, 3),
                              a[-h // 8:, -w // 8:].reshape(-1, 3)])
    bg = np.median(corners, axis=0)
    diff = np.abs(center - bg).mean(axis=2)
    return float((diff > 0.12).mean())


def _squash(x: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.0
    return float(min(1.0, max(0.0, (x - lo) / (hi - lo))))


class HeuristicJudge:
    """不看语义的"可用性"检查；快、稳、可解释."""

    w_sharp, w_contrast, w_subject = 0.45, 0.30, 0.25

    def score_image(self, path: str, prompt: str = "") -> ImageScore:
        a = _arr(path)
        g = _gray(a)
        lap = _laplacian_var(g)
        sharp = _squash(lap, 1e-4, 2.5e-3)
        contrast = _squash(float(g.std()), 0.03, 0.22)
        subject = _squash(_subject_ratio(a), 0.05, 0.45)
        total = self.w_sharp * sharp + self.w_contrast * contrast + self.w_subject * subject
        notes = []
        if float(g.mean()) > 0.92:
            notes.append("整体过曝")
            total *= 0.6
        if float(g.mean()) < 0.04:
            notes.append("整体死黑")
            total *= 0.6
        return ImageScore(total=total, sharp=sharp, contrast=contrast,
                          subject=subject, notes=notes)


class LoopVisionJudge:
    """走 Loop 的 SGC 视觉塔：图像 729 token、视频 169 token/帧，帧间用时间融合."""

    def __init__(self, cfg: Optional[object] = None, device: str = "cpu",
                 llm_dim: int = 128, text_dim: Optional[int] = None,
                 calibrated: bool = False) -> None:
        # calibrated: 视觉塔是否已经训过。没训时 align 是噪声，**不能**拿它当判据，
        # 否则好图会被判成"不对齐"（实测：合成片 align 0.24，把 verdict 拖成 retry）。
        # 训练完把 True 传进来即可，权重与代码都不用改。
        self.calibrated = bool(calibrated)
        from simplcore.mm.video_vlm import LoopVideoVLM, VideoVLMConfig
        if cfg is None:
            # 本地验证用的小塔：9×9 patch 网格，够验通路，不吃内存
            cfg = VideoVLMConfig(vision_dim=64, vision_depth=1, vision_ffn=128,
                                 image_size=126, llm_dim=llm_dim, frames=8, pool=1)
        self.cfg = cfg
        self.device = device
        self.model = LoopVideoVLM(cfg).to(device).eval()
        self.text = HashTextEmbedder(dim=cfg.llm_dim if text_dim is None else text_dim)

    # ---------------------------------------------------------------- 内部
    def _to_tensor(self, path: str) -> torch.Tensor:
        """PIL+numpy 自己做，不依赖 torchvision（本机没有，云端也未必装）."""
        import numpy as np
        from PIL import Image
        size = self.cfg.image_size
        im = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
        a = np.asarray(im, dtype="float32") / 255.0
        a = (a - 0.5) / 0.5
        return torch.from_numpy(a).permute(2, 0, 1).to(self.device)

    @torch.no_grad()
    def embed_image(self, path: str) -> torch.Tensor:
        x = self._to_tensor(path).unsqueeze(0)
        emb = self.model.forward_image(x)["embeds"]          # (1, P, llm_dim)
        return emb.mean(1).squeeze(0)

    @torch.no_grad()
    def embed_frames(self, paths: Sequence[str]) -> torch.Tensor:
        xs = torch.stack([self._to_tensor(p) for p in paths])
        emb = self.model.forward_video(xs.unsqueeze(0))["embeds"]   # (1, T·P, llm)
        P = emb.shape[1] // len(paths)
        return emb.reshape(len(paths), P, -1).mean(1)              # (T, llm)

    def _align(self, vec: torch.Tensor, prompt: str) -> float:
        t = self.text.embed(prompt).to(vec.device)
        cos = float(torch.dot(vec, t) / (vec.norm() * t.norm() + 1e-8))
        return _squash(cos, -0.15, 0.45)          # 随机塔下余弦集中在 0 附近

    # ---------------------------------------------------------------- 图像
    def score_image(self, path: str, prompt: str = "") -> ImageScore:
        v = self.embed_image(path)
        align = self._align(v, prompt) if prompt else 0.0
        h = HeuristicJudge().score_image(path, prompt)
        total = (0.5 * align + 0.5 * h.total) if self.calibrated else (
            0.2 * align + 0.8 * h.total)
        return ImageScore(total=total, align=align, sharp=h.sharp,
                          contrast=h.contrast, subject=h.subject,
                          notes=h.notes + ["视觉塔未训：align 仅验通路"])

    # ---------------------------------------------------------------- 视频
    def sample_frames(self, video: str, n: int = 8) -> List[str]:
        # 不用 tempfile：本环境 TMPDIR 被设成一个带盘符的怪路径（E:\...），
        # mkdtemp 会造出根本不存在的目录。固定落在 cwd 下的临时夹，跑完就删。
        root = os.environ.get("LOOP_TMP") or os.path.join(os.getcwd(), ".loop_frames")
        os.makedirs(root, exist_ok=True)
        tmp = tempfile.mkdtemp(prefix="loopframes_", dir=root)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video,
                        "-vf", "fps=8,scale=256:-2", os.path.join(tmp, "f_%03d.png")],
                       check=True)
        files = sorted(os.listdir(tmp))
        if not files:
            raise RuntimeError("抽帧失败：%s" % video)
        step = max(1, len(files) // n)
        picked = [os.path.join(tmp, f) for f in files[::step][:n]]
        self._last_tmp = tmp
        return picked

    def cleanup(self) -> None:
        tmp = getattr(self, "_last_tmp", None)
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)

    def review_video(self, video: str, prompt: str, threshold: float = 0.45) -> VideoReview:
        import numpy as np
        frames = self.sample_frames(video, n=min(8, self.cfg.frames))
        try:
            emb = self.embed_frames(frames)
            per = [self._align(emb[i], prompt) for i in range(emb.shape[0])]
            # 稳定性：相邻帧 embedding 的余弦（越接近 1 越不闪）
            sims = [float(torch.dot(emb[i], emb[i + 1]) /
                          (emb[i].norm() * emb[i + 1].norm() + 1e-8))
                    for i in range(emb.shape[0] - 1)]
            stability = _squash(sum(sims) / max(1, len(sims)), 0.55, 0.995)
            # 运动量：帧间像素差（真的动了才有视频的意义）——必须在删临时帧之前算
            arrs = [_gray(_arr(p)) for p in frames]
            diffs = [float(np.abs(arrs[i + 1] - arrs[i]).mean())
                     for i in range(len(arrs) - 1)]
        finally:
            self.cleanup()
        motion = _squash(sum(diffs) / max(1, len(diffs)), 0.002, 0.03)
        align = sum(per) / max(1, len(per))
        total = ((0.45 * align + 0.30 * stability + 0.25 * motion) if self.calibrated
                 else (0.55 * stability + 0.45 * motion))
        notes = []
        if motion < 0.15:
            notes.append("几乎没动（更像静帧）")
        if stability < 0.4:
            notes.append("帧间跳变明显（可能闪烁/崩形）")
        if align < 0.3:
            notes.append("与提示词不对齐")
        notes.append("视觉塔未训：分数为结构验证" if not self.calibrated
                     else "视觉塔已训：align 参与判分")
        return VideoReview(total=total, motion=motion, stability=stability,
                           align=align, per_frame=per,
                           verdict="accept" if total >= threshold else "retry",
                           notes=notes)
