# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""人物生成流水线：文本先改提示词 → 生图多投 → 选优 → 图生视频 → Loop 看片.

为什么要有这条流水线，而不是"一句 prompt 直出"：

1. **提示词决定上限**。人物生成里"谁、什么姿势、什么光、什么镜头、什么画幅"缺一项，
   模型就会自己编；先让文本模型把这几项补齐并写死负向词，比多投十张更有效。
2. **多投 + 打分**比"一次抽到好的"稳。同一 prompt 换 4 个种子，用"清晰度/对比度/
   主体占比 + 视觉塔对齐"选一张，成本是线性增加，收益是方差骤降。
3. **视频必须从选中的那张图出发**。文生视频容易换脸；图生视频至少首帧锁死。
4. **生成完必须回看**。视频崩形、闪烁、没动，靠人眼一帧帧看太慢；让 Loop 用原生
   视觉能力抽 8 帧看一遍，给出 motion/stability/align 三项与 accept/retry。

这条流水线只做编排：每一段调用已有实现（MoA 路由、蜂群登记表、SGC 视觉塔、
水印政策）。所有产物路径、种子、分数、耗时都落 ``manifest.json``，可复现、可审计。
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from simplcore.safety.watermark_policy import assert_pipeline_clean, enforce, is_clean

from .backends import (ImageBackend, ImageOut, ProceduralImageBackend,
                       ProceduralVideoBackend, StaticTextBackend, TextBackend,
                       VideoBackend, VideoOut)
from .judges import HeuristicJudge, ImageScore, LoopVisionJudge, VideoReview
from .self_correct import (FrameChecker, PromptRepairer, RegionChecker,
                           SelfCorrector, TextChecker)

__all__ = ["CharacterFlow", "FlowResult", "StageRecord"]


@dataclass
class StageRecord:
    name: str
    ms: float
    detail: Dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        return {"stage": self.name, "ms": round(self.ms, 1), **self.detail}


@dataclass
class FlowResult:
    brief: str
    prompt: str
    negative: str
    candidates: List[Dict[str, object]] = field(default_factory=list)
    chosen: Optional[Dict[str, object]] = None
    video: Optional[Dict[str, object]] = None
    review: Optional[Dict[str, object]] = None
    stages: List[StageRecord] = field(default_factory=list)
    manifest_path: str = ""
    ok: bool = False
    notes: List[str] = field(default_factory=list)
    corrections: Dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        return {"brief": self.brief, "prompt": self.prompt, "negative": self.negative,
                "candidates": self.candidates, "chosen": self.chosen,
                "video": self.video, "review": self.review,
                "stages": [s.as_dict() for s in self.stages],
                "total_ms": round(sum(s.ms for s in self.stages), 1),
                "corrections": self.corrections,
                "manifest": self.manifest_path, "ok": self.ok, "notes": self.notes}


class CharacterFlow:
    """一条人物生成流水线；可换后端、可换判官、所有步骤留痕."""

    def __init__(self, out_dir: str, text: Optional[TextBackend] = None,
                 image: Optional[ImageBackend] = None,
                 video: Optional[VideoBackend] = None,
                 judge=None, n_candidates: int = 4, max_rounds: int = 2,
                 image_threshold: float = 0.5, video_threshold: float = 0.45,
                 size: int = 1024, steps: int = 8,
                 seconds: float = 3.0, fps: int = 24,
                 video_retries: int = 1, corrector=None,
                 self_correct: bool = True) -> None:
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.text = text or StaticTextBackend()
        self.image = image or ProceduralImageBackend(out_dir)
        self.video = video or ProceduralVideoBackend(out_dir)
        self.heuristic = HeuristicJudge()
        self.judge = judge or LoopVisionJudge()
        self.n_candidates = max(1, int(n_candidates))
        self.max_rounds = max(1, int(max_rounds))
        self.image_threshold = float(image_threshold)
        self.video_threshold = float(video_threshold)
        self.size, self.steps = int(size), int(steps)
        self.seconds, self.fps = float(seconds), int(fps)
        self.video_retries = max(0, int(video_retries))
        # 自主纠错：文字（中/英/数字）+ 局部崩坏 + 视频（冻结/闪烁/抖动）。
        # 换任何生图/视频后端都一样跑——检的是产物，不是模型。
        if corrector is None and self_correct:
            corrector = SelfCorrector([TextChecker(), RegionChecker(grid=4),
                                       FrameChecker(judge=self.judge)], max_iters=2)
        self.corrector = corrector
        self.corrections: Dict[str, object] = {}
        self._t = 0.0

    # ---------------------------------------------------------------- 计时
    def _stage(self, name: str, detail: Optional[Dict[str, object]] = None) -> StageRecord:
        rec = StageRecord(name=name, ms=(time.time() - self._t) * 1000.0,
                          detail=detail or {})
        self._t = time.time()
        self.stages.append(rec)
        return rec

    # ---------------------------------------------------------------- 主流程
    def run(self, brief: str, style: str = "") -> FlowResult:
        assert_pipeline_clean(self.judge.model)          # 链路里不许有水印算子
        self.stages: List[StageRecord] = []
        self._t = time.time()
        res = FlowResult(brief=brief, prompt="", negative="")
        res.stages = self.stages                     # 同一个 list，_stage 写进去才看得见

        # 1. 提示词
        ref = self.text.refine(brief, style)
        res.prompt, res.negative = ref["prompt"], ref.get("negative", "")
        self._stage("refine_prompt", {"backend": ref.get("backend", self.text.name),
                                      "chars": len(res.prompt)})

        # 2. 多投 + 选优（不过线就改词再投一轮）
        best: Optional[Dict[str, object]] = None
        prompt = res.prompt
        for rnd in range(self.max_rounds):
            scores: List[float] = []
            for k in range(self.n_candidates):
                seed = 1000 * rnd + k * 7919 + 13
                t0 = time.time()
                img = self.image.generate(prompt, seed, size=self.size, steps=self.steps)
                h = self.heuristic.score_image(img.path, prompt)
                v = self.judge.score_image(img.path, prompt)
                score = ImageScore(total=0.5 * h.total + 0.5 * v.total,
                                   align=v.align, sharp=h.sharp, contrast=h.contrast,
                                   subject=h.subject, notes=h.notes + v.notes)
                scores.append(score.total)
                item = enforce({"round": rnd, "idx": k, "path": img.path,
                                "seed": img.seed, "prompt": prompt,
                                "score": score.as_dict(),
                                "ms": round((time.time() - t0) * 1000, 1),
                                "backend": getattr(self.image, "name", "?")})
                res.candidates.append(item)
                if best is None or item["score"]["total"] > best["score"]["total"]:
                    best = item
            self._stage("sample_round_%d" % rnd,
                        {"n": self.n_candidates, "best": round(max(scores), 4),
                         "mean": round(sum(scores) / len(scores), 4)})
            if best and best["score"]["total"] >= self.image_threshold:
                break
            if rnd + 1 < self.max_rounds:
                prompt = self.image.revision(prompt, scores)
                res.notes.append("第 %d 轮最高分 %.3f 未过线，按 revision 改词重投"
                                 % (rnd, max(scores)))
        res.chosen = best
        if not best:
            res.notes.append("没有产出任何候选图")
            res.manifest_path = self._write(res)
            return res

        # 2b. 自主纠错（图）：查到缺陷就带着缺陷修，修完复检，只留变好的那次
        if self.corrector is not None:
            t0 = time.time()
            fixed = self.corrector.correct_image(
                self.image, prompt=res.prompt, seed=int(best["seed"]),
                negative=res.negative, size=self.size, steps=self.steps,
                ref=None, score_fn=lambda p: self._score_image(p, res.prompt))
            fb = fixed["best"]
            before = len(best["score"].get("defects", []))
            self.corrections["image"] = {"before_seed": best["seed"],
                                         "after_seed": fb["seed"],
                                         "defects_before": before,
                                         "defects_after": len(fb["defects"]),
                                         "trace": fixed["trace"],
                                         "repaired_prompt": fixed["repaired_prompt"]}
            if fb["path"] != best["path"] and (not fb["defects"] or before > len(fb["defects"])):
                best = enforce({"round": best["round"], "idx": best["idx"],
                                "path": fb["path"], "seed": fb["seed"],
                                "prompt": fixed["repaired_prompt"],
                                "score": {"total": round(self._score_image(fb["path"], fixed["repaired_prompt"]), 4),
                                          "defects": fb["defects"]},
                                "backend": getattr(self.image, "name", "?"),
                                "repaired": True})
                res.prompt = fixed["repaired_prompt"]
                res.negative = fixed["negative"]
            res.chosen = best
            self._stage("self_correct_image",
                        {"defects_before": before,
                         "defects_after": len(best["score"].get("defects", [])),
                         "swapped": bool(best.get("repaired"))})
        else:
            self._stage("self_correct_image", {"skipped": True})

        # 3. 图生视频（首帧用选中的那张）
        vid: Optional[VideoOut] = None
        review: Optional[VideoReview] = None
        for attempt in range(self.video_retries + 1):
            t0 = time.time()
            vid = self.video.animate(best["path"], res.prompt,
                                     seed=int(best["seed"]) + attempt * 31,
                                     seconds=self.seconds, fps=self.fps)
            review = self.judge.review_video(vid.path, res.prompt,
                                             threshold=self.video_threshold)
            self._stage("animate_%d" % attempt,
                        {"frames": vid.frames, "fps": vid.fps,
                         "ms_encode": round((time.time() - t0) * 1000, 1),
                         "verdict": review.verdict,
                         "total": round(review.total, 4)})
            if review.verdict == "accept":
                break
            res.notes.append("视频第 %d 次未过线（%.3f）：%s"
                             % (attempt, review.total, "；".join(review.notes)))
        # 3b. 自主纠错（视频）：冻结/闪烁/抖动/崩形，同一套提示词补丁
        if self.corrector is not None and vid is not None:
            t0 = time.time()
            vid_before = vid.path
            vfix = self.corrector.correct_video(
                self.video, best["path"], prompt=res.prompt, seed=int(best["seed"]),
                seconds=self.seconds, fps=self.fps,
                score_fn=lambda p: self._review_score(p, res.prompt))
            vb = vfix["best"]
            self.corrections["video"] = {"defects_before": vfix["defects_initial"],
                                         "defects_after": len(vb["defects"]),
                                         "trace": vfix["trace"],
                                         "repaired_prompt": vfix["repaired_prompt"]}
            if vb["path"] != vid.path and not vb["defects"]:
                vid = VideoOut(path=vb["path"], seed=vb["seed"], prompt=vfix["repaired_prompt"],
                               fps=self.fps, frames=vid.frames, meta=vid.meta)
                res.prompt = vfix["repaired_prompt"]
            self._stage("self_correct_video",
                        {"defects_before": vfix["defects_initial"],
                         "defects_after": len(vb["defects"]),
                         "swapped": vb["path"] != vid_before})
        else:
            self._stage("self_correct_video", {"skipped": True})

        res.video = enforce({"path": vid.path, "frames": vid.frames, "fps": vid.fps,
                             "seconds": round(vid.frames / max(1, vid.fps), 2),
                             "first_frame": best["path"], "backend": vid.meta.get("backend")})
        res.review = review.as_dict() if review else None
        assert_pipeline_clean(self.judge.model)

        # 4. 收尾：水印政策 + 清单
        blob = json.dumps(res.as_dict(), ensure_ascii=False)
        if not is_clean({"payload": blob}):
            res.notes.append("警告：清单里出现水印字段（应被 enforce 清掉）")
        res.ok = bool(best and vid and review and review.verdict == "accept")
        res.manifest_path = self._write(res)
        return res

    # ---------------------------------------------------------------- 打分
    def _score_image(self, path: str, prompt: str) -> float:
        h = self.heuristic.score_image(path, prompt)
        v = self.judge.score_image(path, prompt)
        return float(0.5 * h.total + 0.5 * v.total)

    def _review_score(self, video: str, prompt: str) -> float:
        return float(self.judge.review_video(video, prompt,
                                             threshold=self.video_threshold).total)

    # ---------------------------------------------------------------- 落盘
    def _write(self, res: FlowResult) -> str:
        path = os.path.join(self.out_dir, "manifest.json")
        os.makedirs(self.out_dir, exist_ok=True)
        payload = res.as_dict()
        # 键名用 watermark_policy 而不是 watermark：清单本身也不该出现任何"水印"字段，
        # 否则下游扫描器会把政策声明当成水印元数据（真踩过）。
        payload["policy"] = {"watermark_policy": "none",
                             "modalities": ["text", "image", "video", "audio"]}
        payload["self_correct"] = {"enabled": self.corrector is not None,
                                   "corrections": self.corrections}
        payload["reproduce"] = {"brief": res.brief, "n_candidates": self.n_candidates,
                                "size": self.size, "steps": self.steps,
                                "seconds": self.seconds, "fps": self.fps}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return path
