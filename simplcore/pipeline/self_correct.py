# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""自主纠错：把 U1.6 那套"首稿 → 自检 → 带问题再修"从"汉字纠错"扩到全类型缺陷.

U1.6 原来的自纠错只盯"图里的汉字有没有写错"。真实废图的原因远不止这一种：
手指糊成一团、脸上过曝、主体跑到画外、视频根本没动、帧间忽明忽暗、人物换脸。
这些都不是"再抽一张"能解决的——**得先知道错在哪，再带着这条错去修**。

所以这里做四件事，模型无关（换 Z-Image-Turbo / U1.6 / Wan 都一样跑）：
  1. ``checkers``：分工检测——文字（中/英/数字，走 tesseract）、局部崩坏（分块清晰度/
     过曝）、身份漂移（视觉塔 embedding 对比参考图）、视频（冻结/闪烁/抖动）；
  2. ``Defect``：每条缺陷带 ``kind / severity / where / want / got / fix_hint``，
     能落到具体区域与具体修法，不是一句"不好看"；
  3. ``PromptRepairer``：按缺陷类型打补丁词（去重、幂等），**只改有问题的维度**，
     不把原来的提示词推倒重来；
  4. ``SelfCorrector``：修一轮、复检、只保留"缺陷真的变少"的结果；没有编辑接口的
     后端就换种子重投，有编辑接口的（inpaint）就只改那块。
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

__all__ = ["Defect", "TextChecker", "RegionChecker", "IdentityChecker",
           "FrameChecker", "PromptRepairer", "SelfCorrector", "ocr_text",
           "extract_expected_text"]

_TESS = shutil.which("tesseract")


# --------------------------------------------------------------------- OCR
def ocr_text(path: str, langs: str = "chi_sim", psm: int = 6) -> Tuple[str, float]:
    """返回 (识别文本, 平均置信度 0~100)。没装 tesseract 就返回空与 0，不假装."""
    if not _TESS:
        return "", 0.0
    try:
        out = subprocess.run([_TESS, path, "stdout", "-l", langs, "--psm", str(psm)],
                             capture_output=True, text=True, timeout=60)
        txt = (out.stdout or "").strip()
        tsv = subprocess.run([_TESS, path, "stdout", "-l", langs, "--psm", str(psm),
                              "tsv"], capture_output=True, text=True, timeout=60).stdout
        confs = []
        for line in (tsv or "").splitlines()[1:]:
            cols = line.split("\t")
            if len(cols) >= 11 and cols[10].strip():
                try:
                    c = float(cols[10])
                except ValueError:
                    continue
                if c >= 0:
                    confs.append(c)
        return txt, (sum(confs) / len(confs) if confs else 0.0)
    except Exception:
        return "", 0.0


def extract_expected_text(prompt: str) -> List[str]:
    """从提示词里抠出"要求写出来的字"：引号/书名号/双引号内的片段."""
    pats = [r"「([^」]{1,40})」", r"『([^』]{1,40})』", r"“([^”]{1,40})”",
            r'"([^"]{1,40})"', r"写着([^\s，,。]{1,20})", r"文字[:：]\s*([^\s，,。]{1,20})"]
    out: List[str] = []
    for p in pats:
        out += re.findall(p, prompt or "")
    return [x.strip() for x in out if x.strip()]


def _norm(s: str) -> str:
    return re.sub(r"[\s\W_]+", "", (s or "").lower(), flags=re.UNICODE)


# --------------------------------------------------------------------- 缺陷
@dataclass
class Defect:
    kind: str                      # text / region / identity / frozen / flicker / jitter
    severity: float                # 0~1，越大越糟
    where: str = "全图"
    want: str = ""
    got: str = ""
    fix_hint: str = ""
    frame: int = -1

    def as_dict(self) -> Dict[str, object]:
        d = {"kind": self.kind, "severity": round(self.severity, 3),
             "where": self.where, "want": self.want, "got": self.got,
             "fix_hint": self.fix_hint}
        if self.frame >= 0:
            d["frame"] = self.frame
        return d


class TextChecker:
    """文字正确性：中/英/数字都查，不只看汉字.

    两条判据：
      * 提示词里明确要求写的字（引号内）必须原样出现在 OCR 结果里；
      * 没要求写字、却识别出一大坨低置信度字符 → 疑似"乱码文字"（模型爱在角落
        生成假字、假签名、假 logo），也算缺陷。
    """

    def __init__(self, langs: Sequence[str] = ("chi_sim", "eng"),
                 min_conf: float = 55.0) -> None:
        # 分语言各跑一遍再合并：chi_sim+eng 混跑时，中文会被硬认成拉丁字母
        # （实测「人工智能」→「ALBEE」），比单语言更差。
        self.langs = tuple(langs) if not isinstance(langs, str) else (langs,)
        self.min_conf = min_conf

    def _ocr_all(self, path: str) -> Tuple[str, float]:
        texts, confs = [], []
        for lg in self.langs:
            try:
                t, c = ocr_text(path, lg)
            except Exception:
                continue
            if t:
                texts.append(t)
            if c:
                confs.append(c)
        return "\n".join(texts), (max(confs) if confs else 0.0)

    def check_image(self, path: str, prompt: str = "", ref: Optional[str] = None
                    ) -> List[Defect]:
        txt, conf = self._ocr_all(path)
        want = extract_expected_text(prompt)
        got_n = _norm(txt)
        out: List[Defect] = []
        for w in want:
            w_n = _norm(w)
            if not w_n or w_n in got_n:
                continue
            # 近形字/漏笔画：OCR 认出了大部分字，说明"写了但不准"，严重度中等；
            # 完全没认出来，说明根本没写对，严重度高。
            hit = sum(1 for ch in w_n if ch in got_n)
            ratio = hit / max(1, len(w_n))
            if ratio >= 0.6:
                out.append(Defect("text", 0.45, "文字区", want=w, got=txt[:60],
                                  fix_hint="该处文字被识别成近形字：换黑体/加大字号/"
                                           "把文字放进纯色块，或用强 OCR 复核"))
            elif conf and conf < 65 and any("\u4e00" <= ch <= "\u9fff" for ch in w_n):
                # 中文 OCR 本身可能读不准：降级为"待核"，不硬判"写错"
                out.append(Defect("text", 0.35, "文字区", want=w, got=txt[:60] or "(未识别到)",
                                  fix_hint="OCR 置信度低：人工或强 OCR 复核，别据此重生成"))
            else:
                out.append(Defect("text", 0.85, "文字区", want=w, got=txt[:60] or "(没识别到)",
                                  fix_hint="把要写的字放进独立文字块、加大字号、避免手写体"))
        if not want and len(got_n) >= 6 and conf and conf < self.min_conf:
            out.append(Defect("text", 0.6, "文字区", want="(不要求文字)", got=txt[:60],
                              fix_hint="画面里不要出现文字/签名/水印"))
        return out


class RegionChecker:
    """局部崩坏：分块看清晰度与过曝/死黑，能指到"左上第二格".

    为什么不用人脸检测器：手、耳、衣领这些崩的地方未必有脸；分块统计对任何主体都成立，
    而且能给出可读的坐标（第几行第几列），修的时候能圈到那块。
    """

    def __init__(self, grid: int = 4, blur_ratio: float = 0.22,
                 clip_ratio: float = 0.12) -> None:
        self.grid, self.blur_ratio, self.clip_ratio = grid, blur_ratio, clip_ratio

    def check_image(self, path: str, prompt: str = "", ref: Optional[str] = None
                    ) -> List[Defect]:
        from PIL import Image
        a = np.asarray(Image.open(path).convert("RGB"), dtype="float32") / 255.0
        g = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
        h, w = g.shape
        gh, gw = h // self.grid, w // self.grid
        stats = []
        for i in range(self.grid):
            for j in range(self.grid):
                t = g[i * gh:(i + 1) * gh, j * gw:(j + 1) * gw]
                if t.size == 0:
                    continue
                k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], "float32")
                pad = np.pad(t, 1, mode="edge")
                lap = sum(k[x, y] * pad[x:x + t.shape[0], y:y + t.shape[1]]
                          for x in range(3) for y in range(3))
                stats.append((i, j, float(t.std()), float(lap.var()),
                              float(((t > 0.985) | (t < 0.015)).mean())))
        # 只按"有纹理"筛会把**糊成一片**的那块直接漏掉（它的 std 掉到 0.005），
        # 而"糊"正是要抓的东西。所以：有纹理的算候选，糊平但邻居有纹理的也算候选。
        content = []
        by_pos = {(i, j): (std, lap, clip) for i, j, std, lap, clip in stats}
        for i, j, std, lap, clip in stats:
            neigh = [by_pos.get((i + di, j + dj)) for di, dj in
                     ((1, 0), (-1, 0), (0, 1), (0, -1))]
            textured_neigh = sum(1 for n in neigh if n and n[1] > 0.02)
            if std > 0.03 or textured_neigh >= 2:
                content.append((i, j, std, lap, clip))
        if len(content) < 4:
            return []
        med = sorted(s[3] for s in content)[len(content) // 2]
        out: List[Defect] = []
        for i, j, std, lap, clip in content:
            where = "第%d行第%d列" % (i + 1, j + 1)
            if med > 1e-6 and lap < self.blur_ratio * med:
                out.append(Defect("region", min(0.9, 1.0 - lap / (med + 1e-9)),
                                  where, want="清晰、有细节", got="糊/涂抹感",
                                  fix_hint="加强该区域细节（手部/边缘最容易糊），提高步数或换种子"))
            if clip > self.clip_ratio:
                out.append(Defect("region", min(0.8, clip / max(self.clip_ratio, 1e-6) * 0.4),
                                  where, want="有层次的亮部/暗部", got="整块过曝或死黑",
                                  fix_hint="降低对比/换柔和主光，避免直打高光"))
        out.sort(key=lambda d: -d.severity)
        return out[:4]


class IdentityChecker:
    """人物一致性：中心裁剪与参考图比 embedding；视频里还比"首帧 vs 末帧"."""

    def __init__(self, judge, min_cos: float = 0.62) -> None:
        self.judge, self.min_cos = judge, min_cos

    def _crop(self, path: str) -> str:
        from PIL import Image
        im = Image.open(path).convert("RGB")
        w, h = im.size
        box = (int(w * 0.25), int(h * 0.12), int(w * 0.75), int(h * 0.92))
        tmp = tempfile.mkdtemp(prefix="idcrop_", dir=os.environ.get("LOOP_TMP")
                               or os.path.join(os.getcwd(), ".loop_frames"))
        p = os.path.join(tmp, "crop.png")
        im.crop(box).save(p)
        return p

    def check_image(self, path: str, prompt: str = "", ref: Optional[str] = None
                    ) -> List[Defect]:
        if not ref or not os.path.exists(ref):
            return []
        import torch
        a = self.judge.embed_image(self._crop(path))
        b = self.judge.embed_image(self._crop(ref))
        cos = float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-8))
        if cos < self.min_cos:
            return [Defect("identity", min(0.9, (self.min_cos - cos) * 2 + 0.3), "人物",
                           want="与参考同一人", got="余弦 %.2f" % cos,
                           fix_hint="锁住脸型/发型/服装描述，用参考图做 IP-Adapter 或图生图")]
        return []


class FrameChecker:
    """视频级缺陷：冻结（没动）、闪烁（亮度跳）、抖动（帧间 embedding 掉）."""

    def __init__(self, judge=None, frozen: float = 0.0008,
                 flicker: float = 0.06) -> None:
        self.judge, self.frozen, self.flicker = judge, frozen, flicker

    def _frames(self, video: str, n: int = 8) -> List[str]:
        root = os.environ.get("LOOP_TMP") or os.path.join(os.getcwd(), ".loop_frames")
        os.makedirs(root, exist_ok=True)
        tmp = tempfile.mkdtemp(prefix="scframes_", dir=root)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video,
                        "-vf", "fps=8,scale=256:-2", os.path.join(tmp, "f_%03d.png")],
                       check=True)
        files = sorted(os.listdir(tmp))
        step = max(1, len(files) // n)
        return [os.path.join(tmp, f) for f in files[::step][:n]]

    def check_video(self, video: str, prompt: str = "", ref: Optional[str] = None
                    ) -> List[Defect]:
        from PIL import Image
        paths = self._frames(video)
        arrs = [np.asarray(Image.open(p).convert("RGB"), dtype="float32") / 255.0
                for p in paths]
        g = [0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2] for a in arrs]
        diffs = [float(np.abs(g[i + 1] - g[i]).mean()) for i in range(len(g) - 1)]
        mean_diff = sum(diffs) / max(1, len(diffs))
        bright = [float(x.mean()) for x in g]
        out: List[Defect] = []
        if mean_diff < self.frozen:
            out.append(Defect("frozen", 0.8, "全片", want="有运动", got="帧间几乎无变化",
                              fix_hint="加大运动幅度/运镜，或延长时长让动作发生"))
        jumps = [bright[i + 1] - bright[i] for i in range(len(bright) - 1)]
        alt = sum(1 for i in range(len(jumps) - 1)
                  if jumps[i] * jumps[i + 1] < 0 and abs(jumps[i]) > self.flicker)
        if alt >= 2:
            out.append(Defect("flicker", min(0.85, 0.4 + 0.15 * alt), "全片",
                              want="曝光稳定", got="亮度反复跳变 %d 次" % alt,
                              fix_hint="固定光源与曝光，不要逐帧重采样噪声"))
        if self.judge is not None:
            import torch
            try:
                emb = self.judge.embed_frames(paths)
                sims = [float(torch.dot(emb[i], emb[i + 1]) /
                              (emb[i].norm() * emb[i + 1].norm() + 1e-8))
                        for i in range(emb.shape[0] - 1)]
                if sims and min(sims) < 0.55:
                    out.append(Defect("jitter", 0.6, "全片", want="帧间连贯",
                                      got="最低相似度 %.2f" % min(sims),
                                      fix_hint="降低运动强度，缩短单段时长，用首帧锁内容"))
            except Exception:
                pass
        return out


# --------------------------------------------------------------------- 修
class PromptRepairer:
    """按缺陷类型补词：只补有问题的维度，幂等（重复修不会越堆越长）."""

    PATCH = {
        "text": ", no text, no letters, no signature, no logo",
        "region": ", sharp fine detail, natural anatomy, well-defined hands",
        "identity": ", same person as reference, consistent face shape and hairstyle",
        "frozen": ", clear body motion, camera push-in",
        "flicker": ", consistent exposure, stable lighting across frames",
        "jitter": ", smooth continuous motion, no warping between frames",
    }
    NEG = {
        "text": ", 乱码, 假签名, 假logo",
        "region": ", 涂抹感, 融化的手, 过曝",
        "identity": ", 换脸, 五官漂移",
        "frozen": ", 静止画面",
        "flicker": ", 闪烁, 曝光跳变",
        "jitter": ", 抖动, 形变",
    }

    def repair(self, prompt: str, defects: Sequence[Defect],
               negative: str = "") -> Tuple[str, str]:
        p, n = prompt, negative
        kmax = sorted({d.kind for d in defects},
                      key=lambda k: -max(x.severity for x in defects if x.kind == k))
        for k in kmax[:3]:                      # 一次最多修三类，别把提示词堆爆
            add = self.PATCH.get(k, "")
            if add and _norm(add) not in _norm(p):
                p = p + add
            addn = self.NEG.get(k, "")
            if addn and addn.strip(", ") not in n:
                n = (n + addn) if n else addn.lstrip(", ")
        return p, n


# --------------------------------------------------------------------- 循环
class SelfCorrector:
    """修一轮 → 复检 → 只留"缺陷真的变少"的那次；上行有编辑接口就只改那块."""

    def __init__(self, checkers: Sequence[object], repairer: Optional[PromptRepairer] = None,
                 max_iters: int = 2, min_gain: int = 1) -> None:
        self.checkers = list(checkers)
        self.repairer = repairer or PromptRepairer()
        self.max_iters = max(0, int(max_iters))
        self.min_gain = max(1, int(min_gain))

    # ---------------------------------------------------------------- 图像
    def check_image(self, path: str, prompt: str, ref: Optional[str] = None
                    ) -> List[Defect]:
        out: List[Defect] = []
        for c in self.checkers:
            fn = getattr(c, "check_image", None)
            if fn:
                try:
                    out += list(fn(path, prompt, ref))
                except TypeError:
                    out += list(fn(path, prompt))
        return out

    def check_video(self, video: str, prompt: str, ref: Optional[str] = None
                    ) -> List[Defect]:
        out: List[Defect] = []
        for c in self.checkers:
            fn = getattr(c, "check_video", None)
            if fn:
                out += list(fn(video, prompt, ref))
        return out

    def correct_image(self, backend, prompt: str, seed: int, negative: str = "",
                      ref: Optional[str] = None, size: int = 1024, steps: int = 8,
                      score_fn=None) -> Dict[str, object]:
        """返回最终图、缺陷、每轮记录；score_fn(path) 用来在同分时选更好的一张."""
        trace: List[Dict[str, object]] = []
        cur = backend.generate(prompt, seed, size=size, steps=steps)
        defects = self.check_image(cur.path, prompt, ref)
        best = {"path": cur.path, "prompt": prompt, "seed": seed,
                "defects": [d.as_dict() for d in defects], "score": None}
        if score_fn:
            best["score"] = round(float(score_fn(cur.path)), 4)
        p, n = prompt, negative
        for it in range(self.max_iters):
            if not defects:
                break
            before = len(defects)
            p, n = self.repairer.repair(p, defects, n)
            edit = getattr(backend, "edit", None)
            if callable(edit) and ref is None:
                # 有 inpainting 就先只改最严重那块，不动整张脸
                new = edit(cur.path, prompt=p, negative=n, seed=seed + it + 1)
            else:
                new = backend.generate(p, seed + 101 * (it + 1), size=size, steps=steps)
            defects2 = self.check_image(new.path, p, ref)
            trace.append({"iter": it + 1, "path": new.path, "defects_before": before,
                          "defects_after": len(defects2),
                          "prompt_changed": p != prompt})
            if score_fn:
                sc2 = round(float(score_fn(new.path)), 4)
            else:
                sc2 = None
            if len(defects2) <= before - self.min_gain or (
                    len(defects2) == before and sc2 is not None
                    and best["score"] is not None and sc2 > best["score"]):
                best = {"path": new.path, "prompt": p, "seed": seed + 101 * (it + 1),
                        "defects": [d.as_dict() for d in defects2], "score": sc2}
                cur, defects = new, defects2
            else:
                break                                  # 修了没用就停，不烧算力
        return {"best": best, "trace": trace, "repaired_prompt": p, "negative": n}

    def correct_video(self, backend, image_path: str, prompt: str, seed: int,
                      seconds: float = 3.0, fps: int = 24,
                      score_fn=None) -> Dict[str, object]:
        trace: List[Dict[str, object]] = []
        cur = backend.animate(image_path, prompt, seed, seconds=seconds, fps=fps)
        defects = self.check_video(cur.path, prompt)
        best = {"path": cur.path, "prompt": prompt, "seed": seed,
                "defects": [d.as_dict() for d in defects], "score": None}
        if score_fn:
            best["score"] = round(float(score_fn(cur.path)), 4)
        p = prompt
        for it in range(self.max_iters):
            if not defects:
                break
            before = len(defects)
            p, _ = self.repairer.repair(p, defects)
            new = backend.animate(image_path, p, seed + 37 * (it + 1),
                                  seconds=seconds, fps=fps)
            defects2 = self.check_video(new.path, p)
            sc2 = round(float(score_fn(new.path)), 4) if score_fn else None
            trace.append({"iter": it + 1, "path": new.path, "defects_before": before,
                          "defects_after": len(defects2)})
            if len(defects2) <= before - self.min_gain or (
                    len(defects2) == before and sc2 is not None
                    and best["score"] is not None and sc2 > best["score"]):
                best = {"path": new.path, "prompt": p, "seed": seed + 37 * (it + 1),
                        "defects": [d.as_dict() for d in defects2], "score": sc2}
                cur, defects = new, defects2
            else:
                break
        return {"best": best, "trace": trace, "repaired_prompt": p,
                "defects_initial": (trace[0]["defects_before"] if trace
                                    else len(best["defects"]))}
