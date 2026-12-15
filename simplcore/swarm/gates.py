# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""验收门：能跑就验，验不了就明说（``ok=None``），不许"看起来没问题".

每条门的存在理由都对应一次真实事故或真实需求，写在各自 docstring 里。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import struct
import subprocess
from typing import Dict, Iterable, Optional, Sequence

from .contracts import Artifact, Gate, GateResult

__all__ = [
    "no_repetition", "min_chars", "require_all", "require_none", "json_keys",
    "image_ok", "video_ok", "html_rendered", "code_compiles",
    "default_gates",
]


# --------------------------------------------------------------------------
# 文本
# --------------------------------------------------------------------------
def _repetition_score(text: str, n: int = 6) -> float:
    """冗余度 = 1 - 去重 n-gram / 总 n-gram.

    一开始用的是"最高频 n-gram 占比"，实测抓不住 "我是青小团，"×12 这种复读：
    文本越长、重复次数越多，单 gram 占比反而被稀释（实测只有 0.18，漏过）。
    冗余度对"整段自我循环"是单调敏感的：12 次复读 → 约 0.9；正常文本 ≈ 0。
    """
    t = re.sub(r"\s+", " ", text).strip()
    if len(t) < n * 2:
        return 0.0
    grams = [t[i:i + n] for i in range(0, len(t) - n + 1)]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


def no_repetition(max_redundancy: float = 0.45, n: int = 6):
    """拒复读。

    来自 9B 实测：贪心解码下身份句会退化成 "我是青小团，我是青小团，…"。
    这种产物不能交给下游（下游会把它当"事实"继续加工），必须在门口拦掉。
    """
    def _fn(art: Artifact) -> GateResult:
        if art.kind not in ("text", "code", "html", "json"):
            return GateResult("", None, f"kind={art.kind} 不是文本，跳过复读检查")
        share = _repetition_score(art.read_text(), n=n)
        ok = share <= max_redundancy
        return GateResult("", ok, f"{n}-gram redundancy={share:.2f} (limit {max_redundancy})",
                          {"redundancy": round(share, 4)})
    return Gate("no_repetition", _fn)


def min_chars(n: int):
    def _fn(art: Artifact) -> GateResult:
        if art.kind not in ("text", "code", "html", "json"):
            return GateResult("", None, f"kind={art.kind} 非文本")
        got = len(art.read_text().strip())
        return GateResult("", got >= n, f"{got} chars (min {n})", {"chars": got})
    return Gate("min_chars", _fn)


def require_all(words: Sequence[str], case_sensitive: bool = True):
    def _fn(art: Artifact) -> GateResult:
        body = art.read_text()
        if not case_sensitive:
            body = body.lower()
            miss = [w for w in words if w.lower() not in body]
        else:
            miss = [w for w in words if w not in body]
        return GateResult("", not miss, f"missing {miss}" if miss else "all present",
                          {"missing": miss})
    return Gate("require_all", _fn)


def require_none(banned: Sequence[str]):
    def _fn(art: Artifact) -> GateResult:
        body = art.read_text()
        hit = [w for w in banned if w in body]
        return GateResult("", not hit, f"banned present {hit}" if hit else "clean",
                          {"hits": hit})
    return Gate("require_none", _fn)


def json_keys(keys: Sequence[str]):
    def _fn(art: Artifact) -> GateResult:
        try:
            obj = json.loads(art.read_text())
        except Exception as e:
            return GateResult("", False, f"not valid json: {e}")
        if not isinstance(obj, dict):
            return GateResult("", False, "top-level is not an object")
        miss = [k for k in keys if k not in obj]
        return GateResult("", not miss, f"missing keys {miss}" if miss else "keys ok",
                          {"missing": miss})
    return Gate("json_keys", _fn)


# --------------------------------------------------------------------------
# 图像 / 视频（不依赖 PIL，直接读容器头；验不了就 None）
# --------------------------------------------------------------------------
def image_dims(path: str) -> Optional[tuple]:
    """读 PNG / JPEG / GIF 的宽高；其他格式返回 None（不猜）。"""
    with open(path, "rb") as f:
        head = f.read(32)
        if head[:8] == b"\x89PNG\r\n\x1a\n" and len(head) >= 24:
            w, h = struct.unpack(">II", head[16:24])
            return int(w), int(h)
        if head[:6] in (b"GIF87a", b"GIF89a"):
            w, h = struct.unpack("<HH", head[6:10])
            return int(w), int(h)
        if head[:2] == b"\xff\xd8":
            f.seek(2)
            while True:
                marker = f.read(2)
                if len(marker) < 2:
                    return None
                if marker[0] != 0xFF:
                    continue
                m = marker[1]
                if m in (0xD8, 0xD9):
                    continue
                seg_len = struct.unpack(">H", f.read(2))[0]
                if m in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                         0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                    data = f.read(seg_len - 2)
                    h, w = struct.unpack(">HH", data[1:5])
                    return int(w), int(h)
                f.seek(seg_len - 2, os.SEEK_CUR)
    return None


def image_ok(min_side: int = 512, max_aspect: float = 3.0):
    def _fn(art: Artifact) -> GateResult:
        if art.kind != "image":
            return GateResult("", None, f"kind={art.kind} 不是 image")
        dims = image_dims(art.path)
        if dims is None:
            return GateResult("", None, "无法解析宽高（格式不支持），验收不了")
        w, h = dims
        aspect = max(w, h) / max(1, min(w, h))
        ok = min(w, h) >= min_side and aspect <= max_aspect
        return GateResult("", ok, f"{w}x{h} aspect={aspect:.2f} (min_side {min_side})",
                          {"width": w, "height": h, "aspect": round(aspect, 3)})
    return Gate("image_ok", _fn)


def video_ok(min_seconds: float = 1.0, max_seconds: float = 30.0, fps_range=(8, 60)):
    """用 ffprobe 验时长/帧率；没有 ffprobe 就诚实返回 None。

    为什么必须"验不了就 None"：视频是我们最容易自欺的产物——
    一个 0 字节 mp4、一个 2 帧的"视频"看起来都能通过"文件存在"。
    """
    def _fn(art: Artifact) -> GateResult:
        if art.kind != "video":
            return GateResult("", None, f"kind={art.kind} 不是 video")
        exe = shutil.which("ffprobe")
        if not exe:
            return GateResult("", None, "ffprobe 不可用，无法验收视频（不得视为通过）")
        try:
            out = subprocess.run(
                [exe, "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=width,height,r_frame_rate:format=duration",
                 "-of", "json", art.path],
                capture_output=True, text=True, timeout=20)
            info = json.loads(out.stdout or "{}")
        except Exception as e:
            return GateResult("", False, f"ffprobe failed: {e}")
        dur = float(info.get("format", {}).get("duration", 0) or 0)
        st = (info.get("streams") or [{}])[0]
        num, _, den = str(st.get("r_frame_rate", "0/1")).partition("/")
        fps = float(num) / float(den or 1) if float(den or 1) else 0.0
        ok = (min_seconds <= dur <= max_seconds and fps_range[0] <= fps <= fps_range[1]
              and int(st.get("width", 0)) > 0)
        return GateResult("", ok, f"dur={dur:.2f}s fps={fps:.1f} "
                                  f"{st.get('width')}x{st.get('height')}",
                          {"duration": dur, "fps": fps})
    return Gate("video_ok", _fn)


# --------------------------------------------------------------------------
# HTML / 代码
# --------------------------------------------------------------------------
_HTML_SHELL = re.compile(r"<!doctype html|<html[\s>]|</body>", re.I)


def html_rendered(min_bytes: int = 2048):
    """静态结构检查（真实渲染 diff 需要浏览器，本地没有就明说没验）。

    这里只证明"它是一个自包含的 HTML 壳"，不证明"长得对"。
    """
    def _fn(art: Artifact) -> GateResult:
        if art.kind != "html":
            return GateResult("", None, f"kind={art.kind} 不是 html")
        body = art.read_text()
        has_shell = bool(_HTML_SHELL.search(body))
        local_refs = re.findall(r'(?:src|href)\s*=\s*["\'](\.\.?/[^"\']+)', body)
        ok = has_shell and art.size >= min_bytes and not local_refs
        return GateResult("", ok,
                          f"shell={has_shell} size={art.size} local_refs={local_refs[:3]}",
                          {"size": art.size, "local_refs": local_refs})
    return Gate("html_rendered", _fn)


def code_compiles():
    """``.py`` 产物用 ``compile`` 验语法；其他类型返回 None。"""
    def _fn(art: Artifact) -> GateResult:
        if not art.path.endswith(".py"):
            return GateResult("", None, "非 python 文件，跳过语法检查")
        try:
            compile(art.read_text(), art.path, "exec")
        except SyntaxError as e:
            return GateResult("", False, f"syntax error: {e}")
        return GateResult("", True, "compiles")
    return Gate("code_compiles", _fn)


def default_gates(kind: str) -> list:
    if kind == "image":
        return [image_ok()]
    if kind == "video":
        return [video_ok()]
    if kind == "html":
        return [html_rendered()]
    if kind in ("text", "json", "code"):
        return [no_repetition(), min_chars(8)]
    return []
