# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""蜂群的最小制度件：产物契约 / 验收门 / 任务节点.

为什么先写这个而不是先写"让六个模型聊天"
-----------------------------------------
自由聊天式的多模型协作必然发散：谁都能改、改完没人验、验不过继续聊。
真正能让多模型干活的不是"对话协议"，是三条硬制度：

1. **产物是文件，不是话**（:class:`Artifact`）——上游交给下游的是落盘的
   带摘要的产物，下游读文件，不读聊天记录。聊天记录会被截断、会被改写，
   文件不会。
2. **验收是可执行检查**（:class:`Gate`）——"我觉得还行"不算验收。
   门要么是可跑的函数（长度、重复、分辨率、ffprobe、渲染 diff），
   要么诚实返回 ``ok=None`` 表示"验不了"。``None`` 不算通过。
3. **节点只有一个负责人**（:class:`Node`）——默认一条流水线一个人干完
   交给下一个人；只有"开会"节点允许 2~3 个负责人各自出稿再选一份。
   不允许六个人同时改同一份产物。
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

__all__ = ["Artifact", "GateResult", "Gate", "Node", "make_artifact"]


def _sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


@dataclass(frozen=True)
class Artifact:
    """一份交给下游的产物。``digest`` 让"是不是同一份东西"可判定。"""
    slot: str                       # 逻辑槽位，如 "script" / "video"
    kind: str                       # text|json|image|video|html|code|table
    path: str                       # 落盘绝对路径
    digest: str = ""
    producer: str = ""              # 哪个模型产的（可追责）
    meta: Dict[str, object] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return os.path.getsize(self.path) if os.path.exists(self.path) else 0

    def read_text(self, limit: int = 0) -> str:
        with open(self.path, "r", encoding="utf-8", errors="replace") as f:
            return f.read() if not limit else f.read(limit)


def make_artifact(slot: str, kind: str, path: str, producer: str = "",
                  meta: Optional[Dict[str, object]] = None) -> Artifact:
    if not os.path.exists(path):
        raise FileNotFoundError(f"artifact {slot!r} not written: {path}")
    if os.path.getsize(path) == 0:
        raise ValueError(f"artifact {slot!r} is empty: {path}")
    return Artifact(slot=slot, kind=kind, path=os.path.abspath(path),
                    digest=_sha256(path), producer=producer, meta=dict(meta or {}))


@dataclass
class GateResult:
    """``ok=True`` 通过；``False`` 拒稿；``None`` 验不了（按不通过处理，但不撒谎）。"""
    name: str
    ok: Optional[bool]
    reason: str = ""
    detail: Dict[str, object] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.ok is True


GateFn = Callable[[Artifact], GateResult]


@dataclass
class Gate:
    name: str
    fn: GateFn
    required: bool = True

    def check(self, art: Artifact) -> GateResult:
        try:
            r = self.fn(art)
        except Exception as e:                       # 门自己炸了 = 没验成
            return GateResult(self.name, None, f"gate error: {type(e).__name__}: {e}")
        r.name = r.name or self.name
        return r


@dataclass
class Node:
    """任务图里的一个节点。

    ``owners`` 长度 1 = 单人产稿（默认）；2~3 = 开会各出一稿再选。
    超过 3 个负责人在注册期就报错——"每次最多 3 个模型开会"是结构约束，
    不是提醒。
    """
    nid: str
    owners: Tuple[str, ...]
    intent: str
    inputs: Tuple[str, ...] = ()                    # 依赖的 slot 名
    outputs: Tuple[Tuple[str, str], ...] = ()       # (slot, kind)
    gates: List[Gate] = field(default_factory=list)
    budget_ms: int = 0                              # 0 = 不限
    fallback: Optional[str] = None                  # 失败后只转一次的更专业模型

    def __post_init__(self) -> None:
        if isinstance(self.owners, str):
            self.owners = (self.owners,)
        if not 1 <= len(self.owners) <= 3:
            raise ValueError(f"node {self.nid!r}: owners must be 1..3, got {len(self.owners)}")

    @property
    def is_meeting(self) -> bool:
        return len(self.owners) > 1

    @property
    def slots(self) -> List[str]:
        return [s for s, _ in self.outputs]
