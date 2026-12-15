# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""黑板：蜂群之间唯一合法的信息通道是**落盘产物**，不是聊天记录.

规则（硬）：
* 每个 slot 可以有多个版本，``latest`` 才是下游该读的；
* 内容相同（sha256 相同）不重复入账，避免"版本膨胀"掩盖没改动；
* 每条记录带 producer 与时刻，出问题能追到"哪个模型、第几版"。
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from typing import Dict, List, Optional

from .contracts import Artifact, make_artifact

__all__ = ["Blackboard"]


class Blackboard:
    def __init__(self, root: str, session: str = "default") -> None:
        self.root = os.path.abspath(root)
        self.session = session
        self.dir = os.path.join(self.root, session)
        os.makedirs(self.dir, exist_ok=True)
        self.index_path = os.path.join(self.dir, "index.jsonl")
        self._slots: Dict[str, List[Artifact]] = {}
        if os.path.exists(self.index_path):
            with open(self.index_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rec = json.loads(line)
                        art = Artifact(**rec)
                        self._slots.setdefault(art.slot, []).append(art)

    # -- 读 ------------------------------------------------------------------
    def latest(self, slot: str) -> Optional[Artifact]:
        versions = self._slots.get(slot)
        return versions[-1] if versions else None

    def history(self, slot: str) -> List[Artifact]:
        return list(self._slots.get(slot, []))

    def slots(self) -> List[str]:
        return sorted(self._slots)

    # -- 写 ------------------------------------------------------------------
    def put(self, art: Artifact) -> Artifact:
        """入账。同一 slot 同 digest 视为重复，返回已有版本（不制造假版本）。"""
        for old in self._slots.get(art.slot, []):
            if old.digest == art.digest:
                return old
        rec = asdict(art)
        rec["meta"] = dict(rec.get("meta") or {})
        rec["meta"].setdefault("time", time.strftime("%Y-%m-%d %H:%M:%S"))
        with open(self.index_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._slots.setdefault(art.slot, []).append(art)
        return art

    def adopt(self, slot: str, kind: str, path: str, producer: str = "user",
              meta: Optional[Dict[str, object]] = None) -> Artifact:
        """把外部（用户上传 / 已有文件）的东西纳入黑板，作为流水线的起点。"""
        return self.put(make_artifact(slot, kind, path, producer, meta))

    def version_of(self, art: Artifact) -> int:
        for i, old in enumerate(self._slots.get(art.slot, [])):
            if old.digest == art.digest:
                return i + 1
        return 0

    def snapshot(self) -> Dict[str, Dict[str, object]]:
        out: Dict[str, Dict[str, object]] = {}
        for slot, versions in self._slots.items():
            art = versions[-1]
            out[slot] = {"path": art.path, "kind": art.kind, "producer": art.producer,
                         "version": len(versions), "digest": art.digest[:12],
                         "size": art.size}
        return out
