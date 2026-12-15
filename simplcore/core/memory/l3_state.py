# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""L3 状态的跨进程持久化桥接（只搬状态，不搬规则）。

既有实验 的「跨轮持久继承」发生在**同一进程内**：``policy`` / ``history`` 都是
内存对象，进程重启即丢失。按 RSI 定义「经验转化为对自身的持久改变，并影响
后续改进机制」，严格口径要求这个改变能跨进程传承。本模块补上这一寸：

* 导出的是**标识与观测**，不是规则、代码或权重：policy 只存 ``name``，
  恢复时按名字从**冻结的 POLICY_SPACE** 查回；JSON 里塞任何伪造字段
  （``agg="evil"`` / 新 policy / 代码块）一律拒绝；
* 全量 canonical 校验和 + 逐条 ``RoundRecord.checksum`` 重算，防篡改；
* 恢复后 ``L3Improver.fingerprint()`` 必须与导出时**逐位一致**（真比较）；
* 纯标准库，零 torch / 零 LLM / 零 eval / 零代码自修改。

**这不是 RSI**：恢复的是人预注册空间里的一个选择，元改进器仍固定，
没有新规则、没有权重/代码自写、没有自主目标、没有加速。它只是把
「持久」这个词从「内存跨轮」收紧到「可序列化、可跨进程、可校验」。

加载方式同 l2_ledger / l3_improver（父包 __init__ 依赖 torch）：::

    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("l3_state", PATH)
    m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m
    spec.loader.exec_module(m)
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

__all__ = ["StateTamper", "export_state", "import_state", "FORMAT", "VERSION"]

FORMAT = "simplcore.l3.state"
VERSION = 1


class StateTamper(RuntimeError):
    """导出状态被篡改 / 含未知 policy / 含不允许的字段。"""


def _load_improver():
    name = "simplcore_memory_l3_improver"
    if name in sys.modules:
        return sys.modules[name]
    p = Path(__file__).with_name("l3_improver.py")
    spec = importlib.util.spec_from_file_location(name, str(p))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


_ALLOWED = {
    "format", "version", "train_seeds", "heldout_families", "meta_dist_names",
    "meta_every", "l3_enabled", "policy_name", "round_id", "strikes",
    "history", "fingerprint", "checksum",
}


def _canonical(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: d[k] for k in sorted(_ALLOWED - {"checksum"}) if k in d}


def export_state(imp) -> Dict[str, Any]:
    """把 L3 决策状态导出为纯 JSON 字典（不含任何规则字段/代码/权重）。"""
    M = _load_improver()
    hist = []
    for r in imp.history:
        hist.append({
            "round_id": r.round_id, "policy_before": r.policy_before,
            "candidates": [dict(x) for x in r.candidates],
            "chosen": r.chosen, "chosen_future": dict(r.chosen_future),
            "checksum": r.checksum,
        })
    d = {
        "format": FORMAT, "version": VERSION,
        "train_seeds": list(imp.train_seeds),
        "heldout_families": list(imp.heldout_families),
        "meta_dist_names": list(imp.meta_dist_names),
        "meta_every": imp.meta_every,
        "l3_enabled": bool(imp.l3_enabled),
        # 只存名字；恢复时从冻结空间查回，绝不信任外部字段
        "policy_name": imp.policy.name,
        "round_id": imp._round_id,
        "strikes": imp._strikes,
        "history": hist,
        "fingerprint": imp.fingerprint(),
    }
    d["checksum"] = _sha(_canonical(d))
    return d


def import_state(d: Dict[str, Any], *, reason: str, operator: str):
    """从导出状态重建 L3Improver；任何篡改/越界立即抛 StateTamper。

    ``reason`` / ``operator`` 必填并写入审计日志（与 enable_l3 同纪律），
    不接受匿名恢复。
    """
    M = _load_improver()
    if not isinstance(d, dict):
        raise StateTamper("状态必须是 dict")
    extra = set(d) - _ALLOWED
    if extra:
        raise StateTamper(f"状态含不允许的字段（可能是伪造规则/代码）：{sorted(extra)}")
    if d.get("format") != FORMAT or d.get("version") != VERSION:
        raise StateTamper("format/version 不匹配")
    if not reason or not operator:
        raise StateTamper("恢复必须提供 reason 与 operator（禁止匿名）")
    if d.get("checksum") != _sha(_canonical(d)):
        raise StateTamper("canonical 校验和不匹配：状态被篡改")

    # policy 只按名字从冻结空间查回；未知名 = 运行时生成新规则 → 拒绝
    pname = d.get("policy_name")
    if pname not in {p.name for p in M.POLICY_SPACE}:
        raise StateTamper(f"未知 policy 名 {pname!r}：禁止运行时生成新规则")

    imp = M.L3Improver(
        train_seeds=tuple(d["train_seeds"]),
        heldout_families=tuple(d["heldout_families"]),
        meta_dist_names=tuple(d["meta_dist_names"]),
        meta_every=int(d["meta_every"]),
    )
    if d["l3_enabled"]:
        imp.enable_l3(reason=reason, operator=operator)
    imp.policy = next(p for p in M.POLICY_SPACE if p.name == pname)
    imp._round_id = int(d["round_id"])
    imp._strikes = int(d["strikes"])

    hist = []
    for h in d["history"]:
        payload = {"round_id": h["round_id"], "policy_before": h["policy_before"],
                   "candidates": h["candidates"], "chosen": h["chosen"],
                   "chosen_future": h["chosen_future"]}
        if h["checksum"] != M._sha(payload):
            raise StateTamper(f"RoundRecord {h['round_id']} 校验和被篡改")
        hist.append(M.RoundRecord(
            round_id=int(h["round_id"]), policy_before=h["policy_before"],
            candidates=tuple(dict(x) for x in h["candidates"]),
            chosen=h["chosen"], chosen_future=dict(h["chosen_future"]),
            checksum=h["checksum"]))
    imp.history = hist

    # 真比较：恢复后决策状态必须与导出时逐位一致
    if imp.fingerprint() != d["fingerprint"]:
        raise StateTamper("恢复后 fingerprint 与导出时不一致（跨进程持久失败）")
    imp._audit_log.append({"event": "restore_state", "reason": reason,
                           "operator": operator, "fingerprint": imp.fingerprint()})
    return imp
