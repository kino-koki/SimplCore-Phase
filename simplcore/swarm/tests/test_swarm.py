# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""蜂群编排守护测试：交棒不越权、门不撒谎、开会不超员、失败不无限转."""
from __future__ import annotations

import os
import struct
import tempfile


def _write(dirpath, name, text="x" * 40):
    p = os.path.join(dirpath, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)
    return p


def _mk(tmp):
    from simplcore.swarm import Blackboard
    return Blackboard(tmp, session="s1")


def test_relay_runs_in_order_with_provenance():
    from simplcore.swarm import Relay, no_repetition
    with tempfile.TemporaryDirectory() as tmp:
        bb = _mk(tmp)
        seen = {}

        def ex(owner, intent, inputs, node):
            body = "".join(f"第{i}段由{owner}写，提到数字{i*7}与地名{i*3}。"
                           for i in range(10))
            p = _write(tmp, f"{node.nid}.txt", body)
            seen[node.nid] = (owner, dict(inputs))
            return {node.slots[0]: p}

        rep = (Relay(bb).stage("draft", "loop", "写提纲", "outline", "text", [no_repetition()])
               .stage("polish", "qwen3.8", "润色", "final", "text", [no_repetition()])
               .run(ex))
        assert rep.ok, rep.summary()
        assert seen["polish"][0] == "qwen3.8"
        assert "outline" in seen["polish"][1]          # 下游拿到的是上游文件
        assert bb.latest("final").producer == "qwen3.8"
        assert bb.version_of(bb.latest("final")) == 1


def test_gate_failure_blocks_handoff():
    from simplcore.swarm import Relay, min_chars
    with tempfile.TemporaryDirectory() as tmp:
        bb = _mk(tmp)

        def ex(owner, intent, inputs, node):
            return {node.slots[0]: _write(tmp, f"{node.nid}.txt", "短")}

        rep = (Relay(bb).stage("a", "loop", "写", "s1", "text", [min_chars(20)])
               .stage("b", "qwen3.8", "改", "s2", "text", [min_chars(20)])
               .run(ex))
        assert not rep.ok
        assert rep.runs[0].status == "gate_failed"
        assert rep.runs[1].status == "blocked"        # 上游没过门，下游不许开工
        assert bb.latest("s2") is None


def test_four_owners_rejected_at_construction():
    from simplcore.swarm import Node
    try:
        Node(nid="meet4", owners=("a", "b", "c", "d"), intent="x")
    except ValueError as e:
        assert "1..3" in str(e)
    else:
        raise AssertionError("4 owners should be rejected")


def test_fallback_handoff_happens_once():
    from simplcore.swarm import Relay, min_chars
    with tempfile.TemporaryDirectory() as tmp:
        bb = _mk(tmp)
        calls = []

        def ex(owner, intent, inputs, node):
            calls.append(owner)
            body = "好" * 30 if owner == "qwen3.8" else "短"
            return {node.slots[0]: _write(tmp, f"{node.nid}.txt", body)}

        rep = (Relay(bb)
               .stage("a", "loop", "写", "s1", "text", [min_chars(20)], fallback="qwen3.8")
               .run(ex))
        assert rep.ok, rep.summary()
        assert calls == ["loop", "qwen3.8"]          # 只转一次
        assert rep.runs[0].handoffs and rep.runs[0].chosen == "qwen3.8"


def test_meeting_picks_gate_passing_candidate_by_priority():
    from simplcore.swarm import Blackboard, TaskGraph, Node, min_chars
    from simplcore.moa.registry import default_registry
    with tempfile.TemporaryDirectory() as tmp:
        bb = Blackboard(tmp, "s2")
        g = TaskGraph(bb, registry=default_registry())

        def ex(owner, intent, inputs, node):
            body = "好" * 40 if owner in ("loop", "qwen3.8") else "差" * 3
            return {node.slots[0]: _write(tmp, f"{node.nid}_{owner}.txt", body)}

        g.add(Node(nid="meet_write", owners=("loop", "qwen3.8", "other"),
                   intent="三方各写一版", outputs=(("s", "text"),),
                   gates=[min_chars(20)]))
        rep = g.run(ex)
        assert rep.ok, rep.summary()
        assert rep.runs[0].chosen == "loop"        # priority 0 < 1
        assert len(rep.runs[0].candidates) == 3


def test_cycle_is_rejected():
    from simplcore.swarm import TaskGraph
    with tempfile.TemporaryDirectory() as tmp:
        g = TaskGraph(_mk(tmp))
        g.node("a", "x", "a", inputs=["sb"], outputs=[("sa", "text")])
        g.node("b", "y", "b", inputs=["sa"], outputs=[("sb", "text")])
        try:
            g.validate()
        except ValueError as e:
            assert "cycle" in str(e)
        else:
            raise AssertionError("cycle should be rejected")


def test_missing_input_is_rejected_statically():
    from simplcore.swarm import TaskGraph
    with tempfile.TemporaryDirectory() as tmp:
        g = TaskGraph(_mk(tmp))
        g.node("a", "x", "a", inputs=["ghost"], outputs=[("sa", "text")])
        try:
            g.validate()
        except ValueError as e:
            assert "ghost" in str(e)
        else:
            raise AssertionError("ghost input should be rejected")


def test_repetition_gate_catches_loop_style_degeneration():
    from simplcore.swarm import no_repetition
    from simplcore.swarm.contracts import make_artifact
    with tempfile.TemporaryDirectory() as tmp:
        bad = _write(tmp, "bad.txt", "我是青小团，" * 12)
        good = _write(tmp, "good.txt",
                      "我是青小团，来自六安市青奈科技，可以帮你写代码、算数学，"
                      "也能把一段视频的提示词改得更细，然后逐帧检查效果。")
        gate = no_repetition()
        r1 = gate.check(make_artifact("t", "text", bad))
        r2 = gate.check(make_artifact("t", "text", good))
        assert not r1.passed and r2.passed, (r1.reason, r2.reason)


def test_image_gate_reads_real_header():
    from simplcore.swarm import image_ok
    from simplcore.swarm.contracts import make_artifact
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "a.png")
        with open(p, "wb") as f:                     # 只造头部，本门不校验 CRC
            f.write(b"\x89PNG\r\n\x1a\n")
            f.write(struct.pack(">I", 13) + b"IHDR")
            f.write(struct.pack(">II", 1024, 768))
            f.write(b"\x08\x02\x00\x00\x00" + b"\x00" * 40)
        r = image_ok(512).check(make_artifact("img", "image", p))
        assert r.passed and r.detail["width"] == 1024 and r.detail["height"] == 768


def test_video_gate_never_lies():
    """没有 ffprobe 必须 None（验不了），不能 True；有 ffprobe 时假 mp4 必须被拆穿。"""
    import shutil
    from simplcore.swarm import video_ok
    from simplcore.swarm.contracts import make_artifact
    with tempfile.TemporaryDirectory() as tmp:
        p = _write(tmp, "v.mp4", "not really a video")
        r = video_ok().check(make_artifact("v", "video", p))
        if shutil.which("ffprobe"):
            assert r.ok is False
        else:
            assert r.ok is None and "无法验收" in r.reason


def test_blackboard_dedupes_identical_content():
    from simplcore.swarm.contracts import make_artifact
    with tempfile.TemporaryDirectory() as tmp:
        bb = _mk(tmp)
        p = _write(tmp, "x.txt", "same")
        a1 = bb.put(make_artifact("s", "text", p, "loop"))
        a2 = bb.put(make_artifact("s", "text", p, "qwen3.8"))
        assert a1.digest == a2.digest
        assert len(bb.history("s")) == 1             # 同内容不制造假版本
