# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""不依赖 pytest 的守护测试入口（本机环境未装 pytest）。

用法：``python3 -m simplcore.mm.run_tests``
逐个跑 mm / moa / wave / wavemodel / swarm / identity / pool / router_eval
测试文件里的 ``test_*``，
打印 PASS/FAIL 与耗时；有任何 FAIL 时退出码 1。
"""
from __future__ import annotations

import importlib.util
import sys
import time
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_FILES = [("mm", _HERE / "tests" / "test_mm.py"),
          ("moa", _HERE.parent / "moa" / "tests" / "test_moa.py"),
          ("video_vlm", _HERE / "tests" / "test_video_vlm.py"),
          ("wave", _HERE / "tests" / "test_wave.py"),
          ("wavemodel", _HERE / "tests" / "test_wavemodel.py"),
          ("swarm", _HERE.parent / "swarm" / "tests" / "test_swarm.py"),
          ("ts2sc", _HERE / "tests" / "test_ts2sc.py"),
          ("waveflow", _HERE / "tests" / "test_waveflow.py"),
          ("arch_ext", _HERE / "tests" / "test_arch_ext.py"),
          ("identity", _HERE.parent / "identity" / "tests" / "test_identity.py"),
          ("pool", _HERE.parent / "swarm" / "tests" / "test_pool.py"),
          ("router_eval", _HERE.parent / "moa" / "tests" / "test_router_eval.py"),
          ("hotswitch", _HERE.parent / "swarm" / "tests" / "test_hotswitch.py"),
          ("lora", _HERE.parent / "identity" / "tests" / "test_lora.py"),
          ("watermark", _HERE.parent / "safety" / "tests" / "test_watermark_policy.py"),
          ("self_correct", _HERE.parent / "pipeline" / "tests" / "test_self_correct.py"),
          ("char_flow", _HERE.parent / "pipeline" / "tests" / "test_char_flow.py")]


def main() -> int:
    total = failed = 0
    for tag, path in _FILES:
        spec = importlib.util.spec_from_file_location(f"tests_{tag}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for name in sorted(n for n in dir(mod) if n.startswith("test_")):
            total += 1
            t0 = time.time()
            try:
                getattr(mod, name)()
                print(f"PASS [{tag}] {name} ({time.time() - t0:.2f}s)")
            except Exception as exc:          # noqa: BLE001 - 测试入口要全量报告
                failed += 1
                print(f"FAIL [{tag}] {name}: {type(exc).__name__}: {exc}")
                traceback.print_exc(limit=3)
    print(f"== {total - failed}/{total} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
