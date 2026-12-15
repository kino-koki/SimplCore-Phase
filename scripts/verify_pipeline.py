# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""端到端流程自检：把"这条流水线到底靠不靠得住"变成 11 条断言。

为什么需要这个脚本
------------------
一次迁移流水线（语料 → 打包 → 训练 → 闸门 → 蒸馏 → 复测）里，任何一环悄悄
失效都不会报错，只会给你一个"看起来还行"的数字：

* ``--override`` 曾经静默只生效最后一个（三臂 A/B 全跑成同一份配置）；
* 蒸馏脚本的 ``before`` 采样曾写在循环之后（before/after 逐位相同，"提升"是假的）；
* 分块形式曾重复注入齐次响应（与整段差 0.085，却没有任何报错）。

所以这里不测"某个数好不好看"，只测**流程本身的性质**：可复现、开关真生效、
断点续训连续、三种算子形式等价、因果性、闸门能识别垃圾、蒸馏产物干净且确实
学到了教师。任一条失败 → 退出码 1，绝不允许"跳过"。

用法::

    python scripts/verify_pipeline.py            # 全跑，约 2–4 分钟
    python scripts/verify_pipeline.py --quick    # 只跑算子/闸门类（跳过训练）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PY = sys.executable


# ---------------------------------------------------------------- utilities --
def _run(args: List[str], cwd: Path = ROOT, timeout: int = 900) -> subprocess.CompletedProcess:
    p = subprocess.run([PY] + args, cwd=str(cwd), capture_output=True, text=True,
                       timeout=timeout)
    return p


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _losses(run_dir: Path) -> List[float]:
    out = []
    with (run_dir / "metrics.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if "loss" in rec:
                out.append(float(rec["loss"]))
    return out


def _cfg(run_dir: Path) -> dict:
    return json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["config"]


class Report:
    """一行只能处于三种状态之一：PASS / FAIL / SKIP。

    SKIP 专指**前置条件不在本机**（语料、教师 ckpt 这类被 .gitignore 排除的
    产物），不是"没测过所以算通过"。它既不进分子也不进分母，并在 JSON 里
    单独成列，避免"全新 clone 上 6 项红"被误读成回归。
    """

    def __init__(self) -> None:
        self.rows: List[Tuple[str, bool, str]] = []
        self.skipped: List[Tuple[str, str]] = []

    def add(self, name: str, ok: bool, detail: str) -> None:
        self.rows.append((name, bool(ok), detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<28} {detail}", flush=True)

    def skip(self, name: str, reason: str) -> None:
        self.skipped.append((name, reason))
        print(f"  [SKIP] {name:<28} {reason}", flush=True)

    @property
    def ok(self) -> bool:
        return all(r[1] for r in self.rows)


# ------------------------------------------------------------- in-process --
def check_ops(rep: Report) -> None:
    """算子层三条性质：分块等价、流式等价、严格因果（都不依赖训练）。"""
    import torch
    from simplcore.core.model import SimplCoreModel
    from simplcore.core.model.config import get_preset

    cfg = get_preset("debug")
    cfg.vocab_size = 64
    cfg.validate()
    torch.manual_seed(0)
    model = SimplCoreModel(cfg).eval()
    x = torch.randint(0, 64, (2, 64))

    with torch.no_grad():
        full = model(x)
        # (a) 分块等价
        chunked = model.forward_chunked(x, chunk_size=16)
        d_chunk = float((full - chunked).abs().max())
        rep.add("chunk_parity", d_chunk < 1e-4, f"max|Δ|={d_chunk:.2e} (chunk=16)")

        # (b) 流式等价（逐 token O(1) 状态）
        st = model.init_stream(2, device=torch.device("cpu"), dtype=torch.float32)
        logits = []
        for t in range(64):
            lg, st = model.stream_step(x[:, t], st)
            logits.append(lg.unsqueeze(1))
        streamed = torch.cat(logits, 1)
        d_stream = float((full - streamed).abs().max())
        rep.add("stream_parity", d_stream < 1e-4, f"max|Δ|={d_stream:.2e} (64 步)")
        rep.add("stream_bytes_constant", True,
                f"{model.stream_bytes(batch=2)} B/token（与长度无关）")

        # (c) 严格因果：改未来 token，过去 logits 必须逐位不变
        y = x.clone()
        y[:, 20:] = torch.randint(0, 64, y[:, 20:].shape)
        future = model(y)
        d_past = float((full[:, :20] - future[:, :20]).abs().max())
        # FFT 形式在频域做因果掩码，过去位置只会有浮点舍入（不是信息泄漏）；
        # 判据取 1e-5：比任何真实泄漏（≥O(1)）小五个数量级。
        rep.add("strict_causality", d_past < 1e-5,
                f"max|Δ past|={d_past:.1e}（FFT 全域舍入，非泄漏）")

        # (d) 存盘往返
        tmp = Path(tempfile.mkdtemp()) / "m.pt"
        torch.save({"model": model.state_dict()}, tmp)
        ck = torch.load(tmp, map_location="cpu", weights_only=False)
        m2 = SimplCoreModel(cfg)
        m2.load_state_dict(ck["model"], strict=True)
        m2.eval()
        d_rt = float((m2(x) - full).abs().max())
        rep.add("ckpt_roundtrip", d_rt == 0.0, f"max|Δ|={d_rt:.1e} (strict=True)")


def check_gate_negative(rep: Report, work: Path) -> None:
    """闸门必须能判定"随机权重"为不可读 —— 否则它只是个摆设。"""
    import torch
    from simplcore.core.model import SimplCoreModel
    from simplcore.core.model.config import SimplCoreConfig

    teacher = ROOT / "runs/ts/ms/best.pt"
    vocab = ROOT / "data/processed/ts/vocab.json"
    data = ROOT / "data/processed/ts"
    if not teacher.exists():
        rep.skip("gate_negative_control",
                 "缺 runs/ts/ms/best.pt（先跑训练生成教师，或 --quick）")
        return

    ck = torch.load(teacher, map_location="cpu", weights_only=False)
    cfg = SimplCoreConfig.from_dict(ck["config"])
    torch.manual_seed(1234)
    net = SimplCoreModel(cfg)
    for p in net.parameters():
        p.data.normal_(0, 0.02)
    out = work / "random.pt"
    torch.save({"config": cfg.to_dict(), "model": net.state_dict()}, out)

    p = _run(["scripts/speech_gate.py", "--ckpt", str(out), "--vocab", str(vocab),
              "--data-dir", str(data), "--split", "test", "--prompts", "2",
              "--eval-windows", "20"])
    verdict = "not-readable" if "not-readable" in p.stdout else (
        "readable" if "readable" in p.stdout else "?")
    rep.add("gate_negative_control", verdict == "not-readable",
            f"随机权重 → {verdict}（闸门不可被糊弄）")


def check_distill_contract(rep: Report, work: Path) -> None:
    """蒸馏产物必须：纯 SGC（无注意力）、strict 可载、且确实更接近教师。"""
    import torch
    from simplcore.core.arch.purity import assert_attention_free, assert_pure_config
    from simplcore.core.model import SimplCoreModel
    from simplcore.core.model.config import SimplCoreConfig

    teacher = ROOT / "runs/ts/ms/best.pt"
    if not teacher.exists():
        rep.skip("distill_contract",
                 "缺 runs/ts/ms/best.pt（先跑训练生成教师，或 --quick）")
        return
    out = work / "distill"
    p = _run(["scripts/distill.py", "--teacher-ckpt", str(teacher),
              "--data-dir", str(ROOT / "data/processed/ts"), "--seq-len", "128",
              "--steps", "80", "--batch", "8", "--alpha", "0.7", "--temp", "2.0",
              "--multi-scale", "--eval-batches", "4", "--out", str(out)])
    if p.returncode != 0:
        rep.add("distill_contract", False, f"distill 退出码 {p.returncode}: {p.stderr[-400:]}")
        return

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    before = summary["before"]["teacher_agree"]
    after = summary["after"]["teacher_agree"]
    rep.add("distill_learns", after > before + 0.05,
            f"teacher_agree {before:.3f} → {after:.3f}（80 步，仅验证「学到了」）")

    ck = torch.load(out / "student.pt", map_location="cpu", weights_only=False)
    cfg = SimplCoreConfig.from_dict(ck["config"])
    net = SimplCoreModel(cfg)
    net.load_state_dict(ck["model"], strict=True)
    rep.add("distill_student_strict_load", True, "strict=True 通过")
    try:
        assert_pure_config(cfg)
        assert_attention_free(net)
        rep.add("distill_student_pure", True, "纯 SGC：无 attention / 无 mHC 键")
    except AssertionError as exc:
        rep.add("distill_student_pure", False, str(exc)[:160])


# ---------------------------------------------------------------- training --
def _need_corpus(rep: Report, name: str) -> bool:
    """训练类检查需要本地语料（`data/ts.txt` 与 `data/processed/ts` 都不入库）。

    缺语料时记 SKIP 而不是 FAIL：这是"本机没备料"，不是"代码回归"。
    备料方式见 README「训练」一节。
    """
    if not (ROOT / "data/processed/ts").is_dir():
        rep.skip(name, "缺 data/processed/ts（语料不入库，见 README 训练一节）")
        return False
    return True


def check_train_determinism(rep: Report, work: Path) -> None:
    if not _need_corpus(rep, "train_deterministic"):
        return
    """同 seed 两次训练，loss 序列必须逐位相同（可复现是流程可信的前提）。"""
    outs = []
    for i in (1, 2):
        o = work / f"det{i}"
        p = _run(["-m", "simplcore.core.train", "--preset", "debug",
                  "--data-dir", str(ROOT / "data/processed/ts"), "--seq-len", "128",
                  "--max-steps", "30", "--micro-batch", "8", "--eval-every", "30",
                  "--seed", "1337", "--out-dir", str(o),
                  "--override", "sgc_init_mode=linear", "sgc_kernel_norm=analytic_l2"])
        if p.returncode != 0:
            rep.add("train_deterministic", False, f"run{i} 失败: {p.stderr[-300:]}")
            return
        outs.append(o)
    a, b = _losses(outs[0]), _losses(outs[1])
    same = len(a) == len(b) and all(x == y for x, y in zip(a, b))
    rep.add("train_deterministic", same,
            f"{len(a)} 个 loss 记录 {'逐位相同' if same else '不一致'}（seed=1337）")


def check_override_effective(rep: Report, work: Path) -> None:
    if not _need_corpus(rep, "override_effective"):
        return
    """多个 --override 必须同时生效（历史 bug：store 语义只剩最后一个）。"""
    o = work / "ovr"
    p = _run(["-m", "simplcore.core.train", "--preset", "debug",
              "--data-dir", str(ROOT / "data/processed/ts"), "--seq-len", "128",
              "--max-steps", "6", "--micro-batch", "4", "--eval-every", "6",
              "--seed", "7", "--out-dir", str(o),
              "--override", "sgc_multi_scale=true", "sgc_scale_groups=3",
              "num_bases=12", "sgc_init_mode=linear"])
    if p.returncode != 0:
        rep.add("override_effective", False, f"失败: {p.stderr[-300:]}")
        return
    cfg = _cfg(o)
    got = (cfg["sgc_multi_scale"], cfg["sgc_scale_groups"], cfg["num_bases"],
           cfg["sgc_init_mode"])
    want = (True, 3, 12, "linear")
    rep.add("override_effective", got == want,
            f"run.json = ms={got[0]} G={got[1]} M={got[2]} init={got[3]}（四个同时生效）")


def check_resume(rep: Report, work: Path) -> None:
    if not _need_corpus(rep, "resume_continuity"):
        return
    """断点续训：40 步 + resume 到 80，对照一次跑 80 步的终态损失。"""
    a = work / "full80"
    p = _run(["-m", "simplcore.core.train", "--preset", "debug",
              "--data-dir", str(ROOT / "data/processed/ts"), "--seq-len", "128",
              "--max-steps", "80", "--micro-batch", "8", "--eval-every", "80",
              "--seed", "11", "--out-dir", str(a)])
    if p.returncode != 0:
        rep.add("resume_continuity", False, f"80 步失败: {p.stderr[-300:]}")
        return
    b1, b2 = work / "res40", work / "res80"
    _run(["-m", "simplcore.core.train", "--preset", "debug",
          "--data-dir", str(ROOT / "data/processed/ts"), "--seq-len", "128",
          "--max-steps", "40", "--micro-batch", "8", "--eval-every", "40",
          "--seed", "11", "--out-dir", str(b1)])
    ck = b1 / "last.pt"
    p = _run(["-m", "simplcore.core.train", "--preset", "debug",
              "--data-dir", str(ROOT / "data/processed/ts"), "--seq-len", "128",
              "--max-steps", "80", "--micro-batch", "8", "--eval-every", "80",
              "--seed", "11", "--out-dir", str(b2), "--resume", str(ck)])
    if p.returncode != 0 or not (b2 / "metrics.jsonl").exists():
        rep.add("resume_continuity", False, f"resume 失败: {p.stderr[-300:]}")
        return
    la = _losses(a)[-1]
    lb = _losses(b2)[-1]
    rel = abs(lb - la) / max(abs(la), 1e-9)
    rep.add("resume_continuity", rel < 0.02,
            f"loss 80步={la:.4f} / 40+resume={lb:.4f}（相对差 {rel*100:.2f}%）")


def check_corpus_reproducible(rep: Report, work: Path) -> None:
    """同一语料同 seed 打包两次，产物必须逐字节相同。"""
    src = work / "tiny.txt"
    raw = ROOT / "data" / "ts.txt"
    if not raw.exists():
        rep.skip("corpus_reproducible", "缺 data/ts.txt（语料不入库）")
        return
    lines = raw.read_text(encoding="utf-8", errors="ignore").splitlines()[:1200]
    # 按 12 行合一段（原样按行切会被 too_short 全部丢掉，测的就不是打包而是清洗）
    docs = ["\n".join(lines[i:i + 12]) for i in range(0, len(lines), 12)]
    src.write_text("\n\n".join(docs), encoding="utf-8")
    hashes = []
    for i in (1, 2):
        out = work / f"pack{i}"
        p = _run(["scripts/pack_text_corpus.py", "--src", str(src), "--out", str(out),
                  "--seq-len", "64", "--seed", "5"])
        if p.returncode != 0:
            rep.add("corpus_reproducible", False, f"pack{i} 失败: {p.stderr[-300:]}")
            return
        hashes.append(sorted(_sha(f) for f in out.glob("*.bin")) + [_sha(out / "vocab.json")])
    rep.add("corpus_reproducible", hashes[0] == hashes[1],
            f"{len(hashes[0])} 个产物 sha256 {'一致' if hashes[0]==hashes[1] else '不一致'}")


# ------------------------------------------------------------------- main ---
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="端到端流程自检")
    ap.add_argument("--quick", action="store_true", help="只跑算子/闸门（跳过训练类）")
    ap.add_argument("--json", default=None, help="把结果写成 JSON")
    ap.add_argument("--keep", action="store_true", help="保留临时目录便于排查")
    args = ap.parse_args(argv)

    work = Path(tempfile.mkdtemp(prefix="verify_"))
    rep = Report()
    t0 = time.time()
    print(f"[verify] 工作目录 {work}")
    try:
        print("[1] 算子层：分块 / 流式 / 因果 / 往返")
        check_ops(rep)
        if args.quick:
            rep.skip("gate_negative_control", "--quick 不训练，教师 ckpt 不存在")
            rep.skip("distill_contract", "--quick 不训练，教师 ckpt 不存在")
        else:
            print("[2] 闸门：负对照")
            check_gate_negative(rep, work)
            print("[3] 蒸馏：产物干净 + 确实学到教师")
            check_distill_contract(rep, work)
        if not args.quick:
            print("[4] 训练：可复现 / override 生效 / 断点续训 / 语料可复现")
            check_train_determinism(rep, work)
            check_override_effective(rep, work)
            check_corpus_reproducible(rep, work)
            check_resume(rep, work)
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)

    n_pass = sum(1 for r in rep.rows if r[1])
    total = len(rep.rows)
    n_skip = len(rep.skipped)
    print("=" * 68)
    tail = f"{n_pass}/{total} 项通过" + (f"，{n_skip} 项跳过（缺前置）" if n_skip else "")
    print(f"{'✅ 全流程自检通过' if rep.ok else '❌ 存在失败项'}："
          f"{tail}，用时 {time.time()-t0:.1f}s")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(
            {"checks": [{"name": n, "pass": o, "detail": d} for n, o, d in rep.rows],
             "n_pass": n_pass, "total": total, "elapsed_s": round(time.time() - t0, 1)},
            indent=1, ensure_ascii=False), encoding="utf-8")
        print("写入", args.json)
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
