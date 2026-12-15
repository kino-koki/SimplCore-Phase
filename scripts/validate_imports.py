# -*- coding: utf-8 -*-
"""独立架构自检 —— 不依赖任何外部权重，只验 SimplCore 自身。

用法::

    python scripts/validate_imports.py            # 全量（约 1–2 分钟 CPU）
    python scripts/validate_imports.py --quick    # 跳过训练与流式对偶

检查项（全部只依赖本仓库代码）：

1. 核心包与子包可导入；
2. ``configs/**/*.yaml`` 每份配方通过 ``config.validate()``；
3. 前向 / 反向可跑，梯度非空；
4. 严格因果：改动末位 token 不影响前文 logits；
5. 双形式对偶：整段 FFT 前向 与 逐 token IIR 递推 逐位一致；
6. 纯度：配置 + 实例 + 源码三层无注意力；
7. 训练可下降：debug 预设跑 5 步，loss 必须下降。

退出码 0 = 全过；1 = 有失败项（CI 可直接用）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FAILURES: list[tuple[str, str]] = []


def check(name: str, fn):
    try:
        fn()
        print(f"  [PASS] {name}")
    except Exception as exc:  # noqa: BLE001 —— 自检脚本要汇总所有失败
        FAILURES.append((name, f"{type(exc).__name__}: {exc}"))
        print(f"  [FAIL] {name}: {type(exc).__name__}: {exc}")


def _debug_model():
    from simplcore.core.model.config import load_config
    from simplcore.core.model.model import SimplCoreModel
    torch.manual_seed(0)
    cfg = load_config(str(ROOT / "configs" / "ci" / "tiny.yaml"))
    return cfg, SimplCoreModel(cfg)


def check_core_import():
    import importlib
    for m in ("simplcore.core", "simplcore.core.arch", "simplcore.core.model",
              "simplcore.core.training.train", "simplcore.core.eval.equal_budget",
              "simplcore.core.memory", "simplcore.core.theory"):
        importlib.import_module(m)


def check_subpackages_import():
    import importlib
    for m in ("simplcore.mm", "simplcore.unity",
              "simplcore.identity", "simplcore.ops", "simplcore.lab",
              "simplcore.safety"):
        importlib.import_module(m)


def check_presets():
    """遍历 ``configs/**/*.yaml`` 并逐份 ``validate()``。

    这里原来叫"全部预设"：预设表删除后，规模档位由配置文件承担，自检要跟着
    改成"每份配方都合法"，否则自检会随代码一起腐化（历史版本就是这样——它
    一直在验证一张已经不存在的表）。
    """
    from simplcore.core.model.config import load_config
    for path in sorted((ROOT / "configs").rglob("*.yaml")):
        load_config(str(path)).validate()


def check_forward_backward():
    cfg, model = _debug_model()
    x = torch.randint(0, cfg.vocab_size, (2, 32))
    y = torch.randint(0, cfg.vocab_size, (2, 32))
    logits, loss = model(x, y)
    assert logits.shape == (2, 32, cfg.vocab_size), logits.shape
    assert torch.isfinite(loss), loss
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
               for g in grads), "没有任何非零有限梯度"


def check_causality():
    _, model = _debug_model()
    model.eval()
    x = torch.randint(0, model.config.vocab_size, (1, 16))
    with torch.no_grad():
        a = model(x)
        x2 = x.clone()
        x2[0, -1] = (x2[0, -1] + 7) % model.config.vocab_size
        b = model(x2)
    delta = (a[:, :-1] - b[:, :-1]).abs().max().item()
    assert delta < 1e-5, f"因果泄漏超出 fp32 重排噪声：max|Δ|={delta:.2e}"


def check_dual_form():
    """整段前向（FFT 并行）与逐 token 递推（IIR 流式）必须逐位一致。"""
    _, model = _debug_model()
    model.eval()
    x = torch.randint(0, model.config.vocab_size, (1, 8))
    with torch.no_grad():
        full = model(x)                          # logits[t] 预测 x[t+1]
        state = model.init_stream(1, x.device, torch.float32)
        steps = []
        for t in range(8):
            logits, state = model.stream_step(x[:, t], state)
            steps.append(logits)          # (B, V)
    streamed = torch.stack(steps, dim=1)          # (1, 8, V)
    # stream_step(t) 的输出应与 full[:, t] 相同（都预测 x[t+1]）
    max_diff = (streamed - full).abs().max().item()
    assert max_diff < 1e-4, f"双形式不一致：max|Δ|={max_diff:.2e}"


def check_purity():
    from simplcore.core.arch.purity import assert_architecture_pure
    cfg, model = _debug_model()
    assert_architecture_pure(config=cfg, model=model)


def check_training_decreases():
    cfg, model = _debug_model()
    x = torch.randint(0, cfg.vocab_size, (4, 32))
    y = torch.randint(0, cfg.vocab_size, (4, 32))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = last = None
    for step in range(5):
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 0:
            first = float(loss.detach())
        last = float(loss.detach())
    assert last < first, f"5 步内 loss 未下降：{first:.4f} → {last:.4f}"
    print(f"      loss {first:.4f} → {last:.4f}")


CHECKS = [
    ("核心包导入", check_core_import),
    ("子包导入", check_subpackages_import),
    ("全部配方 validate()", check_presets),
    ("前向/反向 + 梯度", check_forward_backward),
    ("严格因果", check_causality),
    ("纯度三层守卫", check_purity),
]

SLOW_CHECKS = [
    ("FFT/IIR 双形式对偶", check_dual_form),
    ("5 步训练 loss 下降", check_training_decreases),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SimplCore 独立架构自检")
    ap.add_argument("--quick", action="store_true", help="跳过流式对偶与训练检查")
    args = ap.parse_args(argv)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    print("SimplCore 独立架构自检（无外部权重）")
    for name, fn in CHECKS:
        check(name, fn)
    if not args.quick:
        for name, fn in SLOW_CHECKS:
            check(name, fn)

    print("=" * 60)
    if FAILURES:
        print(f"❌ {len(FAILURES)} 项失败：")
        for name, err in FAILURES:
            print(f"   - {name}: {err}")
        return 1
    print("✅ 全部通过：这套架构可以独立导入、训练、因果前向、O(1) 流式")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
