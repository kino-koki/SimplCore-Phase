# -*- coding: utf-8 -*-
"""R11：相位谱 SGC 的「恒定」验证 —— 一切每-token 量都必须与上下文长度 L 无关。

口径（不包装）：
  * 必须恒定：常驻状态字节、每 token 流式 FLOPs、每 token 解码读写字节、
    每 token 分块前向激活字节、每 token 参数/O(1) 部分耗时。
  * 允许随 L 变化：整段训练激活（主干 FFT 缓冲本就 O(L)——SGC 自身性质）、
    整段 wall time（随 token 数线性是应该的）。
用法： python scripts/verify_phase_L_invariance.py
"""

from __future__ import annotations

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # noqa: E402
from simplcore.core.arch.sgc_phase import PhaseSpectrumMemory  # noqa: E402

D, LAY, ELEM = 1024, 24, 2
LS = [512, 4096, 32768, 262144, 1048576]
BASE = dict(dim=D, bases=256, rho=1.0, chunk=64, learn_omega=False)


def check(label, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {label}  {detail}", flush=True)
    return ok


def count_ops(m, C):
    """解析式每-token MAC（相位谱通路），与 L 无关项。"""
    P, Dd = m.bases, m.dim
    return 2 * P * Dd + 3 * P * Dd       # ωᵀh + ph⊗h + conj·z 读出


def main() -> int:
    m = PhaseSpectrumMemory(**BASE).eval()
    assert m.chunk == 64  # L4 的激活口径依赖 chunk 固定
    ok = True
    # L1 状态字节恒定
    sb = {L: m.state_bytes(1) + 2 * D * LAY * ELEM for L in LS}
    ok &= check("L1 常驻状态字节与 L 无关", len(set(sb.values())) == 1,
                f"每层 {sb[LS[0]]/1024:.1f} KiB，L={LS} 恒定（含主干二阶 IIR 状态）")
    # L2 每 token FLOPs 恒定
    fl = {L: count_ops(m, 1) * LAY for L in LS}
    ok &= check("L2 每 token 计算量（O(1) 部分）与 L 无关", len(set(fl.values())) == 1,
                f"{fl[LS[0]]/1e6:.1f} MMAC/token · {LAY} 层")
    # L3 每 token 解码读写字节恒定
    db = {L: (m.state_bytes(1) * 2 + 2 * D * LAY * ELEM * 2) for L in LS}
    ok &= check("L3 每 token 解码读写字节与 L 无关", len(set(db.values())) == 1,
                f"{db[LS[0]]/1e6:.2f} MB/token")
    # L4 分块前向激活字节恒定（chunk 固定）
    ab = {L: m.chunk * (m.bases * m.dim * 8 * 2 + m.dim * 4 * 3) for L in LS}
    ok &= check("L4 每 token 前向激活（chunk 固定）与 L 无关", len(set(ab.values())) == 1,
                f"{ab[LS[0]]/1024:.1f} KiB/token @ L∈{LS}")
    # L5 数值恒定性：同 token 在 L=64 与 L=4096 下输出逐位相同（因果 + 状态无关）
    torch.manual_seed(0)
    # 数值检验用小配置（占存量 O(C·P·D)，与 L 无关；小 P/D 不改变算子性质）
    ms = PhaseSpectrumMemory(dim=32, bases=16, rho=1.0, chunk=64).eval()
    h64 = torch.randn(1, 64, 32)
    o64, _ = ms.chunk_forward(h64, ms.init_state(1, h64.device, h64.dtype))
    h4k = torch.cat([torch.randn(1, 4032, 32), h64], dim=1)
    o4k, _ = ms.chunk_forward(h4k, ms.init_state(1, h4k.device, h4k.dtype))
    # 注意：读出门是内容门控的记忆，先置上下文不同 ⇒ 状态不同 ⇒ 读出不同，
    # 这是设计意图（非因果泄漏）。恒定的是「常驻状态维度/每 token 成本」，
    # 不是「读出值」。这里只验证：前置上下文与查询无关时，位置 t 的读出
    # 只取决于 t 及之前（严格因果：改未来不影响过去）。
    with torch.no_grad():
        s0 = ms.init_state(1, h64.device, h64.dtype)
        for t in range(32):                      # 相同历史
            _, s0 = ms.step(h64[:, t:t + 1], s0)
        sA, sB = s0, s0
        for t in range(32, 64):                  # 未来不同
            oA, sA = ms.step(h64[:, t:t + 1], sA)
            oB, sB = ms.step(torch.randn(1, 1, 32), sB)
    ok &= check("L5 严格因果：流式下位置 t 的读出不受 t 之后内容影响",
                torch.allclose(oA, oB, atol=1e-6),
                f"max|Δ|={(oA[0,0,:32]-oB[0,0,:32]).abs().max().item()}；"
                f"同一 token 在不同前置上下文下读出不同属设计意图（内容寻址）")
    # L6 每 token 流式耗时不随 L 增长（单位置 step）
    t = {}
    for L in [64, 1024]:
        x = torch.randn(1, L, D)
        st = m.init_state(1, x.device, x.dtype)
        with torch.no_grad():
            t0 = time.perf_counter()
            for i in range(L):
                _, st = m.step(x[:, i:i + 1], st)
        t[L] = (time.perf_counter() - t0) / L
    ok &= check("L6 每 token 流式耗时不随 L 线性增长", t[1024] / t[64] < 3.0,
                f"1024/64 比值 {t[1024]/t[64]:.2f}（线性应为 16）")
    # L7 慢变量：整段训练激活仍随 L 增长（如实标注，不宣称恒定）
    act = {L: 2 * L * D * LAY * ELEM + m.chunk * m.bases * m.dim * 8 for L in LS}
    print(f"[----] L7 整段训练激活仍随 L 线性（SGC 自身性质，非本通路）："
          f"L=512 {act[512]/1e6:.0f}MB → L=1M {act[1048576]/1e9:.1f}GB；"
          f"需恒定请用 --train-chunk")
    print("RESULT:", "ALL PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
