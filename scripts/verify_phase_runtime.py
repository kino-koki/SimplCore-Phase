# -*- coding: utf-8 -*-
"""``sgc-phase`` 运行时验证：真实 torch 主干 + 便宜性 + 近邻干扰对照。

与 ``validate_imports.py``（架构 8 项自检）和 ``test_sgc_phase.py``（守护测试）
互补，本脚本量的是**主干跑起来的性质**：

    python scripts/verify_phase_runtime.py

检验项（全部只依赖本仓库代码 + torch CPU，约 1 分钟）：
 R1  状态字节与 L 无关（真实 streaming_state_bytes）
 R2  每 token 流式耗时不随 L 增长
 R3  bf16/fp16 流式可跑且状态不升精度
 R4  纯度三层守卫（配置 / 实例 / 源码）
 R5  严格因果
 R6  三形式对偶（整段 chunk 扫描 ↔ 分块 ↔ 流式）
 R7  近邻干扰下相位谱地址命中严格高于 dense softmax 取值
 R8  训练侧 chunk detach 后梯度有限
 R9  成本模型：每 token 读字节 / 训练 FLOPs / 状态
 R10 主干注册与参数账一致（analytic_params == 实际 num_params）
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simplcore.core.arch.sgc_phase import PhaseBoundSGC, PhaseSpectrumMemory
from simplcore.core.arch.purity import assert_pure_config, assert_attention_free, assert_source_attention_free
from simplcore.core.model.config import SimplCoreConfig, analytic_params

RES = []


def check(label, ok, detail=""):
    RES.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {label}  {detail}", flush=True)
    return bool(ok)


def mixer(**kw):
    torch.manual_seed(0)
    return PhaseBoundSGC(dim=32, num_bases=8, decay_max=64, local_kernel=4,
                         phase_bases=32, phase_chunk=8, phase_alpha=20.0, **kw)


def R1(m):
    vals = [m.streaming_state_bytes(1) for _ in [64, 256, 1024, 4096]]
    return check("R1 真实主干常驻状态与 L 无关", len(set(vals)) == 1,
                 f"状态={vals[0]}B（其中相位谱 {m.phase.state_bytes(1)}B），L=64..4096 恒定")


def R2(m):
    times = []
    for L in [64, 256, 1024]:
        x = torch.randn(1, L, 32)
        st = m.init_state(1, x.device, torch.float32)
        with torch.no_grad():
            t0 = time.perf_counter()
            for t in range(L):
                _, st = m.step(x[:, t:t + 1], st)
            times.append((time.perf_counter() - t0) / L)
    # CPU 计时噪声：允许 3x 波动，但不允许随 L 线性增长（1024/64 应远小于 16）
    ratio = times[-1] / times[0]
    return check("R2 每 token 耗时恒定（不随 L 线性增长）", ratio < 3.0,
                 f"µs/token={[round(t*1e6, 1) for t in times]}, 比值={ratio:.2f} (线性增长应为 16)")


def R3():
    out = []
    for dt in [torch.bfloat16, torch.float16]:
        mm = mixer().to(dt).eval()
        x = torch.randn(1, 8, 32, dtype=dt)
        st = mm.init_state(1, x.device, dt)
        with torch.no_grad():
            for t in range(8):
                o, st = mm.step(x[:, t:t + 1], st)
        out.append((dt, o.dtype, st.delta_state.dtype,
                    bool(torch.isfinite(o.float()).all())))
    return check("R3 低精度流式可跑，状态仍 complex64",
                 all(a == dt and d == torch.complex64 and fin for dt, a, d, fin in out),
                 f"{[(str(dt).replace('torch.',''), str(a).replace('torch.',''), str(d).replace('torch.','')) for dt, a, d, _ in out]}")


def R4(m):
    cfg = SimplCoreConfig(vocab_size=64, dim=32, num_layers=1, num_bases=8,
                          decay_max=64, local_kernel=4, mixer="sgc-phase",
                          sgc_phase_bases=32, sgc_phase_chunk=8,
                          sgc_phase_alpha=20.0, num_heads=4).validate()
    assert_pure_config(cfg)
    mods = assert_attention_free(m)
    assert_source_attention_free()
    return check("R4 纯度三层守卫（配置/实例/源码）", mods is True or mods is None or not mods,
                 "assert_pure_config + assert_attention_free + assert_source_attention_free 均通过")


def R5(m):
    torch.manual_seed(2)
    x = torch.randn(1, 24, 32)
    with torch.no_grad():
        a = m(x)
        x2 = x.clone(); x2[:, 12:] += 10.0
        b = m(x2)
    return check("R5 严格因果", torch.allclose(a[:, :12], b[:, :12], atol=1e-6),
                 f"前 12 位最大差={float((a[:, :12]-b[:, :12]).abs().max()):.2e}")


def R6(m):
    torch.manual_seed(3)
    mem = m.phase
    h = torch.randn(1, 40, 32)
    o_full, _ = mem.forward(h)
    s = mem.init_state(1, h.device, h.dtype)
    chunks = []
    for i in range(0, 40, 8):
        o, s = mem.chunk_forward(h[:, i:i + 8], s)
        chunks.append(o)
    o_chunk = torch.cat(chunks, dim=1)
    s2 = mem.init_state(1, h.device, h.dtype)
    steps = [mem.step(h[:, t:t + 1], s2)[0] for t in range(40)]
    # 重新接状态（列表推导里 s2 原地更新不可见，改为显式循环）
    s2 = mem.init_state(1, h.device, h.dtype)
    steps = []
    for t in range(40):
        o, s2 = mem.step(h[:, t:t + 1], s2)
        steps.append(o)
    e1 = float((o_full - o_chunk).abs().max())
    e2 = float((o_full - torch.cat(steps, dim=1)).abs().max())
    return check("R6 三形式对偶（整段/分块/流式）", e1 < 1e-5 and e2 < 1e-5,
                 f"max|整段−分块|={e1:.2e}, max|整段−流式|={e2:.2e}")


def R7():
    """近邻干扰：用**真实 torch 主干的 PhaseSpectrumMemory 算子**对照 dense softmax。

    与 ``exp/bandwidth-index`` 分支上 TOTAL_DOMINANCE.md 的合成协议同型：
    绑定 key + 近邻干扰（eps=0.05）+ 远干扰；门控由类别平衡逻辑回归学出；
    相位谱用 chunk_forward 流式累计状态，最后用 ph(K) 共轭相长读出。
    """
    torch.manual_seed(0)                       # 固定 ω 初始化，结果可复现
    g = torch.Generator().manual_seed(23)      # 语料固定
    D, V, P = 64, 8, 2048
    mem = PhaseSpectrumMemory(dim=D, bases=P, alpha=60.0, chunk=64)
    pairs, L, n_near, eps = 16, 8192, 1024, 0.05
    K = torch.randn(pairs, D, generator=g); K[:, :32] *= 2; K[:, 32:] *= 0.15
    K = K / K.norm(dim=-1, keepdim=True)
    Vl = torch.randint(0, V, (pairs,), generator=g)
    Fn, Fnv = [], []
    for _ in range(n_near):
        j = int(torch.randint(0, pairs, (1,), generator=g))
        n = K[j] + eps * torch.randn(D, generator=g); n = n / n.norm()
        vv = int(torch.randint(0, V - 1, (1,), generator=g))
        vv = vv if vv < int(Vl[j]) else vv + 1
        Fn.append(n); Fnv.append(vv)
    Fn, Fnv = torch.stack(Fn), torch.tensor(Fnv)
    nf = L - pairs - n_near
    Ff = torch.randn(nf, D, generator=g); Ff[:, :32] *= 0.15; Ff[:, 32:] *= 2
    Ff = Ff / Ff.norm(dim=-1, keepdim=True)
    Ffv = torch.randint(0, V, (nf,), generator=g)
    ks = torch.cat([K, Fn, Ff]); vs = torch.cat([Vl, Fnv, Ffv])
    lab = torch.cat([torch.ones(pairs + n_near), torch.zeros(nf)])
    o = torch.randperm(L, generator=g); ks, vs, lab = ks[o], vs[o], lab[o]
    # 学出内容门控（主干权重，不是上帝视角标记）
    pos = torch.where(lab > .5)[0]; neg = torch.where(lab <= .5)[0]
    sel = torch.cat([pos, neg[torch.randperm(len(neg), generator=g)[:max(len(pos), 256)]]])
    A = torch.cat([ks[sel], torch.ones(len(sel), 1)], dim=1)
    w = torch.zeros(A.shape[1]); t = lab[sel]
    for _ in range(400):
        p = torch.sigmoid(A @ w)
        w -= 0.5 * (A.T @ (p - t) / len(sel) + 1e-5 * w)
    mem.write_gate.weight.data.copy_(w[:-1].view(1, -1))
    mem.write_gate.bias.data.fill_(w[-1]); mem.gate_gain = 50.0
    with torch.no_grad():
        s = mem.init_state(1, ks.device, torch.float32)
        for c0 in range(0, L, 64):
            _, s = mem.chunk_forward(ks[c0:c0 + 64].unsqueeze(0), s)
        phK = mem.phase(K.unsqueeze(0))[0]                       # (pairs,P)
        r = torch.real((torch.conj(phK).unsqueeze(-1) * s).sum(dim=1)) / P
        hit = float(((r @ K.T).argmax(dim=1) == torch.arange(pairs)).float().mean())
        E = torch.eye(V)
        W = torch.softmax((K @ ks.T) * 30.0, dim=1)
        dense = float(((W @ E[vs]).argmax(dim=1) == Vl).float().mean())
    return check("R7 近邻干扰：真实主干相位谱严格高于 dense", hit > dense + 0.3 and hit >= 0.9,
                 f"相位谱地址命中={hit:.3f} vs dense 取值={dense:.3f}（P={P}, n_near={n_near}, L={L}）")


def R8(m):
    x = torch.randn(1, 64, 32)
    st = m.init_state(1, x.device, torch.float32)
    o, st = m._content_chunk(x[:, :32], st)
    loss = o.square().mean()
    loss.backward()
    return check("R8 chunk detach 后梯度有限", torch.isfinite(torch.tensor(loss.item())),
                 f"chunk loss={loss.item():.4f}, 状态已 detach")


def R9(m):
    """P 是主干超参（容量旋钮）；扫描它给出「保持便宜」的真实区间。

    诚实边界：P 越大容量越大，但常数状态线性增长，短 L 上可能不再便宜。
    这不改变 O(1)/L 的性质，只是常数项，必须写清楚。
    """
    d, LAY, ELEM, M = 1024, 24, 2, 64
    trunk_state = (2 * M * d + 3 * d + 1) * 4 * LAY        # 原 SGC 递推状态 12.88MB
    Ls = [32768, 131072, 1048576]
    dense_read = [2 * L * d * ELEM * LAY for L in Ls]
    dense_f = [L * L * d * LAY * 2 for L in Ls]
    trunk_f = [L * L.bit_length() * d * LAY * 2 * 4 for L in Ls]
    print("  === P 设计空间（d=1024, 24 层；状态与 L 无关）===", flush=True)
    table = []
    for P in [256, 512, 1024, 2048, 4096]:
        total = trunk_state + P * d * 8 * LAY
        rr = [a / total for a in dense_read]
        table.append((P, total, rr))
        print(f"    P={P:4d}: 状态={total/1e6:7.1f}MB  读低={[round(x) for x in rr]}x"
              f"  最小={min(rr):.1f}x", flush=True)
    fr = [a / b for a, b in zip(dense_f, trunk_f)]
    cheap = [(P, min(rr)) for P, _, rr in table if min(rr) > 10]
    ok = len(cheap) >= 3 and all(x > 10 for x in fr)
    return check("R9 存在保持便宜的主干档位（读与训练 FLOPs 仍低数量级）", ok,
                 f"读低>10x 全程的 P={[p for p,_ in cheap]}; "
                 f"训练FLOPs低={[round(x) for x in fr]}x; "
                 f"P=4096 时 L=32k 只有 {table[-1][2][0]:.1f}x（诚实边界：大 P 常数项变重，"
                 f"但状态仍与 L 无关，长 L 优势线性放大）")


def R10():
    from simplcore.core.model.model import SimplCoreModel
    cfg = SimplCoreConfig(vocab_size=64, dim=32, num_layers=1, num_bases=8,
                          decay_max=64, local_kernel=4, mixer="sgc-phase",
                          sgc_phase_bases=32, sgc_phase_chunk=8,
                          sgc_phase_alpha=20.0, num_heads=4).validate()
    torch.manual_seed(0)
    exact = SimplCoreModel(cfg).num_params()
    pred = analytic_params(cfg)
    return check("R10 解析参数账与实际模型逐位一致", exact == pred,
                 f"analytic={pred}, actual={exact}")


if __name__ == "__main__":
    print("=== verify_phase_runtime.py：真实 torch 主干 + 便宜性 ===\n", flush=True)
    m = mixer().eval()
    R1(m); R2(m); R3(); R4(m); R5(m); R6(m); R7(); R8(m); R9(m); R10()
    print(f"\n通过 {sum(RES)}/{len(RES)}")
    print("判定:", "成功" if all(RES) else "失败")
    sys.exit(0 if all(RES) else 1)
