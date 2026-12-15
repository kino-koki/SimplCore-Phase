"""
第二十九轮：把此前最关键的隐含前提拆掉做诚实检验
此前设置里 q = x_j（目标块表示本身），等于给寻址器上帝视角。
本轮：查询来自"提示"经主干 O(1) 状态 + 未知正交投影 U：
    q = U · x_j + σ·ε
索引仍建在 x 上。要赢，必须靠少量 (提示, 目标) 配对稠密监督
学出 Wq ≈ U^{-1}（这正是原提案"训练时稠密、推理时稀疏"的核心赌注）。
检验：① 学出来的寻址器能否把查询对齐回索引空间 ② 对齐后稀疏地址是否仍精确
③ 极端噪声 + 多规模 + 严格口径是否仍全超
"""
import numpy as np
import simplcore_v20 as v20
from simplcore_v20 import HBM, NVME, Cache, ours
from simplcore_sgc_full import (D, V, A, M, dP, BP, LAY, ELEM, sm, bytes_of,
                                dense_vecs, haystack)
from simplcore_v27 import build

NTEST = 100


def rand_orth(seed, dim=D):
    g = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(g.normal(size=(dim, dim)))
    return Q


def learn_addresser(sys, U, seed, pairs=2000, steps=300, lr=0.01):
    """稠密教师蒸馏：学 Wq 使 softmax(x @ Wq·q) 命中目标块"""
    g = np.random.default_rng(seed)
    x = sys['x']; C = len(x)
    W = np.eye(D)
    om = np.zeros_like(W); ov = np.zeros_like(W); t = 0
    idx = g.integers(0, C, size=pairs)
    qb = (U @ x[idx].T).T                       # 提示侧查询（未被投影回索引空间）
    for step in range(steps):
        G = np.zeros_like(W)
        bs = 32
        sel = g.integers(0, pairs, size=bs)
        for ii in sel:
            q = W @ qb[ii]
            sc = x @ q / np.sqrt(D)
            p = sm(sc, 0.1)
            y = np.zeros(C); y[idx[ii]] = 1
            dq = x.T @ (p - y) / np.sqrt(D)
            G += np.outer(dq, qb[ii]) / bs
        t += 1
        om = 0.9 * om + 0.1 * G; ov = 0.999 * ov + 0.001 * G * G
        W -= lr * (om / (1 - 0.9 ** t)) / (np.sqrt(ov / (1 - 0.999 ** t)) + 1e-8)
    return W


def align_score(sys, U, W):
    """对齐质量：W·U 与单位阵的接近程度 + 稠密命中率"""
    x = sys['x']; C = len(x)
    g = np.random.default_rng(4242)
    hit = 0.0
    for j in g.integers(0, C, size=200):
        q = W @ (U @ x[j])
        hit += (x @ q / np.sqrt(D)).argmax() == j
    return hit / 200, float(np.linalg.norm(W @ U - np.eye(D)) / np.sqrt(D))


def ours_prompt(sys, W, U, name, g, ntest, sigma, cache):
    """用学出来的寻址器把提示查询投影回索引空间，再走完全便宜的稀疏取回"""
    h = sys['h']; C = h['C']; x = sys['x']; cold = sys['cold']
    acc = hot = cb = 0.0; mode = int(sys['hist'].argmax())
    for _ in range(ntest):
        j = int(g.integers(0, C))
        q0 = U @ x[j] + (g.normal(size=D) * sigma if name == 'T4' else 0)
        q = W @ q0
        if name == 'T2':
            acc += int(sys['hist'].argmax()) == int(np.bincount(h['val'], minlength=V).argmax()); continue
        hops = 2 if name in ('T5', 'T6') else (3 if name == 'T7' else 1)
        vv = -1
        for hop in range(hops):
            ii, qh, hb, cc = v20.fetch(sys, q, cache, soft=(name == 'T4' and hop == 0))
            hot += hb; cb += cc
            if hop == hops - 1:
                vv = v20.sharp_read(sys, cache, qh, ii); break
            if len(ii) == 0: break
            w = sm(x[ii] @ qh / np.sqrt(D), 0.05)
            q = (w[:, None] * np.array([cache.get(sys, int(k), [0], [0])[D:D+D] for k in ii])).sum(axis=0)
        tgt = j
        for _ in range(hops - 1): tgt = h['ptr'][tgt]
        ans = h['val'][tgt]
        if name in ('T3', 'T6', 'T9'): ans = (ans + mode) % V; vv = (vv + mode) % V if vv >= 0 else -1
        acc += (vv == ans)
    return acc / ntest, hot / ntest, cb / ntest


if __name__ == "__main__":
    v20.T, v20.QEXP, v20.CAP = 128, 3, 32
    print("=== A. 学出来的寻址器：能否把提示查询对齐回索引空间 ===")
    for C in [2048, 16384]:
        sys = build(C, 211, 128, 3)
        U = rand_orth(700 + C)
        for pairs in [500, 2000, 8000]:
            W = learn_addresser(sys, U, 800 + C, pairs=pairs, steps=200)
            hit, dev = align_score(sys, U, W)
            print(f"C={C:6d} 配对={pairs:5d} 稠密命中={hit:.3f} 对齐偏差={dev:.3f}")
    print("\n=== B. 对齐后稀疏取回（σ=0.3，多任务，严格口径）===")
    bad = []
    for C, gamma, seed in [(2048, 0.6, 100), (16384, 0.6, 211), (16384, 1.2, 337), (65536, 0.6, 211)]:
        sys = build(C, seed, 128, 3, gamma)
        U = rand_orth(700 + C)
        W = learn_addresser(sys, U, 800 + C, pairs=4000, steps=250)
        hit, dev = align_score(sys, U, W)
        dlat = bytes_of(dense_vecs(C)) / HBM * 1e6
        write = (2 * dP * ELEM * LAY) / NVME * 1e6
        print(f"\nC={C} L={C*BP} 稠密命中={hit:.3f} 偏差={dev:.3f}")
        for name in ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T9']:
            a, hb, cc = ours_prompt(sys, W, U, name, np.random.default_rng(999 + C + seed),
                                    NTEST, 0.3, Cache())
            ratio = dlat / (hb/HBM*1e6 + cc/NVME*1e6 + write)
            ok = a >= 1.0 - 1e-9 and ratio >= 10
            if not ok: bad.append((C, name, round(a, 3), round(ratio)))
            print(f"  {name}: acc={a:.3f} 倍数={ratio:8.0f} {'OK' if ok else 'FAIL'}")
    print("\n失败:", bad)
    print("判定:", "成功" if len(bad) == 0 else "失败")
