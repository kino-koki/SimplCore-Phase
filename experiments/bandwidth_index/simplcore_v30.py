"""
第三十轮：第二十九轮暴露了关键事实 —— 稠密 CE 蒸馏学到的是"可分"而非"对齐"
（稠密命中 1.000，W·U 偏差 0.9，硬地址全失效）。
改用配对回归：训练时稠密教师给出 (提示查询 q_b, 目标块表示 x_j) 配对，
最小二乘学 W ≈ U^{-1}，把查询真正放回索引空间的度量位置。
这是线性的、O(d²)、一次性，训练侧仍完全便宜；推理侧完全不变。
判据：诚实设置（查询来自提示经未知投影）下全任务全超 + 严格口径
"""
import numpy as np
import simplcore_v20 as v20
from simplcore_v20 import HBM, NVME, Cache
from simplcore_sgc_full import (D, V, dP, BP, LAY, ELEM, bytes_of, dense_vecs, haystack)
from simplcore_v27 import build
from simplcore_v29 import rand_orth, align_score, ours_prompt

NTEST = 100


def learn_by_pairs(sys, U, seed, pairs=256):
    """最小二乘对齐：W = argmin ||W·(U x_j) - x_j||²"""
    g = np.random.default_rng(seed)
    x = sys['x']; C = len(x)
    idx = g.integers(0, C, size=pairs)
    Qb = (U @ x[idx].T).T                    # (pairs,D) 提示侧查询
    X = x[idx]                               # (pairs,D) 稠密教师给的目标表示
    W = np.linalg.solve(Qb.T @ Qb + 1e-3 * np.eye(D), Qb.T @ X).T
    return W


if __name__ == "__main__":
    v20.T, v20.QEXP, v20.CAP = 128, 3, 32
    print("=== A. 配对回归：对齐质量 vs 配对数 ===")
    for C in [2048, 16384, 65536]:
        sys = build(C, 211, 128, 3); U = rand_orth(700 + C)
        for pairs in [64, 128, 256, 512]:
            W = learn_by_pairs(sys, U, 800 + C, pairs)
            hit, dev = align_score(sys, U, W)
            print(f"C={C:6d} 配对={pairs:4d} 稠密命中={hit:.3f} 对齐偏差={dev:.4f}")

    print("\n=== B. 诚实设置全任务（σ=0.3，严格口径，含写入摊还）===")
    bad = []
    for C, gamma, seed in [(2048, 0.6, 100), (16384, 0.6, 211), (16384, 1.2, 337), (65536, 0.6, 211)]:
        sys = build(C, seed, 128, 3, gamma)
        U = rand_orth(700 + C)
        W = learn_by_pairs(sys, U, 800 + C, pairs=256)
        hit, dev = align_score(sys, U, W)
        dlat = bytes_of(dense_vecs(C)) / HBM * 1e6
        write = (2 * dP * ELEM * LAY) / NVME * 1e6
        print(f"\nC={C} L={C*BP} 稠密命中={hit:.3f} 偏差={dev:.4f}")
        for name in ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T9']:
            a, hb, cc = ours_prompt(sys, W, U, name, np.random.default_rng(999 + C + seed),
                                    NTEST, 0.3, Cache())
            ratio = dlat / (hb/HBM*1e6 + cc/NVME*1e6 + write)
            ok = a >= 1.0 - 1e-9 and ratio >= 10
            if not ok: bad.append((C, name, round(a, 3), round(ratio)))
            print(f"  {name}: acc={a:.3f} 倍数={ratio:8.0f} {'OK' if ok else 'FAIL'}")

    print("\n=== C. 对齐误差随主干漂移（U 上加扰动）的鲁棒性 ===")
    sys = build(16384, 211, 128, 3); U = rand_orth(707)
    W = learn_by_pairs(sys, U, 808, 256)
    g = np.random.default_rng(31337)
    for e in [0.0, 0.02, 0.05, 0.1]:
        U2 = U + g.normal(size=U.shape) * e
        vals = [ours_prompt(sys, W, U2, 'T1', np.random.default_rng(999 + int(e*1000)), 100, 0.0, Cache())[0],
                ours_prompt(sys, W, U2, 'T4', np.random.default_rng(999 + int(e*1000)), 100, 0.3, Cache())[0]]
        print(f"漂移={e:.2f} T1={vals[0]:.3f} T4={vals[1]:.3f}")
        if min(vals) < 1.0 - 1e-9: bad.append(('drift', e, np.round(vals, 3).tolist()))
    print("\n失败:", bad)
    print("判定:", "成功" if len(bad) == 0 else "失败")
