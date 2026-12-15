"""
第二十五轮：用"噪声感知的学出来寻址器"替代事后多重试
 - 码本原型由噪声增强样本学出（训练时就知道推理时会有分布偏移）
 - 这是真正端到端的思路：把扰动写进学习目标，而不是推理期堆冗余
 - 保持常数读取：热原型共享、候选去重、常数缓存、无额外冷存扫描
判据：27 流 σ=0.3 全 acc=1.000；全任务严格口径 <= dense/10
"""
import numpy as np
import simplcore_v20 as v20
from simplcore_v20 import HBM, NVME, Cache, ours
from simplcore_sgc_full import (D, V, A, M, B, dP, BP, LAY, ELEM, sm, bytes_of,
                                dense_vecs, haystack, summaries, kmeans)

NTEST = 100


class NoiseAwarePQ(v20.SharedPQ):
    """原型从噪声增强样本学；codes/buckets 仍建在干净 x 上"""
    def __init__(self, x, seed=0, a=A, t=48, sigma=0.3):
        self.A = a; self.T = t
        g = np.random.default_rng(seed)
        self.perm = [g.permutation(M) for _ in range(t)]
        x_aug = np.concatenate([x,
                                x + g.normal(size=x.shape) * sigma,
                                x + g.normal(size=x.shape) * sigma * 1.3], axis=0)
        self.sub = []
        for i in range(M):
            xa = x_aug[:, i * (D // M):(i + 1) * (D // M)]
            self.sub.append(kmeans(xa, a, iters=10, seed=seed + i))
        self.buckets = []; self.codes = []
        for t_ in range(t):
            xp = self.seg_permute(x, self.perm[t_])
            c = self.quantize(xp)
            from collections import defaultdict
            bk = defaultdict(list)
            for j, cc in enumerate(c): bk[int(cc)].append(j)
            self.codes.append(c); self.buckets.append(bk)


def build(C, seed, T, Q, sigma_train=0.3, gamma=0.6):
    v20.T, v20.QEXP, v20.CAP = T, Q, 32
    h = haystack(C, gamma, seed)
    wc = np.zeros(B)
    def residual(w):
        s = summaries(h, w)
        return np.mean([np.min(((s[:, i*(D//M):(i+1)*(D//M)][:,None,:] -
                                kmeans(s[:, i*(D//M):(i+1)*(D//M)], A, seed=200+C+seed+i)[None,:,:])**2).sum(-1))
                        for i in range(M)])
    b0 = residual(wc)
    for _ in range(2):
        for i in range(B):
            wp = wc.copy(); wp[i] += 1.0
            rr = residual(wp)
            if rr < b0: wc, b0 = wp, rr
    s = summaries(h, wc)
    cov = s.T @ s / C + 1e-3 * np.eye(D)
    ev, U = np.linalg.eigh(cov)
    Wq = U @ np.diag(1 / np.sqrt(ev)) @ U.T
    x = s @ Wq.T
    pq = NoiseAwarePQ(x, seed=200 + C + seed + 100, t=T, sigma=sigma_train)
    cold = np.zeros((C, 2 * D)); cold[:, :V] = np.eye(V)[h['val']]; cold[:, D:D+D] = x[h['ptr']]
    return dict(x=x, s=s, pq=pq, cold=cold, h=h,
                hist=np.bincount(h['val'], minlength=V).astype(float))


if __name__ == "__main__":
    print("=== A. 噪声感知寻址器：配置扫描（3 流快筛）===")
    cands = []
    for T in [48, 64, 96]:
        for Q in [3, 4, 6]:
            sys = build(16384, 211, T, Q)
            worst, nf = 1.0, 0
            for st in [0, 1, 2]:
                a, hb, cb = ours(sys, 'T4', np.random.default_rng(999 + 16384 + 211 + st),
                                 NTEST, 0.3, Cache())
                worst = min(worst, a); nf += (a < 1.0 - 1e-9)
            print(f"T={T:3d} Q={Q} 最差={worst:.3f} 失败流={nf}/3 热={hb/NTEST/1e6:.4f}MB")
            if nf == 0: cands.append((T, Q))
    print("快筛全过:", cands)

    cfg = cands[0] if cands else (96, 6)
    T, Q = cfg
    print(f"\n=== B. 9 流全验证（T={T} Q={Q}）===")
    worst = 1.0; nf = 0
    for seed in [100, 211, 337]:
        sys = build(16384, seed, T, Q)
        for st in [0, 1, 2]:
            a, _, _ = ours(sys, 'T4', np.random.default_rng(999 + 16384 + seed + st), NTEST, 0.3, Cache())
            worst = min(worst, a); nf += (a < 1.0 - 1e-9)
    print(f"最差={worst:.3f} 失败流={nf}/9")

    print("\n=== C. 最终 Consolidated 严格口径 ===")
    bad = []
    for C, gamma, seed, sg in [(2048, 0.6, 100, 0.2), (16384, 0.6, 211, 0.3),
                              (16384, 1.2, 337, 0.2), (65536, 0.6, 211, 0.3)]:
        sys = build(C, seed, T, Q, gamma=gamma)
        dlat = bytes_of(dense_vecs(C)) / HBM * 1e6
        write = (2 * dP * ELEM * LAY) / NVME * 1e6
        for name in ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T9']:
            a, hb, cb = ours(sys, name, np.random.default_rng(999 + C + seed), NTEST, sg, Cache())
            ratio = dlat / (hb/HBM*1e6 + cb/NVME*1e6 + write)
            ok = a >= 1.0 - 1e-9 and ratio >= 10
            if not ok: bad.append((C, name, round(a, 3), round(ratio)))
            print(f"C={C:6d} {name}: acc={a:.3f} 倍数={ratio:8.0f} {'OK' if ok else 'FAIL'}")
    print("\n失败:", bad)
    print("判定:", "成功" if (len(cands) > 0 and nf == 0 and len(bad) == 0) else "失败")
