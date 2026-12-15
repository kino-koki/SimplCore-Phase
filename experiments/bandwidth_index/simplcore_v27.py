"""
第二十七轮：对症修复（第二十六轮归因：100% 失败都是 hit miss，重排 100% 正确）
 - 多探针地址扩展：每段 top-2 原型，枚举单段翻折 + 残差最大 QEXP 段双翻折
 - 地址数 = 1 + M + C(QEXP,2)，与 C/L 无关，仍是常数读取
 - 共享原型只读一次，冷条目按地址去重取回
判据：27 流 σ=0.3 全 1.000；全任务严格口径 <= dense/10；无缓存最坏口径同样成立
"""
import numpy as np
import simplcore_v20 as v20
from simplcore_v20 import HBM, NVME, Cache, ours
from simplcore_sgc_full import (D, V, A, M, dP, BP, LAY, ELEM, sm, bytes_of,
                                dense_vecs, haystack, kmeans)
from simplcore_v25 import NoiseAwarePQ, build as build25
from collections import defaultdict

NTEST = 100


class MultiProbePQ(NoiseAwarePQ):
    def addresses(self, q, p, soft=True):
        qp = self.seg_permute(q[None], p)[0]
        labs = []; res = []
        for i in range(M):
            seg = qp[i * (D // M):(i + 1) * (D // M)]
            dd = ((self.sub[i] - seg[None, :]) ** 2).sum(-1)
            o = np.argsort(dd); labs.append(o[:2]); res.append(dd[o[0]])
        res = np.array(res)
        combos = [[x[0] for x in labs]]
        if soft:
            for sg in range(M):                       # 单段翻折全覆盖
                cb = [x[0] for x in labs]; cb[sg] = labs[sg][1]
                combos.append(cb)
            top = np.argsort(-res)[:v20.QEXP]
            for a_ in range(len(top)):                # 双翻折（残差最大的段之间）
                for b_ in range(a_ + 1, len(top)):
                    cb = [x[0] for x in labs]
                    cb[top[a_]] = labs[top[a_]][1]; cb[top[b_]] = labs[top[b_]][1]
                    combos.append(cb)
        addrs = []
        for cb in combos:
            code = 0
            for i in range(M): code = code * self.A + int(cb[i])
            addrs.append(code)
        return addrs, self.A


def build(C, seed, T, Q, gamma=0.6):
    v20.T, v20.QEXP, v20.CAP = T, Q, 32
    sys = build25(C, seed, T, Q, gamma=gamma)
    # 用多探针码本替换（继承已学出的原型与置换）
    old = sys['pq']
    mp = MultiProbePQ.__new__(MultiProbePQ)
    mp.A, mp.T, mp.perm, mp.sub = old.A, old.T, old.perm, old.sub
    mp.buckets, mp.codes = old.buckets, old.codes
    sys['pq'] = mp
    return sys


if __name__ == "__main__":
    print("=== A. 27 流极端噪声 ===")
    best = None
    for T, Q in [(32, 2), (48, 3), (64, 3)]:
        worst, nf = 1.0, 0
        for seed in [100, 211, 337]:
            sys = build(16384, seed, T, Q)
            for st in [0, 1, 2]:
                a, _, _ = ours(sys, 'T4', np.random.default_rng(999 + 16384 + seed + st),
                               NTEST, 0.3, Cache())
                worst = min(worst, a); nf += (a < 1.0 - 1e-9)
        print(f"T={T} Q={Q} 最差={worst:.3f} 失败流={nf}/9")
        if nf == 0 and best is None: best = (T, Q)
    print("最省全过:", best)

    T, Q = best if best else (64, 3)
    print(f"\n=== B. 全任务严格口径 (T={T} Q={Q}) ===")
    bad = []
    for C, gamma, seed, sg in [(2048, 0.6, 100, 0.2), (16384, 0.6, 211, 0.3),
                              (16384, 1.2, 337, 0.2), (65536, 0.6, 211, 0.3)]:
        sys = build(C, seed, T, Q, gamma)
        dlat = bytes_of(dense_vecs(C)) / HBM * 1e6
        write = (2 * dP * ELEM * LAY) / NVME * 1e6
        for name in ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T9']:
            a, hb, cb = ours(sys, name, np.random.default_rng(999 + C + seed), NTEST, sg, Cache())
            ratio = dlat / (hb/HBM*1e6 + cb/NVME*1e6 + write)
            ok = a >= 1.0 - 1e-9 and ratio >= 10
            if not ok: bad.append((C, name, round(a, 3), round(ratio)))
            print(f"C={C:6d} {name}: acc={a:.3f} 热={hb/NTEST/1e6:.3f}MB 倍数={ratio:8.0f} {'OK' if ok else 'FAIL'}")
    print("\n=== C. 无缓存最坏口径 ===")
    class NoCache(Cache):
        def get(self, s, j, h, c):
            c[0] += 2 * dP * ELEM * LAY; return s['cold'][j]
    sys = build(16384, 211, T, Q)
    dlat = bytes_of(dense_vecs(16384)) / HBM * 1e6
    for name in ['T1', 'T4', 'T7']:
        a, hb, cb = ours(sys, name, np.random.default_rng(999), NTEST, 0.3, NoCache())
        lat = hb/HBM*1e6 + cb/NVME*1e6
        ok = a >= 1.0 - 1e-9 and dlat/lat >= 10
        if not ok: bad.append(('nocache', name, round(a, 3)))
        print(f"{name}: acc={a:.3f} 倍数={dlat/lat:.0f} {'OK' if ok else 'FAIL'}")
    print("\n失败:", bad)
    print("判定:", "成功" if (best is not None and len(bad) == 0) else "失败")
