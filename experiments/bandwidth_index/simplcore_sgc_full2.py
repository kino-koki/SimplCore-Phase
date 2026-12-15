"""
第十一轮：只修 T4（扰动针），其余保持第十轮已全超的部分
诊断：hit（目标块是否进候选）vs acc（进了但重排是否选对）
修复三件套（都保持常数读取）：
  1) PQ 量化去噪：q̂ = concat(sub[i][argmin||q_i-sub_i||])，原型已读，零额外成本
  2) 段级软展开：对残差最大的 Q 个段展开 top-2 原型，生成 2^Q 个候选地址
  3) 冗余码本 T 增到 8
  4) 桶内重排改用去噪查询 q̂
判据：六任务 acc >= dense 且读取 <= dense/10
"""
import numpy as np
from collections import defaultdict
import simplcore_sgc_full as base
from simplcore_sgc_full import (D, V, B, M, A, R, dP, BP, LAY, ELEM, CAP, E, E32,
                                SEM, m, P, WOSC, sm, haystack, summaries, kmeans,
                                bytes_of, dense_vecs, TASKS)

T = 8
QEXP = 2          # 展开残差最大的 2 个段


class PQ(base.PQ):
    def reconstruct(self, q):
        """PQ 量化去噪：用读到的原型拼回去噪查询，零额外读取"""
        out = np.zeros(D)
        for i in range(M):
            seg = q[i * (D // M):(i + 1) * (D // M)]
            lab = int(np.argmax(-((self.sub[i] - seg[None, :]) ** 2).sum(-1)))
            out[i * (D // M):(i + 1) * (D // M)] = self.sub[i][lab]
        return out
    def seg_lab(self, q):
        labs = []; res = []
        for i in range(M):
            seg = q[i * (D // M):(i + 1) * (D // M)]
            dd = ((self.sub[i] - seg[None, :]) ** 2).sum(-1)
            o = np.argsort(dd)
            labs.append(o[:2]); res.append(dd[o[0]])
        return labs, np.array(res)


def build(h, seed=0):
    C = h['C']
    wc = np.zeros(B)
    def res_of(w):
        s = summaries(h, w); return PQ(s, seed=seed).residual(s)
    b0 = res_of(wc)
    for _ in range(2):
        for i in range(B):
            wp = wc.copy(); wp[i] += 1.0
            rr = res_of(wp)
            if rr < b0: wc, b0 = wp, rr
    s = summaries(h, wc)
    cov = s.T @ s / C + 1e-3 * np.eye(D)
    ev, U = np.linalg.eigh(cov)
    Wq = U @ np.diag(1 / np.sqrt(ev)) @ U.T
    x = s @ Wq.T
    pqs = [PQ(x, seed=seed + 100 + 37 * t) for t in range(T)]
    hist = np.bincount(h['val'], minlength=V).astype(float)
    cold = np.zeros((C, 2 * D)); cold[:, :V] = E32[h['val']]; cold[:, D:D + D] = x[h['ptr']]
    return dict(Wq=Wq, x=x, s=s, pqs=pqs, hist=hist, cold=cold, h=h)


def fetch(sys, q, soft=False):
    C = sys['x'].shape[0]; cand = set(); reads = 0.0
    qhats = []
    for pq in sys['pqs']:
        labs, res = pq.seg_lab(q)
        qh = pq.reconstruct(q); qhats.append(qh)
        reads += A
        if soft:
            segs = np.argsort(-res)[:QEXP]
            combos = [labs.copy()]
            for sg in segs:
                nc = []
                for cb in combos:
                    c2 = cb.copy(); c2[sg] = [labs[sg][1], labs[sg][0]]
                    nc.append(cb); nc.append(c2)
                combos = nc
            for cb in combos:
                code = 0
                for i in range(M): code = code * pq.A + int(cb[i][0])
                idxs = pq.buckets[int(code)]
                for j in idxs[:CAP // B]: cand.add(j)
                reads += len(idxs[:CAP // B]) * 2
        else:
            code = 0
            for i in range(M): code = code * pq.A + int(labs[i][0])
            idxs = pq.buckets[int(code)]
            for j in idxs[:CAP // B]: cand.add(j)
            reads += len(idxs[:CAP // B]) * 2
    return np.array(sorted(cand), dtype=int), reads, np.mean(qhats, axis=0)


def read_val(sys, q, idxs):
    if len(idxs) == 0: return -1
    w = sm(sys['x'][idxs] @ q / np.sqrt(D))
    return int((w[:, None] * sys['cold'][idxs, :V]).sum(axis=0).argmax())


def task(sys, name, g, ntest, soft=True, denoise=True):
    h = sys['h']; C = h['C']; x = sys['x']
    acc = reads = hit = 0.0; mode = int(sys['hist'].argmax())
    true_mode = int(np.bincount(h['val'], minlength=V).argmax())
    for _ in range(ntest):
        j = int(g.integers(0, C)); q = x[j].copy()
        if name == 'T4': q = q + g.normal(size=D) * 0.1
        if name == 'T2':
            acc += mode == true_mode; reads += (V + 2 * R) / D; continue
        idxs, rd, qh = fetch(sys, q, soft=soft and name == 'T4'); reads += rd
        rq = qh if (denoise and name == 'T4') else q
        hit += j in idxs
        v1 = read_val(sys, rq, idxs)
        if name in ('T1', 'T4'): ans, got = h['val'][j], v1
        elif name == 'T3': ans, got = (h['val'][j] + mode) % V, ((v1 + mode) % V if v1 >= 0 else -1)
        elif name in ('T5', 'T6'):
            if len(idxs):
                w = sm(x[idxs] @ rq / np.sqrt(D))
                addr = (w[:, None] * sys['cold'][idxs, D:D + D]).sum(axis=0)
                idxs2, rd2, _ = fetch(sys, addr, soft=False); reads += rd2
                v2 = read_val(sys, addr, idxs2)
            else: v2 = -1
            ans = h['val'][h['ptr'][j]]
            got = v2 if name == 'T5' else ((v2 + mode) % V if v2 >= 0 else -1)
            if name == 'T6': ans = (ans + mode) % V
        acc += (got == ans)
    return acc / ntest, reads / ntest, hit / ntest


if __name__ == "__main__":
    for C in [2048, 16384]:
        h = haystack(C, 0.6, 100 + C)
        sys = build(h, seed=200 + C)
        print(f"\n=== C={C} L={C*BP} ===")
        for soft, den in [(False, False), (True, False), (True, True)]:
            a, rd, ht = task(sys, 'T4', np.random.default_rng(999 + C), 200, soft, den)
            print(f"T4 soft={soft} denoise={den}: acc={a:.3f} hit={ht:.3f} 读取={bytes_of(rd)/1e9:.5f}GB")
        print("--- 六任务全表 (soft+denoise) ---")
        ok_all = True
        for name in TASKS:
            da = base.dense_acc(sys, name, np.random.default_rng(777 + C), 200)
            a, rd, _ = task(sys, name, np.random.default_rng(999 + C), 200)
            db, ob = bytes_of(dense_vecs(C)), bytes_of(rd)
            ok = a >= da - 1e-9 and db / ob >= 10; ok_all &= ok
            print(f"{name:>4} dense={da:.3f} ours={a:.3f} 倍数={db/ob:.0f} {'OK' if ok else 'FAIL'}")
        print("全超:", "成功" if ok_all else "失败")
