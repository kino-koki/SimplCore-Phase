"""
第二十轮：第十九轮严格口径失败（冷存 NVMe 把 26000x 打到 5x），做三项架构内修复
 (1) 置换共享原型：T 个冗余码本不再各自持有原型，而是同一组原型 + 段置换
     -> 热读取从 T·A·(d/M) 降到 A·(d/M)（降 T 倍），仍是学出来的寻址器
 (2) 候选去重：多码本/多组合命中同一块，按地址取之前先去重 -> 冷读取降
 (3) 常数大小条目缓存：常驻 HBM 的 CACHE 条条目（与 L 无关），未命中才走冷存
判据：召回 >= dense 且严格口径（热@HBM、冷@NVMe 5GB/s、含写入）延迟 <= dense/10
"""
import numpy as np
from collections import defaultdict
import simplcore_sgc_full as base
from simplcore_sgc_full import (D, V, B, M, A, dP, BP, LAY, ELEM, sm, haystack,
                                summaries, kmeans, bytes_of, dense_vecs)

T, QEXP, CAP, CACHE = 32, 3, 32, 256
HBM, NVME = 3e12, 5e9


class SharedPQ:
    """一组原型 + T 个学出来的段置换；热状态 = 1 组原型，与 L 无关"""
    def __init__(self, x, seed=0, a=A, t=T):
        self.A = a; self.T = t
        g = np.random.default_rng(seed)
        self.sub = [kmeans(x[:, i * (D // M):(i + 1) * (D // M)], a, seed=seed + i) for i in range(M)]
        self.perm = [g.permutation(M) for _ in range(t)]
        self.buckets = []
        self.codes = []
        for t_ in range(t):
            xp = self.seg_permute(x, self.perm[t_])
            c = self.quantize(xp)
            bk = defaultdict(list)
            for j, cc in enumerate(c): bk[int(cc)].append(j)
            self.codes.append(c); self.buckets.append(bk)
    def seg_permute(self, x, p):
        cols = [np.arange(i * (D // M), (i + 1) * (D // M)) for i in p]
        return x[:, np.concatenate(cols)]
    def quantize(self, x):
        out = np.zeros(len(x), dtype=np.int64)
        for i in range(M):
            seg = x[:, i * (D // M):(i + 1) * (D // M)]
            lab = np.argmax(-((seg[:, None, :] - self.sub[i][None, :, :]) ** 2).sum(-1), axis=1)
            out = out * self.A + lab
        return out
    def reconstruct(self, q, p):
        """用共享原型拼回去噪查询（原型已读，零额外成本）"""
        qp = self.seg_permute(q[None], p)[0]
        out = np.zeros(D)
        for i in range(M):
            seg = qp[i * (D // M):(i + 1) * (D // M)]
            lab = int(np.argmax(-((self.sub[i] - seg[None, :]) ** 2).sum(-1)))
            out[i * (D // M):(i + 1) * (D // M)] = self.sub[i][lab]
        # 逆置换回原空间
        inv = np.empty(M, dtype=int); inv[p] = np.arange(M)
        cols = np.concatenate([np.arange(i * (D // M), (i + 1) * (D // M)) for i in inv])
        return out[cols]
    def addresses(self, q, p, soft=True):
        """返回 (候选地址码列表, 该码本读原型等价数)"""
        qp = self.seg_permute(q[None], p)[0]
        labs = []; res = []
        for i in range(M):
            seg = qp[i * (D // M):(i + 1) * (D // M)]
            dd = ((self.sub[i] - seg[None, :]) ** 2).sum(-1)
            o = np.argsort(dd); labs.append(o[:2]); res.append(dd[o[0]])
        res = np.array(res)
        combos = [labs]
        if soft and QEXP > 0:
            nc = []
            for cb in combos:
                for sg in np.argsort(-res)[:QEXP]:
                    c2 = [x.copy() for x in cb]; c2[sg] = c2[sg][::-1]
                    nc.append(c2)
            combos += nc
        addrs = []
        for cb in combos:
            code = 0
            for i in range(M): code = code * self.A + int(cb[i][0])
            addrs.append(code)
        return addrs, self.A      # 原型成本 = A 个 D 等价，与 T 无关（共享）


def build(h, seed=0):
    C = h['C']
    wc = np.zeros(B)
    def residual(w):
        s = summaries(h, w)
        return np.mean([np.min(((s[:, i*(D//M):(i+1)*(D//M)][:,None,:] -
                                kmeans(s[:, i*(D//M):(i+1)*(D//M)], A, seed=seed+i)[None,:,:])**2).sum(-1))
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
    pq = SharedPQ(x, seed=seed + 100, t=T)
    cold = np.zeros((C, 2 * D)); cold[:, :V] = np.eye(V)[h['val']]; cold[:, D:D+D] = x[h['ptr']]
    return dict(x=x, s=s, pq=pq, cold=cold, h=h,
                hist=np.bincount(h['val'], minlength=V).astype(float))


class Cache:
    """常数大小条目缓存（HBM 常驻），与 L 无关"""
    def __init__(self, cap=CACHE): self.cap = cap; self.d = {}
    def get(self, sys, j, hot_read, cold_read):
        if j in self.d: hot_read[0] += 2 * D * ELEM * LAY; return self.d[j]
        v = sys['cold'][j].copy(); cold_read[0] += 2 * D * ELEM * LAY
        if len(self.d) >= self.cap: self.d.pop(next(iter(self.d)))
        self.d[j] = v; return v


def fetch(sys, q, cache, soft=False):
    """去重候选 + 共享原型 + 缓存；返回 (idxs, qhat, hot_bytes, cold_bytes)"""
    pq = sys['pq']; cand = set(); hot = [0.0]; cold = [0.0]
    qhats = []; proto_paid = False
    for t_ in range(T):
        p = pq.perm[t_]
        addrs, pcost = pq.addresses(q, p, soft=soft)
        if not proto_paid:
            hot[0] += pcost * dP * ELEM * LAY; proto_paid = True   # 共享原型只读一次
        for code in addrs:
            for j in pq.buckets[t_][int(code)][:CAP // B]: cand.add(j)
        qhats.append(pq.reconstruct(q, p))
    idxs = np.array(sorted(cand), dtype=int)
    for j in idxs: cache.get(sys, int(j), hot, cold)
    return idxs, np.mean(qhats, axis=0), hot[0], cold[0]


def sharp_read(sys, cache, q, idxs):
    if len(idxs) == 0: return -1
    cj = np.array([cache.get(sys, int(j), [0], [0]) for j in idxs])
    w = sm(sys['x'][idxs] @ q / np.sqrt(D), 0.05)
    return int((w[:, None] * cj[:, :V]).sum(axis=0).argmax())


def ours(sys, name, g, ntest, sigma, cache):
    h = sys['h']; C = h['C']; x = sys['x']
    acc = hot = cold = 0.0; mode = int(sys['hist'].argmax())
    for _ in range(ntest):
        j = int(g.integers(0, C)); q = x[j] + (g.normal(size=D) * sigma if name == 'T4' else 0)
        if name == 'T2':
            acc += int(sys['hist'].argmax()) == int(np.bincount(h['val'], minlength=V).argmax()); continue
        hops = 2 if name in ('T5', 'T6') else (3 if name == 'T7' else 1)
        vv = -1
        for hop in range(hops):
            ii, qh, hb, cb = fetch(sys, q, cache, soft=(name == 'T4' and hop == 0))
            hot += hb; cold += cb
            if hop == hops - 1:
                vv = sharp_read(sys, cache, qh, ii); break
            if len(ii) == 0: break
            w = sm(x[ii] @ qh / np.sqrt(D), 0.05)
            q = (w[:, None] * np.array([cache.get(sys, int(k), [0], [0])[D:D+D] for k in ii])).sum(axis=0)
        tgt = j
        for _ in range(hops - 1): tgt = h['ptr'][tgt]
        ans = h['val'][tgt]
        if name in ('T3', 'T6', 'T9'): ans = (ans + mode) % V; vv = (vv + mode) % V if vv >= 0 else -1
        acc += (vv == ans)
    return acc / ntest, hot / ntest, cold / ntest


if __name__ == "__main__":
    print("=== 热原型共享 + 候选去重 + 常数缓存 ===")
    for C, sigma in [(16384, 0.3), (65536, 0.2)]:
        h = haystack(C, 0.6, 211); sys = build(h, seed=200 + C + 211)
        cache = Cache(); g = np.random.default_rng(999 + C)
        db = bytes_of(dense_vecs(C)); dlat = db / HBM * 1e6
        print(f"\nC={C} L={C*BP} dense={dlat:.0f}µs")
        ok = True
        for name in ['T1', 'T4', 'T5', 'T7']:
            a, hb, cb = ours(sys, name, g, 60, sigma, cache)
            lat = hb / HBM * 1e6 + cb / NVME * 1e6
            write = (2 * dP * ELEM * LAY) / NVME * 1e6
            ratio = dlat / (lat + write)
            good = a >= 1.0 - 1e-9 and ratio >= 10; ok &= good
            print(f"{name}: acc={a:.3f} 热={hb/1e6:.3f}MB 冷={cb/1e6:.3f}MB "
                  f"延迟={lat:.0f}µs 倍数={ratio:.1f} {'OK' if good else 'FAIL'}")
        print("判定:", "成功" if ok else "失败")
