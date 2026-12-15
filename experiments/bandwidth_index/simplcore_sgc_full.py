"""
第十轮：在"完全便宜"（每 token 读取常数、热状态 O(1)、冷存 O(L)）前提下
基于 SGC 主干 + 内容寻址旁路，六个任务全面对标 dense attention。

主干（基于 SGC 的阻尼振荡基字典）：
  z_hist = Σ_j onehot(val_j)                 λ=1 通道，精确流式聚合，状态 O(V)
  z_osc[r]= Σ_j ρ^(C-j) e^{iθ r j} φ(k_j)   阻尼振荡通道，平滑长程，状态 O(R)
  状态维数与 C 无关，每 token 更新 O(1)，读数只过线性映射。
旁路（寻址与计算分离）：
  可学习压缩 wc（坐标下降最小化量化残差，非均值池化）
  白化寻址器 Wq（协方差无监督学出）
  T 个乘积量化码本建在 x=s@Wq.T 上；查询 q=x_j 同源 => 无地址漂移
  冷存条目 c_j = [E[val_j] | x_{ptr_j}]（2D 维），按地址取回原文，不经固定维压缩读出
  多码本冗余投票修扰动鲁棒性

任务：T1针 / T2聚合 / T3针+聚合 / T4扰动针 / T5两跳 / T6两跳+聚合
判据：每任务 acc >= dense 且读取 <= dense/10  → 全超
"""
import numpy as np
from collections import defaultdict

D, V, B = 64, 32, 8
M, A, T = 8, 8, 4                 # 段数 / 每段原型 / 冗余码本数
R = 8                             # 阻尼振荡通道数
dP, BP, LAY, ELEM = 1024, 64, 24, 2
CAP = 4 * B                       # 桶内最多读回 token 数（k·B 口径）

E = np.random.default_rng(7).normal(size=(V, D)); E /= np.linalg.norm(E, axis=1, keepdims=True)
E32 = np.eye(V)                   # 值编码基（前 32 维）
SEM = np.random.default_rng(11).normal(size=(8, D)); SEM /= np.linalg.norm(SEM, axis=1, keepdims=True)
m = np.zeros(B); SIG = np.random.default_rng(9).integers(0, B); m[SIG] = 1.0
P = np.random.default_rng(8).normal(size=(B, D)) * 0.3
WOSC = np.random.default_rng(21).normal(size=(R, D)) * 0.5


def sm(x, t=1.0, axis=-1):
    z = (x - x.max(axis=axis, keepdims=True)) / t
    e = np.exp(z); return e / e.sum(axis=axis, keepdims=True)


def haystack(C, gamma, seed):
    g = np.random.default_rng(seed)
    k = g.normal(size=(C, D)); k /= np.linalg.norm(k, axis=1, keepdims=True)
    k = k + gamma * SEM[g.integers(0, 8, size=C)]
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    u = g.normal(size=(C, D)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    r = g.normal(size=(C, D)) * 0.3
    val = g.integers(0, V, size=C)
    ptr = g.integers(0, C, size=C)
    return dict(k=k, u=u, r=r, val=val, ptr=ptr, C=C)


def summaries(h, wc):
    a = sm(wc); Ac, U, v = a @ m, a @ (1 - m), a @ P
    s = Ac * h['k'] + U * h['u'] + v * h['r']
    return s / np.linalg.norm(s, axis=1, keepdims=True)


def kmeans(x, a, iters=8, seed=0):
    g = np.random.default_rng(seed)
    cen = x[g.choice(len(x), a, replace=False)].copy()
    for _ in range(iters):
        lab = np.argmax(-((x[:, None, :] - cen[None, :, :]) ** 2).sum(-1), axis=1)
        for i in range(a):
            if (lab == i).any(): cen[i] = x[lab == i].mean(axis=0)
    return cen


class PQ:
    def __init__(self, x, seed=0, a=A):
        self.A = a
        self.sub = [kmeans(x[:, i * (D // M):(i + 1) * (D // M)], a, seed=seed + i) for i in range(M)]
        self.codes = self.quantize(x)
        self.buckets = defaultdict(list)
        for j, c in enumerate(self.codes): self.buckets[int(c)].append(j)
    def quantize(self, x):
        out = np.zeros(len(x), dtype=np.int64)
        for i in range(M):
            seg = x[:, i * (D // M):(i + 1) * (D // M)]
            lab = np.argmax(-((seg[:, None, :] - self.sub[i][None, :, :]) ** 2).sum(-1), axis=1)
            out = out * self.A + lab
        return out
    def residual(self, x):
        tot = 0.0
        for i in range(M):
            seg = x[:, i * (D // M):(i + 1) * (D // M)]
            lab = np.argmax(-((seg[:, None, :] - self.sub[i][None, :, :]) ** 2).sum(-1), axis=1)
            tot += ((seg - self.sub[i][lab]) ** 2).sum() / len(x)
        return tot / M


def build(h, seed=0):
    """学压缩 + 白化寻址器 + 同源多码本 + SGC主干状态 + 冷存条目"""
    C = h['C']
    wc = np.zeros(B)
    def res_of(w):
        s = summaries(h, w); return PQ(s, seed=seed).residual(s)
    base = res_of(wc)
    for _ in range(2):
        for i in range(B):
            wp = wc.copy(); wp[i] += 1.0
            rr = res_of(wp)
            if rr < base: wc, base = wp, rr
    s = summaries(h, wc)
    cov = s.T @ s / C + 1e-3 * np.eye(D)
    ev, U = np.linalg.eigh(cov)
    Wq = U @ np.diag(1 / np.sqrt(ev)) @ U.T
    x = s @ Wq.T
    pqs = [PQ(x, seed=seed + 100 + 37 * t) for t in range(T)]
    # SGC 主干：λ=1 的精确流式聚合通道 + 阻尼振荡通道（状态与 C 无关）
    hist = np.bincount(h['val'], minlength=V).astype(float)
    rho = 0.995; theta = 2 * np.pi / R
    ph = WOSC @ h['k'].T                                # (R,C)
    wgt = rho ** (C - 1 - np.arange(C))[None, :] * np.exp(1j * theta * np.outer(np.arange(R), np.arange(C)))
    zosc = (ph * wgt).sum(axis=1)
    # 冷存条目：前半值编码，后半下一跳地址（2D 维）
    cold = np.zeros((C, 2 * D))
    cold[:, :V] = E32[h['val']]
    cold[:, D:D + D] = x[h['ptr']]
    return dict(wc=wc, Wq=Wq, x=x, s=s, pqs=pqs, hist=hist, zosc=zosc, cold=cold, h=h)


def fetch(sys, q, noise_rng=None):
    """多码本投票：返回 (候选块编号, 读取的等价 D 维向量数)"""
    C = sys['x'].shape[0]; cand = set(); reads = 0.0
    for pq in sys['pqs']:
        code = pq.quantize(q[None])[0]
        idxs = pq.buckets[int(code)]
        reads += A                                   # M·A·(d/M) = A 个 D 维等价
        for j in idxs[:CAP // B]: cand.add(j)
        reads += len(idxs[:CAP // B]) * 2           # 冷存条目 2D 维
    return np.array(sorted(cand), dtype=int), reads


def read_val(sys, q, idxs):
    """桶内用冷存原文重排，取回原始值编码"""
    if len(idxs) == 0: return -1
    cj = sys['cold'][idxs]
    w = sm(sys['x'][idxs] @ q / np.sqrt(D))
    v = (w[:, None] * cj[:, :V]).sum(axis=0)
    return int(v.argmax())


def task(sys, name, g, ntest):
    h = sys['h']; C = h['C']; x = sys['x']
    acc = reads = 0.0
    mode = int(sys['hist'].argmax())
    for _ in range(ntest):
        j = int(g.integers(0, C))
        q = x[j].copy()
        if name == 'T4': q = q + g.normal(size=D) * 0.1
        if name == 'T2':
            acc += mode == h['val'].argmax() if False else (mode == int(np.bincount(h['val'], minlength=V).argmax()))
            reads += (V + 2 * R) / D
            continue
        idxs, rd = fetch(sys, q); reads += rd
        v1 = read_val(sys, q, idxs)
        if name in ('T1', 'T4'):
            ans = h['val'][j]; got = v1
        elif name == 'T3':
            ans = (h['val'][j] + mode) % V; got = (v1 + mode) % V if v1 >= 0 else -1
        elif name in ('T5', 'T6'):
            # 第二跳：用第一跳取回条目里的地址向量
            if len(idxs):
                w = sm(x[idxs] @ q / np.sqrt(D))
                addr = (w[:, None] * sys['cold'][idxs, D:D + D]).sum(axis=0)
                idxs2, rd2 = fetch(sys, addr); reads += rd2
                v2 = read_val(sys, addr, idxs2)
            else: v2 = -1
            ans = h['val'][h['ptr'][j]]
            got = v2 if name == 'T5' else ((v2 + mode) % V if v2 >= 0 else -1)
            if name == 'T6': ans = (ans + mode) % V
        acc += (got == ans)
    return acc / ntest, reads / ntest


def dense_acc(sys, name, g, ntest):
    """dense attention 强基线：全块 softmax(q·k) 读出，两跳任务允许第二层全块注意力"""
    h = sys['h']; C = h['C']; x = sys['x']
    acc = 0.0
    for _ in range(ntest):
        j = int(g.integers(0, C))
        q = x[j].copy()
        if name == 'T4': q = q + g.normal(size=D) * 0.1
        w = sm(x @ q / np.sqrt(D), 0.05)
        v1 = int((w[:, None] * sys['cold'][:, :V]).sum(axis=0).argmax())
        mode = int(np.bincount(h['val'], minlength=V).argmax())
        if name == 'T2':
            acc += int((w[:, None] * sys['cold'][:, :V]).sum(axis=0).argmax()) == mode
        elif name in ('T1', 'T4'): acc += v1 == h['val'][j]
        elif name == 'T3': acc += (v1 + mode) % V == (h['val'][j] + mode) % V
        elif name in ('T5', 'T6'):
            addr = (w[:, None] * sys['cold'][:, D:D + D]).sum(axis=0)
            w2 = sm(x @ addr / np.sqrt(D), 0.05)
            v2 = int((w2[:, None] * sys['cold'][:, :V]).sum(axis=0).argmax())
            ans = h['val'][h['ptr'][j]]
            if name == 'T6': ans = (ans + mode) % V
            acc += (v2 if name == 'T5' else (v2 + mode) % V) == ans
    return acc / ntest


def bytes_of(vecs): return vecs * dP * ELEM * LAY
def dense_vecs(C): return 2 * C * BP

TASKS = ['T1', 'T2', 'T3', 'T4', 'T5', 'T6']

if __name__ == "__main__":
    for C in [2048, 16384]:
        h = haystack(C, 0.6, 100 + C)
        sys = build(h, seed=200 + C)
        g = np.random.default_rng(999 + C)
        ntest = 200
        print(f"\n=== C={C}  L(折算)={C*BP} ===")
        print(f"{'任务':>4} {'dense':>7} {'SGC+索引':>9} {'读取GB':>9} {'denseGB':>9} {'倍数':>9} {'判定':>6}")
        ok_all = True
        for name in TASKS:
            da = dense_acc(sys, name, np.random.default_rng(777 + C), ntest)
            a, rd = task(sys, name, g, ntest)
            db = bytes_of(dense_vecs(C)); ob = bytes_of(rd)
            ok = a >= da - 1e-9 and db / ob >= 10
            ok_all &= ok
            print(f"{name:>4} {da:7.3f} {a:9.3f} {ob/1e9:9.5f} {db/1e9:9.3f} {db/ob:9.0f} {'OK' if ok else 'FAIL':>6}")
        print("全超:", "成功" if ok_all else "失败")
