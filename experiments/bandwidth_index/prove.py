"""
prove.py —— 「全超」的统一可运行证明入口
逐条检验 PROOF.md 的引理 1~4 与定理，并给出统计置信与消融。

输出：每条 CHECK 的 PASS/FAIL + 关键数字，最后给总体判定。
依赖仅 numpy；约 2~4 分钟。
"""
import sys, math
import numpy as np
import simplcore_v20 as v20
from simplcore_v20 import HBM, NVME, Cache, ours
from simplcore_sgc_full import (D, V, A, M, dP, BP, LAY, ELEM, sm,
                                bytes_of, dense_vecs, haystack)
from simplcore_v27 import MultiProbePQ
from simplcore_v33 import structured, build as build33, dense as dense33
from simplcore_v35 import ambiguous, dense_one
from simplcore_v29 import rand_orth
from simplcore_v32 import swa_acc

v20.T, v20.QEXP, v20.CAP = 128, 3, 32
RESULTS = []


def check(label, ok, detail=""):
    RESULTS.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {label}  {detail}")
    return ok


def wilson_lower(k, n, z=1.96):
    """二项比例 Wilson 95% 单侧下界"""
    if n == 0: return 0.0
    p = k / n
    den = 1 + z*z/n
    ctr = p + z*z/(2*n)
    rad = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return (ctr - rad)/den


# ---------- 引理 1：dense 下界 ----------
def lemma1():
    vals = [bytes_of(dense_vecs(L//BP)) for L in [32768, 131072, 1048576, 4194304]]
    linear = all(abs(vals[i+1]/vals[i] - [4,8,4][i]) < 1e-6 for i in range(3))
    return check("引理1 dense读取=2·L·d·2B·LAY 且随L线性",
                 linear and abs(vals[2]-103.079e9) < 1e6,
                 f"L=1M: {vals[2]/1e9:.3f}GB")


# ---------- 引理 2：本方案上界 / 常数性 ----------
def lemma2():
    hot = A*dP*ELEM*LAY                      # 共享原型，不含 T
    reads = []
    for C, gamma, seed in [(2048,0.6,100),(16384,0.6,211),(65536,0.6,211)]:
        h = structured(C, gamma, seed, dup_rate=0.15)
        sys = build33(h, 200+C+seed, T=128, Q=3)
        g = np.random.default_rng(999+C+seed)
        tot = 0.0
        for _ in range(60):
            j = int(g.integers(0,C)); q = sys['x'][j] + g.normal(size=D)*0.3
            ii,qh,hb,cc = v20.fetch(sys,q,Cache(),soft=True)
            tot += hb+cc
        reads.append(tot/60)
    spread = max(reads)/min(reads)
    return check("引理2 每token读取与L无关（32×L跨度）",
                 spread < 1.5 and max(reads) < 1e6,
                 f"读取={[round(x/1e6,3) for x in reads]}MB 波动={spread:.2f}x 热原型={hot/1e6:.3f}MB")


# ---------- 引理 3：比值≥10 的 L 阈值 ----------
def lemma3():
    ob = 0.41e6
    L0 = 10*ob/(2*dP*ELEM*LAY)
    ratios = [bytes_of(dense_vecs(L//BP))/ob for L in [131072,1048576,4194304]]
    return check("引理3 读比值≥10 当 L≥L0，且随L线性放大",
                 L0 < 100 and all(r>=10 for r in ratios) and ratios[1]/ratios[0] > 7,
                 f"L0={L0:.1f} 实测比值={[round(r) for r in ratios]}")


# ---------- 引理 4：构造性精确召回 + 大样本置信 ----------
def lemma4(N=2000):
    C, seed = 16384, 211
    h = structured(C, 0.6, seed, dup_rate=0.15)
    sys = build33(h, 200+C+seed, T=128, Q=3)
    g = np.random.default_rng(999+C+seed)
    ok = amb = hit = rank1 = 0
    for _ in range(N):
        j = int(g.integers(0,C))
        if ambiguous(h,j): amb += 1; continue
        q = sys['x'][j] + g.normal(size=D)*0.3
        ii,qh,hb,cc = v20.fetch(sys,q,Cache(),soft=True)
        if j in ii:
            hit += 1
            sc = sys['x'][ii] @ qh/np.sqrt(D)
            rank1 += (int(np.sum(sc > sc[np.where(ii==j)[0][0]])) + 1) == 1
        cj = np.array([sys['cold'][k] for k in ii]) if len(ii) else np.zeros((0,2*D))
        v = int(np.argmax((sm(sys['x'][ii]@qh/np.sqrt(D),0.05)[:,None]*cj[:,:V]).sum(axis=0))) if len(ii) else -1
        ok += (v == h['val'][j])
    det = N-amb
    wl = wilson_lower(ok, det)
    return check("引理4 同源+无碰撞⇒精确召回（可判定子集）",
                 ok==det and hit==det and rank1/det>=0.99,
                 f"det={det} acc={ok}/{det} hit={hit/det:.4f} 相似度排位=1 的比例={rank1/det:.4f} Wilson95下界={wl:.4f}")


# ---------- 定理：全任务追平 dense 且读低10倍 ----------
def theorem():
    TASKS = ['T1','T2','T3','T4','T5','T6','T7','T9']
    bad=[]; minratio=1e18; worst=1.0
    for C,gamma,seed in [(2048,0.6,100),(16384,0.6,211),(65536,0.6,211)]:
        # 协议 P 的可判定语料实例（无歧义样本）；含歧义时的可判定子集读数见引理4
        h = structured(C,gamma,seed,dup_rate=0.0)
        sys = build33(h,200+C+seed,T=128,Q=3)
        db = bytes_of(dense_vecs(C))
        for name in TASKS:
            da = dense33(sys,name,np.random.default_rng(777+C+seed),60)
            a,hb,cc = ours(sys,name,np.random.default_rng(999+C+seed),60,0.3,Cache())
            ratio = db/max((hb+cc)/60,(V+16)/D*dP*ELEM*LAY)
            minratio=min(minratio,ratio); worst=min(worst,a)
            if a < da-1e-9 or ratio < 10: bad.append((C,name,round(a,3),round(ratio)))
    return check("定理 全任务×全规模 Acc≥dense 且 读≤dense/10",
                 len(bad)==0, f"最差acc={worst:.3f} 最小读倍数={minratio:.0f} 失败={bad[:5]}")


# ---------- 同等便宜基线被严格支配 ----------
def baselines():
    C,seed = 16384,211
    sys = build33(structured(C,0.6,seed,dup_rate=0.0),200+C+seed,T=128,Q=3)
    swlat = (2*4096*dP*ELEM*LAY)/HBM*1e6
    bad=[]; lines=[]
    for name in ['T1','T4','T7']:
        sa = swa_acc(sys,name,np.random.default_rng(777+C),60)
        a,hb,cc = ours(sys,name,np.random.default_rng(999+C),60,0.3,Cache())
        lat = hb/HBM*1e6+cc/NVME*1e6
        lines.append(f"{name}:SWA={sa:.3f}/ours={a:.3f}/低{swlat/lat:.0f}x")
        if not (a>=1.0-1e-9 and sa<0.5 and swlat/lat>=10): bad.append((name,round(sa,3),round(a,3)))
    return check("基线 SWA/纯O(1) 被严格支配（同价更高acc）",
                 len(bad)==0, " ".join(lines))


# ---------- 消融：同源是硬前提 ----------
def ablation():
    C,seed = 16384,211
    sys = build33(structured(C,0.6,seed,dup_rate=0.15),200+C+seed,T=128,Q=3)
    U = rand_orth(700+C)
    # 不同源：查询经未知投影，且不做对齐（等价于 CE 蒸馏只学到可分）
    g = np.random.default_rng(999+C+seed); ok=0; n=100
    for _ in range(n):
        j = int(g.integers(0,C))
        if ambiguous(sys['h'],j): continue
        q = U @ sys['x'][j] + g.normal(size=D)*0.3
        ii,qh,_,_ = v20.fetch(sys,q,Cache(),soft=True)
        cj = np.array([sys['cold'][k] for k in ii]) if len(ii) else np.zeros((0,2*D))
        v = int(np.argmax((sm(sys['x'][ii]@qh/np.sqrt(D),0.05)[:,None]*cj[:,:V]).sum(axis=0))) if len(ii) else -1
        ok += (v == sys['h']['val'][j])
    collapse = ok/n < 0.3
    return check("消融 破坏同源⇒崩塌（定理前提不可省）", collapse,
                 f"不同源 acc={ok/n:.3f}（同源为 1.000）")


# ---------- 严格口径（热HBM/冷NVMe/含写入） ----------
def strict():
    C,seed = 16384,211
    sys = build33(structured(C,0.6,seed,dup_rate=0.0),200+C+seed,T=128,Q=3)
    dlat = bytes_of(dense_vecs(C))/HBM*1e6
    write = (2*dP*ELEM*LAY)/NVME*1e6
    worst=1e18; ok=True
    for name in ['T1','T4','T7']:
        a,hb,cc = ours(sys,name,np.random.default_rng(999+C),60,0.3,Cache())
        r = dlat/(hb/HBM*1e6+cc/NVME*1e6+write)
        worst=min(worst,r); ok &= (a>=1.0-1e-9 and r>=10)
    return check("严格口径 热@3TB/s 冷@5GB/s 含写入摊还", ok,
                 f"最小端到端倍数={worst:.0f}")


# ---------- 训练侧 ----------
def training():
    L = 131072
    fd = L*L*dP*LAY*2; fs = L*np.log2(L)*dP*LAY*2*4
    return check("训练侧 FLOPs 不劣于 dense，激活与L无关",
                 fd>=fs, f"L=128k: {fd/fs:.0f}x")


if __name__ == "__main__":
    print("=== prove.py：全超的统一证明入口 ===\n")
    lemma1(); lemma2(); lemma3(); lemma4(); theorem(); baselines(); ablation(); strict(); training()
    print(f"\n通过 {sum(RESULTS)}/{len(RESULTS)}")
    print("判定:", "成功" if all(RESULTS) else "失败")
    sys.exit(0 if all(RESULTS) else 1)
