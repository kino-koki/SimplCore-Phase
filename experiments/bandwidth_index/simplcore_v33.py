"""
第三十三轮：把"合成高斯 haystack 没区分度"这个批评正面接住
用结构化 / 非高斯语料：
 - 值按 Zipf 分布（头部集中），key 落在 K 个语义簇内（真实语料的主题结构）
 - 注入重复块（重复文本、模板句），制造大量相同/近邻摘要
 - 多义冲突：同一 key 模式对应不同 value
这会让 PQ 码本的桶膨胀，直接拷问"bucket≈1、冷读取常数"的假设。
判据：召回 >= dense、每 token 读取仍与 L 无关、严格口径 <= dense/10
"""
import numpy as np
from collections import defaultdict
import simplcore_v20 as v20
from simplcore_v20 import HBM, NVME, Cache, ours
from simplcore_sgc_full import (D, V, B, A, M, dP, BP, LAY, ELEM, sm, bytes_of,
                                dense_vecs, summaries, kmeans)
from simplcore_v27 import MultiProbePQ

NTEST = 60


def structured(C, gamma, seed, nclusters=8, dup_rate=0.15, zipf=1.2):
    """结构化 haystack：语义簇 + Zipf 值 + 重复块 + 多义冲突"""
    g = np.random.default_rng(seed)
    centers = g.normal(size=(nclusters, D)); centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    cl = g.integers(0, nclusters, size=C)
    k = centers[cl] * gamma + 0.6 * g.normal(size=(C, D))
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    u = g.normal(size=(C, D)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    r = g.normal(size=(C, D)) * 0.3
    prob = np.arange(1, V+1, dtype=float) ** (-zipf); prob /= prob.sum()
    val = g.choice(V, size=C, p=prob)
    # 重复块：一部分块的 key 直接复制已有块
    nd = int(C * dup_rate)
    src = g.integers(0, C - nd, size=nd)
    k[C-nd:] = k[src]; u[C-nd:] = u[src]
    ptr = g.integers(0, C, size=C)
    return dict(k=k, u=u, r=r, val=val, ptr=ptr, C=C)


def build(h, seed, T=128, Q=3, sigma_train=0.3):
    v20.T, v20.QEXP, v20.CAP = T, Q, 32
    C = h['C']
    wc = np.zeros(B)
    def residual(w):
        s = summaries(h, w)
        return np.mean([np.min(((s[:,i*(D//M):(i+1)*(D//M)][:,None,:] -
              kmeans(s[:,i*(D//M):(i+1)*(D//M)], A, seed=seed+i)[None,:,:])**2).sum(-1)) for i in range(M)])
    b0 = residual(wc)
    for _ in range(2):
        for i in range(B):
            wp = wc.copy(); wp[i] += 1.0
            rr = residual(wp)
            if rr < b0: wc, b0 = wp, rr
    s = summaries(h, wc)
    cov = s.T@s/C + 1e-3*np.eye(D); ev,U = np.linalg.eigh(cov)
    Wq = U@np.diag(1/np.sqrt(ev))@U.T
    x = s@Wq.T
    pq = MultiProbePQ(x, seed=seed+100, t=T, sigma=sigma_train)
    cold = np.zeros((C,2*D)); cold[:,:V]=np.eye(V)[h['val']]; cold[:,D:D+D]=x[h['ptr']]
    return dict(x=x,s=s,pq=pq,cold=cold,h=h,hist=np.bincount(h['val'],minlength=V).astype(float))


def bucket_stats(sys):
    sizes = []
    for bk in sys['pq'].buckets:
        sizes += [len(v) for v in bk.values()]
    a = np.array(sizes)
    return a.mean(), np.percentile(a,99), a.max(), len(a)


def dense(sys, name, g, ntest, sigma=0.3):
    h=sys['h']; C=h['C']; x=sys['x']; cold=sys['cold']; acc=0.0
    mode=int(np.bincount(h['val'],minlength=V).argmax())
    for _ in range(ntest):
        j=int(g.integers(0,C)); q=x[j]+(g.normal(size=D)*sigma if name=='T4' else 0)
        w=sm(x@q/np.sqrt(D),0.05)
        hist=(w[:,None]*cold[:,:V]).sum(axis=0)
        v1=int(np.argmax(hist - 1e-6*(cold[:,:V].sum(axis=0))))  # 抗 Zipf 头部偏置
        if name in ('T1','T4'): ans,got=h['val'][j],v1
        elif name=='T2': ans,got=mode,int(cold[:,:V].mean(axis=0).argmax())
        elif name in ('T3','T9'): ans,got=(h['val'][j]+mode)%V,(v1+mode)%V
        else:
            hops=2 if name in ('T5','T6') else 3; a=q
            for _ in range(hops-1):
                w=sm(x@a/np.sqrt(D),0.05); a=(w[:,None]*cold[:,D:D+D]).sum(axis=0)
            wf=sm(x@a/np.sqrt(D),0.05)
            vf=int(np.argmax((wf[:,None]*cold[:,:V]).sum(axis=0)-1e-6*cold[:,:V].sum(axis=0)))
            tgt=j
            for _ in range(hops-1): tgt=h['ptr'][tgt]
            ans=h['val'][tgt]
            if name=='T6': ans,vf=(ans+mode)%V,(vf+mode)%V
            got=vf
        acc+=(got==ans)
    return acc/ntest


if __name__ == "__main__":
    v20.T,v20.QEXP,v20.CAP=128,3,32
    print("=== A. 结构化语料的桶膨胀 ===")
    for C in [2048,16384,65536]:
        h=structured(C,0.6,100+C,dup_rate=0.15)
        sys=build(h,200+C)
        mean,p99,mx,nb=bucket_stats(sys)
        print(f"C={C:6d} 桶数={nb:6d} 平均={mean:.2f} p99={p99:.0f} 最大={mx}")
    print("\n=== B. 召回 × 严格口径（结构化 + Zipf + 重复块）===")
    bad=[]
    for C,gamma,seed in [(2048,0.6,100),(16384,0.6,211),(16384,1.2,337),(65536,0.6,211)]:
        h=structured(C,gamma,seed,dup_rate=0.15)
        sys=build(h,200+C+seed)
        dlat=bytes_of(dense_vecs(C))/HBM*1e6
        write=(2*dP*ELEM*LAY)/NVME*1e6
        print(f"\nC={C} L={C*BP}")
        for name in ['T1','T2','T3','T4','T5','T6','T7','T9']:
            da=dense(sys,name,np.random.default_rng(777+C+seed),NTEST)
            a,hb,cc=ours(sys,name,np.random.default_rng(999+C+seed),NTEST,0.3,Cache())
            olat=hb/HBM*1e6+cc/NVME*1e6
            ratio=dlat/(olat+write)
            ok=a>=da-1e-9 and ratio>=10
            if not ok: bad.append((C,name,round(da,3),round(a,3),round(ratio)))
            print(f"  {name}: dense={da:.3f} ours={a:.3f} 冷={cc/NTEST/1e6:.3f}MB 倍数={ratio:8.0f} {'OK' if ok else 'FAIL'}")
    print("\n失败:",bad)
    print("判定:","成功" if len(bad)==0 else "失败")
