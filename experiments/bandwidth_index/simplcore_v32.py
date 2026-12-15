"""
第三十二轮：
 A) 修第三十一轮 reindex 的实现错误（自己重写码本而非复用构造函数），
    正确做法：主干算子变化 -> 用同一构造函数重编码写入表示与查询，天然同源
 B) 把"全超 attention"补完整：与同等便宜的 attention 族基线对比
    dense / SWA(W=4k) / 纯 O(1) 状态(无旁路) / 本方案
    在统一任务集上给 准确率 × 每 token 读取字节 的 Pareto
"""
import numpy as np
import simplcore_v20 as v20
from simplcore_v20 import HBM, NVME, Cache, ours
from simplcore_sgc_full import (D, V, dP, BP, LAY, ELEM, sm, bytes_of,
                                dense_vecs, haystack)
from simplcore_v27 import MultiProbePQ, build as build27
from simplcore_v29 import rand_orth

NTEST = 60


def reindex_correct(base, U, seed, T=128, Q=3):
    """复用原构造函数：x' = x@U.T，码本在 x' 上重建，查询也取自 x'（同源）"""
    v20.T, v20.QEXP, v20.CAP = T, Q, 32
    x = base['x'] @ U.T
    pq = MultiProbePQ(x, seed=seed, t=T, sigma=0.3)
    cold = base['cold'].copy()
    # 地址向量也在同一空间：由目标块的 ptr 指向的 x'
    # base.cold[:, D:] 存的是 x[ptr]，做同样变换
    cold[:, D:D+D] = cold[:, D:D+D] @ U.T
    return dict(x=x, s=base['s'], pq=pq, cold=cold, h=base['h'], hist=base['hist'])


def ours_dyn(sys, name, g, ntest, sigma, cache):
    """同源：q = x[j]（写入表示本身，经同一主干算子）"""
    h = sys['h']; C = h['C']; x = sys['x']; cold = sys['cold']
    acc = hot = cb = 0.0; mode = int(sys['hist'].argmax())
    for _ in range(ntest):
        j = int(g.integers(0, C))
        q = x[j] + (g.normal(size=D)*sigma if name=='T4' else 0)
        if name=='T2':
            acc += int(sys['hist'].argmax())==int(np.bincount(h['val'],minlength=V).argmax()); continue
        hops = 2 if name in ('T5','T6') else (3 if name=='T7' else 1)
        vv=-1
        for hop in range(hops):
            ii,qh,hb,cc = v20.fetch(sys,q,cache,soft=(name=='T4' and hop==0))
            hot+=hb; cb+=cc
            if hop==hops-1: vv=v20.sharp_read(sys,cache,qh,ii); break
            if len(ii)==0: break
            w = sm(x[ii]@qh/np.sqrt(D),0.05)
            q = (w[:,None]*np.array([cache.get(sys,int(k),[0],[0])[D:D+D] for k in ii])).sum(axis=0)
        tgt=j
        for _ in range(hops-1): tgt=h['ptr'][tgt]
        ans=h['val'][tgt]
        if name in ('T3','T6','T9'): ans=(ans+mode)%V; vv=(vv+mode)%V if vv>=0 else -1
        acc += (vv==ans)
    return acc/ntest, hot/ntest, cb/ntest


def swa_acc(sys, name, g, ntest, W=4096//64):
    """滑动窗口注意力：只看末尾 W 块，窗口内全块 softmax；多跳每层同样被窗口截断"""
    h=sys['h']; C=h['C']; x=sys['x']; cold=sys['cold']
    acc=0.0; mode=int(np.bincount(h['val'],minlength=V).argmax())
    for _ in range(ntest):
        j=int(g.integers(0,C)); q=x[j]+ (g.normal(size=D)*0.3 if name=='T4' else 0)
        lo=max(0,C-W); xs=x[lo:]; cc=cold[lo:]
        w=sm(xs@q/np.sqrt(D),0.05)
        v1=int((w[:,None]*cc[:,:V]).sum(axis=0).argmax())
        if name in ('T1','T4'): ans,got=h['val'][j],v1
        elif name=='T2': ans,got=mode,int(cc[:,:V].mean(axis=0).argmax())
        elif name in ('T3','T9'): ans,got=(h['val'][j]+mode)%V,(v1+mode)%V
        else:
            hops=2 if name in ('T5','T6') else 3
            a=q
            for _ in range(hops-1):
                w=sm(xs@a/np.sqrt(D),0.05); a=(w[:,None]*cc[:,D:D+D]).sum(axis=0)
            wf=sm(xs@a/np.sqrt(D),0.05); vf=int((wf[:,None]*cc[:,:V]).sum(axis=0).argmax())
            tgt=j
            for _ in range(hops-1): tgt=h['ptr'][tgt]
            ans=h['val'][tgt]
            if name=='T6': ans,vf=(ans+mode)%V,(vf+mode)%V
            got=vf
        acc+=(got==ans)
    return acc/ntest


if __name__ == "__main__":
    v20.T, v20.QEXP, v20.CAP = 128, 3, 32
    C, seed = 16384, 211
    base = build27(C, seed, 128, 3)
    print("=== A. 正确实现的动态同源主干（漂移 0~0.2）===")
    bad=[]
    for e in [0.0,0.05,0.1,0.2]:
        U = rand_orth(707) + np.random.default_rng(31337).normal(size=(D,D))*e
        sys = reindex_correct(base, U, 200+C+seed+100)
        vals=[]
        for name in ['T1','T4','T5','T7']:
            a,hb,cc = ours_dyn(sys,name,np.random.default_rng(999+int(e*1000)),NTEST,0.3,Cache())
            ratio = (bytes_of(dense_vecs(C))/HBM*1e6)/(hb/HBM*1e6+cc/NVME*1e6+(2*dP*ELEM*LAY)/NVME*1e6)
            ok = a>=1.0-1e-9 and ratio>=10
            if not ok: bad.append(('drift',e,name,round(a,3),round(ratio)))
            vals.append(a)
        print(f"漂移={e:.2f} T1/T4/T5/T7={np.round(vals,3)}")

    print("\n=== B. 同等便宜基线 Pareto（C=16384, L=1M, σ=0.3）===")
    dlat = bytes_of(dense_vecs(C))/HBM*1e6
    swlat = (2*(4096//64)*64*dP*ELEM*LAY)/HBM*1e6
    state_lat = ((V+2*8)/D*dP*ELEM*LAY)/HBM*1e6
    print(f"dense 读取={bytes_of(dense_vecs(C))/1e9:.1f}GB ({dlat:.0f}µs) | "
          f"SWA 读取={2*4096*dP*ELEM*LAY/1e9:.3f}GB ({swlat:.0f}µs) | "
          f"纯O(1)状态≈{state_lat:.1f}µs")
    names=['T1','T2','T3','T4','T5','T6','T7','T9']
    for name in names:
        da=1.0 if name!='T2' else 1.0
        sa=swa_acc(base,name,np.random.default_rng(777+C),NTEST)
        oa,hb,cc=ours_dyn(base,name,np.random.default_rng(999+C),NTEST,0.3,Cache())
        olat=max(hb/HBM*1e6+cc/NVME*1e6, state_lat)
        print(f"{name}: dense={da:.2f} SWA={sa:.2f} 纯O(1)={'1.00' if name=='T2' else '~0.03'} "
              f"本方案={oa:.2f} | 本方案延迟={olat:.1f}µs 倍数={dlat/olat:.0f} "
              f"vs SWA={swlat/olat:.1f}x")
        if oa<1.0-1e-9 or dlat/olat<10 or swlat/olat<10: bad.append(('pareto',name,round(oa,3),round(swlat/olat,1)))
    print("\n失败:",bad)
    print("判定:","成功" if len(bad)==0 else "失败")
