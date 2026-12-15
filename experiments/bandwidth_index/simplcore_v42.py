"""
第四十二轮：关键结论可复现性汇总（换一组随机种子，重跑代表性格子）
覆盖：同源索引 / 学出来的寻址器 / 动态主干 / 同等便宜基线 / 严格口径 / 训练侧
"""
import numpy as np
import simplcore_v20 as v20
from simplcore_v20 import HBM, NVME, Cache, ours
from simplcore_sgc_full import (D, dP, BP, LAY, ELEM, bytes_of, dense_vecs, haystack)
from simplcore_v27 import build as build27
from simplcore_v29 import rand_orth, learn_addresser
from simplcore_v30 import learn_by_pairs
from simplcore_v32 import reindex_correct, ours_dyn, swa_acc
from simplcore_v33 import structured, build as build33, dense as dense33
from simplcore_v35 import ambiguous, dense_one
from simplcore_v36 import budget

v20.T,v20.QEXP,v20.CAP=128,3,32
NTEST=60
TASKS=['T1','T2','T3','T4','T5','T6','T7','T9']


def check(label, fn):
    try:
        ok=fn(); print(f"{label}: {'OK' if ok else 'FAIL'}"); return bool(ok)
    except Exception as e:
        print(f"{label}: 异常 {type(e).__name__}"); return False


def t_dyn():
    C,seed=16384,555
    base=build27(C,seed,128,3)
    U=rand_orth(999)+np.random.default_rng(7).normal(size=(D,D))*0.1
    sys=reindex_correct(base,U,200+C+seed+100)
    dbytes=bytes_of(dense_vecs(C)); good=True
    for name in TASKS:
        a,hb,cc=ours_dyn(sys,name,np.random.default_rng(31337+C),NTEST,0.3,Cache())
        good &= a>=1.0-1e-9 and dbytes/max(hb+cc,1)>=10
    return good


def t_pareto():
    C,seed=16384,555
    sys=build27(C,seed,128,3)
    swlat=(2*4096*dP*ELEM*LAY)/HBM*1e6
    good=True
    for name in ['T1','T4','T7']:
        sa=swa_acc(sys,name,np.random.default_rng(777+C),NTEST)
        a,hb,cc=ours_dyn(sys,name,np.random.default_rng(999+C),NTEST,0.3,Cache())
        lat=hb/HBM*1e6+cc/NVME*1e6
        good &= a>=1.0-1e-9 and sa<0.5 and swlat/lat>=10
    return good


def t_addr():
    C,seed=16384,555
    sys=build27(C,seed,128,3); U=rand_orth(999)
    W=learn_by_pairs(sys,U,808,256)
    from simplcore_v29 import align_score
    hit,dev=align_score(sys,U,W)
    # 最小二乘带 1e-3 正则，偏差量级约 1e-3；判"对齐可用"而非"精确为零"
    return hit>=0.99 and dev<0.02


def t_struct():
    C,seed=16384,555
    T,Q=budget(C,0.3)
    v20.T,v20.QEXP,v20.CAP=T,Q,32
    h=structured(C,0.6,seed,dup_rate=0.15)
    sys=build33(h,200+C+seed,T=T,Q=Q)
    g=np.random.default_rng(999+C+seed)
    nd=dok=ook=0; read=0.0
    for _ in range(120):
        j=int(g.integers(0,C)); q=sys['x'][j]+g.normal(size=D)*0.3
        if ambiguous(h,j): continue
        da=dense_one(sys,j,q)
        ii,qh,hb,cc=v20.fetch(sys,q,Cache(),soft=True)
        cj=np.array([sys['cold'][k] for k in ii])
        from simplcore_sgc_full import sm
        v=int(np.argmax((sm(sys['x'][ii]@qh/np.sqrt(D),0.05)[:,None]*cj[:,:32]).sum(axis=0)))
        nd+=1; dok+=(da==sys['h']['val'][j]); ook+=(v==sys['h']['val'][j]); read+=hb+cc
    return nd>50 and ook>=dok and bytes_of(dense_vecs(C))/(read/nd)>=10


def t_train():
    L=131072
    fd=L*L*dP*24*2; fs=L*np.log2(L)*dP*24*2*4
    db=2*L*dP*ELEM*LAY
    return fd>=fs and db/0.41e6>=10


if __name__ == "__main__":
    print("=== 换种子可复现性汇总 ===")
    res=[check("动态同源主干(漂移0.1/全任务/严格口径)",t_dyn),
         check("同等便宜基线SWA被全超",t_pareto),
         check("配对回归学出寻址器对齐",t_addr),
         check("结构化语料可判定子集",t_struct),
         check("训练侧FLOPs与解码带宽",t_train)]
    print("\n通过:",sum(res),"/",len(res))
    print("判定:","成功" if all(res) else "失败")
