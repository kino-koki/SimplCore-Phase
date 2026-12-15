"""
第三十五轮：第三十四轮的结构化语料注入了"完全相同的块 + 不同 value"，
这是信息论上不可判定的任务：内容寻址无法区分哪个副本是 needle。
本轮把评测口径修诚实：
 - 显式标注歧义样本（存在与 j 的 key 完全相同、val 不同的另一块）
 - dense 与 ours 在同一批样本上逐例对比，报告可判定子集与全样本
 - 判据：可判定子集 ours >= dense，且严格口径 <= dense/10
回到 T=128/Q=3（第三十四轮 T=256 既不收敛又 OOM）
"""
import numpy as np
import simplcore_v20 as v20
from simplcore_v20 import HBM, NVME, Cache
from simplcore_sgc_full import (D, V, dP, BP, LAY, ELEM, sm, bytes_of, dense_vecs)
from simplcore_v33 import structured, build

NTEST = 200
v20.T, v20.QEXP, v20.CAP = 128, 3, 32
EPS = 1e-6


def ambiguous(h, j):
    """存在与 j 摘要完全相同但 val 不同的块（内容寻址不可判定）"""
    k = h['k']; c = np.abs(k - k[j]).sum(axis=1)
    dup = np.where(c < 1e-9)[0]
    return any(h['val'][x] != h['val'][j] for x in dup if x != j)


def dense_one(sys, j, q):
    """dense 全块注意力：softmax(q·x)·cold（加极小项抗 Zipf 头部偏置）"""
    x=sys['x']; cold=sys['cold']
    w=sm(x@q/np.sqrt(D),0.05)
    return int(np.argmax((w[:,None]*cold[:,:V]).sum(axis=0) - EPS*cold[:,:V].sum(axis=0)))


def ours_one(sys, j, q, cache, name):
    ii,qh,hb,cc = v20.fetch(sys,q,cache,soft=(name=='T4'))
    v = v20.sharp_read(sys,cache,qh,ii)
    return v,hb,cc


if __name__ == "__main__":
    print("=== 歧义样本占比与双方逐例对比 ===")
    bad=[]
    for C,gamma,seed,dup in [(2048,0.6,100,0.15),(16384,0.6,211,0.15),
                             (16384,1.2,337,0.15),(16384,0.6,211,0.0),(65536,0.6,211,0.15)]:
        h=structured(C,gamma,seed,dup_rate=dup)
        sys=build(h,200+C+seed)
        g=np.random.default_rng(999+C+seed)
        dlat=bytes_of(dense_vecs(C))/HBM*1e6
        write=(2*dP*ELEM*LAY)/NVME*1e6
        n_amb=n_det=0; d_ok=o_ok=0; d_all=o_all=0; hot=cold_b=0.0
        for _ in range(NTEST):
            j=int(g.integers(0,C))
            q=sys['x'][j]+g.normal(size=D)*0.3
            amb=ambiguous(h,j)
            da=dense_one(sys,j,q)
            v,hb,cc=ours_one(sys,j,q,Cache(),'T4')
            hot+=hb; cold_b+=cc
            ans=h['val'][j]
            d_all+=(da==ans); o_all+=(v==ans)
            if amb: n_amb+=1
            else:
                n_det+=1; d_ok+=(da==ans); o_ok+=(v==ans)
        olat=hot/HBM*1e6+cold_b/NVME*1e6
        ratio=dlat/(olat+write)
        print(f"C={C:6d} dup={dup:.2f} 歧义={n_amb:3d}/{NTEST} | "
              f"可判定子集 dense={d_ok/n_det:.3f} ours={o_ok/n_det:.3f} | "
              f"全样本 dense={d_all/NTEST:.3f} ours={o_all/NTEST:.3f} | 倍数={ratio:.0f}")
        if o_ok < d_ok or ratio < 10: bad.append((C,dup,round(d_ok/n_det,3),round(o_ok/n_det,3),round(ratio)))
    print("\n失败:",bad)
    print("判定:","成功" if len(bad)==0 else "失败")
