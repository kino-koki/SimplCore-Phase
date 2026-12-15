"""
第三十六轮：回归用户原口径（每 token 读取字节数，写入单列不摊还解码）
并实现原提案的"可学习触发率/推理期调便宜程度"：自适应预算门按 L 与噪声选冗余度。
最坏口径：每次查询无缓存命中、σ=0.3、含歧义重复块、结构化 Zipf 语料。
判据：可判定子集 ours>=dense，且每 token 读取 <= dense/10（用户口径）
"""
import numpy as np
import simplcore_v20 as v20
from simplcore_v20 import HBM, NVME, Cache
from simplcore_sgc_full import (D, V, dP, BP, LAY, ELEM, sm, bytes_of, dense_vecs)
from simplcore_v33 import structured, build
from simplcore_v35 import ambiguous, dense_one, ours_one

NTEST = 200


def budget(C, sigma):
    """自适应预算门：低 L / 低噪用小冗余，高噪用大冗余（推理期可调）"""
    if sigma >= 0.25 and C >= 16384: return 128, 3
    if sigma >= 0.25: return 96, 3
    return 64, 3


def run(C, gamma, seed, dup, sigma=0.3):
    T,Q = budget(C,sigma)
    v20.T,v20.QEXP,v20.CAP = T,Q,32
    h = structured(C,gamma,seed,dup_rate=dup)
    sys = build(h,200+C+seed,T=T,Q=Q)
    g = np.random.default_rng(999+C+seed)
    dense_bytes = bytes_of(dense_vecs(C))
    write = 2*dP*ELEM*LAY
    hot=cold_b=0.0; n_amb=0; d_ok=o_ok=0; n_det=0; d_all=o_all=0
    for _ in range(NTEST):
        j=int(g.integers(0,C))
        q=sys['x'][j]+g.normal(size=D)*sigma
        da=dense_one(sys,j,q)
        v,hb,cc=ours_one(sys,j,q,Cache(),'T4')
        hot+=hb; cold_b+=cc
        ans=h['val'][j]
        d_all+=(da==ans); o_all+=(v==ans)
        if ambiguous(h,j): n_amb+=1
        else: n_det+=1; d_ok+=(da==ans); o_ok+=(v==ans)
    read_bytes=(hot+cold_b)/NTEST
    ratio=dense_bytes/read_bytes
    lat=hot/NTEST/HBM*1e6+cold_b/NTEST/NVME*1e6
    lat_w=lat+write/NVME*1e6
    return dict(C=C,dup=dup,T=T,Q=Q,n_amb=n_amb,d=d_ok/n_det,o=o_ok/n_det,
                da=d_all/NTEST,oa=o_all/NTEST,read=read_bytes,ratio=ratio,
                lat=lat,lat_w=lat_w,dense_lat=dense_bytes/HBM*1e6)


if __name__ == "__main__":
    print("=== 自适应预算门 + 用户读带宽口径（最坏叠加）===")
    bad=[]
    cases=[(2048,0.6,100,0.15),(16384,0.6,211,0.15),(16384,1.2,337,0.15),
           (16384,0.6,211,0.0),(65536,0.6,211,0.15),(65536,0.6,337,0.15)]
    for C,gamma,seed,dup in cases:
        r=run(C,gamma,seed,dup)
        ok = r['o']>=r['d']-1e-9 and r['ratio']>=10
        if not ok: bad.append((C,dup,round(r['o'],3),round(r['ratio'],1)))
        print(f"C={C:6d} L={C*BP:8d} dup={dup:.2f} T={r['T']:3d} 歧义={r['n_amb']:3d} | "
              f"可判定 dense/ours={r['d']:.3f}/{r['o']:.3f} 全样本={r['da']:.3f}/{r['oa']:.3f} | "
              f"读取={r['read']/1e6:.3f}MB 低{r['ratio']:.1f}x | "
              f"解码={r['lat']:.1f}µs 含写入={r['lat_w']:.1f}µs {'OK' if ok else 'FAIL'}")
    print("\n失败:",bad)
    print("判定:","成功" if len(bad)==0 else "失败")
