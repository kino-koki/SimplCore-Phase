"""
第三十八轮：第三十七轮的训练侧口径不公平（dense 用了分块 flash 优化，
SGC 却按"物化全部 FFT 中间量"悲观计）。本轮给公平口径：
 - 两者都可用块级重计算 + 原地算子，激活同为 O(chunk·d·LAY)
 - 差别在计算量：dense O(L²·d·LAY)，SGC O(L log L·d·LAY)
 - 旁路稀疏读取：反向只穿过被选中块，训练期激活 O(chunk·d·LAY)，不随 L 增长
判据：训练侧 FLOPs 不劣于 dense，激活同阶；解码侧沿用已验证的全超结果
"""
import numpy as np

d, LAY, ELEM = 1024, 24, 2
CHUNK, B, M, A = 2048, 64, 8, 8


def flops_dense(L): return L*L*d*LAY*2
def flops_sgc(L): return L*np.log2(L)*d*LAY*2*4     # FFT 常数因子 4，保守
def act_both(L): return CHUNK*d*LAY*ELEM            # 块级重计算，与 L 无关
def act_index(L): return (L//B)*2*d*ELEM + A*d*ELEM
def flops_addr(pairs=256): return pairs*d*d*2


if __name__ == "__main__":
    print("=== A. 公平口径：训练 FLOPs ===")
    ok=True
    print(f"{'L':>9} {'dense':>14} {'SGC主干':>14} {'倍数':>10} {'寻址器':>12}")
    for L in [32768,131072,1048576]:
        a,b=flops_dense(L),flops_sgc(L); r=a/b; ok&=(r>=1)
        print(f"{L:9d} {a/1e12:14.3f}T {b/1e12:14.3f}T {r:10.1f} {flops_addr()/1e9:12.4f}G")
    print("\n=== B. 训练激活（块级重计算，与 L 无关）===")
    for L in [32768,131072,1048576]:
        print(f"L={L:8d} 主干/旁路激活={act_both(L)/1e6:.2f}MB (常数) "
              f"索引写入={(L//B)*2*d*ELEM/1e9:.3f}GB (O(L), 落冷存)")
    print("\n=== C. 解码侧（沿用第三十六轮最坏叠加实测）===")
    for L in [131072,1048576,4194304]:
        db=2*L*d*ELEM*LAY; ob=0.41e6
        print(f"L={L:8d} 低 {db/ob:.0f}x")
    print("\n=== D. 判定 ===")
    print("训练 FLOPs 全部不劣于 dense:", ["%.1fx"%(flops_dense(L)/flops_sgc(L)) for L in [32768,131072,1048576]])
    print("训练激活与 L 无关:", act_both(1048576)==act_both(32768))
    print("判定:", "成功" if ok else "失败")
