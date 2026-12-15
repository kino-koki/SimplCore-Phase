// Copyright 2026 (C) 六安市青奈科技有限责任公司
// -*- coding: utf-8 -*-
//
// SimplCore 设备后端可移植层 —— 同一份算子源码由 nvcc 或 hipcc 编译。
//
// 为什么需要它
// ------------
// 原来的 CUDA kernel 把 NVIDIA 的 warp=32 写死在归约里（threadIdx.x & 31、>>5、
// offset=16、__shared__ warp_buf[8]）。海光 DCU 走 ROCm/HIP 生态，wavefront
// 宽度是 64，直接照搬会让 lane 掩码与二级归约错位。本层把「设备相关」的部分
// 收敛成三个宏/函数，kernel 主体数学一行不改：
//   * sc_warp_size()      —— 运行时取设备内建变量 warpSize（32 或 64）
//   * sc_shfl_down_sync   —— CUDA 的 __shfl_down_sync / HIP 的 __shfl_down
//   * sc_full_mask()      —— 全掩码，不再假设 32 位 lane
//
// 支持的实现（同一份 16-op 契约，见 backend_contract.py）：
//   CPU 参考 (sc_ref_backend.c) / CUDA (nvcc) / HIP (hipcc, 海光 DTK, 含 BW1000 DCU)
//
// 单一事实源（R2）
// ---------------
// 两级树归约的**结构参数**全部由 SC_NWARPS / SC_WARP_FIRST_OFFSET /
// SC_WARP2_FIRST_OFFSET 给出，设备版 sc_block_reduce 与 host 数值模拟
// sc_block_reduce_host_sim 共用同一组宏。改结构必须改宏，不许各改一份。
// 模拟版按 __shfl_down 语义（源 lane 越界时返回自身值）逐轮双缓冲更新，
// 因此可以在无 GPU 的机器上验证 32 宽 warp 与 64 宽 wavefront 数值等价。
//
// 诚实边界：本层是源码级可移植宏，不提供性能等价保证；模拟验证 ≠ 设备实跑。
// DCU 上的 wavefront 分化、寄存器占用、arch 参数由构建/部署侧工具链决定。
#ifndef SIMPLCORE_DEVICE_RUNTIME_H
#define SIMPLCORE_DEVICE_RUNTIME_H

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(__HCC__)
#  define SC_BACKEND_HIP 1
#  include <hip/hip_runtime.h>
#else
#  define SC_BACKEND_HIP 0
#endif

#if defined(__CUDACC__) && !SC_BACKEND_HIP
#  define SC_BACKEND_CUDA 1
#  include <cuda_runtime.h>
#else
#  define SC_BACKEND_CUDA 0
#endif

#define SC_BLOCK_THREADS 256
#define SC_MAX_WARPS_PER_BLOCK 16   /* 256/32=8 与 256/64=4 都覆盖 */

/* --- 两级树归约的结构参数（设备版与 host 模拟版共用）------------------- */
#define SC_NWARPS(ws)               (SC_BLOCK_THREADS / (ws))
#define SC_WARP_FIRST_OFFSET(ws)    ((ws) / 2)
#define SC_WARP2_FIRST_OFFSET(ws)   (SC_NWARPS(ws) / 2)

#if SC_BACKEND_HIP || SC_BACKEND_CUDA
#  define SC_HD __host__ __device__
#  define SC_DEVICE __device__
#  if SC_BACKEND_HIP
#    define sc_shfl_down_sync(mask, v, d) __shfl_down(v, d)
#  else
#    define sc_shfl_down_sync(mask, v, d) __shfl_down_sync(mask, v, d)
#  endif
static SC_DEVICE inline unsigned sc_full_mask(void) { return 0xffffffffu; }
static SC_DEVICE inline int sc_warp_size(void) { return warpSize; }
#else
/* 纯 host 分支：g++ 语法自检 + 数值模拟，不产生设备代码 */
#  define SC_HD
#  define SC_DEVICE
#  define __syncthreads() ((void)0)
#  define sc_shfl_down_sync(mask, v, d) (v)
struct ScThreadIdxStub { unsigned x; };
static ScThreadIdxStub sc_thread_idx_stub = {0};
#  define threadIdx sc_thread_idx_stub
static const int warpSize = 32;
static inline unsigned sc_full_mask(void) { return 0u; }
static inline int sc_warp_size(void) { return warpSize; }
#endif

/// 块内全归约：按运行时 warpSize 分两级，32/64 宽束都正确。
/// 调用方需提供 __shared__ float warp_buf[SC_MAX_WARPS_PER_BLOCK]。
static SC_DEVICE inline float sc_block_reduce(float partial, float* warp_buf) {
    const int ws      = sc_warp_size();                 // 32 (CUDA) / 64 (DCU)
    const int lane    = (int)(threadIdx.x) & (ws - 1);
    const int wid     = (int)(threadIdx.x) / ws;
    const int nwarps  = SC_NWARPS(ws);
    float sum = partial;
    for (int offset = SC_WARP_FIRST_OFFSET(ws); offset > 0; offset >>= 1)
        sum += sc_shfl_down_sync(sc_full_mask(), sum, offset);
    if (lane == 0 && wid < SC_MAX_WARPS_PER_BLOCK) warp_buf[wid] = sum;
    __syncthreads();
    float total = 0.0f;
    if (wid == 0) {
        total = (lane < nwarps) ? warp_buf[lane] : 0.0f;
        for (int offset = SC_WARP2_FIRST_OFFSET(ws); offset > 0; offset >>= 1)
            total += sc_shfl_down_sync(sc_full_mask(), total, offset);
        if (lane == 0) warp_buf[0] = total;
    }
    __syncthreads();
    return warp_buf[0];
}

/* =======================================================================
 * Host 数值模拟：与上面 sc_block_reduce 同源，用于无 GPU 环境下的 32/64 验收。
 *
 * 严格按 __shfl_down 语义：src_lane = lane + delta；若 src_lane >= ws，
 * 返回调用者自身当前值（不是 0）。每轮用双缓冲读上一轮的值，等价于
 * 设备端一次 __syncthreads() 后的 warp 内 shuffle 迭代。
 * 第二级只在 warp0 内做，offset 从 SC_WARP2_FIRST_OFFSET(ws) 折半。
 * ======================================================================= */
static inline float sc_block_reduce_host_sim(const float* partial, int ws) {
    const int nwarps = SC_NWARPS(ws);
    float cur[SC_BLOCK_THREADS], nxt[SC_BLOCK_THREADS];
    float warp_buf[SC_MAX_WARPS_PER_BLOCK];
    for (int t = 0; t < SC_BLOCK_THREADS; ++t) { cur[t] = partial[t]; nxt[t] = 0.0f; }
    for (int w = 0; w < SC_MAX_WARPS_PER_BLOCK; ++w) warp_buf[w] = 0.0f;

    /* stage 1：每个束内折半，lane0 得到该束的和 */
    for (int offset = SC_WARP_FIRST_OFFSET(ws); offset > 0; offset >>= 1) {
        for (int t = 0; t < SC_BLOCK_THREADS; ++t) {
            const int lane = t & (ws - 1);
            const int base = t - lane;
            const int src  = lane + offset;
            nxt[t] = cur[t] + ((src < ws) ? cur[base + src] : cur[t]);
        }
        for (int t = 0; t < SC_BLOCK_THREADS; ++t) cur[t] = nxt[t];
    }
    for (int w = 0; w < nwarps; ++w) warp_buf[w] = cur[w * ws];

    /* stage 2：warp0 的 nwarps 个局部和折半；其余 lane 初值为 0 */
    float s[64], s2[64];
    for (int i = 0; i < 64; ++i) { s[i] = 0.0f; s2[i] = 0.0f; }
    for (int i = 0; i < nwarps; ++i) s[i] = warp_buf[i];
    for (int offset = SC_WARP2_FIRST_OFFSET(ws); offset > 0; offset >>= 1) {
        for (int i = 0; i < ws; ++i)
            s2[i] = s[i] + (((i + offset) < ws) ? s[i + offset] : s[i]);
        for (int i = 0; i < ws; ++i) s[i] = s2[i];
    }
    return s[0];
}

#endif  // SIMPLCORE_DEVICE_RUNTIME_H
