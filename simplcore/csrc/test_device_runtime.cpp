// Copyright 2026 (C) 六安市青奈科技有限责任公司
// -*- coding: utf-8 -*-
//
// sc_block_reduce 的 host 数值验收（无需任何 GPU / torch / DTK）。
// 编译: g++ -std=c++14 -O2 -I. simplcore/csrc/test_device_runtime.cpp -o /tmp/sc_devtest
//
// 验三件事：
//   1. 结构宏在 32 / 64 宽束下给出正确的 nwarps 与 offset；
//   2. 两级树归约结果 == 串行参考和（浮点容差 2e-5，与仓库 1e-4 守护阈值同量级）；
//   3. warp=32 与 wavefront=64 的结果在容差内互相一致。
#include <cstdio>
#include <cmath>
#include <cstdint>
#include "simplcore/csrc/device_runtime.h"

static int failures = 0;
static void check(bool c, const char* what) {
    if (!c) { std::printf("  FAIL %s\n", what); ++failures; }
    else     { std::printf("  PASS %s\n", what); }
}
static float lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return (float)((int32_t)(s >> 8) % 20001) / 1000.0f - 10.0f;  // [-10, 10]
}

int main() {
    std::printf("== sc_block_reduce host 数值验收 ==\n");
    check(SC_NWARPS(32) == 8, "SC_NWARPS(32) == 8");
    check(SC_NWARPS(64) == 4, "SC_NWARPS(64) == 4");
    check(SC_WARP_FIRST_OFFSET(32) == 16, "warp offset 32 -> 16");
    check(SC_WARP_FIRST_OFFSET(64) == 32, "warp offset 64 -> 32");
    check(SC_WARP2_FIRST_OFFSET(32) == 4, "warp2 offset 32 -> 4");
    check(SC_WARP2_FIRST_OFFSET(64) == 2, "warp2 offset 64 -> 2");

    const int TRIALS = 8;
    double worst_rel = 0.0, worst_cross = 0.0;
    for (int tr = 0; tr < TRIALS; ++tr) {
        float p[SC_BLOCK_THREADS];
        uint32_t seed = 20261207u + (uint32_t)tr * 7919u;
        for (int t = 0; t < SC_BLOCK_THREADS; ++t) p[t] = lcg(seed);
        if (tr == 0) for (int t = 0; t < SC_BLOCK_THREADS; ++t) p[t] = 0.0f;  // 全零边界
        if (tr == 1) for (int t = 0; t < SC_BLOCK_THREADS; ++t) p[t] = 1.0f;  // 全一

        double ref = 0.0;
        for (int t = 0; t < SC_BLOCK_THREADS; ++t) ref += (double)p[t];
        const double denom = std::fmax(1.0, std::fabs(ref));
        const float a = sc_block_reduce_host_sim(p, 32);
        const float b = sc_block_reduce_host_sim(p, 64);
        const double ra = std::fabs((double)a - ref) / denom;
        const double rb = std::fabs((double)b - ref) / denom;
        const double cross = std::fabs((double)a - (double)b) / denom;
        worst_rel   = std::fmax(worst_rel,   std::fmax(ra, rb));
        worst_cross = std::fmax(worst_cross, cross);
        std::printf("  trial %d: ref=%.4f  ws32=%.4f  ws64=%.4f  rel=%.2e cross=%.2e\n",
                    tr, ref, a, b, std::fmax(ra, rb), cross);
        if (ra > 2e-5 || rb > 2e-5 || cross > 2e-5) {
            std::printf("  FAIL trial %d 超容差\n", tr); ++failures;
        }
    }
    check(worst_rel   <= 2e-5, "全部 trial 与串行参考和一致 (<=2e-5)");
    check(worst_cross <= 2e-5, "32 宽 warp 与 64 宽 wavefront 数值等价 (<=2e-5)");
    std::printf("== worst_rel=%.3e worst_cross=%.3e failures=%d ==\n",
                worst_rel, worst_cross, failures);
    return failures == 0 ? 0 : 1;
}
