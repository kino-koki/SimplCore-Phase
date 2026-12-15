// Copyright 2026 (C) 六安市青奈科技有限责任公司
// -*- coding: utf-8 -*-
//
// SRF CPU 参考热路径的**纯 host 结构 smoke**（无需 torch / GPU / DTK）。
// 编译: g++ -std=c++17 -O2 -I simplcore/csrc simplcore/csrc/test_srf_stream.cpp -o /tmp/test_srf
//
// 与 mixer_stream 的独立 reference 不同，这里不做逐式数值对照（复数 SSM 递推的
// 独立实现会另起一套公式，容易把"两份都错"包装成一致）。本测试验的是
// 结构性事实，任何一条挂掉都说明 host 路径不可编译 / 状态没推进 / 不确定：
//   1) 连续 6 步全部输出有限；
//   2) 复数状态 h_re/h_im 确实被原地推进；
//   3) energy 运行和单调不减（证据门分母口径）；
//   4) 同输入 + 同初态重放，结果**逐位一致**（确定性，P0 回滚的前提）；
//   5) 全关开关（content/evidence/uncertainty/out_gate=false）仍可跑且有限；
//   6) K=1（无 conv_buf）分支可跑。
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>
#include "srf_stream.h"

namespace {
int failures = 0;
void check(bool c, const char* what) {
    if (!c) { std::printf("  FAIL %s\n", what); ++failures; }
    else    { std::printf("  PASS %s\n", what); }
}
std::vector<float> rnd(std::mt19937& g, size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = d(g);
    return v;
}
bool all_finite(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}
}  // namespace

int main() {
    std::printf("== SRF host 结构 smoke ==\n");
    const int B = 2, D = 8, M = 4, K = 3, STEPS = 6;
    std::mt19937 g(20261208u);

    srf::SrfStreamWeights w;
    w.B = B; w.D = D; w.M = M; w.K = K;
    w.content_gate = true; w.evidence_gate = true;
    w.uncertainty_gate = true; w.out_gate = false;
    w.eps = 1e-6f; w.gate_eps = 1e-6f; w.out_scale = 1.0f;
    w.ev_gain = 0.35f; w.ev_pos_gain = 0.0f; w.ev_bias = -0.4f;
    w.unc_logit = 0.2f; w.dt_bias = 0.01f;

    auto wnorm  = rnd(g, D, 0.7f, 1.3f);
    auto in_w   = rnd(g, D * D, -0.12f, 0.12f);
    auto gate_w = rnd(g, D * D, -0.12f, 0.12f);
    auto out_w  = rnd(g, D * D, -0.12f, 0.12f);
    auto b_in   = rnd(g, M * D, -0.2f, 0.2f);
    auto coef   = rnd(g, M * D, -0.2f, 0.2f);
    auto skip   = rnd(g, D, -0.1f, 0.1f);
    auto dt_w   = rnd(g, D, -0.1f, 0.1f);
    auto local_w= rnd(g, D * K, -0.2f, 0.2f);
    auto rho    = rnd(g, M, 0.80f, 0.98f);       // (0,1)，避免 log(1)=0 的钳位分支
    auto theta  = rnd(g, M, 0.15f, 2.9f);

    w.wnorm = wnorm.data(); w.in_w = in_w.data(); w.gate_w = gate_w.data();
    w.out_w = out_w.data(); w.b_in = b_in.data(); w.coef = coef.data();
    w.skip = skip.data(); w.dt_w = dt_w.data(); w.local_w = local_w.data();
    w.rho = rho.data(); w.theta = theta.data();

    std::vector<float> x(B * D), y_t(B * D);
    std::vector<float> h_re(B * M * D, 0.0f), h_im(B * M * D, 0.0f);
    std::vector<float> conv_buf(B * (K - 1) * D, 0.0f), energy(B, 0.0f);
    std::vector<float> workspace(4 * B * D, 0.0f);

    auto run_steps = [&](int steps, bool gates_on) {
        // 每次重放用**局部固定种子**，否则共享 g 会让两次调用吃掉不同随机数、
        // 把"输入不同"误判成"实现不确定"（本测试第一版就踩过这个坑）。
        std::mt19937 gg(20261208u + (gates_on ? 0u : 1000u));
        w.content_gate = gates_on; w.evidence_gate = gates_on;
        w.uncertainty_gate = gates_on;
        std::fill(h_re.begin(), h_re.end(), 0.0f);
        std::fill(h_im.begin(), h_im.end(), 0.0f);
        std::fill(conv_buf.begin(), conv_buf.end(), 0.0f);
        std::fill(energy.begin(), energy.end(), 0.0f);
        std::vector<float> hist;
        bool finite = true, mono = true, changed = false;
        std::vector<float> h0 = h_re;
        for (int s = 0; s < steps; ++s) {
            x = rnd(gg, B * D, -1.0f, 1.0f);
            w.length = s;
            std::vector<float> prev_e = energy;
            srf::srf_stream_step_host(x.data(), y_t.data(), h_re.data(), h_im.data(),
                                      conv_buf.data(), energy.data(),
                                      workspace.data(), w);
            finite &= all_finite(y_t) && all_finite(h_re) && all_finite(h_im)
                      && all_finite(energy) && all_finite(conv_buf);
            for (int b = 0; b < B; ++b) if (energy[b] + 1e-6f < prev_e[b]) mono = false;
            hist.insert(hist.end(), y_t.begin(), y_t.end());
        }
        for (size_t i = 0; i < h_re.size(); ++i)
            if (h_re[i] != h0[i]) { changed = true; break; }
        return std::make_tuple(finite, mono, changed, hist);
    };

    auto r1 = run_steps(STEPS, true);
    check(std::get<0>(r1), "6 步输出/状态/能量/conv_buf 全部有限");
    check(std::get<1>(r1), "energy 运行和单调不减");
    check(std::get<2>(r1), "复数状态 h_re 被原地推进");

    auto r2 = run_steps(STEPS, true);
    const auto& a = std::get<3>(r1);
    const auto& b = std::get<3>(r2);
    bool same = a.size() == b.size();
    for (size_t i = 0; same && i < a.size(); ++i) same = (a[i] == b[i]);
    check(same, "同初态重放逐位一致（确定性 / 回滚前提）");

    auto r3 = run_steps(2, false);
    check(std::get<0>(r3), "四门全关仍可跑且有限");

    // K=1：无 conv_buf 分支
    std::mt19937 gg_fixed(4242u);
    w.K = 1; w.local_w = local_w.data();
    std::vector<float> x1 = rnd(gg_fixed, B * D, -1.0f, 1.0f);
    std::vector<float> y1(B * D), hr(B * M * D, 0.0f), hi(B * M * D, 0.0f), en(B, 0.0f);
    w.length = 0;
    srf::srf_stream_step_host(x1.data(), y1.data(), hr.data(), hi.data(),
                              nullptr, en.data(), workspace.data(), w);
    check(all_finite(y1), "K=1 / conv_buf=nullptr 分支可跑");

    std::printf("== failures=%d ==\n", failures);
    return failures == 0 ? 0 : 1;
}
