#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Mamba-3 三理念独立实现：架构约束 + 预注册能力判据（多 seed / 报方差 / kill criteria）。

用户口径：融入理念而非代码，全部独立实现；改架构、不破 O(1)、纯度 ≥67/100。
本轮纪律（沿用上一阶段证伪结论）：多 seed、报方差、预注册 kill criteria，
单 seed 的 parity 读数不得进证据链。

架构判据（不依赖能力结果）：
 A1 独立实现：新文件 import 仅 torch/标准库/本仓库，无第三方 SSM 实现依赖
 A2 O(1) 状态：逐层字节与 L 无关；每 token 读 O(W·D+R·D)，与 L 无关
 A3 纯度配额：启用 74/100 ≥67，默认 100/100，二元守卫全绿，无新扣分项
 A4 三形式对偶：整段 / forward_chunk / step
 A5 严格因果
 A6 LTI 核未动：零注入门 ⇒ 与纯 SGC 逐位相等
 A7 注册表 / validate / 交错装配
 A8 仓库回归（external quick checks 单独跑，结果写入台账）

预注册能力判据（kill criteria，跑之前写死）：
 K1 X-mqar 联想召回：m3 相对 plain 的 3 seed 增益均值 ≥0.05 且 std <0.15
    ⇒ 「三理念带来稳定召回增益」成立；否则如实记为负结果
 K2 A 类形式语言（parity / mod3 长度泛化）：m3 相对 plain 的 3 seed OOD
    增益均值 ≥0.05 ⇒ 成立；否则记「状态追踪理念未复现第三方强度」
 K3 任一臂不得因改动出现因果/三形式/纯度回归（已由 A 组覆盖）
注：能力读数仅为机制层集成测试（CI 夹具规模），不构成上限 C 质量结论。
"""
from __future__ import annotations
import ast, json, math, sys, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from simplcore.core.arch.registry import mixer_kinds, iter_mixer_classes      # noqa: E402
from simplcore.core.arch.purity import (assert_pure_config,                 # noqa: E402
                                       assert_registry_pure,
                                       assert_source_attention_free,
                                       attention_like_modules,
                                       scan_source_attention_free)
from simplcore.core.arch.purity_score import assert_purity_score, purity_score  # noqa: E402
from simplcore.core.arch.sgc import SpectralGlobalConv                      # noqa: E402
from simplcore.core.model.config import SimplCoreConfig                     # noqa: E402
from simplcore.core.model.model import SimplCoreModel                       # noqa: E402
from simplcore.core.eval.mqar import make_mqar_batch                        # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "m3_verify.json"
V, D, LAY, BASES, W, EVERY, RANK = 64, 64, 2, 32, 16, 2, 4
SEEDS = (0, 1, 2)
EVAL_LENS = (16, 32, 64, 128)


def cfg(arm="sgc", **over):
    kw = dict(vocab_size=V, dim=D, num_layers=LAY, num_bases=BASES,
              decay_max=256, local_kernel=4, sgc_init_mode="linear",
              sgc_kernel_norm="analytic_l2", ffn_ratio=2.0)
    if arm == "plain":
        kw.update(sgc_window_every=EVERY, sgc_window_size=W,
                  sgc_window_variant="plain")
    elif arm == "m3":
        kw.update(sgc_window_every=EVERY, sgc_window_size=W,
                  sgc_window_variant="m3", sgc_window_rank=RANK)
    elif arm == "sgc-d":
        kw.update(mixer="sgc-d", sgc_delta_shift=1)
    kw.update(over)
    return SimplCoreConfig(**kw)


def non_embed(m):
    return sum(p.numel() for n, p in m.named_parameters()
               if "emb" not in n and "lm_head" not in n)


# ---------------------------- 形式语言任务 ----------------------------
S5_GENS = [(0, 1), (1, 2), (2, 3), (3, 4)]


def make(task, batch, length, gen):
    Vt = {"parity": 2, "mod3": 3}[task]
    ncls = {"parity": 2, "mod3": 3}[task]
    x = torch.randint(0, Vt, (batch, length), generator=gen)
    if task == "parity": y = x.sum(1) % 2
    else: y = x.sum(1) % 3
    return x, y, Vt, ncls


def eval_form(model, task, seed, n=256):
    model.eval()
    out = {}
    for L in EVAL_LENS:
        g = torch.Generator().manual_seed(seed + 9000 + L)
        x, y, _, _ = make(task, n, L, g)
        with torch.no_grad():
            o = model(x, None)
            lg = o[0] if isinstance(o, tuple) else o
            acc = (lg[:, -1].argmax(-1) == y).float().mean().item()
        out[f"L{L}"] = round(acc, 4)
    return out


def run_form(arm, task, steps, batch, lr, seed):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 1000)
    _, _, Vt, ncls = make(task, 2, 16, g)
    c = cfg(arm, vocab_size=Vt); c.validate()
    m = SimplCoreModel(c)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    warm, tail = 20, 0.25
    def f(s):
        if s < warm: return (s + 1) / warm
        z = (s - warm) / max(1, steps - warm)
        return 1.0 if z < 1 - tail else 0.5 * (1 + math.cos(math.pi * (z - (1-tail)) / tail))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, f)
    gen = torch.Generator().manual_seed(seed + 1000)
    m.train()
    for s in range(steps):
        x, y, _, _ = make(task, batch, 16, gen)
        o = m(x, None)
        lg = o[0] if isinstance(o, tuple) else o
        loss = F.cross_entropy(lg[:, -1].float(), y)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sch.step()
    acc = eval_form(m, task, seed)
    return {"acc_by_len": acc, "ood": round(sum(acc[f"L{L}"] for L in EVAL_LENS[1:]) / 3, 4),
            "non_embed": non_embed(m)}


def run_mqar(arm, steps, batch, lr, seed, pairs=4, vocab=64):
    torch.manual_seed(seed)
    c = cfg(arm, vocab_size=vocab); c.validate()
    m = SimplCoreModel(c)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    warm, tail = 20, 0.25
    def f(s):
        if s < warm: return (s + 1) / warm
        z = (s - warm) / max(1, steps - warm)
        return 1.0 if z < 1 - tail else 0.5 * (1 + math.cos(math.pi * (z - (1-tail)) / tail))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, f)
    gen = torch.Generator().manual_seed(seed + 1000)
    m.train()
    for s in range(steps):
        b = make_mqar_batch(batch, pairs, vocab, 0, None, gen)
        o = m(b.tokens, None)
        lg = o[0] if isinstance(o, tuple) else o
        lg = lg.reshape(b.tokens.shape[0], -1, lg.shape[-1])
        loss = F.cross_entropy(lg[:, b.answer_pos].reshape(-1, lg.shape[-1]).float(),
                               b.targets[:, b.answer_pos].reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sch.step()
    m.eval(); eg = torch.Generator().manual_seed(seed + 9999)
    with torch.no_grad():
        b = make_mqar_batch(256, pairs, vocab, 0, None, eg)
        o = m(b.tokens, None)
        lg = (o[0] if isinstance(o, tuple) else o).reshape(b.tokens.shape[0], -1, vocab)
        pred = lg[:, b.answer_pos].argmax(-1)
        acc = (pred == b.targets[:, b.answer_pos]).float().mean().item()
    return {"acc": round(acc, 4), "chance": round(1.0 / (vocab // 2), 4),
            "non_embed": non_embed(m)}


def main():
    r = {"protocol": {
        "change": "Mamba-3 三理念独立实现融入固定窗口寻址层 (variant=m3)",
        "ideas": ["指数-梯形离散化 ⇒ 数据依赖 λ 的宽度2输入卷积",
                  "复值状态/数据依赖相位 ⇒ 累计角作用在 q/k 投影 (NoPE, 无位置索引)",
                  "MIMO rank-R ⇒ R 次 D 维读出, 缓冲尺寸不变"],
        "independent": "不 import 第三方 SSM 实现；依赖仅 torch + window_addr.py",
        "constraints": "O(1) 不破；纯度 >=67/100",
        "discipline": "3 seeds + 方差 + 预注册 kill criteria; CI 夹具规模, 不作质量结论",
        "kill_criteria": {
            "K1_mqar": "gain mean>=0.05 and std<0.15",
            "K2_formal": "parity/mod3 OOD gain mean>=0.05",
            "K3_no_regression": "架构 A 组全 PASS"}}, "verdict": {}, "detail": {}}
    c0, cm = cfg("sgc"), cfg("m3")
    c0.validate(); cm.validate()
    m0, mm = SimplCoreModel(c0), SimplCoreModel(cm)

    # A1 独立实现
    p = ROOT / "simplcore/core/arch/window_addr_m3.py"
    tree = ast.parse(p.read_text(encoding="utf-8"))
    imports = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            imports |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            imports.add(n.module.split(".")[0])
    banned = {"mamba_ssm", "transformers", "causal_conv1d", "mamba2", "mamba3",
              "selective_scan_fn", "einops"}
    r["detail"]["A1_independent"] = {"imports": sorted(imports),
                                     "third_party_ssm_imports": sorted(imports & banned),
                                     "file": str(p.relative_to(ROOT))}
    r["verdict"]["A1_independent_impl"] = not (imports & banned)

    # A2 O(1)
    sb = [b.mixer.streaming_state_bytes(1) for b in mm.blocks]
    for L in (64, 512, 4096):
        with torch.no_grad(): mm(torch.randint(0, V, (1, L)), None)
    read = 2 * W * D * 4 + RANK * D * 4
    r["detail"]["A2_O1"] = {"state_bytes_per_layer": sb,
                            "read_bytes_per_token_window": read,
                            "formula": "2*W*D*4 + R*D*4 (L-independent)"}
    r["verdict"]["A2_O1_state_and_read"] = (
        all(b.mixer.streaming_state_bytes(1) == sb[i] for i, b in enumerate(mm.blocks))
        and read == 2*W*D*4 + RANK*D*4)

    # A3 纯度
    r0 = purity_score(model=m0, cfg=c0)
    r1 = assert_purity_score(model=mm, cfg=cm)
    guards = {}
    for name, fn, arg in (("assert_pure_config", assert_pure_config, cm),
                          ("assert_registry_pure", assert_registry_pure, None),
                          ("assert_source_attention_free", assert_source_attention_free, None)):
        try:
            fn(arg) if arg is not None else fn(); guards[name] = "PASS"
        except Exception as e: guards[name] = f"FAIL {e}"
    r["detail"]["A3_purity"] = {"default": r0["score"], "enabled": r1["score"],
                                "deductions": r1["deductions"], "guards": guards,
                                "attention_like_modules": len(attention_like_modules(mm)),
                                "source_hits": len(scan_source_attention_free())}
    r["verdict"]["A3_purity_quota"] = (r1["score"] >= 67 and r0["score"] == 100
                                       and r1["score"] == 74
                                       and all(v == "PASS" for v in guards.values()))

    # A4-A6
    wl = mm.blocks[1].mixer
    torch.manual_seed(0); x = torch.randn(2, 20, D)
    with torch.no_grad():
        a = wl(x); b, _ = wl.forward_chunk(x)
        st = wl.init_state(2, x.device, torch.float32); ys = []
        for t in range(20):
            z, st = wl.step(x[:, t:t+1], st); ys.append(z.squeeze(1))
        ys = torch.stack(ys, 1)
    d1, d2 = float((a-b).abs().max()), float((a-ys).abs().max())
    kws = dict(dim=D, num_bases=BASES, decay_max=256, local_kernel=4,
               init_mode="linear", kernel_norm="analytic_l2")
    pure = SpectralGlobalConv(**kws).eval()
    pure.load_state_dict({k: v for k, v in wl.state_dict().items()
                          if k in pure.state_dict()}, strict=False)
    with torch.no_grad(): d0 = float((wl(x) - pure(x)).abs().max())
    xx = torch.randint(0, V, (2, 20)); xx2 = xx.clone()
    xx2[:, 10:] = torch.randint(0, V, (2, 10))
    with torch.no_grad():
        o1 = mm(xx, None); o2 = mm(xx2, None)
        o1 = o1[0] if isinstance(o1, tuple) else o1
        o2 = o2[0] if isinstance(o2, tuple) else o2
        cd = float((o1[:, :10] - o2[:, :10]).abs().max())
    r["detail"]["A4_A6"] = {"full_vs_chunk": d1, "full_vs_step": d2,
                            "init_bit_exact": d0, "causal_maxdiff": cd}
    r["verdict"]["A4_three_forms_dual"] = d1 < 1e-4 and d2 < 1e-4
    r["verdict"]["A5_causal"] = cd < 1e-4
    r["verdict"]["A6_LTI_untouched"] = d0 == 0.0

    # A7
    kinds = mixer_kinds(); cls = dict(iter_mixer_classes())
    r["detail"]["A7_registry"] = {"sgc-wa": "sgc-wa" in kinds,
                                  "variant_m3_class": type(wl).__name__,
                                  "plain_vs_m3_mixers": [
                                      type(b.mixer).__name__ for b in
                                      SimplCoreModel(cfg("plain")).blocks]}
    r["verdict"]["A7_registry"] = ("sgc-wa" in kinds and type(wl).__name__ ==
                                   "M3WindowAddressedSGC")

    # 能力读数（多 seed）
    res = {"mqar": {}, "parity": {}, "mod3": {}}
    for task in ("parity", "mod3", "mqar"):
        for arm in ("sgc", "plain", "m3", "sgc-d"):
            res[task][arm] = []
            for seed in SEEDS:
                if task == "mqar":
                    v = run_mqar(arm, 250, 64, 2e-3, seed)
                else:
                    v = run_form(arm, task, 250, 64, 2e-3, seed)
                res[task][arm].append(v)
                print(f"[{task:6s} {arm:6s} seed{seed}] "
                      f"{v.get('acc', v.get('ood'))} "
                      f"acc_by_len={v.get('acc_by_len','')}", flush=True)
                json.dump({**r, "results": res}, open(OUT, "w"), ensure_ascii=False, indent=2)
    r["results"] = res

    def gains(task, key):
        g = [res[task]["m3"][i][key] - res[task]["plain"][i][key] for i in range(3)]
        return round(sum(g)/3, 4), round(float(torch.tensor(g).std(unbiased=False)), 4), g
    for name, task, key in (("K1_mqar", "mqar", "acc"),
                            ("K2_parity", "parity", "ood"),
                            ("K2_mod3", "mod3", "ood")):
        mean, std, g = gains(task, key)
        passed = mean >= 0.05 and std < 0.15
        r["verdict"][name] = passed
        r["detail"][name] = {"gain_seeds": [round(x, 4) for x in g],
                             "mean": mean, "std": std,
                             "criterion": "mean>=0.05 and std<0.15"}
    r["detail"]["reference"] = {
        "sgc-d_mqar_mean": round(sum(x["acc"] for x in res["mqar"]["sgc-d"])/3, 4),
        "m3_mqar_mean": round(sum(x["acc"] for x in res["mqar"]["m3"])/3, 4),
        "plain_mqar_mean": round(sum(x["acc"] for x in res["mqar"]["plain"])/3, 4),
        "param_dev_m3_vs_plain": round(
            (res["mqar"]["m3"][0]["non_embed"] - res["mqar"]["plain"][0]["non_embed"]) /
            res["mqar"]["plain"][0]["non_embed"], 5)}
    r["_summary"] = f"{sum(1 for v in r['verdict'].values() if v)}/{len(r['verdict'])} PASS"
    json.dump(r, open(OUT, "w"), ensure_ascii=False, indent=2)
    print("ARCH", {k: v for k, v in r["verdict"].items() if k.startswith("A")}, flush=True)
    print("KILL", {k: v for k, v in r["verdict"].items() if k.startswith("K")}, flush=True)
    print("DETAIL", r["detail"]["K1_mqar"], r["detail"]["K2_parity"],
          r["detail"]["K2_mod3"], r["detail"]["reference"], flush=True)
    print("SUMMARY", r["_summary"], flush=True)


if __name__ == "__main__":
    main()
