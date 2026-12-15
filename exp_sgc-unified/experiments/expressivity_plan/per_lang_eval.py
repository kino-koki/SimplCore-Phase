#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""分语种 ppl 评测：温度采样配比是否真的提升多语言公平性？

上一轮把「数据配比是公平性最大杠杆」当成叙事；本轮把它变成可证伪判据。
关键口径（跑前固定）：
  * **两套语料共享逐字节相同的 val split**（build_balanced_corpus.py 保证），
    因此「总平均 ppl」与「分语种 ppl」都在同一批 held-out 窗口上算，可比；
  * 语种标签由 val 窗口的字符脚本主导占比推断（天城文/阿拉伯文/假名/汉字/
    拉丁），en 与 fr 无法可靠分开 ⇒ 合并为 latin 并如实标注；
  * 3 seeds，报每语种 ppl 的均值与 std；
  * 预注册判据：均衡配比相对原配比的**离散度**（各语种 ppl 的变异系数 CV）
    下降 ≥10% ⇒ 「公平性提升」成立；若总平均变差但 CV 下降，如实记为
    「公平性换总平均」的取舍，不粉饰。

训练/建模完全复用官方 equal_budget harness 的组件（_default_sc_cfg /
train_arm / open_window_source / match_ts_layers / TransformerBaseline），
不自写训练循环。CI 夹具规模，不构成规模化质量结论。

输出: per_lang_eval.json
"""
from __future__ import annotations
import json, math, sys, time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from simplcore.core.eval.equal_budget import (                             # noqa: E402
    _default_sc_cfg, open_window_source, train_arm, _window_losses,
    match_ts_layers, ts_train_flops_per_token, TSConfig, TransformerBaseline)
from simplcore.core.model.model import SimplCoreModel                      # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "per_lang_eval.json"
ORIG = "/data/workspace/runs/real_multilang"
BAL = "/data/workspace/runs/real_multilang_bal"
SEEDS = (0, 1, 2)
TOKENS, BATCH, LR = 64000, 8, 1e-3
OV = dict(sgc_u_trapezoid=True, sgc_u_phase=True, sgc_u_mimo_rank=4)


def script_of(ch):
    if len(ch) != 1:
        return None
    o = ord(ch)
    if 0x0900 <= o <= 0x097F: return "hi(deva)"
    if 0x0600 <= o <= 0x06FF: return "ar(arab)"
    if 0x3040 <= o <= 0x30FF: return "ja(kana)"
    if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF: return "zh(han)"
    if (0x0041 <= o <= 0x024F or 0x1E00 <= o <= 0x1EFF): return "latin(en/fr)"
    return None


def classify(root, src):
    chars = json.loads((Path(root) / "vocab.json").read_text(encoding="utf-8"))["chars"]
    groups = defaultdict(list)
    for i in range(src.n_windows):
        w = src.window(i).tolist()
        cnt = defaultdict(int)
        for t in w:
            if 0 <= t < len(chars):
                s = script_of(chars[t])
                if s: cnt[s] += 1
        best = max(cnt, key=cnt.get) if cnt else None
        share = (cnt[best] / max(1, sum(cnt.values()))) if best else 0.0
        groups[best if share >= 0.15 else "mixed"].append(i)
    return {k: v for k, v in groups.items()}


def build_arm(root, arm, seed):
    """复用官方组件构造并训练一臂，返回 (模型, val源)。"""
    src = open_window_source(root, "train",
                             max_windows=max(64, TOKENS // 255 * 2))
    ev = open_window_source(root, "val")
    seq_len = ev.seq_len
    if arm == "sc":
        cfg = _default_sc_cfg("smoke", mixer="sgc", **OV)
        cfg.vocab_size = ev.vocab_size
        cfg.validate()
        torch.manual_seed(seed)
        m = SimplCoreModel(cfg)
        res = train_arm("simplcore", m, src, TOKENS, seq_len, eval_source=ev,
                        seed=seed, lr=LR, batch_size=BATCH)
    else:
        cfg = _default_sc_cfg("smoke", mixer="sgc", **OV)
        cfg.vocab_size = ev.vocab_size
        cfg.validate()
        from simplcore.core.eval.scaling import non_embedding_params
        sc_ne = int(non_embedding_params(cfg))
        ts_ffn = int(cfg.ffn_hidden or cfg.ffn_ratio * cfg.dim)
        ts_layers, _ = match_ts_layers(sc_ne, max(cfg.dim, 16), ts_ffn, cfg.num_layers)
        torch.manual_seed(seed + 1)
        m = TransformerBaseline(TSConfig(
            vocab_size=ev.vocab_size, dim=max(cfg.dim, 16), num_layers=ts_layers,
            ffn_hidden=ts_ffn, num_heads=max(1, max(cfg.dim, 16) // 32)))
        res = train_arm("transformer", m, src, TOKENS, seq_len, eval_source=ev,
                        seed=seed, lr=LR, batch_size=BATCH)
    if res.state_dict is not None:
        m.load_state_dict(res.state_dict)
    return m, ev


def ppl_of(m, src, idxs):
    if not idxs: return None
    ce = _window_losses(m, src, idxs)
    return {"ppl": round(float(torch.exp(ce.mean())), 4),
            "mean_ce": round(float(ce.mean()), 5),
            "worst_ce": round(float(ce.max()), 5),
            "n_windows": len(idxs)}


def main():
    out = {"protocol": {
        "question": "温度采样配比是否提升多语言公平性？",
        "corpora": {"orig": ORIG, "balanced": BAL},
        "val_identical": "build_balanced_corpus.py: same val sha256, byte-identical",
        "seeds": list(SEEDS), "tokens": TOKENS, "baseline": "transformer",
        "label": "dominant Unicode script >=0.15 share; en/fr merged as latin",
        "criterion": "CV of per-language ppl drops >=10% on balanced corpus",
        "scope": "CI fixture (smoke/dim32/2 layers/64k tokens), CPU-only"},
        "data": {}, "results": {}}
    groups = {}
    for tag, root in (("orig", ORIG), ("balanced", BAL)):
        _, ev = open_window_source(root, "val"), None
        src = open_window_source(root, "val")
        g = classify(root, src)
        groups[tag] = g
        out["data"][tag] = {"val_windows": src.n_windows,
                            "groups": {k: len(v) for k, v in g.items()}}
        print(tag, "val", src.n_windows, out["data"][tag]["groups"], flush=True)
    # 两套 val 必须逐字节一致
    a = open_window_source(ORIG, "val"); b = open_window_source(BAL, "val")
    same = a.n_windows == b.n_windows and all(
        torch.equal(a.window(i), b.window(i)) for i in range(a.n_windows))
    out["data"]["val_byte_identical"] = bool(same)
    print("val byte-identical", same, flush=True)

    for tag, root in (("orig", ORIG), ("balanced", BAL)):
        out["results"][tag] = {}
        for arm in ("sc", "transformer"):
            per_seed = []
            for seed in SEEDS:
                t0 = time.time()
                m, src = build_arm(root, arm, seed)
                rec = {"seed": seed, "langs": {},
                       "overall": ppl_of(m, src, list(range(src.n_windows)))}
                for lang, idxs in groups[tag].items():
                    if len(idxs) >= 4:
                        rec["langs"][lang] = ppl_of(m, src, idxs)
                per_seed.append(rec)
                print(f"[{tag:8s} {arm:11s} seed{seed}] overall={rec['overall']['ppl']} "
                      f"langs={ {k: v['ppl'] for k, v in rec['langs'].items()} } "
                      f"wall={time.time()-t0:.1f}s", flush=True)
                json.dump({**out, "results": out["results"]},
                          open(OUT, "w"), ensure_ascii=False, indent=2)
            out["results"][tag][arm] = per_seed

    def cv(rec):
        v = [x["ppl"] for x in rec["langs"].values()]
        return (float(torch.tensor(v).std(unbiased=False) / torch.tensor(v).mean())
                if len(v) > 1 else 0.0)
    summ = {}
    for tag in ("orig", "balanced"):
        for arm in ("sc", "transformer"):
            rs = out["results"][tag][arm]
            cvs = [cv(r) for r in rs]
            ov = [r["overall"]["ppl"] for r in rs]
            langmean = {}
            for lang in rs[0]["langs"]:
                vs = [r["langs"][lang]["ppl"] for r in rs if lang in r["langs"]]
                langmean[lang] = {"mean": round(sum(vs)/len(vs), 4),
                                  "std": round(float(torch.tensor(vs).std(unbiased=False)), 4)}
            summ[f"{tag}/{arm}"] = {
                "overall_ppl_mean": round(sum(ov)/len(ov), 4),
                "cv_per_lang_mean": round(sum(cvs)/len(cvs), 5),
                "cv_per_seed": [round(x, 5) for x in cvs],
                "langs": langmean}
    out["summary"] = summ
    o, b = summ["orig/sc"]["cv_per_lang_mean"], summ["balanced/sc"]["cv_per_lang_mean"]
    drop = (o - b) / o if o else 0.0
    out["verdict"] = {
        "cv_orig": o, "cv_balanced": b, "cv_drop": round(drop, 5),
        "fairness_improved": drop >= 0.10,
        "overall_ppl_orig": summ["orig/sc"]["overall_ppl_mean"],
        "overall_ppl_balanced": summ["balanced/sc"]["overall_ppl_mean"],
        "overall_ppl_worse": summ["balanced/sc"]["overall_ppl_mean"] >
                             summ["orig/sc"]["overall_ppl_mean"],
        "note": "CV 下降但总平均变差 ⇒ 公平性换总平均；如实记为取舍，不包装成胜利"}
    print("VERDICT", out["verdict"], flush=True)
    json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
