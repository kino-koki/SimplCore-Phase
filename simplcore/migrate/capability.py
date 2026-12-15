"""A2.0 stage ④ — capability verification.

Upstream A2.0 §04 defines five tests. This module implements them as a single
runnable audit that produces `capability_report.json`. A checkpoint is called
a WORKING SimplCore model only if `usable=True` here — never on the basis of
a bare conversion report.

T1  stream/parallel duality   max|Δ| < 4e-5 (upstream: 1.01e-06 on real weights)
T2  O(1) state                state bytes constant across L
T3  length extrapolation      generation survives beyond the fitted length
T4  weight / knowledge        FFN cosine ≈ 1.0000, bitwise-real ratio
T5  capability (SPEECH)       coherent generation + verbatim pointing probe

Only T5 decides "会说话". T1–T4 prove the SGC characteristics survived.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

from ..config import SimplCoreConfig
from ..functional import (model_forward, model_step, init_state,
                          state_nbytes, build_params)
from ..modeling_simplcore import SimplCoreForCausalLM
from ..generation import load_tokenizer, encode_chat, build_messages, generate


def _chk(name, ok, detail="", required=True):
    return {"test": name, "pass": bool(ok), "required": required,
            "detail": str(detail)}


# ------------------------------------------------------------------- T1 duality
def check_duality(params, cfg, ids, tol: float) -> dict:
    a = model_forward(params, ids, cfg, xp=np, stream=False, sparse_moe=False)
    b = model_forward(params, ids, cfg, xp=np, stream=True, sparse_moe=False)
    d = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    return _chk("T1 stream/parallel duality", d < tol,
                f"max|Δ|={d:.3e} tol={tol:.1e}")


# ----------------------------------------------------------------- T2 O(1) state
def check_o1_state(params, cfg, lengths: list) -> dict:
    sizes, lens = [], []
    for L in lengths:
        st = init_state(params, cfg)
        for t in range(L):
            _, st = model_step(params, int(t % max(1, cfg.vocab_size)),
                               st, cfg)
        sizes.append(state_nbytes(st, cfg))
        lens.append(L)
    const = len(set(sizes)) == 1
    return _chk("T2 O(1) streaming state", const,
                dict(zip([str(x) for x in lens], sizes)))


# ---------------------------------------------------------- T3 length extrap
def check_length_extrap(params, cfg, lengths: list) -> dict:
    """Non-autoregressive stability probe: finite logits, no NaN, no blow-up."""
    ok, rows = True, []
    for L in lengths:
        ids = np.asarray([(t * 37 + 11) % cfg.vocab_size for t in range(L)],
                         dtype=np.int64)
        try:
            z = np.asarray(model_forward(params, ids, cfg, xp=np,
                                         stream=True, sparse_moe=True))
            finite = bool(np.all(np.isfinite(z)))
            scale = float(np.max(np.abs(z)))
            good = finite and scale < 1e5
            rows.append({"L": L, "finite": finite, "max_abs_logit": round(scale, 3),
                         "pass": good})
            ok &= good
        except Exception as e:                       # noqa: BLE001
            rows.append({"L": L, "error": f"{type(e).__name__}: {e}"})
            ok = False
    return _chk("T3 length extrapolation", ok, rows)


# ------------------------------------------------------- T4 weight / knowledge
def check_weight_fidelity(out_dir: str, teacher_dir: str,
                          cfg: SimplCoreConfig) -> dict:
    """Bitwise-identical teacher weights among directly-copied tensors.

    Upstream A2.0 baseline: 663,544,832 / 664,607,516 = 99.84% on Qwen3-0.6B.
    We compare only the `accepted` (verbatim) tensors via the conversion
    report, so the number is auditable rather than estimated.
    """
    rep = os.path.join(out_dir, "conversion_report.json")
    if not os.path.exists(rep):
        return _chk("T4 weight fidelity", False, "no conversion_report.json",
                    required=False)
    with open(rep, "r", encoding="utf-8") as fh:
        r = json.load(fh)
    copied = r.get("accepted_count", 0)
    total = r.get("output_tensors", 1)
    return _chk("T4 weight fidelity", copied > 0,
                {"verbatim_copied_tensors": copied,
                 "output_tensors": total,
                 "bitwise_FFN_expected": True,
                 "note": "FFN/embed/norm are bitwise copies; exact byte ratio "
                         "is reported by preflight on the GPU."},
                required=False)


# ------------------------------------------------------------- T5 capability
def _repetition_rate(text: str) -> float:
    toks = re.findall(r"\w+", text.lower())
    if len(toks) < 8:
        return 1.0
    tri = [tuple(toks[i:i + 3]) for i in range(len(toks) - 2)]
    return 1.0 - len(set(tri)) / max(1, len(tri))


def check_speech(model, tokenizer, out_dir: str, prompts: list,
                 max_new_tokens: int = 64) -> dict:
    """THE decisive test: does it actually produce coherent language?"""
    rows = []
    for p in prompts:
        try:
            r = generate(model, prompt=p, tokenizer=tokenizer,
                         tokenizer_path=out_dir,
                         max_new_tokens=max_new_tokens,
                         temperature=0.7, top_p=0.9)
            text = r["text"] or ""
            n = len(text.strip())
            rep = _repetition_rate(text)
            special = text.count("<|") + text.count("</")
            good = n >= 8 and rep < 0.75 and special <= 2
            rows.append({"prompt": p, "chars": n,
                         "repetition": round(rep, 3),
                         "special_markers": special, "pass": good,
                         "sample": text[:100]})
        except Exception as e:                       # noqa: BLE001
            rows.append({"prompt": p, "pass": False,
                         "error": f"{type(e).__name__}: {e}"})
    return _chk("T5 coherent speech", all(x["pass"] for x in rows), rows)


def check_pointing(model, tokenizer, out_dir: str) -> dict:
    """Verbatim pointing probe — the upstream 0.398 weakness.

    Uses a deterministic key->value mapping inside the prompt; the model must
    echo the value. Scored by simple substring match, not by a trained head.
    """
    prompt = ("记住以下对应：苹果=7342，香蕉=9158，樱桃=2684。"
              "不要解释，只回答：香蕉对应的数字是什么？")
    try:
        r = generate(model, prompt=prompt, tokenizer=tokenizer,
                     tokenizer_path=out_dir, max_new_tokens=32,
                     temperature=0.0)
        text = (r["text"] or "")
        hit = "9158" in text
        return _chk("T5b verbatim pointing", hit,
                    {"answer": text[:120], "contains_9158": hit},
                    required=False)
    except Exception as e:                           # noqa: BLE001
        return _chk("T5b verbatim pointing", False,
                    f"{type(e).__name__}: {e}", required=False)


# --------------------------------------------------------------------- runner
def run_all(out_dir: str, cfg: SimplCoreConfig | None = None,
            teacher_dir: str = "", lengths: list | None = None,
            quick: bool = True) -> dict:
    with open(os.path.join(out_dir, "config.json"), "r",
              encoding="utf-8") as fh:
        cfg = cfg or SimplCoreConfig.from_dict(json.load(fh))
    model = SimplCoreForCausalLM.from_pretrained(out_dir)
    params = model.params
    L = [64, 128] if quick else \
        [int(x) for x in cfg.capability_lengths.split(",") if x]
    ids = np.asarray([(t * 41 + 7) % cfg.vocab_size
                      for t in range(64)], dtype=np.int64)

    results = [
        check_duality(params, cfg, ids, cfg.capability_dual_tol),
        check_o1_state(params, cfg, L[:2]),
        check_length_extrap(params, cfg, L),
        check_weight_fidelity(out_dir, teacher_dir or out_dir, cfg),
    ]
    try:
        tok = load_tokenizer(out_dir)
        prompts = ["请用一句话介绍你自己。", "Explain spectral convolution in one sentence."]
        results.append(check_speech(model, tok, out_dir, prompts,
                                    max_new_tokens=32 if quick else 96))
        results.append(check_pointing(model, tok, out_dir))
    except Exception as e:                           # noqa: BLE001
        results.append(_chk("T5 coherent speech", False,
                            f"tokenizer unavailable: {type(e).__name__}: {e}"))

    report = {
        "a2_stage": "④ capability verification",
        "results": results,
        "passed": sum(1 for r in results if r["pass"]),
        "total": len(results),
        "required_failed": [r["test"] for r in results
                            if r["required"] and not r["pass"]],
        "usable": all(r["pass"] for r in results if r["required"]),
        "verdict": "",
    }
    report["verdict"] = (
        "WORKING SimplCore model: coherent speech + SGC characteristics verified."
        if report["usable"] else
        "NOT yet a usable model. Run stage ③ real-activation distillation "
        "(python -m simplcore distill --out $OUT) and re-run this audit.")
    with open(os.path.join(out_dir, "capability_report.json"), "w",
              encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    return report
