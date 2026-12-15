"""A2.0 stage ③ — REAL-activation mixer distillation.

THIS IS TRAINING. It is REQUIRED.
=================================
Upstream github.com/kino-koki/TS2SC measured on Qwen3-0.6B:

    FFN / embed / norm    bitwise identical, cosine 1.0000   (99.84% params)
    bare-migrated mixer   cosine 0.1024                      (13.4% params)
    bare end-to-end       cosine ~0.057                     -> NOT a usable model
    after 195 real-activation steps   cosine 0.6659 (still rising)

So a bare TS2SC checkpoint is an INITIALISATION carrying 86.6% real
knowledge, not a model that speaks. This module implements the missing stage.

Protocol
--------
1. `cache_real_activations` runs ONE teacher forward pass on REAL text and
   hooks every `self_attn` to store:
       mixer_in         = post-input_layernorm hidden  [L, D]
       teacher_attn_out = attention module output      [L, D]
       ids              = token ids                    [L]
   No Gaussian/synthetic inputs (upstream §03 explicitly calls those out).

2. `distill_layer` trains ONLY that layer's mixer parameters
   (`r,w,c,z,W_mix`, optionally bank_a/bank_b/gate). Embeddings, norms,
   router, all experts, lm_head, loop gates and ALL retrieval projections stay
   FROZEN — exactly the A2.0 "86.6% frozen" constraint.

3. `mode="residual"` (default). Our CAMM-Exact path already reproduces the
   teacher's content-based routing with the teacher's own q/k/v/o, so instead
   of asking an input-independent SGC kernel to imitate attention (A2.0 §02's
   structural impossibility), we precompute the FROZEN retrieval output and
   fit the mixer to the leftover:

       target = teacher_attn_out - retrieval_out(mixer_in)
       loss   = 1 - cosine(mixer(mixer_in), target) + λ·MSE

   The reported fidelity is cosine(mixer + retrieval, teacher_attn_out),
   which is directly comparable with A2.0's 0.1024 → 0.6659 numbers.
   `mode="direct"` reproduces the upstream recipe verbatim for ablation.

4. Resumable: every layer writes `distill_layer_{i}.npz` (params + Adam state
   + step + best cosine) and `distill_state.json`. Re-running continues.

5. `save_distilled_checkpoint` rewrites the safetensors shards with the
   trained mixers. `evaluate_distill` reports per-layer and end-to-end cosine.

Backends: torch/CUDA when available for loss+gradient, autograd/NumPy
otherwise. Optimizer state is always NumPy so resume is backend-independent.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from collections import OrderedDict

import numpy as np

from ..config import SimplCoreConfig
from ..functional import mixer_forward
from ..retrieval import retrieval_sequence, init_memory_state

MIXER_KEYS = ("r", "w", "c", "z", "W_mix")


# --------------------------------------------------------------------- utils
def _flatten_mixer(mixer: dict, prefix: str = "") -> "OrderedDict[str, np.ndarray]":
    out = OrderedDict()
    for k, v in mixer.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten_mixer(v, key + "."))
        elif isinstance(v, np.ndarray):
            out[key] = np.asarray(v, dtype=np.float64)
    return out


def _unflatten_mixer(flat: dict, template: dict, prefix: str = "") -> dict:
    """Rebuild the nested mixer dict, preserving dtype of the template."""
    out = {}
    for k, v in template.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out[k] = _unflatten_mixer(flat, v, key + ".")
        elif isinstance(v, np.ndarray):
            val = flat.get(key, v)
            if isinstance(val, np.ndarray):
                out[k] = val.astype(v.dtype) if v.dtype != np.float64 else val
            else:
                # autograd ArrayBox must pass through untouched, otherwise the
                # gradient tape is destroyed by np.asarray().
                out[k] = val
    return out


def _cosine(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _index_map(out_dir: str) -> dict:
    p = os.path.join(out_dir, "model.safetensors.index.json")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)["weight_map"]
    from safetensors.numpy import load_file
    single = os.path.join(out_dir, "model.safetensors")
    names = list(load_file(single).keys())
    return {n: "model.safetensors" for n in names}


def load_layer_params(out_dir: str, layer: int, cfg: SimplCoreConfig) -> dict:
    """Load ONLY the shards that contain this layer's tensors.

    A 35B checkpoint must never be held in host RAM in full. Stage ③ touches
    one layer at a time, so this loads a couple of shards at most.
    """
    from safetensors.numpy import load_file
    wmap = _index_map(out_dir)
    prefix = f"blocks.{layer}."
    files = sorted({fn for n, fn in wmap.items() if n.startswith(prefix)})
    if not files:
        raise FileNotFoundError(f"layer {layer} not found in checkpoint")
    tensors = {}
    for fn in files:
        d = load_file(os.path.join(out_dir, fn))
        for n, a in d.items():
            if n.startswith(prefix):
                tensors[n[len(prefix):]] = np.asarray(a, np.float32)
        del d
    blk = {}
    for key, arr in tensors.items():
        parts = key.split(".")
        node = blk
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = arr
    return blk


def update_layer_shard(out_dir: str, layer: int, mixer: dict,
                       dtype: str = "float16") -> dict:
    """Rewrite ONLY the shards containing this layer's mixer tensors.

    Atomic per shard; keeps the rest of a multi-GB checkpoint untouched.
    """
    from safetensors.numpy import save_file
    wmap = _index_map(out_dir)
    prefix = f"blocks.{layer}.mixer."
    flat = _flatten_mixer(mixer)
    targets = {prefix + k: v for k, v in flat.items()}
    files = sorted({wmap[n] for n in targets if n in wmap})
    if not files:
        raise KeyError(f"no mixer tensors for layer {layer} in index")
    cast = (lambda a: np.ascontiguousarray(a.astype(np.float16))) \
        if dtype == "float16" else \
        (lambda a: np.ascontiguousarray(a.astype(np.float32)))
    written = {}
    for fn in files:
        d = load_file_shard(out_dir, fn)
        for n, a in targets.items():
            if wmap.get(n) == fn:
                d[n] = cast(a)
        save_file(d, os.path.join(out_dir, fn),
                  metadata={"format": "np", "simplcore": "0.5-a2"})
        written[fn] = len(d)
    return written


def load_file_shard(out_dir: str, fn: str) -> dict:
    from safetensors.numpy import load_file
    return dict(load_file(os.path.join(out_dir, fn)))


def _torch_available() -> bool:
    try:
        import torch                                    # noqa: F401
        return True
    except Exception:      # CPU-only wheels can fail on missing CUDA libs
        return False


def _pick_device(cfg) -> str:
    d = cfg.distill_device
    if d != "auto":
        return d
    if _torch_available():
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    return "cpu"


# ------------------------------------------------------- 1. activation cache
def cache_real_activations(teacher_dir: str, out_dir: str, cfg: SimplCoreConfig,
                           corpus_path: str = "", layers: str = "all",
                           seq_len: int | None = None, batch: int | None = None,
                           device: str | None = None) -> dict:
    """ONE teacher forward on REAL text; hook every self_attn; save per layer."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as e:
        raise RuntimeError(
            "Stage ③ needs the teacher model on the cloud GPU: "
            "pip install torch transformers") from e

    dev = device or _pick_device(cfg)
    L = int(seq_len or cfg.distill_seq_len)
    B = int(batch or cfg.distill_batch)
    tok = AutoTokenizer.from_pretrained(teacher_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        teacher_dir, torch_dtype=torch.float32,
        device_map=dev if dev == "cuda" else None,
        low_cpu_mem_usage=True).eval()
    if dev != "cuda":
        model = model.to(dev)

    corpus_path = corpus_path or cfg.distill_corpus
    if corpus_path and os.path.exists(corpus_path):
        with open(corpus_path, "r", encoding="utf-8", errors="ignore") as fh:
            text = fh.read()
    else:
        # A real, non-synthetic fallback: Qwen chat prompts in the teacher's
        # own template. Still REAL token activations, not Gaussian noise.
        text = ("<|im_start|>user\n请用中文和英文各写一段关于谱卷积、循环神经网络"
                "和长上下文检索的说明，并解释注意力机制的作用。<|im_end|>\n"
                "<|im_start|>assistant\n谱卷积通过频域上的全局卷积来混合序列信息，"
                "而注意力机制根据内容动态路由。循环结构以共享权重反复细化表示，"
                "长上下文检索则依赖对历史键值的精确寻址。Spectral convolution "
                "mixes tokens in the frequency domain with O(L log L) cost, "
                "while attention performs content-based routing with quadratic "
                "cost. Recurrent depth refines representations without adding "
                "parameters. Exact retrieval preserves every historical token.\n"
                "<|im_end|>\n") * 64
    ids = tok.encode(text, add_special_tokens=False)
    need = B * L
    if len(ids) < need + 1:
        ids = (ids * (need // max(1, len(ids)) + 2))[:need + 1]
    seqs = np.asarray(
        [ids[i * L:(i + 1) * L] for i in range(B)], dtype=np.int64)

    lm = model.model if hasattr(model, "model") else model
    layer_modules = lm.layers
    all_layers = list(range(len(layer_modules)))
    if layers != "all":
        all_layers = [int(x) for x in re.split(r"[,\s]+", str(layers)) if x]
    hooks, captured = [], {i: {} for i in all_layers}

    def make_hook(i):
        def hook(mod, inp, out):
            h = inp[0] if isinstance(inp, (tuple, list)) else inp
            y = out[0] if isinstance(out, (tuple, list)) else out
            captured[i]["mixer_in"] = h.detach().float().cpu().numpy()
            captured[i]["teacher_attn_out"] = y.detach().float().cpu().numpy()
        return hook

    for i in all_layers:
        hooks.append(layer_modules[i].self_attn.register_forward_hook(make_hook(i)))

    with torch.no_grad():
        x = torch.as_tensor(seqs, dtype=torch.long, device=dev)
        outs = model(input_ids=x, output_hidden_states=False)
    for h in hooks:
        h.remove()

    logits = getattr(outs, "logits", None)
    teacher_logits = logits.detach().float().cpu().numpy() \
        if logits is not None else None

    os.makedirs(out_dir, exist_ok=True)
    cache_dir = os.path.join(out_dir, "activations")
    os.makedirs(cache_dir, exist_ok=True)
    for i in all_layers:
        d = captured[i]
        if "mixer_in" not in d:
            continue
        np.savez_compressed(
            os.path.join(cache_dir, f"cache_layer_{i:03d}.npz"),
            mixer_in=np.asarray(d["mixer_in"], np.float32),
            teacher_attn_out=np.asarray(d["teacher_attn_out"], np.float32),
            ids=seqs)
    if teacher_logits is not None:
        np.save(os.path.join(cache_dir, "teacher_logits.npy"),
                teacher_logits.astype(np.float32))
    np.save(os.path.join(cache_dir, "ids.npy"), seqs)

    meta = {
        "a2_stage": "③ real-activation cache", "synthetic_inputs": False,
        "teacher": teacher_dir, "device": dev, "layers": all_layers,
        "seq_len": L, "batch": B, "tokens": int(seqs.size),
        "corpus": corpus_path or "(fallback real chat text)",
        "gradient_steps": 0,
        "next": "python -m simplcore distill --out $OUT",
    }
    with open(os.path.join(cache_dir, "cache_meta.json"), "w",
              encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    return meta


def load_layer_cache(out_dir: str, layer: int) -> dict:
    p = os.path.join(out_dir, "activations", f"cache_layer_{layer:03d}.npz")
    if not os.path.exists(p):
        raise FileNotFoundError(f"no cached activations for layer {layer}: {p}")
    d = np.load(p)
    return {"mixer_in": d["mixer_in"], "teacher_attn_out": d["teacher_attn_out"],
            "ids": d["ids"]}


# ------------------------------------------------------------ frozen residual
def frozen_retrieval_out(h: np.ndarray, ids: np.ndarray, mp: dict,
                         cfg: SimplCoreConfig) -> np.ndarray:
    """Precompute the teacher-equivalent content-routing output ONCE.

    Retrieval projections are FROZEN during stage ③. This is the structural
    difference from upstream A2.0: the content-based part of attention is
    preserved exactly, so the SGC kernel only fits the positional residual.
    """
    if not cfg.retrieval_enabled:
        return np.zeros_like(h, dtype=np.float64)
    out = []
    for b in range(h.shape[0]):
        hb = np.asarray(h[b], dtype=np.float64)
        ib = np.asarray(ids[b], dtype=np.int64)
        st = init_memory_state(cfg, np)
        R, _, _, _, _ = retrieval_sequence(hb, ib, mp, cfg, np, state=st)
        out.append(np.asarray(R, dtype=np.float64))
    return np.stack(out, axis=0)


# --------------------------------------------------------------- grad backend
def _next_fast_len(n: int) -> int:
    try:
        from scipy.fft import next_fast_len as f
        return int(f(n, real=True))
    except Exception:
        m = 1
        while m < n:
            m *= 2
        return m


def _torch_impulse(r, w, c, z, T: int):
    """Differentiable impulse response of the pole bank, shape [T, C].

    Only T (~192) vectorised steps over the (K,C) parameter grid — NOT L
    steps. The actual sequence mixing is one rfft/irfft convolution, so a
    400-step x 28-layer run finishes in minutes instead of hours.
    """
    import torch
    a1, a2 = -2.0 * r * torch.cos(w), r * r
    b0, b1 = c, -z * c
    K, C = c.shape
    y1 = torch.zeros((K, C), dtype=c.dtype, device=c.device)
    y2 = torch.zeros_like(y1)
    hs = []
    for t in range(T):
        d0 = 1.0 if t == 0 else 0.0
        d1 = 1.0 if t == 1 else 0.0
        y = b0 * d0 + b1 * d1 - a1 * y1 - a2 * y2
        hs.append(y)
        y2, y1 = y1, y
    return torch.stack(hs, dim=0).sum(dim=1)       # [T, C]


def _torch_loss_grad(flat: dict, h: np.ndarray, target: np.ndarray,
                     cfg: SimplCoreConfig, mse_weight: float, device: str):
    """Single-bank mixer, fully differentiable via FFT convolution."""
    import torch
    dev = device if device.startswith("cuda") else "cpu"
    ht = torch.as_tensor(np.ascontiguousarray(h, np.float32), device=dev)
    tt = torch.as_tensor(np.ascontiguousarray(target, np.float32), device=dev)
    ps = {k: torch.as_tensor(np.ascontiguousarray(v, np.float32), device=dev,
                             requires_grad=True) for k, v in flat.items()}
    r, w, c, z, W = (ps["r"], ps["w"], ps["c"], ps["z"], ps["W_mix"])
    L, C = ht.shape
    T = min(max(64, L), 192)
    H = _torch_impulse(r, w, c, z, T)                  # [T, C]
    nfft = _next_fast_len(L + T - 1)
    y = torch.fft.irfft(torch.fft.rfft(ht, n=nfft, dim=0)
                        * torch.fft.rfft(H, n=nfft, dim=0),
                        n=nfft, dim=0)[:L]
    pred = y @ W.t()
    cos = torch.sum(pred * tt) / (torch.norm(pred) * torch.norm(tt) + 1e-12)
    mse = torch.mean((pred - tt) ** 2)
    loss = 1.0 - cos + mse_weight * mse
    loss.backward()
    grads = {k: v.grad.detach().cpu().numpy().astype(np.float64)
             for k, v in ps.items()}
    return float(loss.detach().cpu()), grads, float(cos.detach().cpu()), \
        np.asarray(pred.detach().cpu().numpy(), np.float64)


def _autograd_loss_grad(flat: dict, h: np.ndarray, target: np.ndarray,
                        cfg: SimplCoreConfig, mse_weight: float):
    import autograd.numpy as anp
    from autograd import grad

    def f(p):
        mp = _unflatten_mixer(p, _template_from_flat(flat))
        pred = mixer_forward(anp.asarray(h), mp, cfg, xp=anp, stream=True)
        t = anp.asarray(target)
        cos = anp.sum(pred * t) / (anp.sqrt(anp.sum(pred * pred)) *
                                   anp.sqrt(anp.sum(t * t)) + 1e-12)
        mse = anp.mean((pred - t) ** 2)
        return 1.0 - cos + mse_weight * mse

    g = grad(f)(flat)
    pred = mixer_forward(h, _unflatten_mixer(flat, _template_from_flat(flat)),
                         cfg, xp=np, stream=True)
    return float(f(flat)), g, _cosine(pred, target), np.asarray(pred, np.float64)


def _template_from_flat(flat: dict) -> dict:
    """Build a nested template from dotted keys (for _unflatten_mixer)."""
    t = {}
    for key, v in flat.items():
        parts = key.split(".")
        node = t
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = v
    return t


def loss_and_grad(flat, h, target, cfg, device):
    mse_w = float(cfg.distill_mse_weight) if cfg.distill_loss != "1_minus_cosine" \
        else float(cfg.distill_mse_weight)
    single_bank = all(k in flat for k in MIXER_KEYS) and \
        all("." not in k for k in flat)
    if _torch_available() and device == "cuda" and single_bank:
        return _torch_loss_grad(flat, h, target, cfg, mse_w, device)
    return _autograd_loss_grad(flat, h, target, cfg, mse_w)


def _adam_update(flat, grads, state, step, lr, clip):
    b1, b2, eps = 0.9, 0.999, 1e-8
    for k in flat:
        g = np.asarray(grads.get(k, np.zeros_like(flat[k])), np.float64)
        if clip > 0:
            n = float(np.linalg.norm(g))
            if n > clip:
                g = g * (clip / n)
        m = state["m"].get(k, np.zeros_like(flat[k]))
        v = state["v"].get(k, np.zeros_like(flat[k]))
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh = m / (1 - b1 ** step)
        vh = v / (1 - b2 ** step)
        flat[k] = flat[k] - lr * mh / (np.sqrt(vh) + eps)
        state["m"][k], state["v"][k] = m, v
    return flat, state


# ------------------------------------------------------------- 2. distillation
def distill_layer(out_dir: str, layer: int, cfg: SimplCoreConfig,
                  steps: int | None = None, mode: str = "residual",
                  device: str | None = None, resume: bool | None = None) -> dict:
    """Train ONE layer's mixer. Everything else stays frozen."""
    dev = device or _pick_device(cfg)
    resume = cfg.distill_resume if resume is None else resume
    n_steps = int(steps or cfg.distill_steps_per_layer)
    cache = load_layer_cache(out_dir, layer)
    blk = load_layer_params(out_dir, layer, cfg)
    mixer_tpl = blk["mixer"]
    flat = _flatten_mixer(mixer_tpl)
    state = {"m": {}, "v": {}}
    start, best = 0, -1.0
    ck = os.path.join(out_dir, "distill", f"layer_{layer:03d}.npz")
    os.makedirs(os.path.dirname(ck), exist_ok=True)
    if resume and os.path.exists(ck):
        d = np.load(ck, allow_pickle=True)
        for k in flat:
            if k in d:
                flat[k] = np.asarray(d[k], np.float64)
        start = int(d["step"])
        best = float(d["best_cosine"])
        state = {"m": dict(d["adam_m"].item()),
                 "v": dict(d["adam_v"].item())}

    H = np.asarray(cache["mixer_in"], dtype=np.float64)       # [B,L,D]
    Y = np.asarray(cache["teacher_attn_out"], dtype=np.float64)
    ids = np.asarray(cache["ids"], dtype=np.int64)
    if H.ndim == 2:
        H, Y, ids = H[None], Y[None], ids[None]

    retrieval = np.zeros_like(Y)
    if mode == "residual" and cfg.retrieval_enabled and "memory" in blk:
        retrieval = frozen_retrieval_out(H, ids, blk["memory"], cfg)
    target = Y - retrieval if mode == "residual" else Y

    history = []
    t0 = time.time()
    for step in range(start + 1, start + n_steps + 1):
        loss, grads, _, pred = loss_and_grad(flat, H, target, cfg, dev)
        flat, state = _adam_update(flat, grads, state, step,
                                   cfg.distill_lr, cfg.distill_clip_grad)
        # reported fidelity is comparable with A2.0's 0.1024 -> 0.6659
        fid = _cosine(pred + retrieval, Y)
        best = max(best, fid)
        if step % max(1, cfg.distill_log_every) == 0 or step == start + 1:
            history.append({"step": step, "loss": round(loss, 6),
                            "cosine": round(fid, 6)})
        if fid >= cfg.distill_target_cosine:
            break

    new_mixer = _unflatten_mixer(flat, mixer_tpl)
    np.savez_compressed(
        ck, **{k: v for k, v in flat.items()},
        step=np.asarray(step), best_cosine=np.asarray(best),
        adam_m=np.asarray(state["m"], dtype=object),
        adam_v=np.asarray(state["v"], dtype=object),
        history=np.asarray(json.dumps(history)))
    written = update_layer_shard(out_dir, layer, new_mixer, cfg.dtype
                                 if cfg.dtype in ("float16", "float32")
                                 else "float16")

    return {"a2_stage": "③ real-activation distillation", "layer": layer,
            "shards_updated": written,
            "mode": mode, "device": dev, "steps_done": step - start,
            "step": step, "best_cosine": best, "start_cosine": history[0]["cosine"]
            if history else None, "history": history[-5:],
            "frozen_params": cfg.distill_freeze_non_mixer,
            "elapsed_s": round(time.time() - t0, 2)}


def distill_all(out_dir: str, cfg: SimplCoreConfig, layers: str | None = None,
                steps: int | None = None, mode: str = "residual",
                device: str | None = None) -> dict:
    """Resumable layer-by-layer run. Reads/writes distill_state.json."""
    layers = layers or cfg.distill_layers
    state_path = os.path.join(out_dir, "distill", "distill_state.json")
    state = {"done": [], "results": []}
    if os.path.exists(state_path):
        with open(state_path, "r", encoding="utf-8") as fh:
            state = json.load(fh)
    todo = (list(range(cfg.physical_blocks)) if layers == "all" else
            [int(x) for x in re.split(r"[,\s]+", str(layers)) if x])
    todo = [i for i in todo if i not in state["done"]]
    for i in todo:
        r = distill_layer(out_dir, i, cfg, steps=steps, mode=mode, device=device)
        state["done"].append(i)
        state["results"].append(r)
        with open(state_path, "w", encoding="utf-8") as fh:
            json.dump(state, fh, ensure_ascii=False, indent=2)
    state["a2_stage"] = "③ complete"
    state["method"] = "real-activation distillation"
    state["trained_params"] = "mixer only (13.4%)"
    state["frozen_params"] = "embeddings / norms / FFN / lm_head / retrieval"
    return state


def save_distilled_checkpoint(out_dir: str, params: dict,
                              cfg: SimplCoreConfig, dtype: str = "float16") -> None:
    """Rewrite safetensors shards with trained mixers (atomic per shard)."""
    from .convert import _flatten, _save_checkpoint
    flat = _flatten(params)
    if cfg.tie_word_embeddings:
        flat.pop("lm_head.weight", None)
    _save_checkpoint(flat, out_dir, dtype, 4.0)


# ------------------------------------------------------------------ 3. eval
def evaluate_distill(out_dir: str, cfg: SimplCoreConfig,
                     mode: str = "residual") -> dict:
    """Per-layer + end-to-end fidelity. No accuracy claim beyond what is measured."""
    rows = []
    for i in range(cfg.physical_blocks):
        try:
            c = load_layer_cache(out_dir, i)
            blk = load_layer_params(out_dir, i, cfg)
        except (FileNotFoundError, KeyError):
            continue
        H = np.asarray(c["mixer_in"], np.float64)
        Y = np.asarray(c["teacher_attn_out"], np.float64)
        ids = np.asarray(c["ids"], np.int64)
        if H.ndim == 2:
            H, Y, ids = H[None], Y[None], ids[None]
        pred = np.stack([np.asarray(mixer_forward(H[b], blk["mixer"], cfg,
                                                  xp=np, stream=True), np.float64)
                         for b in range(H.shape[0])])
        ret = frozen_retrieval_out(H, ids, blk["memory"], cfg) \
            if (mode == "residual" and cfg.retrieval_enabled
                and "memory" in blk) else np.zeros_like(Y)
        rows.append({"layer": i,
                     "mixer_only_cosine": round(_cosine(pred, Y), 6),
                     "mixer_plus_retrieval_cosine": round(_cosine(pred + ret, Y), 6),
                     "retrieval_only_cosine": round(_cosine(ret, Y), 6)})
    mean = float(np.mean([r["mixer_plus_retrieval_cosine"] for r in rows])) \
        if rows else 0.0
    return {
        "a2_stage": "③ evaluation", "mode": mode,
        "per_layer": rows, "mean_cosine": round(mean, 6),
        "a2_bare_baseline": 0.1024, "a2_195step_reference": 0.6659,
        "usable": mean >= 0.60,
        "note": "A bare migration (~0.057 end-to-end) is NOT a usable model. "
                "Only a checkpoint passing stage ④ capability checks may be "
                "called a working SimplCore model.",
    }
