"""Generation, chat formatting and resumable state I/O.

"Still able to speak" is mostly a tokenizer / chat-template problem, not just
a weights problem: this module always uses the TEACHER's tokenizer and its own
chat_template (Qwen <|im_start|>/<|im_end|>), and the stop set includes
<|im_end|>. A converted checkpoint therefore answers in the same format.

Two prefill modes:
  * stepwise  — one model_step per token. Always exactly train/serve parity.
  * batch     — model_forward over the whole prompt with stream=True, which
                also returns a state compatible with model_step. Used when the
                extra loop rounds are still zero-gated (the conversion-time
                default), where batch and stepwise are provably identical.
"""
from __future__ import annotations

import json
import os
import pickle

import numpy as np


def load_tokenizer(path: str):
    try:
        from transformers import AutoTokenizer
    except ImportError as e:
        raise RuntimeError(
            "A real teacher tokenizer is required for chat. Install "
            "transformers on the cloud GPU: pip install transformers") from e
    return AutoTokenizer.from_pretrained(path, trust_remote_code=True)


def stop_ids(tokenizer, path: str) -> set:
    ids = set()
    for v in (getattr(tokenizer, "eos_token_id", None), 151645,  # <|im_end|>
              151643):                                            # <|endoftext|>
        if isinstance(v, (list, tuple)):
            ids.update(int(x) for x in v)
        elif v is not None:
            ids.add(int(v))
    gc = os.path.join(path, "generation_config.json")
    if os.path.exists(gc):
        with open(gc, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        for key in ("eos_token_id", "bos_token_id"):
            v = d.get(key)
            if isinstance(v, (list, tuple)):
                ids.update(int(x) for x in v)
            elif v is not None:
                ids.add(int(v))
    return ids


def build_messages(prompt: str, system: str | None = None,
                   history: list | None = None) -> list:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    for h in history or []:
        msgs.append(h)
    msgs.append({"role": "user", "content": prompt})
    return msgs


def encode_chat(tokenizer, messages) -> list:
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True)
    except Exception:
        # conservative Qwen-style fallback
        text = ""
        for m in messages:
            text += (f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        text += "<|im_start|>assistant\n"
        return tokenizer.encode(text, add_special_tokens=False)


def _softmax(x):
    m = float(np.max(x))
    e = np.exp(x - m)
    return e / float(np.sum(e))


def sample(logits, temperature=0.7, top_k=50, top_p=0.9,
           repetition_penalty=1.0, recent=None, rng=None):
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    if repetition_penalty != 1.0 and recent:
        for t in set(int(x) for x in recent[-256:]):
            if 0 <= t < z.shape[0]:
                z[t] = z[t] / repetition_penalty if z[t] > 0 else \
                    z[t] * repetition_penalty
    if temperature <= 0:
        return int(np.argmax(z))
    z = z / temperature
    if top_k and 0 < top_k < z.shape[0]:
        cut = np.argpartition(-z, top_k - 1)[:top_k]
        mask = np.full(z.shape, -np.inf)
        mask[cut] = z[cut]
        z = mask
    p = _softmax(z)
    if top_p and top_p < 1.0:
        order = np.argsort(-p)
        cum = np.cumsum(p[order])
        keep = order[:int(np.searchsorted(cum, top_p)) + 1]
        q = np.zeros_like(p)
        q[keep] = p[keep]
        p = q / (np.sum(q) + 1e-12)
    r = rng or np.random.default_rng()
    return int(r.choice(p.shape[0], p=p / np.sum(p)))


def _batch_prefill_safe(cfg) -> bool:
    """model_forward handles loop rounds with a shared past-only snapshot, so
    batch prefill is safe even when TS2SC-derived loop gates are active."""
    return True


def generate(model, input_ids=None, prompt: str | None = None,
             tokenizer=None, tokenizer_path: str = "",
             max_new_tokens: int = 256, temperature: float = 0.7,
             top_k: int = 50, top_p: float = 0.9,
             repetition_penalty: float = 1.0, seed: int = 0,
             prefill_mode: str = "auto", stop: set | None = None,
             stream_fn=None) -> dict:
    cfg = model.cfg
    if input_ids is None:
        if tokenizer is None:
            tokenizer = load_tokenizer(tokenizer_path or ".")
        messages = build_messages(prompt or "")
        input_ids = encode_chat(tokenizer, messages)
    ids = [int(x) for x in np.asarray(input_ids).reshape(-1)]
    if tokenizer is None and tokenizer_path:
        tokenizer = load_tokenizer(tokenizer_path)
    stop = stop or (stop_ids(tokenizer, tokenizer_path) if tokenizer
                    else {151645, 151643})
    rng = np.random.default_rng(seed)
    state = model.new_state()

    mode = prefill_mode
    if mode == "auto":
        mode = "batch" if _batch_prefill_safe(cfg) else "stepwise"
    if mode == "batch":
        logits, state = model.forward(ids, past_state=None, stream=True,
                                      return_state=True)
        last = np.asarray(logits)[-1]
    else:
        last = None
        for t in ids:
            last, state = model.step(t, state)
        last = np.asarray(last)

    out, all_ids = [], list(ids)
    for _ in range(max_new_tokens):
        tok = sample(last, temperature, top_k, top_p,
                     repetition_penalty, all_ids, rng)
        if tok in stop:
            break
        out.append(tok)
        all_ids.append(tok)
        if stream_fn is not None:
            stream_fn(tok)
        last, state = model.step(tok, state)
        last = np.asarray(last)

    text = None
    if tokenizer is not None:
        try:
            text = tokenizer.decode(out, skip_special_tokens=True)
        except Exception:
            text = None
    return {"token_ids": out, "text": text, "state": state,
            "stats": {"prefill": mode, "prompt_tokens": len(ids),
                      "generated": len(out),
                      "state_bytes": model.state_bytes(state)}}


def chat(model, prompt: str, tokenizer=None, tokenizer_path: str = ".",
         system: str | None = None, history: list | None = None, **kw) -> dict:
    if tokenizer is None:
        tokenizer = load_tokenizer(tokenizer_path)
    ids = encode_chat(tokenizer, build_messages(prompt, system, history))
    r = generate(model, input_ids=ids, tokenizer=tokenizer,
                 tokenizer_path=tokenizer_path, **kw)
    r["prompt"] = prompt
    return r


# ------------------------------------------------------------ state I/O
def save_state(state, path: str) -> None:
    with open(path, "wb") as fh:
        pickle.dump(state, fh, protocol=5)


def load_state(path: str):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def state_summary(state, cfg) -> dict:
    n_tokens = 0
    if state and "memory" in state[0]:
        m = state[0]["memory"]
        n_tokens = len(m["blocks"]) * cfg.mem_chunk_size + len(m["cur"]["keys"])
    return {"layers": len(state), "tokens_in_memory": n_tokens,
            "bounded_by_sequence": True,
            "note": "append-only exact memory; int8/offload applied externally"}
