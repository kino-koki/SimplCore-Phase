"""HF-style model wrapper: load a converted checkpoint and run it.

The numpy functional core is the frozen numerical specification. On the cloud
GPU this class is the swap-in point for a torch/CUDA backend: keep `params`
and `cfg`, replace `model_forward` / `model_step` with the accelerated ops.
Nothing else in generation.py needs to change.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np

from .config import SimplCoreConfig as SC
from .configuration_simplcore import SimplCoreConfig as HFConfig
from .functional import (model_forward, model_step, init_state,
                         state_nbytes)
from .purity import assert_state_dict_clean


def _to_f32(a):
    arr = np.asarray(a)
    if arr.dtype == np.float32:
        return arr
    if arr.dtype == np.float16:
        return arr.astype(np.float32)
    if "bfloat" in str(arr.dtype):
        u = arr.view(np.uint16).astype(np.uint32)
        return (u << np.uint32(16)).view(np.float32)
    return arr.astype(np.float32)


def load_flat_checkpoint(path: str) -> dict:
    from safetensors.numpy import load_file
    idx = os.path.join(path, "model.safetensors.index.json")
    flat = {}
    if os.path.exists(idx):
        with open(idx, "r", encoding="utf-8") as fh:
            wmap = json.load(fh)["weight_map"]
        by_file = defaultdict(list)
        for name, fn in wmap.items():
            by_file[fn].append(name)
        for fn in sorted(by_file):
            tensors = load_file(os.path.join(path, fn))
            for n in by_file[fn]:
                if n in tensors:
                    flat[n] = _to_f32(tensors[n])
            del tensors
    else:
        flat = {k: _to_f32(v) for k, v in
                load_file(os.path.join(path, "model.safetensors")).items()}
    return flat


class SimplCoreForCausalLM:
    def __init__(self, config=None):
        self.cfg = config.to_sc_config() if isinstance(config, HFConfig) else \
            (config if isinstance(config, SC) else SC())
        self.params = None
        self.backend = "numpy"

    # -------------------------------------------------------------- loading
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str,
                        *model_args, **kwargs):
        path = pretrained_model_name_or_path
        hf_cfg = kwargs.pop("config", None)
        if hf_cfg is None:
            with open(os.path.join(path, "config.json"), "r",
                      encoding="utf-8") as fh:
                hf_cfg = HFConfig(**json.load(fh))
        obj = cls(hf_cfg)
        obj.params = cls._build_params(path, obj.cfg)
        return obj

    @staticmethod
    def _build_params(path, cfg):
        from .migrate.convert import unflatten
        flat = load_flat_checkpoint(path)
        assert_state_dict_clean(flat)
        params = unflatten(flat)
        if cfg.tie_word_embeddings:
            params["lm_head.weight"] = params["embed.weight"]
        # Fill only SMALL optional parameters. Never allocate a random
        # skeleton for a 35B checkpoint (it would double host RAM).
        import math
        R, D = cfg.loop_max_recurrence, cfg.hidden_size
        p = min(max(float(cfg.loop_gate_init), 1e-6), 1 - 1e-6)
        params.setdefault("loop.gate",
                          np.full((R - 1,), math.log(p / (1 - p))))
        params.setdefault("loop.depth_cue", np.zeros((R, D)))
        params.setdefault("loop.ponder", np.asarray(0.0))
        params.setdefault("final_norm.weight", np.ones(D))
        for l in range(cfg.physical_blocks):
            blk = params.get(f"blocks.{l}")
            if blk is None:
                raise ValueError(f"checkpoint missing blocks.{l}")
            for k in ("ln1.weight", "ln2.weight"):
                blk.setdefault(k, np.ones(D))
            if "memory" not in blk:
                raise ValueError(
                    f"checkpoint missing blocks.{l}.memory — retrieval "
                    f"projections are required for compatibility")
        return params

    # -------------------------------------------------------------- forward
    def forward(self, input_ids, past_state=None, use_cache=True,
                stream=True, return_state=True, **kwargs):
        ids = np.asarray(input_ids, dtype=np.int64)
        if ids.ndim == 2:
            ids = ids[0]
        return model_forward(self.params, ids, self.cfg, xp=np,
                             stream=stream, sparse_moe=True,
                             memory_states=past_state,
                             return_state=return_state)

    def __call__(self, input_ids, **kwargs):
        return self.forward(input_ids, **kwargs)

    def step(self, token, state):
        return model_step(self.params, int(token), state, self.cfg)

    def new_state(self):
        return init_state(self.params, self.cfg)

    def state_bytes(self, state):
        return state_nbytes(state, self.cfg)

    def generate(self, *args, **kwargs):
        from .generation import generate
        return generate(self, *args, **kwargs)

    def chat(self, *args, **kwargs):
        from .generation import chat
        return chat(self, *args, **kwargs)

    def to(self, device):
        """Backend hook. The numpy oracle is device-agnostic; a CUDA backend
        will replace `forward`/`step` while keeping the same params/cfg."""
        self.backend = str(device)
        return self


__all__ = ["SimplCoreForCausalLM", "load_flat_checkpoint"]
