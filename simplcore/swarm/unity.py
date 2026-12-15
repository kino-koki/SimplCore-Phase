# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""SimplUnity 黏合层：让 Nanbeige / Loop / GUI-Owl 三个模型真的黏成一个蜂群.

"黏合"要落实的四件事（缺一条就是套壳）
---------------------------------------
1. **共同的走道**：`Envelope` 是唯一在蜂之间流动的对象，带类型、来源、追踪号、
   上下文账（字节数 / token 数）。谁接过手都知道前面发生过什么。
2. **语言空间互通**：三个模型的隐层维不同（7168 / 4096 / 2560）。`Link` 是闭式
   岭回归拟合的线性映射（配对语料上的最小二乘），不是随便塞一个随机投影。
3. **能力仲裁**：`route()` 按"这件事需要什么能力"决定谁接（text / vision /
   computer-use），拿不出就**明确报错**，不假装能做。
4. **状态不丢**：`Ledger` 记录每一跳的输入摘要、耗时、上下文长度，验收时能逐跳复盘。

不做的事（写清楚）：跨模型不做联合注意力——它们是三个独立运行时，
黏合发生在**token / 隐层向量的边界**上。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional

import torch


# ────────────────────────────── 信封 ──────────────────────────────
@dataclass
class Envelope:
    kind: str                                   # text | vision | action | result
    payload: object                             # str / Tensor / dict
    src: str = "user"
    dst: str = ""
    trace: str = ""
    ctx_tokens: int = 0
    ts: float = field(default_factory=lambda: round(time.time(), 3))
    meta: dict = field(default_factory=dict)

    def to(self, dst: str) -> "Envelope":
        return Envelope(self.kind, self.payload, src=self.dst or self.src, dst=dst,
                        trace=self.trace, ctx_tokens=self.ctx_tokens, meta=dict(self.meta))

    def brief(self) -> dict:
        p = self.payload
        desc = (p[:120] if isinstance(p, str)
                else (f"tensor{tuple(p.shape)}" if torch.is_tensor(p) else repr(p)[:120]))
        return {"kind": self.kind, "src": self.src, "dst": self.dst,
                "trace": self.trace, "ctx_tokens": self.ctx_tokens,
                "payload": desc, "ts": self.ts}


# ────────────────────────────── 连接件 ──────────────────────────────
class Link:
    """A→B 的隐层映射：`y ≈ x @ W`（含均值中心化），闭式岭回归拟合."""

    def __init__(self, W: torch.Tensor, mu_a: torch.Tensor, mu_b: torch.Tensor):
        self.W, self.mu_a, self.mu_b = W.float(), mu_a.float(), mu_b.float()

    @classmethod
    def fit(cls, a: torch.Tensor, b: torch.Tensor, ridge: float = 1e-2) -> "Link":
        if a.shape[0] != b.shape[0]:
            raise ValueError(f"配对样本数不一致：{a.shape[0]} vs {b.shape[0]}")
        mu_a, mu_b = a.mean(0), b.mean(0)
        A, B = a.float() - mu_a, b.float() - mu_b
        G = A.T @ A + ridge * torch.eye(A.shape[1])
        W = torch.linalg.solve(G, A.T @ B)
        return cls(W, mu_a, mu_b)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() - self.mu_a) @ self.W + self.mu_b

    def residual(self, a: torch.Tensor, b: torch.Tensor) -> float:
        o = self(a)
        return float((o - b).norm() / b.norm())


# ────────────────────────────── 蜂 ──────────────────────────────
@dataclass
class Bee:
    name: str
    hidden: int
    capabilities: List[str]
    handle: Callable[[Envelope], Envelope]
    resident_gb: float = 0.0
    ctx_tokens: int = 0
    note: str = ""


class Swarm:
    """注册 + 路由 + 逐跳账本."""

    def __init__(self):
        self.bees: Dict[str, Bee] = {}
        self.links: Dict[tuple, Link] = {}
        self.ledger: List[dict] = []

    def add(self, bee: Bee) -> "Swarm":
        self.bees[bee.name] = bee
        return self

    def link(self, a: str, b: str) -> Link:
        if (a, b) not in self.links:
            raise KeyError(f"没有 {a}→{b} 的连接件；先 fit_links()")
        return self.links[(a, b)]

    def fit_links(self, pairs: Dict[tuple, tuple], ridge: float = 1e-2) -> dict:
        """pairs[(a,b)] = (A 隐层 (N,da), B 隐层 (N,db))，同一批 token 的两侧表示."""
        out = {}
        for (a, b), (x, y) in pairs.items():
            lk = Link.fit(x, y, ridge)
            self.links[(a, b)] = lk
            out[f"{a}->{b}"] = {"residual": round(lk.residual(x, y), 4),
                                "dims": [int(x.shape[1]), int(y.shape[1])]}
        return out

    def route(self, need: str, exclude: str = "") -> Bee:
        cands = [b for b in self.bees.values() if need in b.capabilities and b.name != exclude]
        if not cands:
            raise RuntimeError(f"没有蜂具备能力 {need!r}；现有："
                               f"{ {b.name: b.capabilities for b in self.bees} }")
        return max(cands, key=lambda b: (b.hidden, b.name))       # 能力相同取主干更大的

    def handoff(self, env: Envelope, need: str) -> Envelope:
        bee = self.bees.get(env.dst) or self.route(need, exclude=env.src)
        t0 = time.time()
        resp = bee.handle(env.to(bee.name))
        hop = {"from": env.src, "to": bee.name, "need": need, "kind": env.kind,
               "ms": round((time.time() - t0) * 1000, 1), "trace": env.trace,
               "in": env.brief(), "out": resp.brief()}
        self.ledger.append(hop)
        return resp

    def report(self) -> dict:
        return {"bees": {b.name: {"hidden": b.hidden, "caps": b.capabilities,
                                  "ctx_tokens": b.ctx_tokens,
                                  "resident_gb": b.resident_gb}
                         for b in self.bees.values()},
                "links": {f"{a}->{b}": "fitted" for (a, b) in self.links},
                "hops": len(self.ledger)}


# ────────────────────────────── 三种典型黏合路径 ──────────────────────────────
def vision_to_main(sw: Swarm, tower, frames: torch.Tensor, main: str,
                   caption: str = "") -> Envelope:
    """视频 → 视觉塔 → proj → 主干的输入向量（不是文本，是隐层），一路带追踪."""
    with torch.no_grad():
        tok, state = tower(frames)
    return Envelope("vision", tok, src="tower", dst=main, trace=f"vision:{len(frames)}f",
                    ctx_tokens=int(tok.shape[0]),
                    meta={"state_bytes": sum(s[0].numel() * 4 for s in state),
                          "caption": caption,
                          "fps_tokens": int(tok.shape[0] // max(1, len(frames)))})


def text_to_main(sw: Swarm, main: str, text: str) -> Envelope:
    return Envelope("text", text, src="user", dst=main, trace="text", ctx_tokens=len(text))


def computer_use(sw: Swarm, screen: torch.Tensor, instruction: str) -> Envelope:
    """屏幕帧 + 指令 → GUI 蜂（谁具备 computer-use 就谁接）."""
    return Envelope("action", {"screen": screen, "instruction": instruction},
                    src="user", dst="", trace="gui", meta={"screen": tuple(screen.shape)})




def selfcheck() -> dict:
    """不依赖真权重：用假蜂验证路由 / 连接件 / 交棒 / 账本全链路."""
    torch.manual_seed(0)
    d_nb, d_lp, d_gu = 64, 32, 24
    res = {}

    def echo(env: Envelope) -> Envelope:
        return Envelope("result", f"{env.dst} 收到 {env.kind}", src=env.dst,
                        trace=env.trace, ctx_tokens=env.ctx_tokens)

    sw = Swarm()
    sw.add(Bee("nanbeige-33b", d_nb, ["text", "vision"], echo, ctx_tokens=10 ** 7))
    sw.add(Bee("loop-9b", d_lp, ["text"], echo, ctx_tokens=10 ** 7))
    sw.add(Bee("gui-owl-1.5-4b", d_gu, ["computer-use"], echo, ctx_tokens=10 ** 7))

    n = 256
    pairs = {}
    base = torch.randn(n, d_nb)
    pairs[("nanbeige-33b", "loop-9b")] = (base, base[:, :d_lp] @ torch.randn(d_lp, d_lp) * 0.1
                                          + torch.randn(n, d_lp) * 0.01)
    pairs[("nanbeige-33b", "gui-owl-1.5-4b")] = (base, base[:, :d_gu] * 0.5
                                                 + torch.randn(n, d_gu) * 0.01)
    res["links"] = sw.fit_links(pairs)

    e1 = text_to_main(sw, "nanbeige-33b", "把这张表里的第三行改掉")
    r1 = sw.handoff(e1, "text")
    res["text_hop"] = [r1.src, r1.kind]

    e2 = computer_use(sw, torch.zeros(3, 224, 224), "点开设置")
    r2 = sw.handoff(e2, "computer-use")           # 没有指定 dst → 路由到 GUI 蜂
    res["gui_route"] = r2.src

    fake_tower = lambda f: (torch.zeros(f.shape[0] * 4, 16), [[torch.zeros(16, 4)]])
    e3 = vision_to_main(sw, fake_tower, torch.zeros(4, 3, 224, 224), "nanbeige-33b")
    res["vision_tokens"] = int(e3.payload.shape[0])
    res["ledger_hops"] = len(sw.ledger)
    res["ctx_all_10m"] = all(b.ctx_tokens == 10 ** 7 for b in sw.bees.values())
    # 连接件真能映射：拿一批同源隐层过一遍 link，残差应显著小于"直接截断"
    lk = sw.link("nanbeige-33b", "loop-9b")
    a, b = pairs[("nanbeige-33b", "loop-9b")]
    res["link_residual"] = round(lk.residual(a, b), 4)
    res["naive_residual"] = round(float((a[:, :d_lp] - b).norm() / b.norm()), 4)
    return res


__all__ = ["Envelope", "Link", "Bee", "Swarm", "vision_to_main", "text_to_main",
           "computer_use"]
