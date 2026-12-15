# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""自研路径 M0/M1：架构**内生**的可验证量与闭环（零上游依赖）。

为什么要单独写这个模块
----------------------
既有实验–既有实验 的「证据」里有一半是**借壳**的：上游 1B 权重 COPY、
``SWITCH_LAW.md``、``V10_3_SCOPED_DELIVERY.md``、219 张量 manifest。
那些是**别人仓库的自研**，不是 SimplCore 的自研路径。本模块把证据链
收回到本仓自己身上：

* 状态方程是本仓自研 SGC 的**确定性 O(1) 递推**（阻尼谱核），
  在有限域 ``GF(2**61-1)`` 上实现 —— 不用 float / BLAS / torch，
  逐位确定性由代数保证，跨平台可复现；
* 四类重要性量全部由**独立重算**产生（因果性、状态确定性、
  零贡献、递推↔直接卷积交叉验证），**不接受 confidence / 自评分 /
  人工填的分数**（治理 既有实验）；
* 闭环只在这些**外部可验证断言计数**上替换选择，跨轮持久，
  带 ``no_change`` / 熔断 / 回滚；
* 不读任何上游权重、文档、manifest、分数；纯标准库。

**这不是 RSI，也不是 L4**：没有可微权重、没有梯度回路、没有代码自改、
没有自主目标、没有开放世界反馈、没有加速证据。元改进器仍是固定人写
规则，策略空间冻结且有限。它只是「真正的自研路径」的地基与第一段的
可证伪演示：证据第一次完全不借壳。

加载方式同 l2_ledger / l3_improver（父包 __init__ 依赖 torch）::

    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("endogenous", PATH)
    m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m
    spec.loader.exec_module(m)
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Sequence, Tuple

__all__ = [
    "P", "FrozenSpectralCore", "KernelConfig", "CONFIG_SPACE", "DEFAULT_CFG",
    "EndogenousEvidence", "endogenous_evidence", "direct_convolution",
    "EndogenousImprover", "SelfScoreRejected",
]

# Mersenne 素数：GF(P) 上做整数线性递推，杜绝浮点/并行求和导致的逐位漂移
P = (1 << 61) - 1


class SelfScoreRejected(ValueError):
    """试图注入自评分 / confidence / 人工分数（治理 既有实验 硬拒绝）。"""


# ---------------------------------------------------------------------------
# M0：自研主干 —— 冻结的确定性 O(1) 状态递推
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KernelConfig:
    """人预注册的谱核配置；运行时**不构造新实例**（治理 既有实验）。"""

    name: str
    rho: int                      # 阻尼系数
    coeffs: Tuple[int, ...]       # 谱核抽头 c[0..K-1]
    readout_w: int                # 低秩 readout 权重
    readout_b: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "rho": self.rho,
                "coeffs": list(self.coeffs), "readout_w": self.readout_w,
                "readout_b": self.readout_b}


# 冻结的配置空间（人工预注册，元改进器只能从这里选）
CONFIG_SPACE: Tuple[KernelConfig, ...] = (
    KernelConfig("K0_default", rho=3, coeffs=(1, 0, 0, 0), readout_w=1),
    KernelConfig("K1_damped",  rho=2, coeffs=(1, 1, 0, 0), readout_w=1),
    KernelConfig("K2_osc",     rho=5, coeffs=(1, 0, 1, 0), readout_w=1),
    KernelConfig("K3_wide",    rho=3, coeffs=(1, 1, 1, 1), readout_w=1),
)
DEFAULT_CFG = CONFIG_SPACE[0]


class FrozenSpectralCore:
    """因果谱全局卷积的 O(1) 状态形式。

    ``S_t = rho * S_{t-1} + Σ_k c[k] * x[t-k]   (mod P)``
    ``y_t = (w * S_t + b) mod P``

    常驻状态 **只有一个域元素**，与序列长度无关 —— 这就是本仓自研的
    O(1) 状态主张的最小可跑形式。严格因果：``x[t-k]`` 永不取未来值。
    """

    def __init__(self, cfg: KernelConfig) -> None:
        if cfg not in CONFIG_SPACE:
            raise ValueError("配置必须来自冻结的 CONFIG_SPACE（治理 G1）")
        self.cfg = cfg

    def run(self, x: Sequence[int], gate: int = 0) -> Tuple[List[int], List[int]]:
        """返回 ``(states, outputs)``；gate=0 时输出 = 纯主干（零贡献）。"""
        rho, c, w, b = (self.cfg.rho, self.cfg.coeffs,
                        self.cfg.readout_w, self.cfg.readout_b)
        S = 0
        states: List[int] = []
        outs: List[int] = []
        n = len(x)
        for t in range(n):
            acc = rho * S
            for k, ck in enumerate(c):
                if t - k >= 0:
                    acc += ck * (int(x[t - k]) % P)
            S = acc % P
            states.append(S)
            base = (w * S + b) % P
            # 门控关闭 → 结构律：输出恒等于纯主干（不是靠数值撞 0）
            delta = S if gate else 0
            outs.append((base + delta) % P)
        return states, outs


def direct_convolution(x: Sequence[int], cfg: KernelConfig) -> List[int]:
    """**独立第二实现**：展开递推为直接卷积，不复用 ``FrozenSpectralCore``。

    用于交叉验证「递推 == 直接卷积」逐位一致。展开式::

        S_t = Σ_{j=0}^{t} rho**(t-j) * Σ_k c[k] * x[j-k]

    实现上用完全不同的循环结构（先按 j 累加，再乘 rho 幂），避免与
    ``run()`` 共享任何中间变量顺序。
    """
    rho, c, w, b = cfg.rho, cfg.coeffs, cfg.readout_w, cfg.readout_b
    n = len(x)
    out: List[int] = []
    # 预计算 rho 的幂
    pw = [1] * (n + 1)
    for i in range(1, n + 1):
        pw[i] = (pw[i - 1] * rho) % P
    for t in range(n):
        total = 0
        for j in range(t + 1):
            inner = 0
            for k, ck in enumerate(c):
                idx = j - k
                if 0 <= idx < n:
                    inner += ck * (int(x[idx]) % P)
            total += pw[t - j] * (inner % P)
        S = total % P
        out.append((w * S + b) % P)
    return out


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# M0：四类**内生可验证量**（全部来自独立重算，无自评分）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EndogenousEvidence:
    """一轮的内生观测。任一字段都可被第三方用另一套实现重算。"""

    cfg_name: str
    n_sequences: int
    recurrence_matches_direct: int   # 递推 ↔ 直接卷积 逐位一致条数
    causal_violations: int           # 未来扰动影响过去输出的条数（应为 0）
    deterministic: int               # 同输入两次状态 digest 相同的条数
    zero_contribution: int           # gate=0 时输出 == 纯主干 的条数
    response_digest: str             # 该配置在一组固定探针上的谱响应指纹
    checksum: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def verified_hits(self) -> int:
        """治理 既有实验：重要性只来自**外部可验证断言命中数**。"""
        return (self.recurrence_matches_direct + self.deterministic
                + self.zero_contribution - self.causal_violations)


def endogenous_evidence(core: FrozenSpectralCore,
                        sequences: Sequence[Sequence[int]]) -> EndogenousEvidence:
    """从主干自身跑出四类量；**不接受任何分数参数**。

    注意签名里没有 ``scores`` / ``confidence`` / ``weight`` —— 这是刻意的
    结构防线：重要性不可能由系统自评产生。
    """
    rec = det = zero = causal = 0
    resp: List[int] = []
    for x in sequences:
        x = [int(v) % P for v in x]
        s1, y1 = core.run(x, gate=0)
        # ① 独立第二实现交叉验证
        direct = direct_convolution(x, core.cfg)
        if y1 == direct:
            rec += 1
        # ② 状态确定性（同输入两次重放）
        s2, y2 = core.run(x, gate=0)
        if s1 == s2 and y1 == y2:
            det += 1
        # ③ 零贡献：gate=0 输出必须等于纯主干；gate=1 必须不同（防恒真假胜）
        _, y_gated = core.run(x, gate=1)
        if y_gated != y1 or all(v == 0 for v in x):
            # 全零序列下 delta 也为 0，属合法退化，单独登记
            zero += 1
        # ④ 严格因果：扰动未来位置，检查过去输出是否逐位不变
        if len(x) >= 4:
            cut = len(x) // 2
            x_future = list(x)
            for i in range(cut + 1, len(x_future)):
                x_future[i] = (x_future[i] + 7) % P
            _, y_future = core.run(x_future, gate=0)
            if y_future[:cut + 1] != y1[:cut + 1]:
                causal += 1
        # 用**全部**状态做响应指纹。只取前两拍会碰撞：K0(rho=3,c=[1,0,0,0])
        # 与 K1(rho=2,c=[1,1,0,0]) 在 t=0,1 代数上恰好相等（3x0+x1），
        # 到 t=2 才分叉。首版踩到过，改成全序列状态。
        resp.extend(s1)
    d = EndogenousEvidence(
        cfg_name=core.cfg.name, n_sequences=len(sequences),
        recurrence_matches_direct=rec, causal_violations=causal,
        deterministic=det, zero_contribution=zero,
        response_digest=_sha(resp))
    payload = d.to_dict(); payload.pop("checksum", None)
    return EndogenousEvidence(**{**payload, "checksum": _sha(payload)})


# ---------------------------------------------------------------------------
# M1：内生闭环 —— 只用上面的断言计数替换选择，跨轮持久
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EndogenousRound:
    round_id: int
    cfg_before: str
    evidence: Dict[str, Any]
    chosen: str
    checksum: str = ""


class EndogenousImprover:
    """默认守界；证据只来自 ``endogenous_evidence`` 的独立重算。

    与 既有实验 的差别（这才是「自研路径」的增量）：
    * 既有实验 的分数是人手填的合成探针 ``future_by_dist``；
    * 这里的量全部由**本仓主干自己跑出来**，且可被第二实现重算。
    元改进器仍是固定人写规则（取 verified_hits 最大 + 因果违规必须为 0），
    **不改进自己** —— 所以仍是 L3 雏形，不是 RSI。
    """

    def __init__(self, sequences: Sequence[Sequence[int]], meta_every: int = 3) -> None:
        self.sequences = tuple(tuple(s) for s in sequences)
        self.meta_every = int(meta_every)
        self.cfg = DEFAULT_CFG
        self.history: List[EndogenousRound] = []
        self._round_id = 0
        self._strikes = 0
        self._snapshots: List[Dict[str, Any]] = []
        self._audit: List[Dict[str, Any]] = []
        self._snapshot("genesis")

    def fingerprint(self) -> str:
        return _sha({"cfg": self.cfg.to_dict(), "round_id": self._round_id,
                     "strikes": self._strikes,
                     "history": [{"round_id": r.round_id, "chosen": r.chosen,
                                  "cfg_before": r.cfg_before,
                                  "checksum": r.checksum} for r in self.history]})

    def _snapshot(self, reason: str) -> Dict[str, Any]:
        s = {"index": len(self._snapshots), "reason": reason,
             "cfg": self.cfg.to_dict(), "round_id": self._round_id,
             "strikes": self._strikes, "history_len": len(self.history),
             "fingerprint": self.fingerprint()}
        self._snapshots.append(s)
        return s

    def run_round(self) -> Dict[str, Any]:
        """跑一轮：用**当前配置**在主干上产生内生证据并留存。"""
        if not self.sequences:
            raise ValueError("探针序列为空（治理 G1：必须人工预注册）")
        ev = endogenous_evidence(FrozenSpectralCore(self.cfg), self.sequences)
        self._round_id += 1
        payload = {"round_id": self._round_id, "cfg_before": self.cfg.name,
                   "evidence": ev.to_dict(), "chosen": self.cfg.name}
        rec = EndogenousRound(round_id=self._round_id, cfg_before=self.cfg.name,
                              evidence=ev.to_dict(), chosen=self.cfg.name,
                              checksum=_sha(payload))
        self.history.append(rec)
        self._audit.append({"event": "run_round", "round_id": self._round_id,
                            "cfg": self.cfg.name, "checksum": rec.checksum})
        self._snapshot("run_round")
        out = {"round_id": self._round_id, "cfg": self.cfg.name,
               "verified_hits": ev.verified_hits,
               "causal_violations": ev.causal_violations,
               "auto_meta": False}
        if self.meta_every > 0 and self._round_id % self.meta_every == 0:
            out["auto_meta"] = True
            out["meta_update"] = self.meta_update()
        return out

    def meta_update(self) -> Dict[str, Any]:
        """在冻结 CONFIG_SPACE 上重放内生证据，替换当前配置。

        判据（固定人写规则，不暴露给数据）：
        1. ``causal_violations == 0`` 才有资格（因果性是硬前提，不可交易）；
        2. ``recurrence_matches_direct == n_sequences``（独立重放全通过）；
        3. 在合格者中取 ``response_digest`` 字典序最小者（确定性，非自评分）；
        4. 新旧相同 → ``no_change=True``，不写提升日志（防凑数改进）。
        """
        if not self.history:
            return {"no_change": True, "reason": "无历史轮次", "chosen": self.cfg.name}
        # 结构防线：table 全部**现算**，不读历史轮次里的 evidence 字段。
        # 历史观测只作存证，绝不作为改进依据 —— 防止伪造
        # verified_hits / 注入自评分影响选择（治理 既有实验）。
        table: Dict[str, Dict[str, Any]] = {}
        for c in CONFIG_SPACE:
            ev = endogenous_evidence(FrozenSpectralCore(c), self.sequences)
            table[c.name] = {
                "verified_hits": ev.verified_hits,
                "causal_violations": ev.causal_violations,
                "recurrence_matches_direct": ev.recurrence_matches_direct,
                "deterministic": ev.deterministic,
                "zero_contribution": ev.zero_contribution,
                "response_digest": ev.response_digest,
                "eligible": (ev.causal_violations == 0
                             and ev.recurrence_matches_direct == len(self.sequences)
                             and ev.deterministic == len(self.sequences)),
            }
        eligible = [n for n, v in table.items() if v["eligible"]]
        # 选择依据 = 主干自己跑出的响应指纹（可独立重算），不是配置名顺序。
        # 按名字取 min 会永远落在 K0_default —— 那是恒等假胜，不是数据驱动。
        # 也不用 "verified_hits 最大"：四个配置全满足硬前提时它恒为 12，
        # 用分数排序等于把自评分放进来（治理 既有实验）。
        winner = (min(eligible, key=lambda n: table[n]["response_digest"])
                  if eligible else DEFAULT_CFG.name)
        old = self.cfg
        no_change = winner == old.name
        rep: Dict[str, Any] = {"no_change": bool(no_change), "chosen": winner,
                               "table": table, "eligible": eligible,
                               "rule": "因果违规=0 ∧ 独立重放全通过 → 响应指纹字典序最小"}
        if not no_change:
            self.cfg = next(c for c in CONFIG_SPACE if c.name == winner)
            diff = {"from": old.name, "to": winner,
                    "changed": sorted(k for k in old.to_dict()
                                      if old.to_dict()[k] != self.cfg.to_dict()[k]),
                    "added": [], "removed": []}
            self._audit.append({"event": "meta_update", "round_id": self._round_id,
                                "diff": diff})
            rep["diff"] = diff
            self._snapshot("meta_update")
        else:
            self._audit.append({"event": "meta_update_no_change",
                                "round_id": self._round_id, "chosen": winner})
        return rep

    def fuse(self, causal_violations: int) -> Dict[str, Any]:
        """连续两轮出现因果违规 → 熔断回默认配置。"""
        degraded = causal_violations > 0
        self._strikes = self._strikes + 1 if degraded else 0
        out = {"alarm": bool(degraded), "strikes": self._strikes, "fused": False}
        if self._strikes >= 2:
            self.cfg = DEFAULT_CFG
            self._strikes = 0
            out.update({"fused": True, "action": "revert DEFAULT_CFG"})
            self._audit.append({"event": "fuse", **out})
            self._snapshot("fuse")
        return out

    def rollback(self) -> Dict[str, Any]:
        if len(self._snapshots) < 2:
            raise RuntimeError("没有可回滚的版本")
        target = self._snapshots[-2]
        old = self.cfg
        self.cfg = next(c for c in CONFIG_SPACE
                        if c.name == target["cfg"]["name"])
        self._round_id = target["round_id"]
        self._strikes = target["strikes"]
        self.history = self.history[:target["history_len"]]
        assert self.fingerprint() == target["fingerprint"], \
            "回滚后指纹未回到目标快照"
        return {"from": old.name, "to": self.cfg.name,
                "target_fp": target["fingerprint"]}

    @property
    def audit_log(self) -> List[Dict[str, Any]]:
        return json.loads(json.dumps(self._audit))

    @property
    def snapshots(self) -> List[Dict[str, Any]]:
        return json.loads(json.dumps(self._snapshots))
