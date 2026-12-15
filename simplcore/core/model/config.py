# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""SimplCore configuration objects and GPU scale presets."""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
import warnings
from dataclasses import dataclass, asdict, field
from typing import Optional


# ---------------------------------------------------------------------------
# 对外品牌标识
# ---------------------------------------------------------------------------
# 架构内核仍为 SGC（谱全局卷积 mixer，simplcore.core.sgc）；对外发布的模型产品
# 命名为「青小团」，英文代号 Tuan。预设规模名（tuan-150m …）即此品牌下的型号。
MODEL_NAME = "青小团"
MODEL_CODENAME = "Tuan"


@dataclass(frozen=True)
class SelfRewriteConfig:
    """Opt-in rule-version ledger wiring — DEFAULT OFF.

    Wiring only: not a sequence mixer, no per-token path change, no effect
    on C(sigma) or the analytic parameter budget.  Enabling requires explicit
    ``graded_keys``; see ``SimplCoreConfig.validate``.
    """
    enabled: bool = False
    primitive_space_size: int = 6
    graded_keys: tuple = ()


@dataclass
class GateConfig:
    """抗幻觉闸门的统一配置 —— 把分散在 ``SimplCoreConfig`` 上的多个开关与阈值收敛到一处。

    默认全关。四层闸门（L2/L3 证据与不确定门、L4 拒答头）本质是**可选的监督增强**：
    只有在你提供外部证据 / grounded 标签去训练它们时才有意义。未给监督时一律关闭，
    模型退化为纯 SGC —— 这正是消除「监督缺失即空转」双刃剑的做法。

    字段映射
    --------
    * ``use_abstain`` / ``evidence_gate`` / ``uncertainty_gate`` → ``SimplCoreConfig`` 同名开关；
    * ``tau_grounded`` / ``coverage_answer`` / ``coverage_hedge`` / ``tau_retrieval`` /
      ``w_grounded`` / ``w_coverage`` / ``w_retrieval`` / ``min_coverage`` / ``min_ngram``
      → 传给 ``abstain.GroundedPolicy``（L4 四态拒答的判定阈值，详见 ``abstain.py``）。
    """

    use_abstain: bool = False
    evidence_gate: bool = False
    uncertainty_gate: bool = False
    # —— L4 拒答策略阈值（对应 abstain.GroundedPolicy 字段）——
    tau_grounded: float = 0.50
    coverage_answer: float = 0.80
    coverage_hedge: float = 0.50
    tau_retrieval: float = 0.25
    w_grounded: float = 0.45
    w_coverage: float = 0.45
    w_retrieval: float = 0.10
    min_coverage: float = 0.62
    min_ngram: float = 0.35

    def policy(self):
        """构造对应的 ``abstain.GroundedPolicy``（仅当 ``use_abstain`` 时消费）。"""
        from ..arch.abstain import GroundedPolicy
        return GroundedPolicy(
            tau_grounded=self.tau_grounded, coverage_answer=self.coverage_answer,
            coverage_hedge=self.coverage_hedge, tau_retrieval=self.tau_retrieval,
            w_grounded=self.w_grounded, w_coverage=self.w_coverage,
            w_retrieval=self.w_retrieval, min_coverage=self.min_coverage,
            min_ngram=self.min_ngram)


@dataclass
class SimplCoreConfig:
    """Configuration of a SimplCore language model (non-attention backbone).

    Note there is **no positional-embedding table and no ``max_len``**: the causal
    spectral convolution is inherently position aware, so sequences longer than
    any value seen in training remain well defined — and, unlike a Transformer
    decoder, there is **no softmax self-attention and no KV cache** that grows
    with the sequence.

    **Streaming precision invariant (bf16 GPUs):** the recurrent O(1) state
    (IIR oscillator state for SGC / gated-SGC, and the complex SSM state for SRF)
    is always held in ``float32`` when the compute dtype is ``bfloat16`` /
    ``float16`` — see :func:`simplcore.core.sgc.recurrent_dtype`. This keeps the
    headline O(1) streaming numerically honest on low-precision hardware (a bf16
    IIR / SSM recurrence would otherwise accumulate rounding error token by token),
    while all I/O stays in the compute dtype. With ``float32`` compute the state is
    ``float32`` already, so behaviour is unchanged. The policy is uniform across all
    three mixer families (SGC, SRF, GatedSpectralConv2) and the fused hot path.

    Attributes:
        vocab_size: tokenizer vocabulary size.
        dim: model width D.
        num_layers: number of blocks.
        ffn_hidden: SwiGLU hidden width; ``None`` -> ``ffn_ratio * dim``.
        ffn_ratio: FFN expansion when ``ffn_hidden`` is None.
        mixer: mixer kind — one of the non-attention families:
            ``sgc`` (content-gated spectral global conv),
            ``sgc-nogate`` (no content gate),
            ``sgc-nolocal`` (no depthwise local FIR),
            ``snn-sgc`` (experimental signed-LIF readout over SGC),
            ``srf`` (Spectral Resonance Flow: selective-SSM spectral conv).
        num_bases: number of damped-oscillator bases M of the global kernel.
        decay_max: longest decay time constant (kernel initialisation scale).
        local_kernel: depthwise causal conv width.
        content_gate: input-dependent (selective) gating.
        out_gate: output gating.
        evidence_gate: L2 evidence gate (causal-prefix energy damps the long path).
            **Default OFF.** The gate is an opt-in anti-hallucination feature that only
            earns its keep when you train it with external grounded / evidence labels.
            An *untrained* gate would sit at a non-identity weight and silently attenuate
            the long-range path — the "supervision absent = idle" double-edged sword.
            Turn it on only when you actually have the supervision signal.
        uncertainty_gate: L3 uncertainty gate (long/local disagreement damps the long path).
            **Default OFF.** Same opt-in discipline as ``evidence_gate``.
        use_abstain: attach the L4 abstention head to the model. **Default OFF** — it
            needs external evidence labels to train; otherwise it stays a no-op head.
        use_memory: attach the CMT memory-injection projection (D×D).
        norm: ``rmsnorm`` or ``layernorm``.
        num_heads: head count for the multi-head spectral mixer variant
            (``GatedSpectralConv2``); ignored by SGC / SRF mixers.
        tie_embeddings: tie the output head to the token embedding.
        dropout: residual/embedding dropout.
        norm_eps: normalisation epsilon.
        fft_dtype: dtype for the FFT path (``"float32"`` recommended).
        grad_checkpoint: wrap blocks in activation checkpointing.
        init_std: std of the normal-distribution init for linear layers.
        gate_ab: enable GLA/Mamba2-style channel-independent gamma/beta content
            gates on the multi-head spectral mixer variant.
        use_mixer_stream: 启用融合 C++/CUDA 流式热路径（``simplcore.ops.mixer_stream``，
            ``SpectralGlobalConv`` mixer 专属）。默认 False；仅当 fp32 且扩展已构建
            时生效，否则自动回退纯 PyTorch。
        srf_heads: ``srf`` mixer Delta-head count (channels within a head share stride).
        srf_chunk: ``srf`` chunked-scan block length.
        codec_kind: codec type for the vocab-free mode ("char" | "byte" | "bpe").
        codec_kwargs: kwargs passed through to ``tokenization.make_codec``.
    """

    vocab_size: int = 32000
    dim: int = 768
    num_layers: int = 12
    ffn_hidden: Optional[int] = None
    ffn_ratio: float = 4.0
    mixer: str = "sgc"
    num_bases: int = 64
    decay_max: float = 8192.0
    local_kernel: int = 4
    content_gate: bool = True
    out_gate: bool = False
    evidence_gate: bool = False
    uncertainty_gate: bool = False
    use_abstain: bool = False
    use_memory: bool = False
    #: 物理世界模型（**实验功能，opt-in 默认关闭**）——物理一致性判据，
    #: 与 L2 证据门/L3 不确定门正交的第三抗幻觉信号源。
    #: **tuan-2b 等全部预设完全不使用**（预设不置 True）；训练主路径零引用
    #: （test_physics_world.py 守护）。只有显式置 True 才接线，未开时
    #: 零行为差异、零依赖。见 ``model/physics_world.py`` 的诚实边界。
    use_physics_world_model: bool = False
    norm: str = "rmsnorm"
    num_heads: int = 12
    tie_embeddings: bool = True
    dropout: float = 0.0
    norm_eps: float = 1e-6
    fft_dtype: str = "float32"
    grad_checkpoint: bool = False
    init_std: float = 0.02
    gate_ab: bool = False
    use_mixer_stream: bool = False
    # -- SRFN（谱振流网络）-----------------------------------------------------
    #: ``srf`` mixer 的 Delta 头数：同一个头内的通道共享步长。
    #: 取 ``dim // 40`` 附近比较自然（head_dim≈40 时 8 个头）。
    srf_heads: int = 8
    #: ``srf`` chunked scan 的块长。32 是 CPU/GPU 折中：块越大 (C,C) 矩阵乘
    #: 越贵，但跨块串行次数越少。对话场景 T<=512，32 已经够。
    srf_chunk: int = 32
    # SimplCore 无词表模式（vocab-free）：编解码器类型（"char" | "byte" | "bpe"），
    # 及其参数字典（透传给 tokenization.make_codec）。
    # 模型 vocab_size 仍须与 codec.size() 一致（validate 不做自动校验，
    # 由调用方保证；init_simplcore_from_hf 的 cfg_override 路径推荐用
    # ``SimplCoreConfig.from_codec(codec)`` 工厂方法自动填充）。
    codec_kind: str = "char"
    codec_kwargs: Optional[dict] = None
    # -- 训练期上下文 / 序列长度课程（非模型超参，模型前向完全忽略）----------------
    #: 训练编排元信息：超长上下文课程、max_seq_len 等。仅 ``train.py`` 读取，
    #: 不影响模型结构或推理（SGC 本身无 max_len、O(1) 状态，4M 在架构上可行）。
    #: 形如 ``{"max_seq_len": 4000000, "curriculum": [{"seq_len":4096,"until_frac":0.1},
    #:        {"seq_len":16384,"until_frac":0.25}, ..., {"seq_len":4000000}]}``。
    #: 缺省 None = 固定 ``--seq-len``，行为与旧版逐位一致（零回归）。
    context: Optional[dict] = None

    # -- SGC v1.2 增强（全部默认关；开启不影响 FFT/IIR 对偶与纯洁性）----------
    #: 三路（长程/局部/瞬时）softmax 自适应混合：w_t = softmax(W h_t + b)，
    #: 逐位置因果，并行/流式逐位一致。关闭时保持固定相加。
    sgc_path_gate: bool = False
    #: 瞬时项非线性 feed·SiLU(u)（关闭时 feed·u）。
    sgc_inst_nonlin: bool = False
    #: 振荡基网格初始化："logfreq"（默认，theta 对数分布，周期与衰减窗口
    #: 尺度配对，且无 legacy 网格的公共零点）| "legacy"（theta 均匀分布，
    #: 存在公共零点（首个 tau=2M-1、周期 2M，即 tau=2Mk-1 全体），显式选择需过 _assert_no_common_zero
    #: 守护）。仅影响初始值。
    sgc_init_mode: str = "logfreq"
    #: 既有实验 分层多尺度衰减（**实验，opt-in 默认 1.0 逐位不变**）：层 i 的
    #: decay_max = decay_max · decay_scale^i（几何递增——深层看更长的记忆）。
    #: 仅重置 SGC 家族的振荡网格；其它 mixer / scale=1.0 零行为差异。
    decay_scale: float = 1.0
    #: 衰减极点参数化："sigmoid"（默认，兼容旧 checkpoint，最长记忆 ~1e6）|
    #: "logspace"（``rho = exp(-softplus(raw))``，可表达 4M 所需 0.99999975，
    #: 仅 SGC 家族 mixer 支持；state_dict 自动迁移）。
    sgc_rho_param: str = "sigmoid"
    #: 核归一化："none"（默认，逐位兼容旧 checkpoint）| "analytic_l2"
    #: （每振荡基按无限长 L2 能量归一 readout 系数，消除注入幅度随序列
    #: 长度的漂移；闭式、与 L 无关，FFT/IIR 对偶保持）。零新增参数。
    sgc_kernel_norm: str = "none"
    #: **多尺度分层记忆（opt-in，默认关，关闭时与旧路径逐位等价）**：
    #: 把 M 个极点按时间尺度几何分段（段 0 短记忆、段 G-1 长记忆），
    #: θ 用全局线性正交栅格（避开 logfreq 的 1/|sinθ| 病态），每段有独立的
    #: 逐 token 读出门 α_g(h_t)。写入门仍是内容门 → 读写分离。
    #: 流式状态字节与单尺度**完全相同**（分组只切 M 维）；FFT/IIR 对偶保持
    #: （α 是当前 token 的因果函数，只缩放已算好的逐段卷积）。
    sgc_multi_scale: bool = False
    #: 尺度段数 G（≥2）；num_bases 不必整除 G（余数给前段）。
    sgc_scale_groups: int = 2
    #: ``snn-sgc`` 的 LIF 膜电位泄漏、阈值与 surrogate 梯度斜率。
    #: 只在实验性脉冲 mixer 中消费，其他 mixer 的行为不受影响。
    snn_decay: float = 0.9
    snn_threshold: float = 0.1
    snn_surrogate_slope: float = 5.0
    #: **NCM（Next Concept Modeling）实验路径**：在 SGC / SNN 主干上增加因果
    #: 概念状态递归，并通过标准 next-token loss 端到端训练；当前实现没有独立
    #: 的概念标签/辅助损失，因此不应解释为显式概念分类器。默认关闭。
    use_ncm: bool = False
    #: 概念状态宽度；仅 use_ncm=True 时消费。
    ncm_dim: int = 64
    #: 新概念写入递归状态的固定比例，范围 [0, 1]；0 表示冻结状态。
    ncm_alpha: float = 0.15
    #: 概念回写到 token 隐状态的残差系数，范围 [0, 1]。
    ncm_beta: float = 0.7
    #: 自监督未来隐状态预测辅助损失权重。
    ncm_future_weight: float = 1.0
    #: 可选外部概念标签分类数；0 表示不创建该预测头。
    ncm_label_classes: int = 0
    #: 可选外部概念标签辅助损失权重。
    ncm_label_weight: float = 1.0
    #: 可选 token-group 分类数；0 表示不创建该预测头。
    ncm_group_classes: int = 0
    #: 可选 token-group 辅助损失权重。
    ncm_group_weight: float = 1.0
    # -- SGC-R 谱专家路由（mixer="sgc-r"）------------------------------------
    #: 把 M 个振荡基按频率连续分成 G 组"谱专家"，逐 token 路由器 top-k 选择
    #: 注入组（MoE 路由，无 token↔token 成对打分，非注意力）。O(1) 流式
    #: 状态与 sgc 逐字节相同。要求 num_bases % G == 0。
    sgc_route_groups: int = 4
    #: 每 token 激活的专家数 k（1 ≤ k ≤ sgc_route_groups）。
    sgc_route_topk: int = 2
    #: switch 负载均衡辅助损失权重（0 = 关闭；训练侧显式取用，
    #: model/train 主路径不自动加）。
    sgc_route_aux: float = 1.0
    # -- SGC-Bind 定容绑定记忆辅助通路（mixer="sgc-bind"）---------------------
    #: 槽数 S（定容 O(S·D)，与序列长度无关）。应 ≥ 任务的关键绑定数；
    #: 序列长于 S 时最老绑定被 FIFO 覆盖。
    sgc_bind_slots: int = 128
    #: 注入强度 ``mem_gate`` 的初始 logit（默认 0 → σ=0.5 起步）。
    sgc_bind_gate_init: float = 0.0
    #: 槽写入模式：``"bound"``（默认，硬 FIFO one-hot，探针实证可学）|
    #: ``"soft"``（逐槽 σ 门控——**失败对照**，探针实证槽内容趋同、梯度相消）。
    sgc_bind_mode: str = "bound"
    # -- SGC-D delta 规则内容寻址（mixer="sgc-d"）----------------------------
    #: delta 记忆的头数 H（``dim % H == 0``）；每头独立一个 ``d×d`` 矩阵状态，
    #: ``d = dim/H``。状态字节 = ``H·d²`` = ``dim²/H``（与序列长度无关）。
    sgc_delta_heads: int = 8
    #: 分块并行（训练路径）的块长 C：块内一次 ``C×C`` 单位下三角求解，
    #: 块间只传递 ``d×d`` 状态。C 越大 matmul 越省、三角求解越贵（O(C³)）。
    sgc_delta_chunk: int = 64
    #: 记忆注入门 ``mem_gate`` 的初始 logit（默认 0 → σ=0.5，记忆立即可用）。
    # sgc-d：delta 记忆的 key 通道移位（0=不移位；1=key 取上一 token）。
    # MQAR 的 [k_i, v_i] 相邻配对需要它，等价于宽度 2 的因果短卷积。
    sgc_delta_shift: int = 0
    # sgc-d：记忆注入门的 logit 初值（0 → sigmoid=0.5，立即可用）。
    sgc_delta_gate_init: float = 0.0
    # sgc-d：三路混合（长程/局部/瞬时）的初始幅度。0.1 = 先学绑定、后学长程。
    sgc_base_scale_init: float = 0.1
    # sgc-d：内容通路**自带的残差读出尺度**。``out_proj`` 以 0.02 初始化，
    # 三路混合的输出因此比残差小 ~50×；内容读出若共用同一个 ``out_proj``
    # 会被压到 1/50，训练只停在 ln G。1.0 = 与残差同量级。
    sgc_content_scale_init: float = 1.0
    # sgc-d：本层只留内容通路（三路基线乘 0）。用于"绑定层 / SGC 层"交错，
    # 也用于隔离实验：证明 MQAR 上的 ln G 捷径确实来自三路混合的 bag-of-tokens。
    sgc_delta_only: bool = False
    # -- SGC-Phase 相位谱内容寻址（mixer="sgc-phase"）-------------------------
    #: 地址谱基数量 P；有效状态维 P·D，状态 (B,P,D) 复数、与 L 无关。
    sgc_phase_bases: int = 256
    #: 相位核带宽 α（主干权重）：近邻相干 ≈ exp(−α²‖Δk‖²/2)，越大越抑制近邻。
    sgc_phase_alpha: float = 60.0
    #: 地址谱组衰减率 ρ；(0,1]，1.0 = 无阻尼极限（长程绑定不衰减）。
    sgc_phase_rho: float = 1.0
    #: 内容写入门 σ 的锐度（标量参数，同 SGC 的 gain 口径）。
    sgc_phase_gate_gain: float = 50.0
    #: 整段/分块扫描块长；激活 O(chunk·P·D)，不物化 L×L。
    sgc_phase_chunk: int = 64
    #: ω 是否参与训练（False = 固定随机傅里叶特征）。
    sgc_phase_learn_omega: bool = False
    #: 是否提供地址正交化辅助损失（训练侧显式取用，主路径不自动加）。
    sgc_phase_ortho_aux: bool = False
    #: 内容读出可学注入门的初始 logit（默认 -4.0 → σ≈0.018）。
    #: 负值起步，避免未训练的相位谱读出淹没主干三路混合。
    sgc_phase_gate_init: float = -4.0
    #: 内容读出接法：``"out_proj"``（默认，只经 out_proj，LM 友好）|
    #: ``"off"``（不计算也不输出，LM 逐位等价于纯 SGC）|
    #: ``"residual"``（自带残差尺度直加，绑定任务有利但伤 LM 初期）。
    sgc_phase_content_mode: str = "out_proj"
    #: 本层只留内容通路（三路基线乘 0），用于交错排布与隔离实验。
    sgc_phase_only: bool = False
    #: 内容读出逐位置 RMS 归一化到隐状态幅度（无新增参数，默认关）。
    #: 关时与旧行为逐位一致；开时消除未训练读出淹没主干三路的幅度失配。
    sgc_phase_content_norm: bool = False
    #: 零初始化逐通道内容注入门（D 个新增可训练参数/层，默认关）。
    #: 开时初始前向与纯 SGC 逐位一致，但梯度可进入内容通路。
    sgc_phase_channel_gate: bool = False
    #: Opt-in bounded self-rewrite ledger; default-OFF so C(sigma) and the
    #: parameter budget are unchanged.  NOT a mixer, never enters the registry.
    self_rewrite: SelfRewriteConfig = field(default_factory=SelfRewriteConfig)

    @classmethod
    def from_gate_policy(cls, gate: "GateConfig", **kw) -> "SimplCoreConfig":
        """用统一的 :class:`GateConfig` 一次性注入所有抗幻觉开关，再叠加其余模型参数。

        例::

            cfg = SimplCoreConfig.from_gate_policy(
                GateConfig(evidence_gate=True, uncertainty_gate=True,
                           use_abstain=True, tau_grounded=0.6),
                dim=768, num_layers=12)

        显式传入的同名 ``kw`` 优先于 ``gate``（``setdefault`` 语义）。
        """
        kw.setdefault("use_abstain", gate.use_abstain)
        kw.setdefault("evidence_gate", gate.evidence_gate)
        kw.setdefault("uncertainty_gate", gate.uncertainty_gate)
        return cls(**kw)

    # -- derived -------------------------------------------------------------
    @property
    def hidden(self) -> int:
        if self.ffn_hidden is not None:
            return int(self.ffn_hidden)
        # SwiGLU keeps ~ the same parameter count as a 4x GELU MLP at ratio 4.
        return int(self.ffn_ratio * self.dim)

    def resolve_fft_dtype(self):
        import torch
        return {"float32": torch.float32, "float64": torch.float64,
                "bfloat16": torch.bfloat16, "float16": torch.float16,
                "none": None, "auto": None}.get(self.fft_dtype, torch.float32)

    # -- io ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> "SimplCoreConfig":
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown SimplCoreConfig fields: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def from_codec(cls, codec, **kw) -> "SimplCoreConfig":
        """由编解码器构造 config：自动填充 ``vocab_size = codec.size()`` 及
        ``codec_kind`` / ``codec_kwargs``（供检查点序列化还原 codec）。

        额外 kw 透传给 ``SimplCoreConfig``（如 ``dim`` / ``num_layers`` / ``mixer``）。
        这是"舍去传统 Transformer 词表"的推荐入口：

            from simplcore.core import CharTokenizer, SimplCoreConfig
            cfg = SimplCoreConfig.from_codec(CharTokenizer(), dim=384, num_layers=6)
            m = SimplCoreModel(cfg)   # vocab_size 自动 = codec.size()
        """
        from .tokenization import Tokenizer
        assert isinstance(codec, Tokenizer)
        kind = type(codec).__name__
        kw.setdefault("vocab_size", codec.size())
        kw.setdefault("codec_kind",
                      "char" if kind == "CharTokenizer"
                      else "byte" if kind == "ByteTokenizer"
                      else "bpe")
        kw.setdefault("codec_kwargs", {})
        return cls(**kw)

    def rebuild_codec(self):
        """从 ``codec_kind`` / ``codec_kwargs`` 还原编解码器（检查点加载路径）。

        BPE 需要额外 vocab/merges 数据，由调用方通过 ``codec_kwargs`` 传入；
        数据缺失时返回 None（模型仍可按纯数字 ID 流运行，仅无法自动编解码文本）。
        """
        from .tokenization import make_codec
        if self.codec_kwargs is None:
            self.codec_kwargs = {}
        try:
            return make_codec(self.codec_kind, **self.codec_kwargs)
        except (ValueError, KeyError):
            return None

    @classmethod
    def from_json(cls, path: str) -> "SimplCoreConfig":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def validate(self) -> "SimplCoreConfig":
        # mixer 白名单来自注册表（simplcore/core/registry.py）的单一事实源，
        # 不再手写元组——新增 mixer 只需在注册表登记，validate 自动放行。
        from ..arch.registry import get_mixer_spec
        if self.dim % 2:
            raise ValueError("dim must be even for the FFT path")
        get_mixer_spec(self.mixer)          # 未登记 mixer 在这里抛 ValueError
        _sr = getattr(self, "self_rewrite", None)
        if getattr(_sr, "enabled", False) and not getattr(_sr, "graded_keys", ()):
            raise ValueError("self_rewrite.graded_keys must be non-empty when enabled")
        if self.mixer == "srf":
            if self.dim % self.srf_heads:
                raise ValueError("dim must be divisible by srf_heads")
            if self.srf_chunk < 1:
                raise ValueError("srf_chunk must be >= 1")
        if self.mixer == "sgc-d":
            if self.dim % self.sgc_delta_heads:
                raise ValueError(
                    f"dim must be divisible by sgc_delta_heads "
                    f"(dim={self.dim}, heads={self.sgc_delta_heads})")
            if self.sgc_delta_chunk < 1:
                raise ValueError("sgc_delta_chunk must be >= 1")
        if self.mixer == "sgc-phase":
            if self.sgc_phase_bases < 1 or self.sgc_phase_chunk < 1:
                raise ValueError("sgc_phase_bases/chunk must be >= 1")
            if not 0.0 < self.sgc_phase_rho <= 1.0:
                raise ValueError("sgc_phase_rho must be in (0, 1]")
            if not math.isfinite(self.sgc_phase_alpha) or self.sgc_phase_alpha <= 0:
                raise ValueError("sgc_phase_alpha must be finite and positive")
            if self.sgc_phase_content_mode not in ("out_proj", "residual", "off"):
                raise ValueError("sgc_phase_content_mode must be 'out_proj' | 'residual' | 'off'")
        if self.use_ncm:
            if self.ncm_dim <= 0 or self.ncm_dim > self.dim:
                raise ValueError(f"ncm_dim must be in (0, dim], got {self.ncm_dim}")
            if not math.isfinite(self.ncm_alpha) or not 0.0 <= self.ncm_alpha <= 1.0:
                raise ValueError(f"ncm_alpha must be in [0, 1], got {self.ncm_alpha}")
            if not math.isfinite(self.ncm_beta) or not 0.0 <= self.ncm_beta <= 1.0:
                raise ValueError(f"ncm_beta must be in [0, 1], got {self.ncm_beta}")
            if self.ncm_label_classes < 0 or self.ncm_group_classes < 0:
                raise ValueError("NCM class counts must be non-negative")
            for name in ("ncm_future_weight", "ncm_label_weight",
                         "ncm_group_weight"):
                value = getattr(self, name)
                if not math.isfinite(value) or value < 0.0:
                    raise ValueError(f"{name} must be finite and non-negative")
        if self.num_bases < 1:
            raise ValueError("num_bases must be >= 1")
        if self.local_kernel < 1:
            raise ValueError("local_kernel must be >= 1")
        if self.decay_scale <= 0:
            raise ValueError(f"decay_scale must be positive, got {self.decay_scale}")
        # P0-1（上游待修清单）：init_mode="linear" 已在 sgc.py 实现且有 10 项
        # 守护测试，但这里的历史白名单漏了它，导致 SimplCoreConfig →
        # SimplCoreModel 主路径无法启用频率网格修复。放行并保持默认 logfreq。
        init_mode = getattr(self, "sgc_init_mode", "logfreq")
        if init_mode not in ("legacy", "logfreq", "hybrid", "linear"):
            raise ValueError(
                f"sgc_init_mode must be 'legacy' | 'logfreq' | 'hybrid' | "
                f"'linear', got {init_mode!r}")
        if init_mode == "legacy":
            # legacy 均匀网格存在不可修的代数公共零点，构造期
            # _assert_no_common_zero 会显式抛 ValueError；在这里提前说明，
            # 免得用户看到的是算子层的间接报错。
            warnings.warn(
                "sgc_init_mode='legacy' has an unfixable algebraic common "
                "zero (kernel identically zero at tau=2M-1); mixer "
                "construction will be rejected. Use 'logfreq' / 'linear' "
                "/ 'hybrid'.", RuntimeWarning, stacklevel=2)
        rho_param = getattr(self, "sgc_rho_param", "sigmoid")
        if rho_param not in ("sigmoid", "logspace"):
            raise ValueError(
                f"sgc_rho_param must be 'sigmoid' or 'logspace', "
                f"got {rho_param!r}")
        if rho_param == "logspace" and self.mixer not in (
                "sgc", "sgc-nogate", "sgc-nolocal", "sgc-r", "snn-sgc"):
            # SRF / selective 的 SSM 复极点参数化不同；静默忽略会让配置
            # "看起来开了 logspace"却仍被 1e-6 夹住 —— 直接拒绝。
            raise ValueError(
                "sgc_rho_param='logspace' 仅支持 SGC 家族 mixer "
                f"(sgc/sgc-nogate/sgc-nolocal/sgc-r/snn-sgc)，got {self.mixer!r}")
        if getattr(self, "sgc_multi_scale", False):
            groups = int(getattr(self, "sgc_scale_groups", 2))
            if groups < 2:
                raise ValueError(
                    f"sgc_scale_groups must be >= 2, got {groups}")
            if self.num_bases < groups:
                raise ValueError(
                    f"num_bases={self.num_bases} < sgc_scale_groups={groups}")
            if int(getattr(self, "num_kernels", 1)) > 1:
                raise ValueError(
                    "sgc_multi_scale 与 num_kernels>1 不能同时开启"
                    "（两者都占用核轴，语义会互相覆盖）")
            if self.mixer not in ("sgc", "sgc-nogate", "sgc-nolocal"):
                raise ValueError(
                    "sgc_multi_scale 仅支持基础 SGC mixers "
                    "(sgc/sgc-nogate/sgc-nolocal)，"
                    f"got {self.mixer!r}")
        if self.mixer == "sgc-r":
            groups = getattr(self, "sgc_route_groups", 4)
            topk = getattr(self, "sgc_route_topk", 2)
            if groups < 1 or self.num_bases % groups:
                raise ValueError(
                    "sgc_route_groups 必须整除 num_bases "
                    f"(num_bases={self.num_bases}, sgc_route_groups={groups})")
            if not (1 <= topk <= groups):
                raise ValueError(
                    f"sgc_route_topk 必须在 [1, sgc_route_groups] 内，"
                    f"got {topk} (groups={groups})")
        if self.gate_ab:
            if self.mixer == "snn-sgc":
                raise ValueError(
                    "mixer='snn-sgc' cannot be combined with gate_ab; "
                    "the SNN mixer already wraps the SGC readout")
            # gate_ab 走 GatedSpectralConv2 的多头谱基（每 head 独立谱基），
            # 因此 dim 必须能被 num_heads 整除。
            if self.num_heads < 1:
                raise ValueError("num_heads must be >= 1 when gate_ab is enabled")
            if self.dim % self.num_heads:
                raise ValueError(
                    "dim must be divisible by num_heads when gate_ab is enabled "
                    f"(dim={self.dim}, num_heads={self.num_heads}); "
                    "GatedSpectralConv2 splits the channel dim across heads")
        if self.mixer == "snn-sgc":
            if not math.isfinite(self.snn_decay) \
                    or not 0.0 <= self.snn_decay < 1.0:
                raise ValueError(
                    f"snn_decay must be in [0, 1), got {self.snn_decay}")
            if not math.isfinite(self.snn_threshold) \
                    or self.snn_threshold <= 0.0:
                raise ValueError(
                    f"snn_threshold must be positive, got {self.snn_threshold}")
            if not math.isfinite(self.snn_surrogate_slope) \
                    or self.snn_surrogate_slope <= 0.0:
                raise ValueError(
                    "snn_surrogate_slope must be positive, "
                    f"got {self.snn_surrogate_slope}")
        return self


# ---------------------------------------------------------------------------
# Config I/O：YAML 是唯一真源（预设只是 YAML 的别名）
# ---------------------------------------------------------------------------
# 历史版本在 ``config.py`` 里维护了一张 **硬编码** 的 ``SIMPLCORE_PRESETS`` 表
# （tuan-30m / tuan-1b / tuan-2b …），42 处调用按名字去查。问题是：模型规模
# 变成代码常量——改宽度/深度要么改 Python，要么用一个 preset 名隐式带入一堆
# 没写进实验记录的字段。
#
# 现在的分工：
#   * ``configs/**/*.yaml`` 是**数据**，唯一的数值来源；
#   * ``configs/legacy/*.yaml`` 把历史档位的每个字段逐字冻结（从 82bca3c 的
#     旧表机械导出），所以 archive/复现脚本仍能拿到**逐位相同**的 config；
#   * ``SIMPLCORE_PRESETS`` / ``get_preset`` 保留为**只读别名**：按名字去
#     ``configs/legacy/<name>.yaml`` 惰性加载。代码里不再有任何规模数字。
#
# 这样 archive 里的 42 处 ``get_preset("tuan-1b")`` 不用改，而"想改规模"这件事
# 也从"改代码"变成"改 YAML"。给新代码的入口只有 ``load_config``。

_LEGACY_PRESET_DIR = (
    Path(__file__).resolve().parents[3] / "configs" / "legacy")


class _PresetIndex(Mapping):
    """``name → SimplCoreConfig`` 的惰性只读映射，背后是 ``configs/legacy/*.yaml``。

    ``SIMPLCORE_PRESETS[name]`` 返回 config（历史调用点都这么用），
    ``sorted(SIMPLCORE_PRESETS)`` 给 argparse 的 choices，``.items()`` 遍历。
    每次 ``__getitem__`` 都重新读文件（配置很小，且允许用户就地改 YAML 后立刻
    生效）；不做缓存是为了避免"改了 YAML 但进程里还是旧值"这种静默错误。
    """

    _cache: Optional[dict] = None

    def _names(self) -> list:
        if not _LEGACY_PRESET_DIR.is_dir():
            return []
        return sorted(p.stem for p in _LEGACY_PRESET_DIR.glob("*.yaml"))

    def __getitem__(self, name: str) -> "SimplCoreConfig":
        path = _LEGACY_PRESET_DIR / f"{name}.yaml"
        if not path.is_file():
            raise KeyError(
                f"unknown preset {name!r}; 可选：{self._names()}。"
                f"（预设只是 configs/legacy/*.yaml 的别名，可直接给 --config）")
        return load_config(str(path))

    def __iter__(self):
        return iter(self._names())

    def __len__(self) -> int:
        return len(self._names())

    def __repr__(self) -> str:
        return f"SIMPLCORE_PRESETS({self._names()})"


SIMPLCORE_PRESETS: Mapping = _PresetIndex()


def __getattr__(name: str):
    """历史导出的两个 4M 上下文常量，改为从 legacy YAML 的 ``context`` 段取。

    ``_CTX_LONGCTX_4M`` / ``_CTX_2B_4M`` 曾是写在 config.py 里的字面 dict，
    被 campaign / mathproof / 预算测试直接 import。现在它们的数值只存在于
    ``configs/legacy/*.yaml``，这里是**按名字延迟解析**的兼容出口（PEP 562），
    既不复制数字，也不在 ``import simplcore`` 时多读文件。
    """
    if name == "_CTX_2B_4M":
        return load_config(str(_LEGACY_PRESET_DIR / "tuan-2b.yaml")).context
    if name == "_CTX_LONGCTX_4M":
        return load_config(str(_LEGACY_PRESET_DIR / "tuan-1b.yaml")).context
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_preset(name: str) -> "SimplCoreConfig":
    """按名字取历史档位（``configs/legacy/<name>.yaml``）。

    保留本函数只为 archive / 复现脚本兼容；**新代码请用 :func:`load_config`**，
    并把 ``--config`` 当成唯一入口。名字不存在时抛 ``KeyError``，不会静默退回
    某个默认规模。
    """
    return SIMPLCORE_PRESETS[name]

def load_config(path: str) -> "SimplCoreConfig":
    """从 YAML/JSON 读一个 config。

    两种写法都接受：

    1. 扁平（整份文件就是 ``SimplCoreConfig`` 的字段）::

           dim: 1024
           num_layers: 20
           mixer: sgc-d

    2. 分段（``model:`` 下是模型字段，其余段落由训练器自己消费）::

           model: {dim: 1024, num_layers: 20, mixer: sgc-d}
           train: {lr: 3e-4, max_steps: 100000}
           data:  {seq_len: 4096, data_dir: data/processed/zh}
    """
    import os
    if not os.path.exists(path):
        raise FileNotFoundError(f"config not found: {path}")
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    else:
        import yaml
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: config must be a mapping, got {type(raw)}")
    model = raw.get("model", raw)
    # 分段写法里 model 段之外的键不属于 SimplCoreConfig
    model = {k2: v for k2, v in model.items() if k2 in
             SimplCoreConfig.__dataclass_fields__}
    cfg = SimplCoreConfig.from_dict(model)
    cfg.validate()
    return cfg


def recipe_sections(path: str) -> dict:
    """读配置里的非模型段（train / data / eval），原样返回给训练器。"""
    import os
    if not os.path.exists(path):
        raise FileNotFoundError(f"config not found: {path}")
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    else:
        import yaml
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    return {k2: v for k2, v in raw.items() if k2 != "model"}


def config_main(argv=None) -> int:
    """``simplcore-config <file.yaml>``：打印解析后的 config 与解析式参数量。"""
    import argparse
    ap = argparse.ArgumentParser(prog="simplcore-config",
                                 description="解析 config（YAML）并给出解析式参数量")
    ap.add_argument("config", help="configs/ 下的 YAML 路径")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    n = analytic_params(cfg)
    print(f"config     : {a.config}")
    print(f"model      : dim={cfg.dim} layers={cfg.num_layers} "
          f"vocab={cfg.vocab_size} mixer={cfg.mixer}")
    print(f"params     : {n:,} ({n * 2 / 1e9:.2f} GB bf16 weights)")
    print(f"non-embed  : {n - cfg.vocab_size * cfg.dim:,}")
    return 0



# ---------------------------------------------------------------------------
# Analytic parameter accounting
# ---------------------------------------------------------------------------
def sgc_gate_params(cfg: SimplCoreConfig) -> int:
    """四层闸门在**单个 SGC mixer** 上额外引入的标量参数量。

    * L2 证据门：``evidence_gain`` + ``evidence_pos_gain`` + ``evidence_bias``（3 个标量）
    * L3 不确定门：``uncertainty_logit``（1 个标量）

    L4 拒答门在模型层（``use_abstain``），不计入 mixer。
    """
    n = 0
    if getattr(cfg, "evidence_gate", False):
        n += 3
    if getattr(cfg, "uncertainty_gate", False):
        n += 1
    return n


def analytic_params(cfg: SimplCoreConfig) -> int:
    """Exact parameter count of :class:`~simplcore.core.model.SimplCoreModel` for ``cfg``.

    Computed from the architecture formula rather than by instantiating the model,
    so the 1.3B/3B presets can be inspected on a machine that cannot hold them.
    The count includes the token embedding (and the tied output head, which shares
    it) and every per-layer term:

    * SGC mixer: in/out projections (2·D²), optional content gate (D²),
      optional output gate (D²), oscillator bank (M·D coefficients + 2·M
      parameters), instantaneous ``feed`` (D), depthwise local conv (D·K),
      ``out_scale`` (1); SRFN replaces the oscillator bank with a selective
      SSM (2·M·D coupling + 2·M + 2·D + 1);
    * each block: SwiGLU gate/up/down (3·D·H) + two norm weights (2·D);
    * the final RMSNorm ``ln_f`` (D weight).

    ``gate_ab`` adds ``2·D² + 2·D`` to the multi-head spectral mixer term
    (gamma/beta channel gates: two ``D×D`` projections plus two length-``D``
    bias vectors).  Verified bit-exactly against
    ``SimplCoreModel(cfg).num_params()`` in ``tests/test_mixer_math.py``.

    mixer 家族分支来自注册表（``MixerSpec.family``），变体语义
    （``sgc-nogate`` 不吃 content_gate、``sgc-nolocal`` 不吃 local_conv）
    也从注册表读取——构造分支与参数公式不再各写一遍。
    """
    cfg.validate()
    d, L, V, h = cfg.dim, cfg.num_layers, cfg.vocab_size, cfg.hidden

    from ..arch.registry import get_mixer_spec
    spec = get_mixer_spec(cfg.mixer)

    def sgc_per() -> int:
        per = 2 * d * d
        if cfg.content_gate and spec.respects_content_gate:
            per += d * d
        if cfg.out_gate:
            per += d * d
        if cfg.gate_ab:
            # γ/β 通道门：两个 Linear(dim→dim) 各 D²，加上两个独立偏置向量各 D
            per += 2 * d * d + 2 * d
        if spec.family == "srf":
            # selective SSM 的耦合项：b_in 与 coef 各 M·D（SGC 只有 coef 一份），
            # 加直通 skip(D)、dt_proj(D+1)、rho/theta 各 M。
            per += 2 * cfg.num_bases * d + 2 * cfg.num_bases + 2 * d + 1
        else:
            per += cfg.num_bases * d + cfg.num_bases * 2 + d
        k = cfg.local_kernel if spec.respects_local_conv else 1
        per += d * k + 1
        per += sgc_gate_params(cfg)
        # SGC v1.2 增强：path_gate 的三路路由 W(D→3)+b(3)
        if getattr(cfg, "sgc_path_gate", False):
            per += 3 * d + 3
        # SGC-R 谱专家路由器：W(D→G)+b(G)
        if cfg.mixer == "sgc-r":
            per += cfg.sgc_route_groups * d + cfg.sgc_route_groups
        # SGC-Bind 定容绑定记忆辅助通路：addr_key/addr_value/addr_query 三个
        # D×D 投影 + 读出锐度 τ(1) + 注入强度标量 1；soft 模式另有写入门
        # W(2D→S)+b(S)（bound 模式无写入门参数）。
        # SGC-D delta 规则内容寻址：key/val/qry 三个 D×D 投影 + β 投影
        # D→H + 三个标量（记忆注入门 mem_gate、三路幅度 base_scale、
        # 内容通路残差尺度 content_scale）。状态是激活，不是参数。
        # SGC-Phase 相位谱内容寻址：ω(P·D) + α(1) + 写入门 W(D)+b(1)
        # + 两个标量（base_scale / content_scale）。状态是激活，不是参数。
        if cfg.mixer == "sgc-phase":
            per += cfg.sgc_phase_bases * d + d + 5
            if getattr(cfg, "sgc_phase_channel_gate", False):
                per += d                      # 零初始化逐通道注入门
        if cfg.mixer == "sgc-d":
            per += 3 * d * d + d * cfg.sgc_delta_heads + 3
        if cfg.mixer == "sgc-bind":
            per += 3 * d * d + 2
            if cfg.sgc_bind_mode == "soft":
                per += cfg.sgc_bind_slots * (2 * d) + cfg.sgc_bind_slots
        return per

    per = sgc_per()
    per += 3 * d * h + 2 * d
    total = V * d + L * per          # token embedding (tied head shares it)
    if not cfg.tie_embeddings:
        total += V * d               # separate, untied output head
    total += d                       # final RMSNorm (ln_f) weight
    if getattr(cfg, "use_memory", False):
        total += d * d               # CMT 记忆注入投影 (memory_in)
    if getattr(cfg, "use_ncm", False):
        total += 3 * d * cfg.ncm_dim  # 状态投影、回写投影、未来隐状态预测头
        total += cfg.ncm_dim * (
            cfg.ncm_label_classes + cfg.ncm_group_classes)
    return total


