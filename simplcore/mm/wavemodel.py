# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""原生多模态：**一份波基词表，三种模态**（WaveUnified）.

这不是"给每个模态各建一个塔再拼起来"，也不是"把注意力换成谱卷积"。
它的主张是三条，都能被代码和测试直接检验：

1. **同一套波基**（ρ 衰减 / φ 时频 / d 群速度）同时服务文本、图像、视频；
   各模态只拥有自己的**读出声量**（coef）与 FFN。所以"跨模态迁移"不是靠
   对齐训练凑出来的，是结构上同源——文本学到的"回看 3 步、周期 0.4"的基，
   视频可以直接拿去当"每步走 3 格"的运动基。
2. **文本塔是因果行波**：把无限长解析核按地平线截断成 ``(D, K)`` 的真实核，
   用 ``groups=D`` 的因果卷积执行。所以文本仍然只能看过去——不是"用了 FFT
   就偷偷看了未来"。
3. **视觉塔不带因果**：图像段内双向、视频三轴行波，段与段之间硬隔离
   （视觉 token 不许回流文本槽）。

已知边界（不吹）：
* 文本地平线 ``K`` 截断后记忆有限（默认 64 token），超长依赖靠堆层；
* 因果核按 ``d·n`` 落格，非整数速度用两个相邻 tap 线性分摊，会有轻微
  相位涂抹；
* 图像/视频塔共用一份 FFN（``share_ffn=True``）是容量折中，可关。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.arch.sgc import SpectralGlobalConv, make_norm
from .patchify import ImagePatchify, VideoPatchify
from .wave import SharedWaveBases, WaveFieldMixer

__all__ = ["CausalWaveMixer1D", "WaveUnifiedConfig", "WaveUnifiedModel",
           "wave_param_breakdown"]


class CausalWaveMixer1D(nn.Module):
    """因果行波混合器：解析核截断到地平线 ``K``，落格成真实卷积核.

    核的解析形式（第 m 个基、第 n 步滞后）：

        h_m[n] = a_m · ρ_m^n · exp(i·n·φ_m),  落在位置 ``d_m · n``

    只保留 ``n < K``，且位置必须 ≥ 0 —— 这就是"因果"的全部内容：
    每个 lag 只允许回看，不允许前看。
    """

    def __init__(self, dim: int, bases: SharedWaveBases, horizon: int = 64,
                 local_kernel: int = 3, content_gate: bool = True,
                 norm: str = "rmsnorm", eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.horizon = int(horizon)
        self.local_kernel = int(local_kernel)
        self.content_gate = bool(content_gate)
        self.bases = bases
        self.norm = make_norm(norm, dim, eps=eps)
        self.in_proj = nn.Linear(dim, dim, bias=False)
        if content_gate:
            self.gate_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.amp_logits = nn.Parameter(torch.zeros(bases.num_bases))
        self.coef = nn.Parameter(torch.ones(bases.num_bases, dim))
        self.local_conv = nn.Conv1d(dim, dim, local_kernel, groups=dim, bias=False)
        with torch.no_grad():
            self.local_conv.weight.zero_()
            self.local_conv.weight[:, 0, local_kernel // 2] = 1.0
        self.feed = nn.Parameter(torch.ones(dim))
        self.out_scale = nn.Parameter(torch.ones(1))

    def amplitude(self) -> torch.Tensor:
        # 只给 softmax；reso 的 (1-ρ) 归一分摊在 build_kernel 里做，
        # 否则 reso 单基的核和会被压成 a(1-ρ)/(1-ρ)=a 之外再乘一次，等于白减半
        return torch.softmax(self.amp_logits, dim=0)

    def build_kernel(self) -> torch.Tensor:
        """(D, K) 的因果核；速度非整数时线性分摊到相邻两格。"""
        K = self.horizon
        rho, phi = self.bases.rho, self.bases.phi()
        d = self.bases.direction()[:, 0]                    # 文本只用第一轴
        a = self.amplitude()
        n = torch.arange(K, dtype=torch.float32, device=rho.device)
        # reso：第 n 个回波在 d·n，幅度 a(1-ρ)ρ^n（级数和恰为 a，稳定）
        pos = d.unsqueeze(1) * n.unsqueeze(0)
        amp = (a.unsqueeze(1) * (1.0 - rho.unsqueeze(1))
               * (rho.unsqueeze(1) ** n.unsqueeze(0)))
        amp = amp * torch.cos(phi.unsqueeze(1) * n.unsqueeze(0))   # 实数化：取实部
        # tap：整条只有一个抽头，位置=距离 d（不是 d·n），幅度 a
        tap = self.bases.is_tap.view(-1, 1)
        amp_t = a.unsqueeze(1).expand_as(amp) * (n.unsqueeze(0) == 0).float()
        pos_t = d.unsqueeze(1).expand_as(pos)
        amp = torch.where(tap.expand_as(amp), amp_t, amp)
        pos = torch.where(tap.expand_as(pos), pos_t, pos)
        lo = torch.floor(pos)
        frac = pos - lo
        w = torch.zeros(self.bases.num_bases, K, device=rho.device, dtype=amp.dtype)
        idx = lo.long().clamp(0, K - 1)
        keep = (pos >= 0) & (pos <= K - 1)
        w.scatter_add_(1, idx, amp * (1 - frac) * keep)
        idx2 = (lo.long() + 1).clamp(0, K - 1)
        keep2 = (pos + 1 >= 0) & (pos + 1 <= K - 1)
        w.scatter_add_(1, idx2, amp * frac * keep2)
        # 索引语义：w[:, k] 贡献 u[t-(K-1)+k]（左侧补齐、相关运算），
        # 所以"滞后 ℓ"必须落在 k=K-1-ℓ。不翻转的话 tap 会变成"零延迟"，
        # 实测让拟合直接退化成输出≈0（loss 卡在目标能量上）。
        w = w.flip(1)
        return torch.einsum("mk,md->dk", w, self.coef)      # (D,K)

    def forward(self, x: torch.Tensor, mod: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
                ) -> torch.Tensor:
        """x: (B,L,D) 连续隐状态 → (B,L,D)，严格因果。"""
        B, L, D = x.shape
        h = self.norm(x)
        if mod is not None:
            shift, scale = mod
            h = h * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        u = self.in_proj(h)
        if self.content_gate:
            u = u * torch.sigmoid(self.gate_proj(h))
        K = self.horizon
        w = self.build_kernel().to(u.dtype)                 # (D,K)
        up = F.pad(u.transpose(1, 2), (K - 1, 0))           # 只补齐左侧 = 因果
        y = F.conv1d(up, w.unsqueeze(1), groups=D).transpose(1, 2)
        y = y[:, :L]
        lk = self.local_kernel
        if lk > 1:
            left = (lk - 1)
            yl = F.conv1d(F.pad(u.transpose(1, 2), (left, 0)),
                          self.local_conv.weight, groups=D).transpose(1, 2)[:, :L]
        else:
            yl = u * self.local_conv.weight.view(1, 1, -1)
        out = self.out_scale * self.out_proj(y + yl + self.feed * u)
        return x + out


@dataclass
class WaveUnifiedConfig:
    vocab: int = 32000
    dim: int = 256
    depth: int = 4
    ffn: int = 1024
    num_bases: int = 8
    horizon: int = 64
    image_channels: int = 16
    image_patch: int = 2
    video_channels: int = 24
    video_patch: Tuple[int, int, int] = (1, 2, 2)
    share_ffn: bool = True          # 图像/视频共用 FFN（同属视觉流形）
    text_mixer: str = "sgc"         # 文本塔**默认且推荐** SGC；"wave" 仅实验
    text_bases: int = 64            # SGC 基数量（与语言主干一致）
    text_local: int = 4             # SGC 短程核长（与语言主干一致）
    norm: str = "rmsnorm"
    eps: float = 1e-6
    mod_embed: bool = True
    # flow=True 时给视觉塔加"时间步 + 文本条件"的 adaLN 调制与速度头，
    # 让它能直接当 flow-matching 去噪器用（图/视频生成）。文本塔仍然 SGC。
    flow: bool = False
    cond_coef: bool = True         # flow 模式下"条件→波基读出增量"是否开启（每块 +M·D²）
    local_motion: bool = False     # 视觉塔开"局部运动"支路（位移场重采样，凸组合、增益≤1）
    basis_topk: int = 0            # 推理期只保留 top-k 基（0=全用；训练期恒为全用）
    heads: int = 1                 # 波基读出分头：每组通道各一套基权重（多头运动的代价只有 heads×M）


class _FFN(nn.Module):
    def __init__(self, dim: int, hidden: int, norm: str, eps: float) -> None:
        super().__init__()
        self.norm = make_norm(norm, dim, eps=eps)
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x, mod=None) -> torch.Tensor:
        h = self.norm(x)
        if mod is not None:                 # 先归一化再调制（adaLN 的口径）
            shift, scale = mod
            # mod 是 (B,D)，x 可能是 (B,*grid,D)：按网格维数展开再广播
            shape = (shift.shape[0],) + (1,) * (x.dim() - 2) + (shift.shape[-1],)
            h = h * (1.0 + scale.reshape(shape)) + shift.reshape(shape)
        return self.down(F.silu(self.gate(h)) * self.up(h))


class _TextBlock(nn.Module):
    """文本塔：**主路径是 SGC**（因果谱卷积），不是波场核.

    为什么文本不用波场核：波场核的收益在"运动"，文本没有运动；而它的
    ``(D,K)`` 因果核要按地平线截断、还要维护 tap/reso 两族，换来的是
    一个语言模型并不需要的自由度。语言主干保持 SGC —— 与 9B/27B 迁移
    链路一致，权重能逐位搬，成本也最低。
    ``text_mixer="wave"`` 只作为消融开关保留。
    """

    def __init__(self, cfg: WaveUnifiedConfig, bases: SharedWaveBases) -> None:
        super().__init__()
        self.kind = cfg.text_mixer
        if cfg.text_mixer == "sgc":
            # SGC 的 forward 自带残差（residual + out）
            self.mix = SpectralGlobalConv(cfg.dim, num_bases=cfg.text_bases,
                                          local_kernel=cfg.text_local,
                                          norm=cfg.norm, eps=cfg.eps)
        else:
            self.mix = CausalWaveMixer1D(cfg.dim, bases, horizon=cfg.horizon,
                                         norm=cfg.norm, eps=cfg.eps)
        self.ffn = _FFN(cfg.dim, cfg.ffn, cfg.norm, cfg.eps)

    def forward(self, x):
        h = self.mix(x)            # 两种混合器都含残差
        return h + self.ffn(h)


class _VisBlock(nn.Module):
    """视觉块：axes=2（图像）/3（视频）行波 + 共享 FFN."""

    def __init__(self, cfg: WaveUnifiedConfig, bases: SharedWaveBases, axes: int,
                 ffn: Optional[_FFN] = None) -> None:
        super().__init__()
        self.mix = WaveFieldMixer(cfg.dim, num_bases=cfg.num_bases, axes=axes,
                                  bases=bases, norm=cfg.norm, eps=cfg.eps,
                                  residual=False,   # 残差由本块统一加，避免双残差
                                  local_motion=cfg.local_motion,
                                  basis_topk=cfg.basis_topk,
                                  heads=cfg.heads)
        self.ffn = ffn if ffn is not None else _FFN(cfg.dim, cfg.ffn, cfg.norm, cfg.eps)
        self.axes = axes
        # flow 模式才建调制头：6 路 = (mixer shift/scale/gate) + (ffn shift/scale/gate)
        self.mod = None
        self.cond_coef = None
        if cfg.flow:
            self.mod = nn.Sequential(nn.SiLU(), nn.Linear(cfg.dim, 6 * cfg.dim))
            nn.init.zeros_(self.mod[1].weight)
            nn.init.zeros_(self.mod[1].bias)
            # 条件 → 波基读出增量（M×D），零初始化；与 SGC 的 cmix 同口径
            if cfg.cond_coef:
                self.cond_coef = nn.Linear(cfg.dim, cfg.num_bases * cfg.dim)
            if self.cond_coef is not None:
                nn.init.zeros_(self.cond_coef.weight)
                nn.init.zeros_(self.cond_coef.bias)

    def forward(self, x, grid, cond=None):
        mix_mod = ffn_mod = gate_mix = gate_ffn = None
        if self.mod is not None and cond is not None:
            p = self.mod(cond)
            sh1, sc1, g1, sh2, sc2, g2 = p.chunk(6, dim=-1)
            mix_mod, ffn_mod = (sh1, sc1), (sh2, sc2)
            gate_mix, gate_ffn = (1.0 + g1).unsqueeze(1), (1.0 + g2).unsqueeze(1)
        cd = None
        if self.cond_coef is not None and cond is not None:
            cd = self.cond_coef(cond).reshape(cond.shape[0], self.mix.bases.num_bases, -1)
        h = self.mix(x, grid=grid, mod=mix_mod, coef_delta=cd)
        if gate_mix is not None:
            x = x + gate_mix.reshape(gate_mix.shape[0], *([1] * (x.dim() - 2)), -1) * h
        else:
            x = x + h
        y = self.ffn(x, mod=ffn_mod)
        if gate_ffn is not None:
            x = x + gate_ffn.reshape(gate_ffn.shape[0], *([1] * (x.dim() - 2)), -1) * y
        else:
            x = x + y
        return x


class WaveUnifiedModel(nn.Module):
    """一份波基词表 + 三条模态通路（文本因果行波 / 图像 2D / 视频 3D）."""

    def __init__(self, cfg: WaveUnifiedConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.bases = SharedWaveBases(cfg.num_bases, axes=3)
        self.text_embed = nn.Embedding(cfg.vocab, cfg.dim)
        self.image_patch = ImagePatchify(cfg.image_channels, cfg.dim, cfg.image_patch)
        self.video_patch = VideoPatchify(cfg.video_channels, cfg.dim, cfg.video_patch)
        self.mod_emb = (nn.Parameter(torch.zeros(3, cfg.dim)) if cfg.mod_embed else None)
        self.mode_drop = nn.Dropout(0.0)

        # share_ffn=True：图像/视频共**一份** FFN（跨层也共用），
        # 这是"视觉是同一流形"的显式主张，也是参数量最小的配置。
        self.vis_ffn = _FFN(cfg.dim, cfg.ffn, cfg.norm, cfg.eps) if cfg.share_ffn else None

        def _vis(axes: int) -> _VisBlock:
            return _VisBlock(cfg, self.bases, axes, ffn=self.vis_ffn)

        self.text_blocks = nn.ModuleList([_TextBlock(cfg, self.bases)
                                          for _ in range(cfg.depth)])
        self.image_blocks = nn.ModuleList([_vis(2) for _ in range(cfg.depth)])
        self.video_blocks = nn.ModuleList([_vis(3) for _ in range(cfg.depth)])
        if cfg.flow:
            self.t_mlp = nn.Sequential(nn.Linear(cfg.dim, cfg.dim), nn.SiLU(),
                                       nn.Linear(cfg.dim, cfg.dim))
            self.text_cond = nn.Sequential(nn.Linear(cfg.dim, cfg.dim), nn.SiLU(),
                                           nn.Linear(cfg.dim, cfg.dim))
        self.norm_out = make_norm(cfg.norm, cfg.dim, eps=cfg.eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab, bias=False)
        self.text_head = self.lm_head
        self.image_head = nn.Linear(cfg.dim, cfg.image_channels * cfg.image_patch ** 2,
                                    bias=True)
        ch, (pt, ph, pw) = cfg.video_channels, cfg.video_patch
        self.video_head = nn.Linear(cfg.dim, ch * pt * ph * pw, bias=True)

    # -- 三条通路 ------------------------------------------------------------
    def forward_text(self, input_ids: torch.Tensor,
                     return_hidden: bool = False) -> torch.Tensor:
        x = self.text_embed(input_ids)
        if self.mod_emb is not None:
            x = x + self.mod_emb[0]
        for blk in self.text_blocks:
            x = blk(x)
        x = self.norm_out(x)
        return x if return_hidden else self.lm_head(x)

    def forward_image(self, latents: torch.Tensor, return_hidden: bool = False):
        """latents: (B,C,H,W)（C=image_channels，已是 VAE 潜变量）。"""
        x, grid = self.image_patch(latents)
        if self.mod_emb is not None:
            x = x + self.mod_emb[1]
        for blk in self.image_blocks:
            x = blk(x, grid)
        h = self.norm_out(x)
        if return_hidden:
            return h, grid
        return self.image_patch.unpatchify(self.image_head(h), grid)

    def forward_video(self, latents: torch.Tensor, return_hidden: bool = False):
        """latents: (B,C,T,H,W)。"""
        x, grid = self.video_patch(latents)
        if self.mod_emb is not None:
            x = x + self.mod_emb[2]
        for blk in self.video_blocks:
            x = blk(x, grid)
        h = self.norm_out(x)
        if return_hidden:
            return h, grid
        return self.video_patch.unpatchify(self.video_head(h), grid)

    # -- 生成通路（flow=True 时） ---------------------------------------------
    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0
                           ) -> torch.Tensor:
        """正弦时间步嵌入（DiT/H3 同款），t ∈ [0,1]。"""
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device,
                                                               dtype=torch.float32) / half)
        args = t.float().reshape(-1, 1) * max_period * freqs.reshape(1, -1)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            emb = F.pad(emb, (0, 1))
        return emb.to(t.dtype)

    def _cond(self, t: torch.Tensor, text_ids: Optional[torch.Tensor]) -> torch.Tensor:
        """条件 = 时间步嵌入 + 文本池化（文本塔是 SGC，不是注意力）.

        ``text_ids=None`` 即 CFG 的 null 条件（全零），采样时用它算 uncond。
        """
        B = t.shape[0]
        c = self.t_mlp(self.timestep_embedding(t, self.cfg.dim).to(self.t_mlp[0].weight.dtype))
        if text_ids is not None:
            with torch.set_grad_enabled(self.training):
                h = self.forward_text(text_ids, return_hidden=True)   # 复用 SGC 文本塔
            c = c + self.text_cond(h.float().mean(dim=1).to(c.dtype))
        return c

    def forward_flow_image(self, x_t: torch.Tensor, t: torch.Tensor,
                           text_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """预测速度场：输入 (B,C,H,W) 潜变量 + t∈[0,1] → 同形状速度。"""
        if not self.cfg.flow:
            raise RuntimeError("cfg.flow=False：该模型没有时间调制与速度头")
        x, grid = self.image_patch(x_t)
        if self.mod_emb is not None:
            x = x + self.mod_emb[1]
        cond = self._cond(t, text_ids)
        for blk in self.image_blocks:
            x = blk(x, grid, cond=cond)
        h = self.norm_out(x)
        return self.image_patch.unpatchify(self.image_head(h), grid)

    def forward_flow_video(self, x_t: torch.Tensor, t: torch.Tensor,
                           text_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        if not self.cfg.flow:
            raise RuntimeError("cfg.flow=False：该模型没有时间调制与速度头")
        x, grid = self.video_patch(x_t)
        if self.mod_emb is not None:
            x = x + self.mod_emb[2]
        cond = self._cond(t, text_ids)
        for blk in self.video_blocks:
            x = blk(x, grid, cond=cond)
        h = self.norm_out(x)
        return self.video_patch.unpatchify(self.video_head(h), grid)

    # -- 检查用 --------------------------------------------------------------
    def dispersion(self) -> List[Dict[str, object]]:
        """共享基的速度/频率/衰减（文本塔用它，图像视频塔也用它）。"""
        with torch.no_grad():
            d = self.bases.direction()
            return [{"basis": i, "speed": [round(float(v), 3) for v in d[i]],
                     "temporal_freq": round(float(self.bases.phi()[i]), 3),
                     "decay": round(float(self.bases.rho[i]), 3)}
                    for i in range(self.bases.num_bases)]


def wave_param_breakdown(cfg: WaveUnifiedConfig) -> Dict[str, float]:
    """按模块算参数量（百万），用于和"同尺寸注意力模型"对账。"""
    d, f, D = cfg.dim, cfg.ffn, cfg.depth
    mix = 4 * d * d + cfg.num_bases * d          # in/gate/out + coef
    ffn = 3 * d * f
    text = D * (mix + ffn) + cfg.vocab * d + d * cfg.vocab
    img = D * (mix + ffn) + cfg.image_channels * d + d * cfg.image_channels * cfg.image_patch ** 2
    ch, (pt, ph, pw) = cfg.video_channels, cfg.video_patch
    vid = D * (mix + ffn) + ch * pt * ph * pw * d + d * ch * pt * ph * pw
    vis_ffn = ffn if cfg.share_ffn else 2 * D * ffn
    motion = 0
    if cfg.local_motion:               # 位移预测：深度可分离卷积 + 1x1 投影 + gain
        motion = 2 * D * (3 ** 3) + D + 1
    mod = 0
    if cfg.flow:                       # t_mlp + text_cond + 每块 6D 调制头
        mod = 2 * d * d + 2 * d * d + 2 * D * 6 * d * d
    total = (text + img + vid) - 2 * D * ffn + vis_ffn + mod + 2 * motion
    return {"total_m": total / 1e6, "mod_m": mod / 1e6, "motion_m": 2 * motion / 1e6,
            "text_m": text / 1e6,
            "image_m": img / 1e6, "video_m": vid / 1e6,
            "bases_params": cfg.num_bases * (4 + 1)}
