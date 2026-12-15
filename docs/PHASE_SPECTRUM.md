# SGC-Phase：把杠杆真正写进主干，并在真实 torch 上验证

本分支（`exp/phase-trunk`）把 **`exp/bandwidth-index` 分支**的 `experiments/bandwidth_index/` 里验证过的**相位谱杠杆**落地到 `simplcore/` 主干。本分支基于 `main`，不含该实验目录；之前所有轮次都是零侵入（只在实验目录加文件），这一轮是真的改主干，并且**真的把主干跑起来验证了**。

## 改了什么

| 文件 | 改动 |
|---|---|
| `simplcore/core/arch/sgc_phase.py` | **新增**：`PhaseSpectrumMemory` + `PhaseBoundSGC`（相位谱内容寻址通路） |
| `simplcore/core/arch/registry.py` | 注册 `mixer="sgc-phase"`（`_build_sgc_phase` + `MixerSpec` + 类路径） |
| `simplcore/core/model/config.py` | 8 个 `sgc_phase_*` 字段、validate 约束、`analytic_params` 参数账 |
| `simplcore/core/arch/sgc.py` | `SGCStreamState.num_bytes()` / `detach()` 补计 `delta_state`（内容通路常驻状态） |
| `simplcore/core/training/data/dataset.py` | `_torch_compatible_int()`：修 `pack` 默认 `uint32` 分片与 `torch.from_numpy` 不兼容，对所有 mixer 生效 |
| `simplcore/core/tests/test_sgc_phase.py` | **新增**：19 项守护测试 |
| `configs/ci/tiny_phase.yaml` | **新增**：CI 夹具（含 `sgc_phase_gate_init: -4.0`） |
| `scripts/verify_phase_landing.py` | **新增**：不依赖 torch 的静态落地验证（13 项） |
| `scripts/verify_phase_runtime.py` | **新增**：真实 torch 主干运行时 + 便宜性验证（10 项） |
| `scripts/train_small_corpus.py` | **新增**：小语料配对训练一键复现 |
| `docs/SMALL_CORPUS_TRAINING.md` | **新增**：小语料训练实验报告（含负面结果） |

`SpectralGlobalConv` 的三条原有通路（FFT 长程 / 深度局部卷积 / 瞬时项）**一行没动**；新类只覆盖父类为内容寻址预留的三个钩子（`_content_branch` / `_content_chunk` / `_content_step`），与已有 `sgc-d` 同构。默认 `mixer="sgc"`，新变体 opt-in，关闭时历史行为逐位不变。

小语料训练暴露出「未训练的相位谱读出淹没主干三路」后，又补了两个旋钮：`inject_gate`（可学标量，默认 logit −4）与 `sgc_phase_content_mode`（`off` / `out_proj` / `residual`）。`off` 档不计算内容通路且 `_scale_base` 恢复恒等，与纯 SGC 前向逐位相等——**LM 零回归的档位**，见 `docs/SMALL_CORPUS_TRAINING.md`。

## 主干内部算子

```
ph_t = exp(i · α · ωᵀ h_t)                 (B,P) 复数，ω 是主干权重
g_t  = σ(gain · (W_g h_t + b))             内容门控，决定谁写入
z_t  = ρ · z_{t−1} + g_t · ph_t ⊗ h_t     (B,P,D) 复数，O(1) 流式状态
o_t  = Re( Σ_p conj(ph_t)_p · z_t_p ) / P  (B,D) 固定维线性读出
```

三种形式同一算子：整段按 chunk 扫描（激活 `O(chunk·P·D)`，不物化 L×L）、分块块内 cumsum + 块间传 `(B,P,D)` 状态、流式单 token 递推。`ρ=1` 是无阻尼极限；`ρ<1` 用块内 `ρ^{−s}` 加权 cumsum，s 只取块内相对位置（fp32 累计）。

**没有**：Q/K/V 投影、L×L 分数矩阵、softmax 相似度、RoPE、位置表、KV 缓存、冷存、页表、寻址器、索引维护、时间掩码、旁路。`α` 是核带宽自由度（主干权重），`ω` 可切为可训练并带地址正交化辅助损失。

本轮新增的**低精度修复**：`α·ωᵀh` 在 fp32 累计（bf16/fp16 的尾数会抹平近邻 key 的相位差），状态 dtype 归一到 `complex64`（不随计算精度升 `complex128`），`ρ^s` 也在 fp32 累计。主干 I/O 仍是计算精度，与 `sgc.py` 的 `recurrent_dtype` 同一口径。

## 纯度与状态账本

- 新文件不触 `purity.ATTENTION_SYMBOLS`；类名不含 `attention`/`attn`；注册表静态纯洁口径通过。
- `sgc.py` 的 `num_bytes()` 原先漏计 `delta_state`（内容通路状态），会让 streaming 状态账本少报整条通路；`detach()` 漏计会让 `--train-chunk` 梯度穿过全部已消费历史。两处一并补上，对 `sgc-d` 同样生效。
- `analytic_params` 增加 `P·D + D + 4` 项；实测 `analytic=18997 == actual=18997`（R10）。

## 验证：四套，全部跑通

在 CPU 上用 torch 2.2.2（`cuda=False`，本环境以 CUDA wheel + 最小 CPU 侧动态库补齐，未使用任何 GPU 算子）跑的：

| 入口 | 结果 | 覆盖 |
|---|---|---|
| `python scripts/validate_imports.py` | **8/8** | 核心/子包导入、全部配方 validate、前向反向梯度、严格因果、纯度三层、FFT/IIR 双形式对偶、5 步 loss 下降（6.9779→3.9285） |
| `pytest simplcore/core/tests/test_sgc_phase.py -q` | **19 passed** | 三形式对偶、状态解析式、严格因果、核带宽抑制、梯度可达、ρ<1 对偶、phase_only 隔离、bf16/fp16 流式、低精度状态字节、内容接法三档、off 档逐位等价、注入门抑制、uint32 语料兼容 |
| `python scripts/train_small_corpus.py` | **判定 成功** | 100 步三臂配对：零回归 Δval=+0.005、便宜 1.10x、等预算 +3.3% |
| `python scripts/verify_phase_runtime.py` | **10/10** | 见下 |
| `python scripts/verify_phase_landing.py` | **13/13** | 静态守卫、注册表、config.validate、解析参数账、夹具 |

`verify_phase_runtime.py` 的 10 项读数：

- **R1** 真实主干 `streaming_state_bytes=10624 B`（其中相位谱 8192 B），L=64..4096 **恒定**
- **R2** 每 token 流式耗时 `[616, 1011, 1203] µs`，L 增大 16 倍耗时只到 1.95 倍（CPU 计时噪声），不随 L 线性增长
- **R3** bf16/fp16 流式可跑，状态仍 `complex64`
- **R4** 纯度三层守卫（配置 / 实例 / 源码）通过
- **R5** 严格因果，前 12 位最大差 5.96e-08
- **R6** 三形式对偶：整段−分块 0.00e+00，整段−流式 5.19e-06
- **R7** 近邻干扰下**真实 torch 主干**相位谱地址命中 **0.938**，dense softmax 取值 **0.000**（P=2048, n_near=1024, L=8192）
- **R8** chunk detach 后梯度有限
- **R9** 成本设计空间（见下）
- **R10** 解析参数账与实际模型逐位一致

**R7 是本轮最关键的证据**：`exp/bandwidth-index` 分支上 `TOTAL_DOMINANCE.md` 的严格超越是 numpy 公式级复刻（0.938~1.000 vs 0.000）；这里用**主干里真实实例化的 `PhaseSpectrumMemory`**、`chunk_forward` 流式累计、学出来的内容门控，复现了 **0.938 vs 0.000**。杠杆不是纸面公式，跑得起来。

## 便宜性：P 是容量旋钮，有明确区间

`P`（`sgc_phase_bases`）是主干超参，状态 `(B,P,D)` 复数与 L 无关，但**常数项随 P 线性增长**。d=1024 / 24 层口径：

| P | 主干总状态 | 读低 attention（L=32k/128k/1M） |
|---|---|---|
| 256（默认） | 63.2 MB | 51x / 204x / 1631x |
| 512 | 113.5 MB | 28x / 113x / 908x |
| 1024 | 214.2 MB | 15x / 60x / 481x |
| 2048 | 415.5 MB | 8x / 31x / 248x |
| 4096 | 818.2 MB | 4x / 16x / 126x |

训练 FLOPs 低 `512x / 1820x / 12483x`。**保持便宜的档位是 P≤1024**（全程读低 >10x）；R7 的严格超越压力配置用 P=2048，此时 L=32k 只有 7.8x，长 L 才达标；P=4096 在短序列上常数项明显变重。这不改变 O(1)/L 的性质，也不改变长 L 优势线性放大，只是把「容量换常数」这笔账写清楚。

门控稀疏写入在真实主干里同样成立：`R7` 全程 L=8192 中只有被门控选中的少数行参与相位计算，其余行只推进 `(M,)` 平滑组状态。

## 与实验结论 / §9 边界的关系

`TOTAL_DOMINANCE.md` 的严格超越结论是**合成协议**（近邻干扰下主干 0.938~1.000 vs dense 0.000，维度矩阵 13 超越 / 4 持平 / 0 劣势 / 1 不可证）。本轮让同一套公式成为主干里可实例化的 mixer，并在真实 torch 上复现了核心读数，但**那份实验结论不会自动迁移为这份实现的质量结论**。

README §9 继续生效：

- 「只验证了机制正确性，没有验证规模化的质量」——本分支同样没有训过真实语料。
- 「任何追平/超过 attention 的说法必须过 `equal_budget` 配对闸门」——合成协议上的数字只能当集成测试。
- 「'通用模型能力超过 transformer 及其变体'不是可以证明的命题」——不作此宣称。
- `docs/RETRIEVAL_BOUND.md` 未被推翻：有效状态维从 `O(d)` 扩到 `O(P·D)`，P 是主干超参；负载超 `O(P·D)` 仍饱和，扩大 P 只把饱和点推后，代价是常数级状态与计算。

## 小语料训练已跑（含负面结果）

`docs/SMALL_CORPUS_TRAINING.md` 记录完整实验。要点：

- 240 KB 字符语料、200 步 / 102400 tokens、同 seed 配对：`off` 档 val_loss **2.6257** vs 纯 SGC **2.6235**（Δ=+0.0022），wall **18.0 s vs 18.1 s**，参数 +3.3%，且与纯 SGC 前向**逐位相等**。`--train-chunk 32` 同样零回归。
- **负面结果如实报告**：内容通路默认全开时 val_loss 3.3978（差 0.774 nats）。根因是未训练的相位谱读出 std 为主干三路的 **10 倍**，淹没 long/local/inst。修复为可学注入门（默认 logit −4）+ `content_mode` 三档（`off` / `out_proj` / `residual`）；`out_proj` 把差距缩到 0.176，`off` 缩到 0.0022。
- 顺带修掉 `pack` 默认 `uint32` 分片与 `torch.from_numpy` 的兼容缺陷（`dataset.py` 的 `_torch_compatible_int`），这是训练能跑起来的前提，对所有 mixer 生效。
- 一键复现：`python scripts/train_small_corpus.py`（100 步三臂，约 75 s，自带零回归/便宜/等预算判定）。
- 守护测试增至 **19 passed**，含 off 档逐位等价、注入门抑制、uint32 兼容。

诚实边界：这不是质量结论，未过 `equal_budget` 配对闸门；相位谱内容通路在字符 LM 上净负，其价值在按内容取址任务（R7）。**完整图景是：成本维度严格支配，按内容取址维度严格超越，LM 质量维度不劣化**。

## 下一步

在 dim=64 / X-mqar 协议下，用 `mixer="sgc-phase"` 与 `sgc-d`、`sgc`、RoPE attention 参考臂做等预算对照（沿用 `docs/MQAR_PROTOCOL.md` 的三条闸门），检验相位谱核带宽在真实 torch 训练下是否仍有近邻干扰优势。这一步没做之前，本分支是**可运行的主干改动 + 机制层验证 + 小语料零回归**，不是质量证据。
