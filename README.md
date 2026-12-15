# SimplCore-Phase

**SGC 主干里的相位谱内容寻址**：把「每 token 读多少字节」当作成本口径，在主干内部用 M 个阻尼振荡基的频率维做内容地址谱，用核带宽 α 抑制近邻干扰。不挂旁路、不用冷存、不建页表、不做全库打分。

从 [kino-koki/SimplCore](https://github.com/kino-koki/SimplCore) 的 `exp/phase-trunk` 分支（commit `8885ee9`）独立出来的干净仓库：保留完整 `simplcore` 产品树、全部 `configs`、验证链脚本与关键文档，去掉上层仓库的历史产物（`atlas/` `research/` `repro/` `artifacts/` `paper/` 等约 2400 个文件）。463 个文件 / 5 MB，可独立 `pip install -e .`、独立跑自检与训练。上游该分支在清理时已删除，但 commit 对象仍可按 sha 访问，其 12 个差异文件已全部落在本仓库 `main`（逐路径核对 12/12）。

## 一句话结论

- **成本维度**：主干 `mixer="sgc-phase"` 常驻状态与 L 无关、每 token 耗时恒定；d=1024 / 24 层口径下 P≤1024 档每 token 读低 attention 10x 以上，训练 FLOPs 低 512~12483x。
- **按内容取址维度**：近邻干扰协议上真实 torch 主干地址命中 **0.938**，dense softmax 取值 **0.000**。
- **语言建模质量维度**：小语料上可关闭内容通路（`content_mode=off`），与纯 SGC 前向**逐位相等**、val_loss 差 +0.0022、耗时持平。**更进一步的 LM 质量档**（`configs/ci/tiny_phase_lm.yaml`）：SGC 原生 `num_bases` 16→64 把 val_loss 从 2.6235 拉到 **2.5526（−0.0709 nats）**，靠零初始化可学通道门让相位谱挂载而不干扰起点，无需人工切档。见 `docs/LM_QUALITY_LEVER.md`。**不宣称质量超过 attention**。

## 无 tokenize 真对比（byte256）

`python scripts/pack_true_bytes.py` → `python scripts/no_tokenize_ab.py --steps 250` →
`python scripts/fairness_units.py`；读数 `docs/NO_TOKENIZE_EVIDENCE.json`。

**真 UTF-8 字节（id=byte+1，无 BPE / 无子词 / 无 OOV / 无语言相关规则）**，6 个 UD
树库、同种子同 1M byte-token 预算、只换 mixer 的统一骨架、held-out test bits/byte：

- SGC 主干 **3.2109** vs 最小因果注意力对照 **3.3820**（注意力臂参数还多 16%）
- 完整架构的 SGC 原生杠杆（`num_bases=64` + `linear` + `analytic_l2` + `local_kernel=16`）
  **3.0737 bpb**、跨语言 std **1.0345**：比 attention 低 9.1%、离散度低 14.6%、参数少 6.3%
- 换 seed 复核方向不变；所有臂因果硬判定 PASS

公平性：byte256 是唯一 OOV=0 且 OOV 极差=0 的单元（学习式 char v4096 仍 2.2%）；
但每字符 token 税 CV 0.394 由 UTF-8 决定，不是词表偏见，不能靠换 tokenizer 消除。

**互补方向的裁决**：层级 patch 在严格因果下失败（此前的 0.1996 bpb 是编码周期伪影
+ 未来泄漏两处错误），多尺度分组无增益；成立的是 SGC 原生杠杆，不是注意力层。
详见 `docs/NO_TOKENIZE_AB.md`。边界：CI 夹具规模、对照是最小注意力实现、
按语言 bpb 受 UTF-8 字节税影响。

## 恒定预算内容寻址（CBCA）

新增 `simplcore/core/arch/phase_const.py`：**把容量与每 token 预算拆开**——K 个槽轮转
写入（状态 `K·P·D`，与 L 无关），每 token 只对 top-S 槽（S=2）做完整 P 维相位相关
打分与共轭相长组合，工作量 `K·P + S·P·D + …` 与 L 无关。找到的杠杆是**槽地址改为
槽内所有项相位的累加摘要**（不是最后一项相位），同协议召回 0.188 → 0.875。

`python scripts/prove_const_budget.py` **13/13 PASS**：
- 状态 2129956 B、每 token 200964 MAC，跨 L=512..4096 完全相同；K=4→32 容量涨 8 倍
  而每 token MAC 只涨 7.2%
- 三形式逐位等价（0.0）、严格因果（0.0）、纯度守卫通过
- 同预算下召回 **0.438**（17026 MAC/token，比对比架构的 24576 更便宜 31%）vs
  线性注意力 **0.000**、SWA 窗口外结构上限 0.062、随机 0.125

见 `docs/CONSTANT_BUDGET.md`。**边界**：CBCA 尚未接入主干，合成协议，S 是结构性
寻址带宽上限，对照是结构同型简化实现而非官方模型。

## 「还便宜、还保留 SGC」的准确口径

这两件事**只在 `content_mode=off` 档无条件同时成立**，其余档位要分开讲。

**保留 SGC（结构证据，与档位无关）**：相对上游 `main`，`simplcore/` 下 403 个文件有 **399 个逐 blob 相同**；4 个改动分别是注册新 mixer（`registry.py`）、加配置字段与校验（`config.py`）、给 `SGCStreamState.num_bytes()/detach()` 补计 `delta_state`（`sgc.py`，对所有 mixer 生效的 bug 修复）、`uint32` 语料兼容（`dataset.py`）；新增 2 个文件（`sgc_phase.py`、守护测试）。**FFT 长程 / 深度局部卷积 / 瞬时项三条原有通路一行未动**。纯度三层守卫、严格因果（1.19e-07）、三形式对偶（5.19e-06）、26 项真实能力清单（见 `docs/PHASE_SPECTRUM.md`）全部在。

**便宜（确定性口径，与档位无关）**：实测 `streaming_state_bytes` = **10624 B，L=64..4096 恒定**（其中相位谱 8192 B）；每 token 耗时比值 **1.21**（若线性增长应为 16）；d=1024 / 24 层 / P=256 档每 token 读低 attention **51 / 204 / 1631x**（L=32k/128k/1M），训练 FLOPs 低 **512 / 1820 / 12483x**；状态 63.2 MB 与 L 无关。

**必须说清的三处张力**：

1. **默认档不便宜于 CPU 墙钟**。`content_mode=out_proj`（默认）在 100 步配对里 val_loss 3.0905 vs 纯 SGC 2.8026，墙钟 **29.8 s vs 8.9 s（3.3x）**；`residual` 更差。开启相位谱通路时，「便宜」指的是**渐近性质与资源口径**（O(1) 状态、无全历史扫描、读字节数低数量级），不是 CPU 墙钟。相位谱的块循环是本实现的常数开销。
2. **CPU 墙钟不能当判据**。同一 100 步配对重复 4 次，`off/sgc` 墙钟比依次 1.156 / 1.10 / 0.99 / 1.07，调度噪声足以让原 1.15x 阈值偶发假失败。已把 `train_small_corpus.py` 的「便宜」判据换成上面的确定性成本模型，墙钟只作参考读数。
3. **两个招牌读数不在同一档位**。R7 的 0.938 vs dense 0.000 用 **P=2048**；而 P=2048 在 L=32k 的读优势只有 **7.8x**，P=4096 只有 3.9x。「按内容取址严格超越」与「读低 >10x 的便宜档」不完全重合，P 是容量旋钮，扩大它要付常数代价。

所以准确说法是：**off 档无条件「便宜且逐位保留 SGC」；开启相位谱后，SGC 依然完整保留、渐近成本依然便宜，但 CPU 墙钟变贵且 LM 质量净负**。这不是「全超 attention」，是成本严格支配 + 按内容取址严格超越 + LM 不劣化（仅在 off 档）。

**本轮的修法**：新增零初始化逐通道注入门 `sgc_phase_channel_gate`（每层 +D 参数）与 SGC 原生容量旋钮 `num_bases`。零门 + `base_scale_init=1.0` 时整层前向与纯 SGC **逐位相等**，但零点梯度非零、可被任务学开；M=64 带来 −0.0709 nats 的真实质量提升且 wall 不增。于是「LM 质量」与「相位谱能力」不再靠人工切 `off` 互斥，而是同一份主干上由任务决定门是否打开。仍需说清：相位谱本身在字符 LM 上**没有可学增益**，开启通路 CPU 墙钟仍约 3x（扫过 `phase_chunk` 16→128 未改善，开销来自算子本身 O(L·P·D)），「便宜」依旧是渐近/资源口径。

## 架构

```
ph_t = exp(i · α · ωᵀ h_t)                 (B,P) 复数内容相位，ω 主干权重
g_t  = σ(gain · (W_g h_t + b))             内容门控，决定谁写入
z_t  = ρ · z_{t−1} + g_t · ph_t ⊗ h_t     (B,P,D) 复数，O(1) 流式状态
o_t  = Re( Σ_p conj(ph_t)_p · z_t_p ) / P  (B,D) 固定维线性读出
```

三条原有 SGC 通路（FFT 长程 / 深度局部卷积 / 瞬时项）一行未动，新类 `PhaseBoundSGC` 只覆盖父类预留的三个钩子（`_content_branch` / `_content_chunk` / `_content_step`）。整段 chunk 扫描、分块 cumsum、流式单 token 递推三形式对偶（实测误差 ≤ 5.2e-06）。

无 Q/K/V、softmax 相似度矩阵、RoPE、位置表、KV 缓存、冷存、寻址器、索引维护、时间掩码。纯度由 `purity.py` 的配置 / 实例 / 源码三层守卫强制。

**两个旋钮**（小语料训练暴露的问题）：`sgc_phase_content_mode` = `off`（LM 推荐，逐位等价于纯 SGC）/ `out_proj` / `residual`；`sgc_phase_gate_init` 为可学注入门初值（默认 −4）。未训练的相位谱读出幅度是主干三路的 10 倍，直接注入会淹没它们，故默认给小门。

## 快速开始

```bash
python -m pip install -e .
python scripts/validate_imports.py                 # 8 项架构自检
pytest simplcore/core/tests/test_sgc_phase.py -q # 19 项守护测试
python scripts/verify_phase_runtime.py             # 真实主干运行时 + 便宜性，10 项
python scripts/verify_phase_landing.py            # 静态守卫，13 项

# 小语料配对训练（约 75 s，100 步三臂）
python scripts/train_small_corpus.py

# 手动训练（200 步 / 102400 tokens）
python scripts/pack_text_corpus.py --src corpus.txt --out data/processed/demo --seq-len 128
python -m simplcore.core.train --config configs/ci/tiny_phase.yaml \
  --data-dir data/processed/demo --seq-len 128 --max-steps 200 \
  --micro-batch 4 --override sgc_phase_content_mode=off --out-dir runs/demo
```

依赖：Python ≥3.10、torch ≥2.1、numpy ≥1.24、pytest、pyyaml。本仓库验证环境为 torch 2.2.2 / CPU fp32；torch 2.2.2 需配 `numpy<2`。

## 验证结果（全部在本仓库可复现）

| 入口 | 结果 |
|---|---|
| `validate_imports.py` | 8/8（含 5 步训练 loss 6.9779→3.9285） |
| `test_sgc_phase.py` | 19 passed |
| `verify_phase_runtime.py` | 10/10 |
| `verify_phase_landing.py` | 13/13 |
| `train_small_corpus.py` | 判定成功：零回归 Δval=+0.005、等预算 +3.3%、便宜判据为确定性成本口径（读低 ≥51x、FLOPs 低 ≥512x、状态与 L 无关） |

200 步配对（240 KB 字符莎士比亚，同 seed/lr/token 预算，CPU fp32）：

| 臂 | val_loss | wall_s |
|---|---|---|
| 纯 SGC | 2.6235 | 18.1 |
| phase/off | 2.6257 | 18.0 |
| phase/off + `--train-chunk 32` | 2.6255 | 38.1 |
| phase/out_proj | 2.7990 | 58.6 |
| phase/residual | 2.9986 | 60.0 |
| 修复前默认（内容通路全开） | 3.3978 | 57.0 |

`verify_phase_runtime.py` 的 R7 用真实 `PhaseSpectrumMemory` 算子、`chunk_forward` 流式累计、学出来的内容门控，在 P=2048 / n_near=1024 / L=8192 的近邻干扰协议下得到 0.938 vs dense 0.000。

## CI 配置（待启用）

`ci/verify.yml` 是写好的完整 workflow：push / PR / 手动触发时跑完整个验证链——CPU-only torch → 静态守卫 13/13 → 架构自检 8/8 → **console script 入口 20/20** → 守护测试 19 passed → 真实主干运行时 10/10 → 小语料配对训练（60 步三臂）。不需要 GPU、外部权重或数据集。

入口检查是本轮补的：`pyproject.toml` 里 `simplcore-corpus` 与 `simplcore-presets` 原先分别指向不存在的 `data:main` 与 `config:report_presets`，`pip install -e .` 能成功但一调用就崩。已改为 `data.cli:main` 与 `config:config_main`，20 个入口现全部可导入；同一修复已同步到上游 main（`d3886ea`，只改这 2 行）。

workflow 共 10 步，其中 **7 个执行步骤已在本地逐条跑通**（静态、架构、20 入口、守护测试、运行时、60 步配对训练、版本打印；含配对训练判定成功）；另 3 步是 checkout / setup-python / 安装，由本机已配好的等价环境覆盖，未单独模拟。

当前凭据的 `X-OAuth-Scopes` 只有 `repo`，**没有 `workflow`**，GitHub 拒绝以它创建 `.github/workflows/*.yml`（git push 被拒，contents API 同样 404）。所以文件放在 `ci/` 下、**尚未自动运行**。两种启用方式：

```bash
# A. 用带 workflow scope 的凭据
mkdir -p .github/workflows && cp ci/verify.yml .github/workflows/verify.yml
git add .github/workflows/verify.yml && git commit -m "ci: enable verify workflow" && git push

# B. 网页端（无需换 token）：Add file → Create new file
#    文件名 .github/workflows/verify.yml，内容粘贴 ci/verify.yml，直接 commit 到 main
```

本地命令行手动复验不受影响，下面四套入口都是可跑的。

## 可复现基线 tag

**`v0.1.0-phase`**（annotated tag，指向 `8ba06e4`）是首个可复现基线，tag message 里写明了该 commit 上的全部读数。想复现本 README 的数字，用 `git checkout v0.1.0-phase`，别用会因后续提交漂移的 `main`。

## 归档与上游仓库状态

| 位置 | 内容 |
|---|---|
| 本仓库 `main` | 相位谱主干的落地形态、四套验证、小语料训练报告 |
| 本仓库 `archive/bandwidth-index` | 上游 `exp/bandwidth-index`（`f58b680`）的 26 个实验文件 + `ARCHIVE.md`；归档分支，不参与主线验证 |
| 上游 `main`（`87e6b5a`） | 原仓库主线，本次清理**一个字节未改**；根目录资产由 `MANIFEST.json` / `atlas/RESTORE_HASH_COMPARE.tsv` 挂住，删任何一项都会破坏清单自洽 |
| 上游 4 个 `archive-20261215-*` tag | 旧分支 `a2-qwen3-06b`、`copilot/save-all-worktree-20261112`、`exp/sgc-purity-parity`、`merged-with-delta` 的轻量归档引用；它们各自承载 `.archive/`、atlas PDF 等 main 没有的历史资产 |

上游清理后为 **1 分支 + 4 tag**，0 PR / 0 issue / 0 release。旧分支内容零丢失，需要恢复分支时：`git push origin refs/tags/archive-20261215-<name>:refs/heads/<name>`。

上游 [`docs/REPO_STATUS_2026-12-15.md`](https://github.com/kino-koki/SimplCore/blob/main/docs/REPO_STATUS_2026-12-15.md) 记录了清理后的完整状态：`MANIFEST.json` 34 条清单的逐条 sha256 核验结果（17 一致 / 1 README 过期 / 3 条按 `Simpl-Cloud/` 归位 / 13 条已移出）、4 个 tag 的树规模、两处 console script 修复，以及本轮验证读数。该文档只新增、不改任何历史证据文件。

## 文档

- `docs/PHASE_SPECTRUM.md` — 主干落地设计、四套验证、P 设计空间与便宜性区间
- `docs/SMALL_CORPUS_TRAINING.md` — 小语料训练完整报告，**含负面结果与根因**
- `docs/LM_QUALITY_LEVER.md` — LM 质量杠杆八轮扫描、误归因修正、推荐档读数与边界
- `docs/CONSTANT_BUDGET.md` — 恒定预算内容寻址（CBCA）结构、13/13 严格证明与边界
- `docs/NO_TOKENIZE_AB.md` — 无 tokenize 真对比、多语言公平性、互补方向裁决与两处伪影
- `docs/SGC_CORE.md` — 原 SGC 公式与代码逐条对应
- `docs/RETRIEVAL_BOUND.md` — 固定状态检索 SNR 界
- `docs/MQAR_PROTOCOL.md` — 按内容取址协议与三条闸门

## 诚实边界

1. 只验证了机制正确性，**没有验证规模化的质量**；训练证据最大到 102400 tokens 的字符级 smoke。
2. 与 attention 的对照只在合成协议和这份小语料上跑过，**未过 `equal_budget` 的配对区间与吞吐闸门**，不能引用为质量结论。
3. 相位谱内容通路在字符 LM 上**净负**；其价值在按内容取址任务。这份仓库不把负面结果包装成「主干全面超越」。
4. `RETRIEVAL_BOUND` 未被推翻：有效状态维从 `O(d)` 扩到 `O(P·D)`，P 是主干超参；负载超 `O(P·D)` 仍饱和，扩大 P 只把饱和点推后，代价是常数级状态与计算。
5. 「通用模型能力超过 transformer 及其变体」不是可证明的命题，只靠预注册实验证伪/证实。
6. P 是容量旋钮：P≤1024 全程读低 >10x，P=2048 在 L=32k 只有 7.8x，P=4096 在 L=32k 只有 3.9x；状态始终与 L 无关，长 L 优势线性放大。

## 许可

Apache-2.0，见 LICENSE。源自 kino-koki/SimplCore（同许可，Copyright 2026 六安市青奈科技有限责任公司）。
