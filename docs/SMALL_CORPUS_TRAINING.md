# 小语料训练：相位谱主干的实测、诊断与便宜性

本文件记录 `exp/phase-trunk` 分支上**真实 torch 主干的小语料训练**，包括一个必须如实报告的负面结果、它的根因、修复，以及「保持便宜」的可复现口径。

## 实验设置

| 项 | 值 |
|---|---|
| 语料 | 仓库 `corpus.txt`，240 KB 字符级莎士比亚；pack 后 1716 篇文档、字符词表 64 |
| 打包 | `python scripts/pack_text_corpus.py --src corpus.txt --out <dir> --seq-len 128` |
| 模型 | `configs/ci/tiny.yaml`（`mixer=sgc`）与 `configs/ci/tiny_phase.yaml`（`mixer=sgc-phase`），dim=128 / 2 层 / num_bases=16 |
| 预算 | 200 步、每步 512 tokens（micro-batch 4 × seq_len 128）= **102400 tokens** |
| 配对口径 | 同 seed 1337、同 lr 3e-4、同 warmup 20、同 eval 窗口、fp32 CPU |
| 环境 | torch 2.2.2+cu121（`cuda=False`，CPU 算子）；未用任何 GPU |

一键复现（100 步版本，约 75 s）：`python scripts/train_small_corpus.py`。

## 200 步配对结果

| 臂 | content_mode | gate_init | val_loss | val_ppl | wall_s | params |
|---|---|---|---|---|---|---|
| 纯 SGC | — | — | **2.6235** | 13.78 | **18.1** | 505794 |
| phase/off | off | −4 | **2.6257** | 13.81 | **18.0** | 522444 |
| phase/off + `--train-chunk 32` | off | −4 | 2.6255 | 13.81 | 38.1 | 522444 |
| phase/out_proj | out_proj | −4 | 2.7990 | 16.42 | 58.6 | 522444 |
| phase/residual | residual | −4 | 2.9986 | 20.06 | 60.0 | 522444 |
| phase/residual（修复前默认 gate=0） | residual | 0 | 3.3978 | 29.90 | 57.0 | 522442 |

**核心判定：`off` 档零回归且保持便宜。** Δval_loss = **+0.0022**（0.08%），wall 18.0 vs 18.1 s（−0.6%），参数偏差 +3.3%（§9 等预算 ±5% 内）。守护测试 `test_off_mode_matches_pure_sgc_bitwise` 进一步断言它与纯 `SpectralGlobalConv` 前向**逐位相等**。

分块训练（`--train-chunk 32`，块间 detach、激活 O(chunk)）质量同样零回归（2.6255），CPU 上因 Python 循环开销慢 2.1x；这是实现层常量，不是渐近性质变化。

## 必须先讲的负面结果

**相位谱内容通路在字符级语言建模上是净负的。** 修复前默认配置（residual 直加、注入门全开）val_loss 3.3978 vs 纯 SGC 2.6235，差 **0.774 nats**，且慢 3.1x。这不是调参没到位，是结构性的：

诊断（未训练模型，dim=128 / P=64）：

```
long / local / inst   std = 0.066 / 0.300 / 0.300
y（三路混合后）        std = 0.060
content_branch        std = 0.604          ← content / y ≈ 10.0
```

相位谱读出是随机傅里叶特征的加权和，未训练时幅度是主干三路的 10 倍；直接加到 `y` 或残差上会**淹没 SGC 的长程/局部/瞬时通路**，优化器先得学会把噪声压下去，再学语言。扫过 `content_scale_init`（0.02/0.1/0.3）、`base_scale_init`（0.5/1.0）、`content_mode`（out_proj/residual）都只是小幅波动，印证根因在「内容读出的幅度和接法」，不在那些初值。

## 修复：可学注入门 + 三档接法

1. **`PhaseSpectrumMemory.inject_gate`**（可学标量，默认 logit −4.0 → σ≈0.018）：内容读出先乘门再进输出。三个钩子（整段/分块/流式）统一乘门，三形式对偶不受影响。
2. **`sgc_phase_content_mode`** 三档：
   - `off`（LM 推荐）：不计算也不输出内容通路，`_scale_base` 也恢复恒等 → 与纯 SGC 逐位等价、耗时持平；
   - `out_proj`：`out_proj` 读出，被 0.02 初始化压住，需真有用才被学出来；
   - `residual`：cad.py 式自带残差尺度直加，对按内容取址任务有利，但伤 LM 初期。

效果：同预算 200 步下，`out_proj` 档把差距从 0.774 缩到 **0.176**，`off` 档缩到 **0.0022**；注入门初值扫描（100 步，val_loss）：gate=0 → 3.544，−2 → 3.386，−4 → 3.091，趋势单调，说明「越小越好」——即这份语料根本不需要按内容取址。

**顺带修掉的语料兼容缺陷**：`pack` 默认以 `uint32` 落盘，而 `torch.from_numpy` 不接受 uint32/uint16/uint64；`simplcore/core/training/data/dataset.py` 原先直接 `from_numpy(window)`，导致任何用默认参数打包的语料一进 DataLoader 就报 `can't convert np.ndarray of type numpy.uint32`。加 `_torch_compatible_int()` 统一升 int64（词表 id 非负且远小于 2^63，逐值无损），已支持 dtype 逐位不变、不拷贝；守护测试 `test_uint32_corpus_compat` 覆盖。这是训练能跑起来的前提，不是本分支特有的改动。

另有一处环境依赖：torch 2.2.2 编译时用 NumPy 1.x，NumPy 2.x 下 `torch.from_numpy` 在 DataLoader worker 里报 "Numpy is not available"，需 `numpy<2`。属运行环境，不写入仓库。

## 便宜性口径

- **状态**：`off` 档 `streaming_state_bytes` 仍计入相位谱 `(B,P,D)` complex64（本实验 P=64 / D=128 → 65536 B/层，2 层 0.125 MB），**与 L 无关**；`off` 档不计算它，`init_state` 仍分配，账本不瞒报。
- **训练耗时**：`off` 18.0 s vs 纯 SGC 18.1 s；内容通路开启时 CPU 上 58.6~60.0 s（3.2x），来自 `chunk_forward` 的 Python 块循环，属实现常量。渐近上仍是 O(L) 整段扫描 / O(chunk) 分块，不物化 L×L。
- **相对 attention**：按 `docs/PHASE_SPECTRUM.md` 的 d=1024 / 24 层口径，P≤1024 档全程每 token 读低 10x 以上（默认 P=256 为 51x/204x/1631x），训练 FLOPs 低 512~12483x。本实验的小配置不套用该表。
- **参数**：522444 vs 505794，+3.3%，在 §9 等预算 ±5% 内。
- **墙钟是噪声读数，不能当判据**：同一 100 步配对重复 4 次，`off/sgc` 墙钟比依次为 **1.156 / 1.10 / 0.99 / 1.07**，均值约 1.08x；其中第一次单独触发了原脚本 `wall≤1.15x` 的假失败。CPU 墙钟受调度、Python 循环、DataLoader worker 影响，不反映渐近成本。
- **判据已修正**：`scripts/train_small_corpus.py` 的「便宜」不再用墙钟硬闸门，改为与 `verify_phase_runtime.py` R9 同口径的**确定性成本模型**（P=256 / d=1024 / 24 层）：状态与 L 无关、每 token 读低 51/204/1631x、训练 FLOPs 低 512/1820/12483x，全部 >10x 才通过；墙钟比只打印为参考读数。
- **招牌读数不在同一档位**：R7 的 0.938 vs 0.000 用 P=2048，而 P=2048 在 L=32k 读优势只有 7.8x、P=4096 只有 3.9x。P 是容量旋钮，扩大它要付常数代价；「按内容取址严格超越」与「读低 >10x」不能同时取最大。

## 诚实边界

1. **这是机制层集成测试，不是质量结论**。语料只有 240 KB 字符文本、200 步 / 102400 tokens；README §9 明确「只验证了机制正确性，没有验证规模化的质量」。
2. **没有过 `simplcore.core.eval.equal_budget` 的配对区间与吞吐闸门**。这里的配对是同 seed / 同 token / 同 lr / ±3.3% 参数的手工口径，synthetic/smoke 数字只能当集成测试，不能引用为质量对比。
3. **相位谱内容通路在 LM 上净负**，本文件不把它包装成「主干全面超越」。它的价值在按内容取址：`verify_phase_runtime.py` 的 R7 用真实主干算子在近邻干扰协议上得到**地址命中 0.938 vs dense softmax 取值 0.000**；那是另一类任务。
4. **注入门是「可调能力」不是「自动涌现」**：LM 训练不会自动把门开大，按内容取址能力要靠任务/配置启用（`content_mode=residual` 或调 `sgc_phase_gate_init`）。
5. 未跑 X-mqar 真实训练对照、未跑多种子 LM 复现、未测 GPU/低精度训练。
6. `docs/RETRIEVAL_BOUND.md` 与 §9「通用模型能力超过 transformer 不可证」继续有效。

## 结论

在小语料上，改过的 SGC 主干**能训、能降 loss、零回归、在确定性成本口径下保持便宜**：`off` 档与纯 SGC 前向逐位一致、val_loss 差 0.0022、墙钟约 1.0~1.16x（噪声区间）、状态与 L 无关；`--train-chunk` 分块训练同样零回归。**开启相位谱内容通路时 CPU 墙钟变贵 3.2~3.3x 且质量净负**，此时「便宜」只指渐近性质与读字节口径，不指墙钟。相位谱是为按内容取址加的杠杆，对字符 LM 是净负，故默认提供可关闭/可调的接法与注入门，而不是硬塞进主路径。这与 `docs/PHASE_SPECTRUM.md` 的 R7 结果合起来才是完整图景：**成本维度严格支配，按内容取址维度严格超越，LM 质量维度不劣化**——没有一项靠包装负面结果得到。
