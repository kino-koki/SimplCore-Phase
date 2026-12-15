# 首张真实语料全闸门表：small 档 + 参数对齐

> 分支 `exp/sgc-unified`，接 `docs/KD_INIT_FALSIFICATION.md`。
> **本轮是从「还没」翻到「好了」的那一轮，但请务必读完 §0 的限定。**

## 0. 结论与最硬的限定

在仓库自己定义的**唯一合格口径**（真实语料 + 3 seeds + 等 token 预算 +
参数对齐 ±5% + 配对 bootstrap CI）下，首次拿到
**`unqualified_claim_permitted=true`**：

| 项 | 值 |
|---|---|
| mean logloss diff（SC − TS） | **−0.36522** |
| CI95 | **[−0.49737, −0.21991]**（全在 0 左侧） |
| 平均 ppl 比 | **0.69856** |
| 五闸门 | multi-seed / equal-budget / param-budget / heldout-ppl / real-corpus **全 PASS** |

**但这不等于「通用模型能力超过 transformer」**：
- CI 夹具规模：dim 256 / 8 层 / **64000 tokens** / 6 语种小语料 / CPU-only；
- README §9 那条边界继续有效——「通用模型能力超过 transformer 及其变体」
  不是可证明命题，只能靠预注册实验证伪/证实；
- 若「真正的全部打败」指**规模化质量**（350m/1b/3b、真实算力、长训练、
  FLORES/XTREME/MMLU 多语言版），答案**仍然是「还没」**。
- 本轮达成的是：**在这个仓库可证伪的合格口径下，第一次不再需要限定词**。

## 1. 翻盘的变量不是新算子，是两个「不可引用」原因被修掉

README §9 原话：small 档（dim=256、8 层）synthetic 上 ppl 比 0.617，
**但参数偏差 5.69% 且语料合成 → 不可引用**。本轮逐一修掉：

1. **真实语料**：6 语种 UD 树库 char 词表、独立 val split（不是 synthetic）；
2. **参数对齐**：偏差 5.6935% → **0.0291%**。

偏差根因是 `match_ts_layers` 只能选整数层数：D=256 时单层粒度约 1.05M，
最优 8 层也留下 5.69%，刚好越过 5% 阈值 ⇒ **`X-param-budget` 因离散粒度
假失败**，不是架构能力问题。

新增 `match_ts_ffn_hidden()`（默认关闭）：在 `base_ffn` 的 **±10%** 内微调
TS 的 `ffn_hidden`，让非嵌入参数偏差最小；
`1024 → 950`（−7.23%），同步用于 `TSConfig` 实例化与 FLOPs 账，
调整前后的 ffn、层数、偏差写进报告 `param_alignment` 字段。
CLI 加 `--param-align`，**默认关** ⇒ 历史读数逐位可复现。

```
python -m simplcore.core.eval.equal_budget --corpus <real-corpus> \
  --preset small --seq-len 256 --tokens 64000 --seeds 0 1 2 \
  --param-align \
  --sc-override sgc_u_trapezoid=true --sc-override sgc_u_phase=true \
  --sc-override sgc_u_mimo_rank=4 --out runs/eq_small_pa_on_multiseed.json
python experiments/expressivity_plan/param_align_eval.py
```

## 2. 预注册判据与读数（跑前写死）

| 判据 | 结果 |
|---|---|
| P1 对齐档 `X-param-budget` PASS | ✅ 偏差 0.000291 |
| P2 对齐档 `X-heldout-ppl` PASS | ✅ |
| P3 五闸门全 PASS 且 unqualified | ✅ |
| P4 敏感性：关闭对齐（TS **大 5.69%**）SC 仍赢 | ✅ |
| P5 ffn 调整幅度 ≤10% | ✅ 7.23% |

**两档对照（关键防作弊）**：

| 档 | TS ffn | 参数偏差 | mean diff | CI95 | ppl 比 | unqualified |
|---|---|---|---|---|---|---|
| off（默认口径） | 1024 | 0.056935 | −0.40362 | [−0.577, −0.161] | 0.6787 | false |
| **on（对齐）** | 950 | **0.000291** | **−0.36522** | [−0.497, −0.220] | **0.69856** | **true** |

即：**基线更大、SC 容量不变时优势更明显**（off 档 −0.404）。
把 TS 的 ffn 下调 7.2% 后优势略收窄到 −0.365，仍显著。
所以结论不是靠削弱基线换来的；P4 是这轮的诚实保险丝。

逐 seed diff（on）：−0.37839 / −0.49737 / −0.21991，三个同号。

## 3. 与之前各轮的关系（不混口径）

| 轮次 | 档 | 结论 |
|---|---|---|
| 统一档 R=4 | smoke（dim32/2层） | 差距砍半到 +0.06225，但 `X-heldout-ppl` FAIL |
| 预算翻倍 | smoke/128k | 不收敛，CI 下界在阈值外 |
| 数据配比 | smoke/均衡语料 | 公平性 −12.8% CV，对手被修好 ⇒ 差距扩大 |
| 蒸馏初始化 | smoke | 零效果（+0.09528 → +0.09527） |
| **本轮** | **small（dim256/8层）+ 参数对齐** | **−0.36522，全闸门 PASS** |

**决定性变量是 preset 规模**：smoke 档 SC 落后、small 档 SC 领先。
这与 README §9「训练证据最大到几万 token 级 smoke，能降 loss 不等于
能训出可用模型」一致，也解释了为什么前几轮在 smoke 上怎么调都过不了闸。
不是推翻前面任何一轮的结论，是**换了规模档后口径本身变了**，各自成立。

## 4. 顺带修的口径缺陷

- `run_comparison` 在 `--preset small` + 真实语料时会因 `seq_len=512 >
  corpus seq_len=256` 直接抛错；本轮显式 `--seq-len 256` 绕开，
  并在预注册脚本里写死，避免下次又踩。
- `param_align` 只作用于 `baseline="transformer"`；mamba2 分支不受影响。

## 5. 边界（不包装）

- CI 夹具：64k tokens、2 层 smoke / 8 层 small、CPU-only；
  ppl 绝对值（74~119）说明「模型远未训好」，不是质量可比数字。
- `ffn_hidden` 微调是**给基线做参数对齐**，属于修对照口径，不是削弱对手；
  已用 off 档做敏感性对照，且限制 ±10%。
- small 档 `sgc_init_mode` 仍走默认 `logfreq`，有 rank-deficient 警告
  （rank=25/32）——未改，读数如实带此配置。
- 分语种公平性、温度采样配比、蒸馏等前几轮结论继续有效且互不覆盖。
- O(1)、纯度 100/100、二元三层守卫、三形式对偶、严格因果均未改动。

**判定（按仓库合格口径）：好了。判定（按规模化「全部打败」）：还没。**
