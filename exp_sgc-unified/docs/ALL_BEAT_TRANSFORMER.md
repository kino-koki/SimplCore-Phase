# 「全部打败 Transformer」：定量差距与硬条件台账

> 分支 `exp/sgc-unified`，基于 main `d785e77`；接 `docs/SGC_FAMILY.md`。
> 本轮不新增能力宣称，只把「还没」从定性改成**可复现的定量**。

## 0. 结论先行

**仍然没做到，但现在知道差多少了。**

在唯一合格的口径（真实语料 + 3 seeds + 等预算配对 + 配对 bootstrap CI）下，
统一档相对参数对齐的 Transformer 基线：

| 臂 | mean logloss diff | CI95 | ppl 比 | X-heldout-ppl |
|---|---|---|---|---|
| 纯 SGC（上一轮） | +0.1242 | [0.0674, 0.1905] | 1.1338 | FAIL |
| **统一档 R=4（本轮最优）** | **+0.06225** | **[0.0148, 0.0998]** | **1.0649** | **FAIL** |
| 统一档 + 预算翻倍 128k | +0.0606 | [0.0529, 0.0737] | 1.0625 | FAIL |
| 闸门阈值 | ≤ log(1.05) = **0.04879** | 上界 ≤ 0.04879 | ≤ 1.05 | PASS |

- 三理念原生实现把差距**缩小了一半**（0.1242 → 0.06225）；
- 但均值仍差 **0.01346 nats**（约 1.4% ppl），CI 上界还差 **0.0510**；
- **预算翻倍不收敛**：0.0622 → 0.0606，CI 收窄却没往 0 走，128k 档 CI 下界
  0.0529 已经 > 0.04879 ⇒ 在 1.05 容差下**统计显著地劣于** transformer。
  所以这不是「算力/预算不够」，是这套夹具上的稳定差距。

`unqualified_claim_permitted: False` 三档全部如此。

## 1. 本轮做了什么（可复现入口）

1. 修真实缺陷：`dataset.py` 的 `uint32` 窗口 → `torch.from_numpy` 抛错，
   升 `int64` 逐值无损（真实语料 manifest 就是 uint32，之前任何 mixer 一进
   DataLoader 都炸）。
2. `equal_budget` CLI 加 `--sc-override K=V`（可重复），把统一旋钮接进
   **官方等预算 harness**，而不是自写对照。
3. 预注册旋钮扫描 `u_knob_scan.py`：5 档 × 3 seeds，档位/seed/预算/判据
   跑前写死，val split 对照口径。
4. O(1) 实测扫描 `o1_timing_scan.json`。

```
python -m simplcore.core.eval.equal_budget --corpus /data/workspace/runs/real_multilang \
  --preset smoke --tokens 64000 --seeds 0 1 2 \
  --sc-override sgc_u_trapezoid=true --sc-override sgc_u_phase=true \
  --sc-override sgc_u_mimo_rank=4 --out runs/eq_u_multiseed.json
python experiments/expressivity_plan/u_knob_scan.py
```

语料：6 语种 UD 树库（en/fr/hi/zh/ar/ja）抽句 → char 词表 3793、
seq_len 256、独立 val split 451 窗；`claim_eligible_real_corpus=true`。

## 2. 旋钮扫描：真正起作用的杠杆只有一根

| 档 | 旋钮 | diff | CI | ppl 比 |
|---|---|---|---|---|
| A_full_r4 | 梯形+相位+R=4 | **+0.06225** | [0.0148, 0.0998] | **1.0649** |
| B_trap_phase | 梯形+相位，R=1 | +0.08747 | [0.0416, 0.1443] | 1.0924 |
| C_trap_r4 | 梯形+R=4 | **+0.06225** | [0.0148, 0.0998] | **1.0649** |
| D_phase_r4 | 相位+R=4 | **+0.06225** | [0.0148, 0.0998] | **1.0649** |
| E_full_r8 | 梯形+相位+R=8 | +0.11364 | [0.0796, 0.1412] | 1.1207 |

**A/C/D 逐位几乎相同**（CI 也几乎相同）⇒ 梯形与相位旋钮在这个真实语料
char LM 上**没有可测增益**，只有 `sgc_u_mimo_rank` 起作用；且 R=4 优于 R=8
（R=8 明显变差）。这与前几轮的「路由塌缩」「自由度不被使用」是同一类现象：
三理念里有两根给的是**可表示但在此任务上不可学/不被需要**的表达力。

预注册判据 `any_gate_passed = False`，`best_arm = A_full_r4`，
`gap_to_threshold = 0.01346`，`ci_upper_gap = 0.05097`。
按纪律，没有任何档位需要动用独立 test split 复核（因为没有过闸门档）。

## 3. O(1) 契约在统一档上仍成立

| L | 每 token 流式耗时 | 状态字节 |
|---|---|---|
| 256 | 999.0 µs | 17412 |
| 1024 | 1194.7 µs | 17412 |
| 4096 | 1279.8 µs | 17412 |

16× 的 L 只带来 1.28× 耗时波动（CPU 缓存/噪声），状态逐字节恒定；
每 token 读 `R·D·4` = 1024 B，与 L 无关。
**这是唯一站得住的相对优势**：长上下文解码，不是短序列训练，更不是质量。

## 4. 「全部打败」到底需要什么（硬条件，不打折）

按 README §9 与方案 §0.3，架构改动给不了上限 C。缺口有三层：

1. **质量轴**：要让 `X-heldout-ppl` PASS，需把 0.06225 压到 ≤0.04879
   **且** CI 上界 ≤0.04879。目前连 CI 下界都在阈值外（128k 档）。
   旋钮扫描显示调旋钮做不到；预算翻倍也做不到 ⇒ 只能靠
   **真训 / 数据配方（温度采样、语言交错）/ 蒸馏初始化**，以及更大模型与
   更长的训练，不是新的 mixer 旋钮。
2. **能力轴**：`X-mqar` 已有 `sgc-d` 达 1.000，但那是联想召回，不是质量；
   parity 类状态追踪仍是身份后果（时不变核把 A 关在门外），
   前几轮四根不变量内轴已全部证伪。
3. **可证性**：「通用模型能力超过 transformer 及其变体」不是可证明命题，
   只能靠预注册实验证伪/证实。所以「全部打败」在工程上等价于
   **攒出一张过全部闸门的真实语料等预算对照表**，不是一次架构提交。

已过的闸门（三档一致）：`X-multi-seed` / `X-equal-budget` / `X-param-budget` /
`X-real-corpus` 全 PASS；**唯一挡住的还是 `X-heldout-ppl`**。

## 5. 边界（不包装）

- CI 夹具规模：`preset=smoke` = dim 32 / 2 层 / 64k~128k tokens，
  6 语种小语料、char 词表、CPU-only。差距数值**只在这个夹具上有意义**，
  不能外推到 350m / 1b / 3b 配方。
- 6 语种语料未做温度采样配比、未分语种报 ppl/召回 ⇒ 多语言公平性空白仍在。
- 旋钮扫描在 val split 上做对照口径；过闸门档才需要 test split 复核。
- 100 分制纯度是本仓库自定语义口径；`purity.py` 二元防火墙继续跑。
- `equal_budget` 的 flops 账显示 `baseline/sc = 0.3691`（即该夹具下
  transformer 训练 FLOPs 反而更低）——短序列训练本来就是让出的那一侧，
  与 README §9 一致，不拿来当优势。

**判定：还没。但「还差多少」现在是一个可复现的数字。**
