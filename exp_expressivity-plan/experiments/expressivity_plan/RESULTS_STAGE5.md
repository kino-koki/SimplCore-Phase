# Stage 5（MesaNet 二阶在线学习器）预注册实验：读数与裁决

**入口**：`python experiments/expressivity_plan/stage5.py --steps 200 --seed 0`
**读数**：`stage5_results.json`（含 `verdict` 与 `seed_replication`）
**所属上限**：**B**（联想召回 / 低秩聚合）；不得据此宣称 A 或 C。

**一句话**：方案实施以来**第一个换种子稳定的正结果**，但**幅度未达预注册判据**——
二阶闭式读出相对产品树一步 delta 在低预算大负载下稳定 +0.065，代价是
1.94× 状态与 2.8× 壁钟；`mesa_oneshot_hypothesis_supported = False`。

## 1. 落地内容

- **delta 臂用产品树真实类** `simplcore.core.arch.delta.DeltaMemory`（一步 delta，
  `shift=1` 好配方），不是自写代理。
- **mesa 臂**为实验目录内提案实现 `MesaMemory`：`G_t=γG+βv kᵀ`、
  `H_t=γH+βk kᵀ`，读出解 `(H+ΛI)X=q` 后 `o=GX`（读在写前、严格因果）。
  `torch.linalg.solve` 而非显式逆。产品树**零改动**。
- 数据用仓库 X-mqar（`eval/mqar.make_mqar_batch`），独立新数据流 512 样本。
- **等预算**：按条件解 FFN，非嵌入参数最大偏差 **0.161%**（严于 ±5% 闸门）。

## 2. 主表（seed=0，chance=0.0625）

| 条件 | sgc | delta | mesa | attn |
|---|---|---|---|---|
| small_load (G=4, filler=0, 200 步) | 0.1484 | **1.0000** | **1.0000** | 0.2754 |
| big_load (G=8, filler=16, 200 步) | 0.0762 | **0.9590** | 0.9531 | 0.1270 |
| big_load_lowbudget (同负载, 66 步) | 0.0625 | 0.8379 | **0.9062** | 0.0742 |

- `delta_beats_sgc_on_recall = True` 三档全成立，复现方案 A4 / 本仓库
  X-mqar 协议「delta 矩阵状态结构上优于时不变卷积」的定理级结论。
- **小负载两臂都满分**，无区分度（与方案里「benchmark 已无区分度」的提醒一致）。
- 大负载满预算两臂持平（−0.0059）。

## 3. 换种子复核（决定性读数）

低预算大负载档 `mesa − delta`：

| seed | 0 | 1 | 2 |
|---|---|---|---|
| 增益 | +0.0683 | +0.0664 | +0.0644 |

- `gain_direction_positive = True`，数值极稳（0.064~0.068），**不是幸运种子**。
- `gain_stable_ge_0.10 = False`：预注册阈值 +0.10 未达 ⇒
  **「二阶能 one-shot 写入、delta 需反复呈现」这个声称在本骨架上未获支持**。
- 代价：`cost_state_ratio = 1.94`（mesa 16896 B vs delta 8704 B，两层），
  `cost_wall_ratio_big_load = 2.8`（67.4s vs 24.1s）。两者状态都与 L 无关，
  但 mesa 的 `solve` 每 token 每头一次，属于**常数级**开销放大，不是渐近变化。

**裁决**：一个稳定但小幅、且要付约 2~3× 常数代价的增益。够写进
「学习器阶数这根轴的实测账」，不够支撑方案 A4 引用的第三方
「one-shot 写入」强度，也不够改推荐路径。

## 4. 代价账与不变量

| 项 | 结果 |
|---|---|
| 产品树改动 | **零**（只新增 `experiments/expressivity_plan/`） |
| LTI 核 / FFT-IIR 对偶 / 纯度三层 / 16-op / configs 唯一真源 | 未动 |
| 流式状态 | delta 8704 B、mesa 16896 B，**均与 L 无关**；sgc 34304 B |
| O(1) 口径 | 不变 ⇒ 不触发 `CHANGELOG.md` / `CLAIM_STATUS.md` 改写义务 |
| 等预算参数闸 | PASS（最大 0.161%） |
| 因果硬判定 | 12 组全 PASS（阈值 1e-4，FFT 全域舍入口径，与 `verify_pipeline` 一致） |
| 仓库回归 | `validate_imports.py --quick` 全 PASS；`verify_pipeline.py --quick` 5/5 PASS + 2 SKIP（缺前置） |

## 5. 对实施路径的影响

- Stage 5 是方案里**第一个给出稳定正读数**的不变量内改动，但按预注册判据
  不算「杠杆成立」。它的正确定位是：给「学习器阶数」这根轴标了价格——
  **+0.065 召回 / 1.94× 状态 / 2.8× 壁钟**。
- 结合 Stage 1/2/3/4 的负结果：方案六轴里**不破不变量的五根已全部测完**，
  四根无效、一根小幅且贵。要再往上走，只剩 Stage 6（Fenwick 桶，
  **O(1)→O(log L)**、须同步改写口径）、Stage 7（NoPE 5:1 hybrid，
  **纯度越界**、须另立分支重定义身份）、Stage 8（训练配方 / 蒸馏，属上限 C）。
  这三步的方案 §0.4/§0.5 前置义务都还没触发，也未执行。
- Stage 6/7/8 都**不是**「继续微调不变量内轴」能替代的；下一轮若继续，
  应先明确选哪一条并接受相应的口径变更代价。

## 6. 边界

CI 夹具规模（约 0.08M 非嵌入参数、2 层、dim=64、≤200 步）、合成 X-mqar 协议、
单 seed 主表 + 2 个复核 seed（仅低预算档）。
上限 B 的读数**不得**写成上限 A（状态追踪 / 形式语言）或 C（通用 LM 质量）结论；
不宣称「超过 attention」「精确召回收敛上限被突破」「规模化质量」；
方案 §1 第三方收益数字未复核原始出处，不复制为本仓库已验证结论。
