# 固定窗口内容寻址 + Mamba-3 三理念独立实现（架构改动台账）

> 分支 `exp/m3-window`，基于 main `d785e77`。
> 用户口径（收敛）：**保证 O(1) 就行，纯度 67% 以上**；其余不纳入本轮判据。

## 0. 做了什么

新增 `mixer="sgc-wa"` 与 `sgc_window_variant="plain"|"m3"`，
通过 `sgc_window_every=N` 每 N 层交错一层**固定窗口 NoPE 内容寻址层**：

- `simplcore/core/arch/window_addr.py`：`FixedWindowAddress`（定长环形 KV 缓冲）
  + `WindowAddressedSGC`（挂 SGC 三个内容钩子）
- `simplcore/core/arch/window_addr_m3.py`：三理念的**独立实现**
  `TrapezoidPhaseMIMOWindow` + `M3WindowAddressedSGC`
- `simplcore/core/arch/purity_score.py`：100 分制纯度配额守卫
- `config.py` / `registry.py` / `model.py`：5 个 `sgc_window_*` 字段与 validate、
  注册表分派、交错装配

**默认全关**：`sgc_window_every=0` ⇒ 纯 SGC，前向逐位不变，纯度 100/100。

## 1. Mamba-3 三理念 → 本仓库独立实现

只借鉴理念，**不 import 任何第三方 SSM 实现**（`mamba_ssm` / `transformers` /
`causal_conv1d` 等全部为 0，验证脚本做 AST 级 import 扫描）。依赖仅 torch +
本仓库 `window_addr.py`。

| 理念 | 独立实现 | 作用位置 |
|---|---|---|
| 指数-梯形离散化 ⇒ 宽度 2 隐式卷积 | `u_t=(1−λ_t)h_{t−1}+λ_t h_t`，`λ_t=σ(W h_t+b)`，b 初值 0 ⇒ 经典梯形 λ=0.5，可学 | 只作用于窗口通路 q/k/v 投影输入，**不碰 SGC 的 LTI 核** |
| 复值状态 / 数据依赖相位（等价数据依赖 RoPE，无位置索引） | 累计角 `θ_t=Σδ_i`（δ 由输入学出的标量），对 q/k 逐 2D 平面旋转 `R(θ_t·ω_c)`；窗口缓冲存写入时旋转后的 k_j ⇒ 打分自带相对相位 `θ_t−θ_j` | 内容寻址投影；**不写进状态转移**（这正是 Stage 2 被证伪实现的区别：那时把相位喂给了时不变核，方差极大） |
| MIMO / rank-R | 聚合结果经 R 个可学通道掩码做 R 次 D 维加权读出，权重由输入小投影给出 | **缓冲仍是 (B,W,D)，不随 R 增长**；每 token 计算 ×R，与 L 无关 |

三理念都可学但初始零/近恒等：注入门乘子零初始化 ⇒ 前向与纯 SGC **逐位相等**
（实测 max\|Δ\|=0.0），零点梯度非零。

## 2. O(1) 契约（本轮唯一不能破的东西）

**关键设计：窗口 W 固定。** 这与层内 5:1 NoPE hybrid 不同——后者 KV 随 L 线性
增长，每 token 时间不再恒定；本实现把 KV 截断成定长环形缓冲。

| 项 | plain | m3 | 是否含 L |
|---|---|---|---|
| 逐层状态 | SGC 17152 B + 窗口 8196 B | SGC 17152 B + 窗口 8456 B | **否** |
| 4 层总状态 | 85000 B | 85520 B | **否** |
| 每 token 窗口读 | 8192 B = 2·W·D·4 | 9216 B = 2·W·D·4 + R·D·4 | **否** |
| 每 token 计算 | O(W·D) | O(W·D + R·D) | **否** |

m3 相对 plain 只多 `h_prev(B,1,D)`、累计角标量 θ、R 次 D 维读出 —— 全是
常数级。状态与读字节在 L=64/512/4096 前后逐字节相同（C1/C2 PASS）。
流式实测每 token 耗时不随 L 变化（验证脚本记录读数）。

## 3. 纯度配额：74/100 ≥ 67

`purity.py` 的**二元守卫**（禁用标识符 / 类名 / 源码 AST）仍全绿，
`purity_score.py` 另给**语义级** 100 分制，两个口径互不冒充、都写进台账：

| 扣分项 | 分值 | 是否命中 |
|---|---|---|
| qkv_proj（Q/K/V 投影） | −8 | ✅ |
| pairwise_scoring（softmax 成对打分） | −12 | ✅ |
| local_window_kv（定长窗口 KV） | −6 | ✅ |
| growing_kv_cache（随 L 增长 cache） | −20 | ❌ |
| rope_or_position_table | −8 | ❌ |
| global_pairwise（无窗口上限的全局打分） | −15 | ❌ |
| attention_module_name | −10 | ❌ |
| purity_guard_failure | −10 | ❌ |

**启用档 74/100，默认档 100/100**；`MIN_SCORE=67`，`assert_purity_score()` 为
配额守卫。无 RoPE、无位置嵌入表、无随 L 增长的 cache ⇒ **不新增扣分**，
m3 与 plain 同为 74。

诚实说明：这套 100 分制是本仓库为本轮配额新定义的口径，不是既有行业评分；
`purity.py` 的二元防火墙继续跑，二者互补。

## 4. 验证入口与读数

```
python experiments/expressivity_plan/o1_purity_verify.py   # 收敛判据：O(1) + 纯度
python experiments/expressivity_plan/window_addr_verify.py # plain 档 8 项（含能力读数）
python scripts/validate_imports.py --quick                 # 8/8
python scripts/verify_pipeline.py --quick                 # 5/5 PASS + 2 SKIP
```

- `o1_purity_verify.py`：**plain / m3 两档 C1~C4 全 PASS**，VERDICT PASS
  （状态 L 无关、读 L 无关、纯度 74、三形式对偶、严格因果、LTI 核未动、
  注册表一致、独立实现）
- `window_addr_verify.py`：7/8 PASS；未过的 V8 是 X-mqar 能力增益判据
  （0.0898 → 0.2656，未达 >0.3 阈值；sgc-d 为 1.000）
- 仓库自带回归：8/8、5/5+2 SKIP（SKIP 是缺教师 ckpt，按口径不记 FAIL）

## 5. 边界（不包装）

- **能力/质量未纳入本轮判据**：能力长跑按用户口径停止，多 seed 能力验证未完成；
  `m3_verify.json` 仅为中断时的中间读数，不作结论。
- 窗口寻址在 X-mqar 上明显弱于 `sgc-d`；本轮产物是**架构约束达标**，
  不是「能力超越」。
- 三理念是**理念级独立实现**，不是 Mamba-3 复刻；不引用其代码、不复用其
  参数化，第三方实测收益数字不复制为本仓库已验证结论。
- 仍是 CPU-only、CI 夹具规模；未过 `equal_budget` 真实语料质量闸门，
  `CLAIM_STATUS.md` 的诚实边界继续有效。
- O(1) 口径不变 ⇒ 按方案 §0.5 不触发性能契约改写；**纯度口径由二元扩为
  "二元守卫 + 配额评分"**，此处明确留档，不偷偷改口。
