# SGC 家族命名统一台账

> 分支 `exp/sgc-unified`，基于 main `d785e77`。
> 起因：`sgc` 旗下散着 `sgc-d` / `sgc-bind` / `sgc-r` / `sgc-nogate` /
> `sgc-nolocal` / `snn-sgc` / `srf` 等名字，每加一条机制就多一个 mixer 名，
> 旋钮与名字混在一起，配置面越来越难读。

## 1. 三条统一规则

1. **`mixer` 名只表示「序列混合机制族」**，不再为可学习增强新增名字。
2. **可学习增强一律走 `sgc_u_*` 正交旋钮**，统一挂在 `mixer="sgc"` 主名下。
   `sgc_u_trapezoid` / `sgc_u_phase` / `sgc_u_mimo_rank` 三个字段同前缀，
   `validate()` 会拒绝把它们挂到别的 mixer 上（避免命名再次扩散）。
3. **命名表有单一真源**：`simplcore.core.arch.registry.SGC_FAMILY`
   （`family_legend()` 查询）。自检断言它覆盖 `mixer_kinds()` 全部条目，
   文档 / 配置提示 / 自检共用同一张表，不再各写一份。

## 2. 家族表（程序化真源：`registry.family_legend()`）

| mixer | 机制 | 等价旋钮 | 状态 |
|---|---|---|---|
| `sgc` | **主名**：谱全局卷积 | `sgc_u_*` | 唯一推荐默认 |
| `sgc-d` | delta 规则内容寻址 | — | 内容寻址任务的推荐档 |
| `sgc-nogate` | 去内容门消融 | `content_gate=False` | 消融 |
| `sgc-nolocal` | 去局部卷积消融 | `local_kernel=1` | 消融 |
| `sgc-r` | 读出侧路由（MoK 另一实现） | `num_kernels` / `sgc_u_mimo_rank` | opt-in |
| `sgc-bind` | 定容绑定记忆 | — | opt-in |
| `snn-sgc` | 脉冲读出实验 | — | experimental |
| `srf` | 谱振流（输入相关 Δ） | — | opt-in |

**本轮没有新增 mixer 名，也没有删除历史名**（删名会破坏 archive 配置、
`configs/legacy/*.yaml` 与 checkpoint 的兼容）。做的是收敛：
新能力进主名 + 旋钮，旧名字进表里标注定位与等价旋钮。
`_MIXER_CLASS_PATHS` 仍与注册表逐键一致，`assert_registry_pure()` 全绿。

## 3. 三理念实现换了落点，纯度从 74 回到 100

同一批 Mamba-3 理念，两种落点：

| | 上一版 `exp/m3-window` | 本版 `exp/sgc-unified` |
|---|---|---|
| 实现方式 | Q/K/V 投影 + softmax 成对打分 + 定长 KV 环形缓冲 | 输入投影 / readout 侧的 SGC 原生通路 |
| 新 mixer 名 | `sgc-wa` + `variant=m3` | **无**（主名 + `sgc_u_*`） |
| 语义纯度 | **74/100**（−8 −12 −6） | **100/100**（零扣分） |
| O(1) | 保住（W 固定） | 保住（状态只多 260 B/层） |

理念 → 原生落点：

1. **指数-梯形离散化 ⇒ 宽度 2 数据依赖输入卷积**
   `u_t=(1−λ_t)h_{t−1}+λ_t h_t`，`λ_t=σ(Wh_t+b)`（b 初值 0 ⇒ 经典梯形
   λ=0.5，不强制 1/2、可学）。只作用于本通路输入，**不碰 LTI 核 / 二阶 IIR**。
2. **复值状态 / 数据依赖相位 ⇒ 累计角作用在投影侧（NoPE）**
   `θ_t=Σδ_i`，对 `D/2` 个 2D 平面做 `R(θ_t·ω_c)` 旋转；无位置索引、
   无 rotary 表、无位置嵌入。**这是与 Stage 2 被证伪实现的关键区别**：
   那时把相位喂给了时不变核，换种子方差极大；这里只作用在逐位置投影上。
3. **MIMO / rank-R ⇒ 读出侧 R 路加权**
   `o=Σ_r c_r(h)·(mask_r ⊙ proj(u_rot))`；每 token 计算 ×R，
   **常驻状态不含 R 份缓冲**。产品树 `num_kernels`（MoK）是同一根轴的
   另一实现，可独立开关。

`sgc_u.py` 不 import 任何第三方 SSM 实现，文件头带
`# purity: sgc-native` 声明；`purity_score.py` 按**当前启用路径**做语义级
AST 扫描，六类特征全不命中 ⇒ 100/100，且 `purity.py` 二元三层守卫全绿。
两套口径并列记账，互不冒充。

## 4. O(1) 账（dim=64, 2 层, W 无关, R=4）

| 项 | 纯 SGC | 三旋钮全开 |
|---|---|---|
| 每层状态 | 17152 B | **17412 B**（+260 B = h_prev 256 B + 累计角 4 B） |
| 每 token 读 | 与 L 无关 | 与 L 无关（O(R·D) 计算，状态常量） |
| LTI 核 / FFT-IIR 对偶 | — | 一行未动 |
| 初始前向 | — | 与纯 SGC **逐位相等**（零初始化乘子，零点梯度非零） |

注入门是零初始化**乘子**而非 σ(logit)，保证 `d(g·o)/dg = o ≠ 0`，
避开之前 σ(−8) 梯度约 3e-4、200 步学不动的坑。

## 5. 验证入口

```
python experiments/expressivity_plan/sgc_u_verify.py
python scripts/validate_imports.py --quick
python scripts/verify_pipeline.py --quick
```

收敛判据：O(1) 状态/读与 L 无关、纯度 100 ≥ 67、二元守卫全绿、
三形式对偶、严格因果、初始逐位等价、命名表覆盖、独立实现、零点梯度非零。

## 6. 边界

- 本轮只做**架构约束与命名收敛**，不新增能力宣称；三旋钮的表达力收益
  未在真实语料等预算对照里验证（沿用前几轮纪律：多 seed、报方差、
  预注册 kill criteria 才进证据链）。
- 100 分制是本仓库自定的语义口径，不是行业评分；`purity.py` 二元防火墙
  继续跑。
- CI 夹具规模、CPU-only；`equal_budget` 真实语料闸门与
  `CLAIM_STATUS.md` 的诚实边界继续有效。
- 与 `exp/m3-window` 的关系：那一版是「降纯度换窗口寻址」的探索档，
  保留作对照；本版是「理念不降纯度」的收敛档，不合并、不覆盖。
