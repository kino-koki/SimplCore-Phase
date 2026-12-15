# X-mqar：内容寻址召回的对齐协议

`simplcore/core/eval/mqar.py`。这是一个**协议**，不是一条读数：它规定"什么
条件下才允许说 SGC 的召回达到了 attention 级"，并把不满足条件的数字自动标成
不可引用。

---

## 1. 任务

序列 `[k₁ v₁ k₂ v₂ … k_G v_G q]`，末位预测 `q` 在上下文里对应的 value。

- key 取词表前半、value 取后半（默认 `vocab=32` → 16/16，互不重叠）；
- value 与 key 一一绑定一次，query 一定是某个出现过的 key；
- 随机打乱键值对顺序、`filler` 可插入干扰 token；
- 读数：末位 top-1 准确率（512 条新样本），随机基线 `1/(V/2)`。

MQAR 是 Zoology（arXiv:2312.04927）与 Based（arXiv:2402.18668）共同采用的
联想召回基准：它只测"按内容取址"，不测语言建模质量。两者不能互相替代。

## 2. 三条闸门（不满足就不可引用）

| 闸门 | 内容 | 判定 |
|---|---|---|
| `X-above-chance` | 最优臂显著高于随机 | 报了 `chance` 与各臂 acc |
| `X-param-budget` | 参考臂非嵌入参数**不少于**被测臂（±5% 内） | `non_embed` 逐臂打印 |
| `X-pos-encoding` | 参考臂必须带位置信息（RoPE），否则它在 MQAR 上连"末位"都不知道 | 代码内固定 |

第三条是本协议最容易被忽略的一条。`simplcore/core/eval/equal_budget.py` 与
`throughput_eval.py` 里的 `_TSBlock` / `TSDecoder` 早期**没有任何位置信息**，
于是"attention 基线只有 0.30"这种读数其实是被一个无位置编码的残废基线撑出来
的——那种对比不成立。两处现在都补了 RoPE（GPT-NeoX 口径的相邻两维成对旋转），
`mqar.py` 的 `ReferenceBlock` 从一开始就用 RoPE。

参考臂结构：pre-LN + RoPE 多头 + SwiGLU + 词嵌入绑定输出头。`match_reference_ffn`
按 SGC 的非嵌入参数解出 FFN 宽度，并且**向上取整到 8 的倍数**——向下取整会让
"参考臂更小"变成给 SGC 送参数优势。

## 3. 训练口径

- AdamW（β=0.9/0.95，wd 0.01）、梯度裁剪 1.0；
- 调度：线性 warmup 20 步 → **恒定** → 末 25% 余弦退火。恒定段是必要的：
  MQAR 的学习是相变式的，全程 cosine 会在相变点之前把步长压死；
- 评测用**新数据流**（`seed+9999`）与更大 batch（512），避免在训练分布上读分；
- `--pairs-curriculum`（1→2→…→G）可选，三臂共用同一课程。

```bash
python -m simplcore.core.eval.mqar --arms sgc-d,ref --pairs 4 \
  --steps 1200 --batch 96 --dim 64 --layers 2 --seeds 1 --lr 2e-3 \
  --delta-shift 1 --out /tmp/mqar.json
```

## 4. 读数（CPU，dim 64 / 2 层 / 4 头 / batch 96 / lr 2e-3 / 1200 步 / 1 seed）

| pairs | sgc-d（非嵌入 155,208） | ref（RoPE attention，≥ 同参数） | 随机 |
|---|---|---|---|
| 4 | **1.000**（loss 0.000，300 步内） | 0.242（loss 停在 1.41 ≈ ln 4） | 0.0625 |
| 8 | **1.000**（300 步，238 s） | — | 0.0625 |
| 16 | **1.000**（300 步，144 s） | — | 0.0625 |

`pairs > vocab/2` 会被拒绝（key 池只有 16 个），所以 `vocab=32` 的上限是 G=16。
G=8/16 两档没有跑参考臂：参考臂在 G=4 就已经学不动，G 更大只会更差，跑它
除了烧 CPU 不提供信息；这一列留空是刻意的，不是遗漏。

`ref` 在同一 token 预算下停在 `ln G`：它学到了"上下文里出现过哪几个 value"，
没学到"哪个 value 配这个 key"。这不是本协议要证明的结论，而是它的**对照**：
同一个预算下，delta 记忆通路能跨过这道相变，时不变谱卷积单靠自己不能。

负载扩展见上表。

**2026-12-11 合并后复跑**（与云端 `0df6be6` 合并、预设改 YAML 别名之后）：
`--pairs 4` → sgc-d **1.000** / ref **0.248**；`--pairs 8` → sgc-d **1.000** /
ref **0.141**（chance 0.125）。与上表一致，`arch/` 未被合并改动。

### 这条结论有多脆：一次故意的反例

同一份代码，只把配方从「batch 96 / lr 2e-3 / `--delta-shift 1`」换成
「batch 32 / lr 1e-3 / `--delta-shift 0`（CLI 默认值）/ 300 步」，读数变成：

| 臂 | seed0 | seed1 | seed2 |
|---|---|---|---|
| sgc-d | 0.221 | 0.295 | 0.219 |
| ref | 0.213 | 0.229 | 0.234 |

**打平**。原因不是随机波动：`delta_shift=0` 时 key 通道取的是本 token 的
混合隐状态，`k` 与 `v` 在同一位置互相污染，第 5 节第 1 条那个机制直接失效；
batch 32 又把 300 步的有效样本量砍到 1/3。所以：

- 「内容寻址追平并超过同预算 attention」成立的前提是**机制配置正确**
  （`delta_shift=1` + 恒等初始化 + `content_scale`），不是"换个 mixer 就赢"。
- 上线口径必须把 `sgc_delta_shift=1` 写进配方，不能留给 CLI 默认值。
  合并版已把 `eval/mqar.py` 的 `--delta-shift` 默认从 0 改成 1，与
  `SimplCoreConfig.sgc_delta_shift` 的默认值对齐——默认配方不应该是一个坏的配方。

## 5. 这条通路为什么能过（机制，不是调参）

`DeltaMemory` 把绑定写成矩阵状态：`S_t = S_{t-1} + k_t w_tᵀ`，
`w_t = β_t (v_t − S_{t-1}ᵀ k_t)`。读出 `o_t = S_{t-1}ᵀ q_t` 是**按内容**的
成对打分，SGC 的长程通路结构上没有这个自由度（核与输入无关）。

三个实现选择决定了它能不能在预算内学到：

1. **key 移位一格**（`sgc_delta_shift=1`）：MQAR 的 `[k v]` 相邻配对里，value
   位置的隐状态同时混着 key（局部卷积漏过来的）与 value。key 通道取上一 token
   的 `h`，等价于给 k/v 各加一条宽度 2 的因果短卷积。
2. **相对恒等初始化**（`identity_init=True`）：`key_w/val_w/qry_w` 用单位阵，
   于是同一个 token 的 `q·k ≈ 1`、不同 token 的 `q·k ≈ 0.03`，读出在第 0 步
   就近似正确（实测 MQAR-4 初始化期 acc = 1.000），梯度只需要"保住"而不是
   "发现"这个解。这条也正是 DeltaNet 系列能在 MQAR 上追平 attention 的原因。
3. **内容通路自带残差读出尺度**（`content_scale`，默认 1.0）：`out_proj` 以
   0.02 初始化，三路混合的输出因此比残差小 ~50×；如果把 delta 读出也塞进同一个
   `out_proj`，它同样被压掉，训练就只能停在 `ln G`。

## 6. 已证伪的路径（不要再试）

这些都不是"调参没调够"，而是被读数否掉的假设：

| 假设 | 实验 | 结果 |
|---|---|---|
| 容量不够 | dim 64→128、head 16/32 | 0.266–0.295 |
| 注入门太小 | `gate_init` 1.5 / 3.0 | 0.191–0.271 |
| 长程 bag 提供捷径 | `base_scale` 冻结 0.05 | 0.248 |
| 深度/FFN 提供捷径 | 1 层、1 层无 FFN、2 层无 FFN、`delta_only` 层 | 全部停在 1.42–1.47 |
| 课程能带过去 | `--pairs-curriculum` 1→2→4 | G=2 到 0.78，切 G=4 弹回 1.579 |

上表最后两行在本轮被**证实为"不是原因"**：`delta_only` 层把所有三路乘 0，
仍然停在 `ln G`——真正的原因是模型级 `self.apply(self._init_weights)` 把
`DeltaMemory` 的恒等初始化覆盖成了 `N(0, 0.02)`（`key_w` 对角只剩 0.003），
以及 `_build_sgc_d` 从来没把 `sgc_delta_shift` 传下去（shift 恒为 0）。修掉
这两处之后，同一套超参 300 步内到 1.000。教训：**"架构不 work"的结论必须先
排除集成层的初始化/透传 bug**，否则会把机制误杀。

## 7. 不能由本协议得出的结论

- 不能说"通用模型能力超过 transformer 及其变体"。MQAR 只测联想召回，且这里是
  dim 64 / 2 层 / 10⁶ token 级的微规模；
- 不能把 `pairs=4` 的 1.000 外推到语言建模。要外推必须跑 `configs/pretrain/*.yaml`
  的真实语料配方（本机 2 vCPU / 3 GB 无法执行）；
- 参考臂在同一预算下没学会，不等于"attention 学不会"——它是"同等算力下更慢"，
  这个差别在论文里必须写清楚。
