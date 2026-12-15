# 会说话证据：分级、读数与边界

问题只有一个：**这个纯 SGC 模型到底会不会说人话，把握有多大。**
答案不能是一句"看着还行"，所以下面每一项都是可复算的读数，口径固定、
脚本可复现、坏消息照写。

## 1. 三级判定（为什么需要第二级）

早期的闸门只有 `word_valid`（生成里有多少词是语料里的真词）。它抓得住
"字母乱码"，抓不住**"每个词都对、语序全错"**——后者照样能拿 0.9 以上。
真实样本长这样（0.5M 档早期）：

```
' that this should have been seen, and through to thy she was a strange an end of'
```

每个词都是真词，句子结构却空转。所以加第二级：**词序像话**。

| 级别 | 判据 | 说明 |
|---|---|---|
| `readable` | `unk<.05`、`alpha>.75`、`repeat4<.20`、`word_valid>.55`，且**贪心与采样两种解码都要过** | 能力下限：不乱码、不复读、用真词 |
| `phraseful` | 在 `readable` 之上，**贪心路径的词 3-gram 命中率 ≥ 0.10** | 词序像话：生成的 3 词片段真的在语料里出现过 |

`phrase3` 的定义是 precision：生成文本按空白切词后取 3 词滑动窗口，命中
train split 3-gram 集合的比例。它不是 recall、不是条件概率，只是"这段词序
在真实文本里存在过"的代理。

采样路径的 `phrase3` 单独报告、不进判定：0.5M 档实测在 0.000–0.064 之间抖
（3 seed 标准差 0.007–0.015），拿它当门槛等于让噪声决定结论。

## 2. 读数（books 语料，test split，100 窗口）

语料：Gutenberg 十本，字符级，vocab 121，packed seq 256，train 5.00M token。
闸门：6 个 prompt、每个续写 80 token；贪心 = argmax + 禁 4-gram 重复；
采样 = T 0.8 / top-k 40 / 3 seeds。

| 臂 | 参数 | 训练 token | val ppl | test ppl | top-1 | 整词有效率 | 贪心 p3 | 贪心 p4 | 判定 |
|---|---|---|---|---|---|---|---|---|---|
| `single32` 3k 步 | 0.517M | 6.1M | 4.81 | 4.67 | 0.533 | 0.928 | 0.082 | 0.000 | readable |
| `single32` 6k 步 | 0.517M | 12.3M | 4.31 | 4.20 | 0.560 | 0.958 | 0.158 | 0.000 | **phraseful** |
| `single32` 12k 步 | 0.517M | 24.6M | 4.12 | **4.02** | 0.573 | **0.991** | 0.100 | 0.022 | readable（临界） |
| `big192` 5k 步 | 1.705M | 10.2M | 4.02 | **3.93** | 0.579 | 0.945 | 0.162 | 0.026 | **phraseful** |
| `single`（M=16） | 0.513M | 6.1M | 4.96 | 4.80 | 0.529 | 0.943 | 0.159 | 0.062 | phraseful |
| `legacy`（logfreq） | 0.513M | 6.1M | 5.06 | 4.87 | 0.526 | 0.949 | **0.173** | **0.070** | phraseful |
| **`student`（蒸馏）** | **0.517M** | 6.1M | 4.43（KD 内评） | **4.38** | 0.547 | 0.956 | 0.123 | 0.010 | **phraseful** |

三个必须一起看的事实：

1. **单纯加 token 有效**：0.517M 档 6.1M → 24.6M token，test ppl 4.67 → 4.02（−14%），
   整词有效率 0.928 → 0.991。这条最稳，且成本最低（本机 12k 步约 29 分钟）。
2. **加参数也有效但性价比低**：1.705M 档 10.2M token 拿到 3.93，比 0.517M/24.6M
   的 4.02 只好 2%，却多 3.3 倍参数、少一半 token。
3. **蒸馏能在 3.3 倍压缩下保住"会说话"**：1.705M 教师 → 0.517M 纯 SGC 学生，
   3000 步 KD 把 ppl 从 126.3 拉到 4.38、教师 top-1 一致率 2% → **84%**，
   闸门直接判 `phraseful`（p3 0.123）。学生权重里没有一条 attention、没有 mHC。

样本（教师 `big192`，贪心）：

```
' that this was a stranger through to thus man who had been a considerable to\nthe'
'any of the street of\nthe\nstranger than this was a state off to those way to\nthin'
```

样本（蒸馏学生 0.517M，采样）：

```
' with\nher continual of good windown. I might in that sometake out, and desired i'
'lish and went of the dequest. I fell off or got it any lives with one had a clea'
```

能看出词组、句式、专名都在，但语义不连贯、拼写会崩（windown / dequest / througe）。
这就是 0.5M 字符级模型的真实上限，不做美化。

## 3. 指标之间会打架（所以不给单一结论）

* `legacy`（logfreq 初始化）的 **ppl 最差**（4.87）却是 **p3/p4 最高**（0.173 / 0.070）。
  合理解释：它的分布更"背短语"、更少泛化 —— 词序命中率高不等于语言能力高。
* `single32` 12k 步 ppl 最好（4.02）、整词率最高（0.991），p3 却掉到 0.100。
  更长训练把分布推向"高频套话"，三词片段更常见但更像模板。
* 采样路径的 p3 在所有臂上都显著低于贪心路径，且 seed 间抖动大。

结论口径：**"会说话"是分级的、多维的，不能用一个数字概括。**
本项目只宣称到"局部合法 + 可读 + 词序部分像话"，并且给出每一维的读数。

## 4. 顺手修掉的一个真 bug（KD 缩放）

`distill.py` 原来用 `F.kl_div(..., reduction="batchmean")` 在 `(B, L, V)` 上算蒸馏项。
batchmean 只按第一维（batch）除，等于把 L 个位置的 KL 累加却没除 L：

| | 修复前（books L=256） | 修复后 |
|---|---|---|
| kd | ≈ 520 | ≈ 4.5 |
| ce | ≈ 2.6 | ≈ 2.6 |
| α=0.7 的实际含义 | **≈ 1.0（CE 完全不参与）** | 0.7 / 0.3 名副其实 |

叠加 `grad-clip=1.0` 后，旧实现实际退化成"只沿教师方向走、不要真标签"。
已改为逐 token 平均，并加 `simplcore/core/tests/test_distill_kd_scale.py` 三条测试
锁定（与逐 token KL 差 <10%、与 batch/L 规模无关、学生=教师时 kd=0）。

## 5. 复现

```bash
# 0.517M 档、24.6M token（本机约 29 分钟）
python -m simplcore.core.train --preset debug --data-dir data/processed/books \
  --seq-len 256 --max-steps 12000 --micro-batch 8 --eval-every 2000 --seed 1337 \
  --out-dir runs/books/single32_12k \
  --override sgc_init_mode=linear sgc_kernel_norm=analytic_l2 num_bases=32

# 1.705M 教师（3 层 / dim 192，约 21 分钟）
python -m simplcore.core.train --preset debug --data-dir data/processed/books \
  --seq-len 256 --max-steps 5000 --micro-batch 8 --eval-every 1000 --seed 1337 \
  --out-dir runs/books/big192 \
  --override sgc_init_mode=linear sgc_kernel_norm=analytic_l2 num_bases=32 \
             dim=192 num_layers=3

# 蒸馏（教师 → 0.517M 纯 SGC 学生，约 6.5 分钟）
python scripts/distill.py --teacher-ckpt runs/books/big192/best.pt \
  --data-dir data/processed/books --seq-len 256 --steps 3000 --batch 8 \
  --lr 4e-4 --temp 2.0 --alpha 0.7 --dim 128 --layers 2 \
  --kernel-norm analytic_l2 --eval-batches 6 --seed 2026 --out runs/distill_books

# 闸门（两种解码 + 3 个采样 seed）
python scripts/speech_gate.py --ckpt runs/distill_books/student.pt \
  --vocab data/processed/books/vocab.json --data-dir data/processed/books \
  --seq-len 256 --split test --prompts 6 --eval-windows 100 \
  --sample-seeds 20261206 7 99 --json runs/distill_books/gate_test.json
```

读数汇总：`docs/EVIDENCE_SPEECH.json`（7 个臂 × 两解码 × 六个指标）。

## 6. 边界（不能靠这段话外推的东西）

* 语料是 19 世纪英文小说，字符级；**不覆盖中文、不覆盖 BPE 词表**。
* 参数 0.5–1.7M、token 6–25M；这是"证明机制能说话"的档位，不是可用模型的档位。
* 本机 CPU、无 CUDA，没跑过任何 >2M 参数或 >30M token 的配置。
* `phraseful` 说明"词序部分像话"，**不说明语义、事实、指令跟随**。要那些能力，
  得上真实规模 + 多 seed A/B，与本文无关。
