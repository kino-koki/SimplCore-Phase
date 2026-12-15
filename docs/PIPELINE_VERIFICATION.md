# 流程自检：13 条断言（`scripts/verify_pipeline.py`）

这份文档回答一个具体问题：**"这条迁移流水线靠不靠得住"**，而不是"某个模型好不好"。
两件事必须分开量化，否则很容易把"流程能跑"说成"质量达标"。

## 为什么要断言式自检

这条流水线上每一个环节都**可以在不报错的情况下悄悄失效**。已经真实发生过三次：

| 事故 | 症状 | 如果没有断言 |
|---|---|---|
| `--override` 用 `nargs="*"` + `store` | 多个 override 只剩最后一个，三臂 A/B 跑成同一份配置 | 会得到"三臂完全等价"的假结论 |
| 蒸馏脚本 `before` 采样写在训练循环之后 | before/after 读数逐位相同 | 会得到"蒸馏提升了 0%"却以为在报数 |
| `forward_chunk` 重复注入齐次响应 | 分块与整段差 0.085 | 长上下文训练数值悄悄错，loss 曲线仍"正常下降" |

所以自检不测指标高低，只测**流程性质**：可复现、开关真生效、断点续训连续、
三种算子形式等价、因果性、闸门抓得住垃圾、蒸馏产物干净且确实学到教师。

## 怎么跑

```bash
python scripts/verify_pipeline.py                # 全跑，约 75 s（CPU）
python scripts/verify_pipeline.py --quick        # 只跑算子/闸门/蒸馏，约 25 s
python scripts/verify_pipeline.py --json runs/verify_pipeline.json
```

任一条失败 → **退出码 1**。设计上不允许 `skip`、不允许"已知失败"白名单：
一条断言要看护的东西，就必须现在成立。

## 13 条断言与实测读数（2026-12-06，CPU，torch 2.15）

| # | 断言 | 实测 | 判据 |
|---|---|---|---|
| 1 | `chunk_parity` 分块前向 == 整段前向 | max\|Δ\| = 4.77e−7（chunk=16） | < 1e−4 |
| 2 | `stream_parity` 逐 token 流式 == 整段 | max\|Δ\| = 7.15e−7（64 步） | < 1e−4 |
| 3 | `stream_bytes_constant` 流式状态与长度无关 | 71,680 B/token（L 任意） | 恒定 |
| 4 | `strict_causality` 改未来不影响过去 | max\|Δ past\| = 4.2e−7 | < 1e−5（FFT 全域舍入） |
| 5 | `ckpt_roundtrip` 存盘往返逐位一致 | max\|Δ\| = 0.0 | 严格相等 |
| 6 | `gate_negative_control` 随机权重必须判 not-readable | 实测 not-readable | 必须 |
| 7 | `distill_learns` 80 步蒸馏确实更接近教师 | teacher_agree 0.020 → 0.450 | +0.05 以上 |
| 8 | `distill_student_strict_load` 学生 ckpt 可 strict 载入 | 通过 | 必须 |
| 9 | `distill_student_pure` 学生无 attention / 无 mHC 键 | `assert_pure_config` + `assert_attention_free` 通过 | 必须 |
| 10 | `train_deterministic` 同 seed 两次训练 loss 逐位相同 | 4 条记录逐位相同（seed 1337） | 严格相等 |
| 11 | `override_effective` 多个 `--override` 同时生效 | run.json: ms=True / G=3 / M=12 / init=linear | 四项全中 |
| 12 | `corpus_reproducible` 同语料同 seed 打包逐字节相同 | 4 个产物 sha256 一致 | 严格相等 |
| 13 | `resume_continuity` 断点续训轨迹连续 | 80 步 3.2262 vs 40+resume 3.2173（相对差 0.28%） | < 2% |

当前状态：**13/13 通过，73.7 s**。原始输出在 `runs/verify_pipeline.json`。

## 一个必须说清的边界

第 13 条**不是逐位相等**：`--resume` 会重建 dataloader 的洗牌游标，LR 调度也按
step 重算，所以续训轨迹与"一次跑完"在 0.28% 量级上不同。这是可接受的工程口径，
但不能说成"完全一致"。如果哪天要做到逐位续训，需要把 dataloader 状态与 RNG 一起
存进 checkpoint —— 目前没做，文档里也就不能写"逐位"。

同类边界还有第 4 条：FFT 形式在频域做因果掩码，过去位置会有 1e−7 量级舍入，
**不是信息泄漏**（真实泄漏是 O(1) 量级）。判据取 1e−5，并在输出里写明原因，
而不是假装能取 0。

## 这 13 条覆盖了什么、没覆盖什么

**覆盖**（可以按 95%+ 的把握说）：

* 同一份语料 + 同一个 seed，产物逐字节可复现；
* 配置开关真的生效，不会被 CLI 静默吞掉；
* 分块 / 流式 / 整段三种算子形式在 1e−7 内一致，流式状态字节恒定；
* checkpoint 存读无损，旧 ckpt 可 strict 热启动；
* 闸门有负对照，随机权重一定判不可读；
* 蒸馏产物是纯 SGC（无 attention），且确实把教师 top-1 一致率从 2% 拉到 45%（80 步小规模验证）。

**不覆盖**（这些不能靠自检，只能靠规模实验）：

* 学生质量是否追平某个具体教师（要 L2/L4 的等预算对照，见 `MULTISCALE_MEMORY.md` §4）；
* 9B 规模的真实吞吐 / 显存 / 长上下文稳定性（本机无 CUDA）；
* 多尺度机制是否带来收益 —— 已由两组独立语料判定为**净负**，见 `MULTISCALE_MEMORY.md` §6。

## 复现实验时踩过的坑（写进文档，省下一次重踩）

1. `pytest.ini` 用 `--basetemp=.pytest_tmp`，**不要删这个目录**，删了会全量假失败。
2. `--eval-every 0` 会触发 `step % 0` → `ZeroDivisionError`；想每轮都评就填 `max_steps`。
3. 打包器按"空行"切段，短句语料（如逐行剧本）会被 `too_short` 全部丢弃 —— 自检脚本
   因此按 12 行合一段构造夹具，测的是打包而不是清洗。
4. Gutenberg 原文含私用区字形与弯引号：解码显示前要归一（`speech_gate._norm`），
   否则 `word_valid` 被"don’t"切词压低、样本里出现 `\ue000`（那是文档分隔哨兵，
   渲染成换行即可）。
