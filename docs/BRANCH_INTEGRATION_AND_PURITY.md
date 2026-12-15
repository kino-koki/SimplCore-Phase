# 分支资产整合与 SGC 纯净性验证

> 对 `kino-koki/SimplCore` 全部 9 条云端分支执行整合，硬约束是**不破坏 SGC
> 纯洁性**：不引入注意力实现、不接 mixer 注册表、不改任何既有源码。
> 结论：摘入 **33 个纯新增文件**（逐位一致 33/33），其余分支逐条登记取舍，
> 六项纯度判据全部通过。

## 1 整合白名单（纯新增，逐位守恒）

| 来源 | 文件数 | 内容 |
|---|---|---|
| `merged-with-delta` | 25 | 16 `configs/**.yaml`、5 `.py`（内容寻址候选与评测协议）、4 `docs/*.md` |
| `exp/sgc-purity-parity` | 8 | `experiments/sgc_parity/` 独立实验包（协议、阶梯、蒸馏、隔离测试、smoke 账本） |
| 合计 | **33** | 远端分支 tree 的 blob sha1 与落盘字节 **33/33 一致、0 缺失、0 多余** |

新增的 11 个 `.py`：module docstring **11/11 有**，`import *` **0**，
AST 全 OK，会话元数据 / 硬编码绝对根 / 代际号 / 凭据 **全部 0**。

**合入性质**：零既有文件改动、零删除、零重命名、零逻辑行改动；
既有 `.py` 对新增模块的引用 **0 处**（单向引用，新文件可读既有模块，
既有模块不感知新文件）。`configs/`、`experiments/` 不在忽略列表，
无需改 `.gitignore`。

## 2 SGC 纯净性验证（真跑，非声明）

| 判据 | 实测 |
|---|---|
| `scan_source_attention_free(simplcore/core)` | **0 命中**；`assert_source_attention_free` = True |
| 关键纯度文件与 HEAD 逐位一致 | `purity.py` / `sgc.py` / `registry.py` / `config.py` **4/4 True** |
| `registry.py` 白名单 | `sgc-d` **未登记**；无 `attn` / `hybrid` 注册串 |
| 评测参考臂合规 | `mqar.py` 头 3000 字符含 `purity: allow-attention-reference`，与既有 `equal_budget.py` / `axis_probe.py` 同一先例；类名 `ReferenceBlock` / `ReferenceLM` 不含 `attention` / `attn`，**0 个定义级命中** |
| 主干冻结 | `sgc.py` 一个字节未改，静态核 / 纯度守卫 / 配置白名单全部原样 |
| 接线 | 不接 mixer 注册表、不改默认预设、不参与导入自检 |

**范围说明**：实例级 `assert_attention_free(model)` 与
`test_sgcd.py`（262 行）/ `mqar.py`（420 行）的回归需 `import torch`，
本沙盒无 torch → `BLOCKED_NO_TORCH`，如实登记，不拿静态证明冒充真跑。
源码级守卫是纯 `ast` / `pathlib` 实现，不需要 torch，已真跑。

## 3 明确不整合的部分及理由

| 分支 / 重叠面 | 裁决 |
|---|---|
| `merged-with-delta` 的 **44 个 modified** | 与 main **44/44 全不同**，分支侧带 33 个代际号、3 处绝对根、1 个冻结证据链 `.json`，32 个落在 363 核心包 AST 等价证明范围；覆盖会打掉守恒并触发门禁，**需真合并 PR + 有 torch 的目标机复跑** |
| `a2-qwen3-06b`（22 新增 / 4 重叠） | `qkv_init.py` / `qwen_spec.py` / `weight_map.py` 等 QKV 迁移工具与「无 Q/K/V」纯度声明冲突，**为守住纯洁性明确不摘** |
| `copilot/save-all-worktree-20261112` | Java 归档资产，与 Python 架构线无关 |
| `research/gated-readout-round14` / `round18` / `round26` | 严格包含关系，研究目录已纯新增合入；合入后 26 个文件被后续清理轮改动，「83/83 逐位一致」是合入当时的守恒证据，非现役读数 |
| `chore/repo-slim` | main 的严格祖先，0 差异，无内容可合；删分支是安全卫生动作，本轮不执行 |

## 4 门禁与守恒

- 分层残留门禁：**ALL_GREEN**，可清理叙述层残留 **0**；
  `.json`/`.jsonl` 机读证据链 **930 个**与 HEAD 逐位不一致 **0**
- `repo_hygiene.py`：**ALL_GREEN**，363 核心模块 AST 等价不一致 0、
  26 包 0 悬空符号、15 项判定字段稳定
- 全仓 **973 个 `.py`** bytes 编译：**0 错误 / 0 警告**（含新增 11 个）；
  口径差如实登记：`repo_hygiene` 报 962 是已跟踪范围，
  `clean_session_metadata` 的 `compile_audit` 报 973 是全仓范围，两者同时成立
- 零删除、零凭据串、工作树除 33 个新增文件与运行时报告外无其它变化；
  `SESSION_METADATA_CLEAN_REPORT.json` 的证据链计数（930）与编译计数（973）
  随新增资产合法更新，`REPO_HYGIENE_REPORT.json` 属生成时刻快照，归位不改

## 5 口径边界

- `docs/MERGE_2026-12-11.md`、`docs/MQAR_PROTOCOL.md` 等分支侧文档中的
  MQAR 合成协议读数与「追平同预算参考臂」表述，按既有口径**不并入自研
  证据链**，不改 `claim_registry`、不改 README 的机制层定位；
  L2 真实质量轴仍 BLOCKED。
- 新增配置与实验包**不接默认加载路径**，不改变任何既有运行行为。
- 主链 226/226、定理 R、8.0× 缺口、L2 与级联 BLOCKED、
  严格 RSI `NOT_ACHIEVED` 全部不受本轮影响。本轮是资产整合与纯度复核，
  不是实证轮次，也不是能力接线。
