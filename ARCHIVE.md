# 归档：带宽口径 / 相位谱杠杆的前期探索

本分支把 `kino-koki/SimplCore` 的 `exp/bandwidth-index` 分支（commit `f58b680`）
在 `experiments/bandwidth_index/` 下的 **26 个文件**原样归档下来，方便在新仓库里
追溯想法来源，而不必回原仓库翻旧分支。

## 它是什么

这是"换资源口径：从状态多大改成每 token 读多少字节"那条路线的探索链：
三层旁路索引（PROOF / BEYOND_ATTENTION / REAL_SGC / TRUNK_DIRECT）→ 发现旁路不便宜 →
改在主干里找杠杆（LEVER / phase_bound.py）→ 相位谱核带宽的严格超越（TOTAL_DOMINANCE /
total_dominance.py）。`simplcore_v*.py` 是各轮验证脚本，`*_v42` 是汇总复验入口。

## 与 main 的关系

**归档分支，不参与主线。** `SimplCore-Phase` 的 `main` 是这些结论的**落地形态**：
相位谱杠杆直接写进 `simplcore/core/arch/sgc_phase.py`，用 `verify_phase_runtime.py`
在真实 torch 主干上复现核心读数（近邻干扰 0.938 vs dense 0.000）。

本分支里的旁路方案已被否决并明确定价（O(L) 冷存、写入维护、训练中间量劣势），
见 `TRUNK_DIRECT.md`。不要把这里的系统级「全超」结论与主干级裁决混用。

## 诚实边界

- 全部是合成协议 / numpy 公式级复刻，不是规模化质量证据。
- 未过 `equal_budget` 配对闸门；README §9 的边界继续有效。
- 原分支已删除，本分支与原仓库的 `exp/phase-trunk` 分支（其 12 个差异文件全部
  在新仓库 `main` 中）共同构成完整的迁移记录。

来源：`kino-koki/SimplCore@exp/bandwidth-index` (`f58b6801e87b1fc07ae2abb30606ff3240821776`)。
