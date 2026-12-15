# 配置层：模型规模只由 YAML 决定

本仓库**没有预设表**。模型宽度、层数、mixer、FFN 比例、训练超参，全部来自
`configs/**/*.yaml`；代码里没有任何 `if size == "1b"` 分支。

历史包袱：早期版本有 `SIMPLCORE_PRESETS`（`debug` / `tuan-150m` / `tuan-1b` /
`tuan-3b` / `tuan-120b` …）配 `get_preset()`。那些档位是"论文口径的固定规模"，
既不能被配方覆盖，也不允许用户改 FFN 比例，实际上把"能训练通用模型"这件事
锁死在一张表里。该表已删除，`--preset` 参数一并删除。`docs/` 里仍有历史文档
引用旧预设名，那是**历史记录**，不是当前可用接口。

## 1. 一份配置长什么样

```yaml
model:                      # 透传给 SimplCoreConfig
  vocab_size: 32000
  dim: 1024
  num_layers: 20
  num_bases: 64
  decay_max: 8192
  local_kernel: 4
  num_heads: 16
  ffn_ratio: 2.9
  mixer: sgc-d
  sgc_delta_heads: 8
  sgc_delta_chunk: 64
  sgc_delta_shift: 1
train:                      # 训练器读这一段
  seq_len: 4096
  micro_batch: 4
  global_batch_tokens: 524288
  lr: 6.0e-4
  lr_min: 6.0e-5
  warmup: 500
  weight_decay: 0.1
  betas: [0.9, 0.95]
  grad_clip: 1.0
  dtype: bf16
  max_steps: 60000
  eval_every: 500
  save_every: 2000
data:
  data_dir: data/processed/zh
```

`model:` 段可以省略（此时整份文件都是模型字段，扁平写法）；`train:` 里的每个
键都对应训练 CLI 的同名参数，**命令行显式给出的值覆盖 YAML**（命令行里没给的
才用 YAML）。

```bash
python -m simplcore.core.model.config configs/pretrain/general-350m.yaml
# → dim / layers / vocab / mixer / 参数量 / non-embed
python -m simplcore.core.train --config configs/pretrain/general-350m.yaml \
  --data-dir data/processed/zh --out-dir runs/350m
```

`--config` 是必填项：缺失即退出并提示"模型规模只由配置文件决定"。这是刻意的，
因为一条隐式默认（比如偷偷用 4M 窗口的 debug 档）会让"我训了个 1B"变成假话。

## 2. 仓库里的配方

| 文件 | total | non-embed | 定位 |
|---|---|---|---|
| `configs/ci/tiny.yaml` | 0.2M | 0.2M | 测试夹具，**任何质量数字都不能用它** |
| `configs/pretrain/general-350m.yaml` | 342.6M | 309.9M | 单卡 24 GB / bf16 / seq 4096 |
| `configs/pretrain/general-1b.yaml` | 1013.9M | 948.4M | 单卡 80 GB 或多卡；Adafactor |
| `configs/pretrain/general-3b.yaml` | 3491.7M | 3409.8M | 多卡；`train_chunk: 4096` |

参数账由 `analytic_params(cfg)` 解析给出，与 `model.num_params()` 逐位一致
（`simplcore/core/tests/test_mixer_math.py` 锁死这条）。

## 3. 为什么 FFN 比例是 2.9 / 3.0 / 3.4 而不是 4.0

`sgc-d` 每层多一条内容寻址通路：三个 `D×D` 投影 + `D→H` 的 β 投影 + 3 个标量，
即 `3D² + DH + 3`。这与 attention 层里的 QKV 是同一量级——所以"同参数量对齐"
不能靠在 FFN 里白拿，必须从 FFN 让出：

```
per_layer ∝ 3D²（QKV 等价） + 2.9–3.4 · 3D²（SwiGLU）
```

350M 用 2.9、1B 用 3.0、3B 用 3.4，使"总参数 / 非嵌入参数"落在档位名上，且
1B 的推理常驻（bf16 权重 + fp32 master + Adafactor 状态）落在 2 GiB 以内
（`simplcore/core/deploy/deploy_budget.py` 的账本）。

## 3.5 历史档位：`configs/legacy/` 与 `--preset`

`82bca3c` 之前的 `SIMPLCORE_PRESETS` 是**写在 `config.py` 里的硬编码表**。它的
问题不是"有名字"，而是"规模是代码常量"：改宽度/深度要改 Python，而且一个
`tuan-1b` 会隐式带入 55 个字段，实验记录里根本看不出来。

现在这些档位被**机械导出**成 `configs/legacy/<name>.yaml`（逐字段冻结，含
`context` 段的 4M 课程），代码里只剩一个只读别名：

```python
SIMPLCORE_PRESETS["tuan-1b"]      # → load_config("configs/legacy/tuan-1b.yaml")
get_preset("tuan-1b")             # 同上（兼容入口，会提示"新代码用 load_config"）
```

```bash
python -m simplcore.core.train --preset tuan-2b --data-dir data/processed/zh
# 等价于 --config configs/legacy/tuan-2b.yaml
```

为什么保留而不是删干净：仓库里有 42 处 `get_preset(...)` / `--preset`（campaign、
deploy_budget、acceptance 脚本、`scripts/verify_pipeline.py` 的全流程自检）。
删掉表而不同时提供别名，等于让"自检 13/13"这条验收链直接断掉——那不是简化，
是把可复现性换成洁癖。别名方案两头都成立：**调用点不改，数字在文件里**。

`_CTX_2B_4M` / `_CTX_LONGCTX_4M` 这两个模块级常量同理：用 PEP 562 的
`__getattr__` 从 legacy YAML 的 `context` 段延迟解析，不再复制字面 dict。

## 4. 纪律

- **配置是数据，不是论文档位**。想让模型更大就改 YAML，不要往代码里加分支；
- 任何"同预算对比"必须打印 `analytic_params` 与 `non_embed`，并写明 mixin 的
  FFN 比例——否则读者无法判断参数是从哪里挪过来的；
- `tests/` 里的 `_cfg.py` 只是测试夹具（`_TINY` + 若干个命名宽度字典），
  它不是预设表，也不导出给产品代码。
