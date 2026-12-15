# 后端可移植性：从单 CUDA 到设备无关（含海光 BW1000 DCU）

日期：2026-12-07 · 本轮起，**架构层不再绑定任何具体加速卡**。

## 一、改了什么

| 项 | 改前 | 改后 |
|---|---|---|
| 算子源码 | `mixer_stream_cuda.cu` / `srf_stream_cuda.cu`（仅 nvcc） | `mixer_stream_device.cu` / `srf_stream_device.cu`（nvcc 或 hipcc 同源编译） |
| 归约假设 | 硬编码 warp=32：`&31`、`>>5`、`offset=16`、`__shared__ warp_buf[8]`、`__shfl_down_sync(0xffffffff,…)` | `csrc/device_runtime.h` 的 `sc_block_reduce`，按运行时设备内建变量 `warpSize` 自适应 |
| 后端选择 | 契约头部写死「目标硬件为单张 目标加速设备」 | `core/backend/device_portability.py` 在部署期探测；契约层零型号 |
| 构建入口 | 单卡战役脚本 | `scripts/build_backend.sh BACKEND=cpu\|cuda\|hip`，arch 由工具链给出 |
| 单卡专项脚本 | `bench_train_throughput.py`、`train_tuan_local_proof.ps1`、`arm_boot.pid`、`AUDIT_CUDA_BACKEND.md` | 已删除；通用 `bench_streaming.py` 保留（测 O(1) 状态，与型号无关） |

**16-op `sc_*` ABI 一字未改**，`purity.py`、`SimplCoreConfig.validate()` 一字未改，
FFT↔IIR 双形式与因果约束不变。改动只发生在「设备适配层」，不动数学。

## 二、为什么是 HIP / DTK

海光 BW1000 属 DCU 系列，软件栈为 DTK（基于 ROCm/HIP 定制），编译器 `hipcc`，
运行时头文件 `hip/hip_runtime.h`，CUDA API 由 `hipify-perl` / `hipify-clang`
映射到 `hipMalloc` / `hipMemcpy` / `hipStreamCreate` 等；`<<<grid,block>>>`
启动语法与 CUDA 一致 [citation:3][citation:9][citation:13]。

三个必须记住的事实（写进代码注释，避免再踩）：

1. **DCU 在 DTK 的 torch fork 里以 `device.type == "cuda"` 形态暴露**，
   所以「是不是 DCU」不能靠 `torch.cuda` 判断；`probe_backend()` 改查
   `hy-smi` / `hipcc` / `DTK_HOME` / `/opt/dtk` [citation:8]。
2. **wavefront 宽度 64，NVIDIA warp 是 32**。硬编码 32 位 lane 掩码、
   `&31`、`<<5`、32 位整数移位在 64 宽束上会静默出错 [citation:6][citation:9]。
   这就是本轮把 `block_reduce` 换成 `sc_block_reduce` 的原因。
3. **DTK ≠ 社区 ROCm**：路径通常是 `/opt/dtk` 而非 `/opt/rocm`，
   直接用社区 ROCm 镜像会踩坑；`hy-smi` 只在容器内存在 [citation:7][citation:8]。

## 三、构建与验收

```bash
# CPU 参考后端（任何机器可跑，fp32 数值 oracle）
BACKEND=cpu bash scripts/build_backend.sh

# CUDA 与 HIP 由构建机工具链决定，arch 不写死在脚本里
BACKEND=cuda bash scripts/build_backend.sh
BACKEND=hip  bash scripts/build_backend.sh     # 海光 DTK / DCU
```

验收清单（与 `backend_contract.py` 的 9 项一致性检查对齐）：

- [x] `dlopen` 符号校验：**14 个 ABI 设备内核 + 1 个版本符号**全命中
  （契约 16 op 中 `evidence_uncertainty_gate` 拆 3 个 ABI 符号，
  4 个宿主簿记按设计不进 ABI；详见 `backend_contract.ABI_SYMBOL_MAP`）
- [ ] FFT↔IIR 双形式逐位一致、分块状态携带、回滚逐位恢复
- [ ] 32 宽与 64 宽束下 `sc_block_reduce` 结果一致（同 seed、容差 1e-4）
- [ ] 纯度守卫仍 `PURE`（无 Q/K/V、无 SDPA、无 KV cache、无位置表）
- [ ] 设备探测回退链：显式 override > DCU > CUDA > CPU_REF

## 四、诚实边界（本轮未做的）

- 沙盒无 `nvcc` / `hipcc` / DTK / torch，**未编译任何设备二进制、未在 DCU 上实跑**；
  本轮交付的是源码级可移植改造 + host 分支语法自检 + 探测模块的离线运行验证。
- `hipify` 自动转换不覆盖内联 PTX、NVIDIA 专有库扩展与部分 launch_bounds 语义，
  本项目 kernel 未使用这些特性，但真实工具链上的编译与性能仍需在目标机验收 [citation:10][citation:13]。
- **不承诺性能等价**：wavefront 分化、寄存器占用、arch 相关优化由部署侧处理，
  架构层只保证数学契约一致。
- 历史留档（`CHANGELOG`、`paper/reports/REVISION_LOG.md`、`atlas/`、
  `artifacts/` 证据 JSON）里仍保留当时的卡型号字样，那是**读数记录**，
  不代表现行架构支持或绑定该型号，本轮刻意不篡改证据。


---

## 五、R42 补充：本地可判定项已全部跑实（2026-12-07）

上一版的诚实边界写的是「未编译任何设备二进制、未在 DCU 实跑」。
本轮把其中**所有在无 GPU 机器上能判定**的部分补成一条命令：

```bash
BACKEND=cpu VERIFY=1 bash scripts/build_backend.sh
# 或
python3 scripts/validate_backend.py
```

`scripts/validate_backend.py` 纯标准库 + numpy，**零 torch / 零 GPU / 零 DTK**，
26 项断言分七组：

| 组 | 补实了什么 |
|---|---|
| V1 | CPU 参考后端**真编译**；修了上一版脚本漏掉的 `-ffp-contract=off`（契约 `P0-chunked-carry` 禁止 FMA 收缩的硬要求，漏了会让分块 vs 整段无法逐位一致） |
| V2 | 真 `dlopen` + `sc_abi_version()==1` + **14 个 ABI 设备符号**全命中；并显式断言 4 个宿主簿记不进 ABI |
| V3 | 5 个算子走**真 ctypes 编组**（指针 / shape / dtype / 输出回填），与 numpy 参考对照，max\|Δ\| < 1e-5 |
| V4 | `sc_block_reduce` 的 32 宽 warp 与 64 宽 wavefront **数值等价**：8 trials，`worst_rel=2.47e-07`、`worst_cross=4.93e-07`；并断言设备版与模拟版共用结构宏 |
| V5 | 后端探测：override 优先级、`hy-smi` DCU 桩、`nvcc` CUDA 桩、无工具链 CPU 回退、`warp_hint` 32/64 |
| V6 | 16-op 契约对 HEAD 逐位不变、`purity.py`/`config.py` 未改、改造层零具体卡型号 |
| V7 | 全仓零真 token / 零沙盒绝对路径 |

报告输出到 `docs/BACKEND_VALIDATION.json`。

### 两处口径修正（比新增断言更重要）

**① 「16/16 个 `sc_*` 符号全命中」是错的。** 契约的 16 个 op 里：
`evidence_uncertainty_gate` 在 ABI v1 拆成 `evidence_gate_parallel` /
`evidence_gate_chunk` / `uncertainty_gate` 三个符号；
`stream_state_init` / `stream_state_serialize` / `weight_decay_exempt` /
`shard_allreduce` 是**宿主侧簿记**，按 `backend_bridge.py` 的设计约定不进 ABI。
所以 `16 - 1 - 4 + 3 = 14` 个 ABI 键 + 1 个版本符号才是正确口径。
单一事实源已写进 `backend_contract.ABI_SYMBOL_MAP` 与 `abi_symbols()`。

**② 上一版只做了 `g++ -fsyntax-only`，没验数值。** 那版 host 分支的
`sc_shfl_down_sync` 是恒等 `(v)`，归约根本没真跑。本轮新增
`sc_block_reduce_host_sim`：按 `__shfl_down` 语义（源 lane 越界返回自身值）
逐轮双缓冲模拟，设备版与模拟版共用 `SC_NWARPS` / `SC_WARP_FIRST_OFFSET` /
`SC_WARP2_FIRST_OFFSET` 三个结构宏，改结构必须改宏，不许各改一份。

### `backend_acceptance_plan(kind)`

`backend_contract.py` 新增按探测后端生成验收清单的函数（不 import torch、
不绑定卡型号）：`cpu_ref` 全本地可验；`hip_dcu` 追加 hipcc/DTK 编译、
wavefront=64 归约一致、`hy-smi` 设备枚举；`cuda` 追加 nvcc 与 warp=32 对照。
与 `device_portability.probe_backend()` 串起来就是「部署期决定后端 → 自动生成该后端的验收表」。

### 仍未做（不因本地全绿而抹掉）

- 无 `nvcc` / `hipcc` / DTK / torch → **未编译任何设备二进制、未在 BW1000 DCU 实跑**；
  V4 是 host 数值模拟，不是设备执行。
- 9 项 `conformance_runner` 对照 torch oracle 仍须目标机跑（该模块 import torch）。
- `hipify` 不覆盖内联 PTX / NVIDIA 专有库扩展 / 部分 launch_bounds 语义；
  arch 参数、wavefront 分化、寄存器占用、RCCL 多卡扩展都在部署侧 [citation:10][citation:13]。
- **不承诺性能等价**。本地全绿只证明数学契约与可移植结构自洽。


---

## 六、R43：全 14 个 ABI 算子 + 7 条契约硬项（2026-12-07）

上一轮 V3 只冒烟了 5 个最简单的算子（emb/rmsnorm/gemm/swiglu/residual）。
本轮新增 `scripts/validate_backend_ops.py`，**把 ABI_SPEC 的 14 个设备内核
全部**走一遍真 ctypes 编组，与 numpy 数值规格逐项对照；`validate_backend.py`
以 V8 组把它接入主链，一条命令即 50 项：

```bash
BACKEND=cpu VERIFY=1 bash scripts/build_backend.sh   # 26 + 24 = 50 项
python3 scripts/validate_backend_ops.py              # 单独跑全算子套件
```

### 与上一轮的差别

| | R42 | R43 |
|---|---|---|
| ctypes 编组 | 隐式参数转换 | **14 个函数全部显式 `argtypes`/`restype`**（张量数 / double 数 / int64 数逐一对 C 声明） |
| 覆盖算子 | 5 | **14（ABI_SPEC 全量）** |
| 数值规格 | 5 个 numpy 表达式 | 14 个显式 fp32 顺序累加 oracle（不用 BLAS 并行求和） |
| 契约硬项 | host 归约模拟 | 7 条，见下 |

### 7 条硬项（此前只在目标机 / import torch 才能验）

| | 项 | 实测 |
|---|---|---|
| H1 | `P0-chunked-carry`：IIR 整段 vs 分两段带状态，**输出与终态逐位一致** | `dev = 0.0` |
| H2 | 因果性：`spectral` / `depthwise` 改未来输入不影响过去输出（各 1 项） | `dev = 0.0` / `0.0` |
| H3 | **FFT↔IIR 双形式**：二阶递推冲激响应核 `K[τ]` 与时域谱卷积一致 | `dev = 1.19e-07`（契约容差 4e-5） |
| H4 | `evidence_gate_parallel ≡ chunk` 分块携带 | `dev = 0.0` |
| H5 | AdamW 冻结位 `p/m/v` 逐位不动 | `dev = 0.0`（3 位） |
| H6 | `ce_loss` 的 `-100` 忽略 == 有效子集 mean | `dev = 0.0` |
| H7 | 参考后端零注意力算子符号（扫 9 个禁用名） | `hits=[]` |

H1 是上一轮修的 `-ffp-contract=off` 的**直接数值证据**：禁止 FMA 收缩后，
分块与整段的浮点运算序列完全相同。H3 则把契约 `C-dual-form` 从"目标机
跑 torch oracle 才知道"变成"纯 numpy + ctypes 本地可验"——构造
`K[0]=c, K[1]=ac, K[τ]=aK[τ-1]+bK[τ-2]`，单振荡器 `use_coef=1` 的 IIR
输出与 `spectral_causal_conv(u,K)` 在 1.19e-07 内一致。

### 三处口径修正

1. **`weight(D,1,K)` 是三维**：`causal_depthwise_conv` 的 C 实现读
   `wsh[2]` 取 `K`，拍平成 `(D,1,K)`；首版 oracle 误用二维 `(D,K)`，
   导致 `K` 越界读到垃圾、`new_buf_len=0`。改回三维后两臂 `dev=0.0`。
2. **`energy_sum(b)` 是标量**：`evidence_gate_chunk` 的初值须按 `es0[b,0]`
   取标量，写成 `es0[b]` 会把 `(1,)` 数组一路传播到最后赋值报错。
3. **显式签名才叫契约**：上一轮靠 ctypes 默认转换虽能过，但 int64 标量
   与 `int64_t*` 出参混用有静默风险；本轮逐函数钉死 `argtypes`。

报告：`docs/BACKEND_OPS_VALIDATION.json`（24 项逐条带 dev/tol/note）。

### 仍然不做（不因 50 项全绿而抹掉）

- 验的是 **fp32 CPU 参考后端自身的数学正确性**，不是 nvcc / hipcc 编译产物，
  也不是海光 DCU 上的执行结果。它的意义是让目标机 9 项
  `conformance_runner` 的**对照对象可信**。
- 设备二进制编译、DCU 实跑、wavefront 分化 / arch 优化 / RCCL 多卡扩展、
  性能等价 —— 全部仍须目标机，清单见 `backend_acceptance_plan(kind)`。


---

## 七、R44：编译分派回归修复 + 三个真 bug（2026-12-08）

前几节里的「26 项」「50 项」是当时快照；**当前主验收链为 82/82**：
`BACKEND=cpu VERIFY=1 bash scripts/build_backend.sh`。

本轮不是继续加断言数量，而是**抓出并修掉三个会让目标机出问题的真缺陷**。

### Bug 1（结构性回归）：`.cu` 被我上一轮改名成 `.cpp`

R41 把 `mixer_stream_cuda.cu` / `srf_stream_cuda.cu` 改成 `*_device.cpp` 时，
只考虑了「源码内容可移植」，**没考虑 PyTorch `cpp_extension.load()` 按文件后缀
分派编译器**：`.cpp` 交给 g++，`.cu` 才交给 nvcc；ROCm / 海光 DTK 下 `.cu`
由 hipcc 接管。设备源码含 `__global__` / `<<<>>>` / `__shared__` / `threadIdx`，
用 g++ 编译必然失败 —— 而 `ops/*_stream.py` 的 `_build()` 会 catch 异常后
保守降级，**在 GPU / DCU 机器上融合热路径会静默不可用**。

修复：
- 两个设备源码改回 `.cu` 后缀（`mixer_stream_device.cu` / `srf_stream_device.cu`），
  内容仍是可移植的 `device_runtime.h` + `sc_block_reduce`；
- `ops/*_stream.py` 的 `sources` 指向 `.cu` 并加 `endswith(".cu")` 守卫；
- 保留 `torch.cuda.is_available()` 判定并补注释：DTK 把 DCU 暴露成
  `device.type=="cuda"`，该分支在海光机器上同样命中；
- 新增 **V9 编译分派静态检查**：设备源码必须是 `.cu`、含启动语法与可移植头、
  所有 `.cpp` 不得残留 `__global__`、`*_ext.cpp` 的 BUILD_DEVICE 宏与
  `is_cuda()` 分发齐全、`device_runtime.h` 双工具链分支齐全。

### Bug 2：空块 `seq==0` 整数除零（SIGFPE）

参考后端 5 处把 batch 维算成 `sc_numel(ush,ur) / (seq * D)`；当
`T==0` / `C==0` / `L==0`（空块）时 `seq*D == 0`，**整数除零 → 子进程 exit -8**。
分块扫描在流式推理里完全可能遇到空块（末尾对齐、空 batch、回滚到 chunk 边界）。

修复：
- 5 处 B 一律改为直接读 `ush[0]`（ABI_SPEC 的 u 固定 `(B,seq,D)` 三维，
  `ush[0]` 就是 B，合法输入下与旧式逐位相同）；
- `chunked_iir_scan` / `evidence_gate_chunk` 加 `C==0` 早退：
  IIR 终态逐位等于初态、evidence 能量初值原样带回；
- `spectral_causal_conv` / `causal_depthwise_conv` 空块返回 0；
- **E7 把这四条钉成回归测试**，报告里明写「修复前子进程 exit -8」。

### Bug 3：`adamw_frozen_mask(step=0)` 静默产出 inf

`bc1 = 1 - beta1^0 = 0` → `mnew/bc1` 得 inf/NaN，但函数仍返回 0（成功）。
契约里 step 是 1-based bias-correction 步数，step<1 属于调用方错误，
应显式报错而非静默污染参数。修复：`step < 1` 返回错误码 **3**，
由 `backend_bridge.CtypesBackendAdapter` 转成带算子名的 RuntimeError；E8 验 `rc==3`。

### 新增：边界/鲁棒性套件 14 项（V10）

`scripts/validate_backend_edges.py`，纯 numpy + ctypes：

| | 项 | 实测 |
|---|---|---|
| E1 | **P0-bf16-accum**：bf16 输入 / fp32 累加 vs fp64 真值 ≤1e-2，纯 bf16 累加必须超容差 | `0.000e+00` / `9.022e-01` |
| E2 | **L=4096** FFT↔IIR 双形式（把 H3 从 T=14 推到 CI profile 规模） | `2.384e-07` < 4e-5，误差不随 T 增长 |
| E3 | IIR **5 段随机切分**携带，输出与终态逐位一致 | `0.0`，切点 `[0,9,13,14,22,23]` |
| E4 | evidence **5 段**携带 ≡ parallel | `0.0` |
| E5 | K=1 / `conv_buf=nullptr` 退化深度卷积 | `0.0`，`new_buf_len=0` |
| E6 | `ce_loss` 全 -100 → NaN（契约语义）、D=1 rmsnorm | 通过 |
| E7 | **空块回归**（4 条，见 Bug 2） | 通过 |
| E8 | adamw step<1 → `rc=3`（见 Bug 3） | 通过 |
| E9 | 参考后端 `-Wall -Wextra -Wpedantic` **零告警**编译 | 0 字符输出 |
| E10 | 全零输入产出有限值（无 NaN/Inf） | 通过 |

E1 的纯 bf16 误差在本构造下是 90.2%（大数吃小数，累加几乎停滞），
契约文档在另一构造下记 ~9% —— 量级不同但都远超 1e-2 容差，
如实登记，不包装成"复现了 9%"。

### 新增：SRF CPU 参考热路径 smoke（V9 真编译真跑）

`csrc/test_srf_stream.cpp`（纯 host，无需 torch/GPU/DTK）编译成可执行文件真跑：
6 步输出/状态/能量/conv_buf 全有限、复数状态被原地推进、energy 单调不减、
**同初态重放逐位一致**、四门全关可跑、K=1 无 buf 可跑。
原有的 `test_mixer_stream.cpp`（独立 reference 交叉验证）也一并接入 V9。

> 测试自身也修了一个坑：首版 smoke 两次重放共用同一个 `std::mt19937`，
> 随机数被消耗导致两次**输入不同**，误判成"实现不确定"。改用局部固定种子后
> 6/6 PASS。留档是因为这类"测试假红"很容易被误当成架构缺陷。

### 仍须目标机（不因 82/82 全绿而抹掉）

- V9 验证的是**编译器分派的文件/宏事实**与**纯 host CPU 参考路径**，
  不是 nvcc / hipcc 真的编出了设备二进制。
- 全部数值项验的是 **fp32 CPU 参考后端自身**；海光 BW1000 DCU 上的
  HSACO 编译、wavefront=64 归约实跑、9 项 `conformance_runner` 对照
  torch oracle、arch 优化、RCCL 多卡、性能等价 —— 仍按
  `backend_acceptance_plan("hip_dcu")` 在目标机完成。
- `hipify` 不覆盖内联 PTX / NVIDIA 专有库扩展 / 部分 launch_bounds 语义；
  本项目 kernel 未用这些特性，但不等于目标机零工作量。
