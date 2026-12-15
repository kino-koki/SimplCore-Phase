#!/usr/bin/env bash
# SimplCore 设备后端构建入口 —— 不绑定任何具体加速卡型号。
#
# 用法:
#   BACKEND=cpu bash scripts/build_backend.sh                 # 真编译 CPU 参考后端
#   BACKEND=cpu VERIFY=1 bash scripts/build_backend.sh        # 编译 + 226 项稳定快照（V32/V33/V34/V35/V36/V37/V38/V39/V40/V41/V42/V43/V44/V45/V46/V47/V48/V49/V50 已接入，脚本口径 250 + V35/V36/V37/V38/V39/V40/V41/V42/V43/V44/V45/V46/V47/V48/V49/V50 项；干净 HEAD 冷启动见 G13 / docs/R66_G13_CHAIN_REPRO.json 与 R75 / docs/R75_COLDSTART.json）（V22/V25/V26/V27/V28/V29/V30/V31 需 CPU torch；V1–V21/V23/V24/V32 零 torch）（含全 14 算子 / 边界 / 编译分派 / L2 记忆）
#   BACKEND=cuda|hip bash scripts/build_backend.sh            # 打印目标机可执行命令
#   bash scripts/build_backend.sh --verify                    # 只跑本地验收
#
# 诚实纪律：无 nvcc / hipcc / torch 时，cuda|hip 分支明确输出 SKIPPED_ON_HOST，
# **不假装编译成功**；设备二进制与 DCU 实跑必须在目标机完成。
set -euo pipefail
BACKEND="${BACKEND:-cpu}"
VERIFY="${VERIFY:-0}"
if [[ "${1:-}" == "--verify" ]]; then VERIFY=1; fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${SC_BUILD_OUT:-$ROOT/build/backend}"
mkdir -p "$OUT"

run_verify() {
  echo "[verify] python3 scripts/validate_backend.py --so "$OUT/libsc_ref.so""
  python3 "$ROOT/scripts/validate_backend.py" --so "$OUT/libsc_ref.so"
}

case "$BACKEND" in
  cpu)
    echo "[cpu] 编译 fp32 CPU 参考后端（数值 oracle）"
    # -ffp-contract=off 是契约 P0-chunked-carry 的硬要求：禁止 FMA 收缩，
    # 否则分块扫描 vs 整段扫描无法逐位一致。上一版脚本漏了此参数，本轮修正。
    "${CC:-cc}" -std=c99 -O2 -ffp-contract=off -fPIC -shared \
      "$ROOT/simplcore/csrc/sc_ref_backend.c" -lm -o "$OUT/libsc_ref.so"
    echo "[cpu] OK -> $OUT/libsc_ref.so"
    if [[ "$VERIFY" == "1" ]]; then run_verify; fi
    ;;
  cuda|hip)
    if [[ "$BACKEND" == "cuda" ]]; then BIN=nvcc; else BIN=hipcc; fi
    echo "[$BACKEND] 设备源码: simplcore/csrc/{mixer,srf}_stream_device.cpp"
    echo "[$BACKEND] 可移植头: simplcore/csrc/device_runtime.h (warpSize 运行时自适应)"
    echo "[$BACKEND] 目标机完整命令:"
    echo "    export SC_BACKEND=$BACKEND"
    if [[ "$BACKEND" == "cuda" ]]; then
      echo "    nvcc -O3 -arch=\${SC_DEVICE_ARCH:-native} -DMIXER_STREAM_BUILD_DEVICE \\"
      echo "         -I\$(python -c 'import torch;print(torch.utils.cpp_extension.include_paths())') \\"
      echo "         -c simplcore/csrc/mixer_stream_device.cu -o mixer_stream_device.o"
    else
      echo "    hipcc -O3 --offload-arch=\${SC_DEVICE_ARCH:-gfx936} -DMIXER_STREAM_BUILD_DEVICE \\"
      echo "          -I/opt/dtk/include -c simplcore/csrc/mixer_stream_device.cu -o mixer_stream_device.o"
      echo "    # DTK 路径通常是 /opt/dtk，不是社区 ROCm 的 /opt/rocm"
    fi
    echo "    python -m simplcore.core.backend_contract   # 16-op 契约 + 一致性清单"
    echo "    python -m simplcore.core.conformance_runner --adapter <your.adapter:Class>"
    if command -v "$BIN" >/dev/null 2>&1; then
      echo "[$BACKEND] 检测到 $BIN；但本脚本不代替 PyTorch C++ 扩展链接（需 torch 头文件）。"
      echo "[$BACKEND] STATUS=SKIPPED_ON_HOST（设备链接与实跑在目标机验收）"
    else
      echo "[$BACKEND] $BIN 不在 PATH。STATUS=SKIPPED_ON_HOST（不假装编译成功）"
    fi
    if [[ "$VERIFY" == "1" ]]; then echo "[verify] 设备侧跳过，仅跑本地可判定项"; python3 "$ROOT/scripts/validate_backend.py" --so "$OUT/libsc_ref.so" || true; fi
    ;;
  *) echo "unknown BACKEND=$BACKEND (cpu|cuda|hip)" >&2; exit 2 ;;
esac
echo "[done] $BACKEND -> $OUT"
