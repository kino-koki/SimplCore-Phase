# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""设备后端探测：把「用哪个后端」从架构里拿掉，交给部署期决定。

设计纪律
--------
1. **不 import torch**。海光 DCU 在 DTK 的 torch fork 里以 ``device.type == "cuda"``
   形态暴露，因此「是不是 DCU」不能靠 ``torch.cuda`` 判断；本模块按厂商工具链
   与环境变量探测，避免把某一张卡写进架构。
2. **不写死 arch / 显存 / 束宽常量**。``warp_size`` 只给提示值，kernel 内部一律
   使用设备内建变量 ``warpSize``（见 ``csrc/device_runtime.h``）。
3. 探测失败一律回退 ``CPU_REF``，不抛异常、不假装设备已就绪。

优先级：显式 ``SIMPLCORE_BACKEND`` > DTK/DCU 工具链 > CUDA 工具链 > CPU 参考。
"""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, asdict
from enum import Enum
from typing import Optional

__all__ = ["BackendKind", "DeviceInfo", "probe_backend", "warp_hint", "describe"]


class BackendKind(str, Enum):
    CPU_REF = "cpu_ref"
    CUDA = "cuda"
    HIP_DCU = "hip_dcu"          # 海光 DTK / DCU（含 BW1000）


@dataclass(frozen=True)
class DeviceInfo:
    backend: BackendKind
    compiler: str
    toolkit_root: Optional[str]
    warp_hint: int
    probe_evidence: str
    explicit_override: bool = False

    def as_dict(self) -> dict:
        return {**asdict(self), "backend": self.backend.value}


def _has(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def _hy_smi() -> bool:
    """hy-smi 只在 DCU 容器内存在；宿主机查不到不等于设备没就绪。"""
    if not _has("hy-smi"):
        return False
    try:
        r = subprocess.run(["hy-smi", "--showproductname"], capture_output=True,
                           text=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


def _dtk_root() -> Optional[str]:
    for k in ("DTK_HOME", "ROCM_PATH", "HSA_PATH"):
        v = os.environ.get(k)
        if v and ("dtk" in v.lower() or os.path.isdir(os.path.join(v, "bin", "hipcc"))):
            return v
    for v in ("/opt/dtk", "/opt/rocm"):
        if os.path.isdir(v) and (os.path.isfile(os.path.join(v, "bin", "hipcc"))
                                 or os.path.isdir(os.path.join(v, "hip"))):
            return v
    return None


def probe_backend() -> DeviceInfo:
    override = os.environ.get("SIMPLCORE_BACKEND", "").strip().lower()
    if override:
        m = {"cpu": BackendKind.CPU_REF, "cpu_ref": BackendKind.CPU_REF,
             "cuda": BackendKind.CUDA, "nvcc": BackendKind.CUDA,
             "hip": BackendKind.HIP_DCU, "dcu": BackendKind.HIP_DCU,
             "hip_dcu": BackendKind.HIP_DCU}
        if override in m:
            k = m[override]
            return DeviceInfo(k, {"cpu_ref": "cc", "cuda": "nvcc",
                                  "hip_dcu": "hipcc"}[k.value],
                              _dtk_root() if k is BackendKind.HIP_DCU else None,
                              warp_hint(k), "SIMPLCORE_BACKEND=" + override, True)

    # DCU 优先：DTK 的 torch fork 会把设备报成 cuda，不能先判 nvidia-smi
    root = _dtk_root()
    if _hy_smi() or (root and os.path.basename(root.rstrip("/")).lower().startswith("dtk")) \
            or _has("hipcc") or os.environ.get("DCU_VISIBLE_DEVICES") is not None:
        return DeviceInfo(BackendKind.HIP_DCU, "hipcc", root, 64,
                          "hy-smi / hipcc / DTK 工具链命中（DCU 以 cuda 形态暴露，"
                          "故不依赖 device.type 判定）")

    if _has("nvcc") or _has("nvidia-smi") or os.environ.get("CUDA_HOME"):
        return DeviceInfo(BackendKind.CUDA, "nvcc", os.environ.get("CUDA_HOME"), 32,
                          "nvcc / nvidia-smi / CUDA_HOME 命中")

    return DeviceInfo(BackendKind.CPU_REF, "cc", None, 32,
                      "未探测到设备工具链，回退 fp32 CPU 参考后端")


def warp_hint(kind: BackendKind) -> int:
    """只给提示值；kernel 必须用设备内建变量 warpSize，禁止把它当常量。"""
    return 64 if kind is BackendKind.HIP_DCU else 32


def describe(info: Optional[DeviceInfo] = None) -> str:
    i = info or probe_backend()
    return (f"backend={i.backend.value} compiler={i.compiler} "
            f"warp_hint={i.warp_hint} toolkit={i.toolkit_root or '-'} "
            f"evidence={i.probe_evidence}")


if __name__ == "__main__":
    print(describe())
