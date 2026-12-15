"""simplcore.core.backend 子包（0.1-α 结构化拆分）。"""

# 设备后端探测（部署期决定，不绑定具体加速卡）
from .device_portability import BackendKind, DeviceInfo, probe_backend, describe  # noqa: E402

# Explicit public API (hygiene).
__all__ = ["BackendKind", "DeviceInfo", "probe_backend", "describe"]
