"""Core SimplCore components.

Package marker for the SimplCore test namespace; no public API is re-exported here.
"""
import os


__author__ = "青奈科技青小团团队"
__version__ = "0.1-α"
PROJECT_SUMMARY = "SimplCore: a research prototype for attention-free sequence modeling."

__all__ = [
    "__author__",
    "__version__",
    "PROJECT_SUMMARY",
    "cache_root",
    "report_environment",
]


def cache_root() -> str:
    """缓存根目录：默认平台用户缓存，可用 ``SIMPLCORE_CACHE_ROOT`` 覆盖。

    这里不写死任何盘符——早期 ``_cache_env`` 会把 ``E:\\SimplCore\\cache``
    当根目录，在非 Windows 机器上变成一个非法路径并把临时文件塞进仓库。
    """
    root = os.environ.get("SIMPLCORE_CACHE_ROOT")
    if root:
        return os.path.abspath(os.path.expanduser(root))
    return os.path.join(os.path.expanduser("~"), ".cache", "simplcore")


def report_environment() -> dict[str, object]:
    """收集最小开发诊断信息，便于快速确认本机环境。"""
    info: dict[str, object] = {
        "project": "SimplCore",
        "version": __version__,
        "author": __author__,
        "cache_root": cache_root(),
    }

    try:
        import numpy as np
        info["numpy_version"] = np.__version__
    except Exception as exc:  # pragma: no cover - does not affect import path
        info["numpy_error"] = str(exc)

    try:
        import torch
        info["torch_version"] = torch.__version__
    except Exception as exc:  # pragma: no cover - does not affect import path
        info["torch_error"] = str(exc)

    return info

