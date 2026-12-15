"""HuggingFace AutoConfig-compatible wrapper for SimplCore.

`config.json` written by convert.py has model_type="simplcore" and auto_map
pointing here and to modeling_simplcore.py, so a converted directory can be
loaded with the standard HF entry points once `trust_remote_code=True` is set.
"""
from __future__ import annotations

try:
    from transformers import PretrainedConfig as _Base
except ImportError:                                   # numpy-only environments
    class _Base:                                      # pragma: no cover
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

        def to_dict(self):
            return dict(self.__dict__)


class SimplCoreConfig(_Base):
    model_type = "simplcore"

    def __init__(self, **kwargs):
        kwargs.pop("model_type", None)
        super().__init__(**kwargs)
        self.model_type = "simplcore"

    def to_sc_config(self):
        """Return the real dataclass used by the functional model."""
        from .config import SimplCoreConfig as SC
        d = self.to_dict() if hasattr(self, "to_dict") else dict(self.__dict__)
        return SC.from_dict(d)


__all__ = ["SimplCoreConfig"]
