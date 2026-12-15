"""SimplCore architecture implementations.

The research candidate is loaded lazily so importing lightweight configuration
and registry modules does not pull in PyTorch.
"""

__all__ = [
    "FluxLedgerBlock",
    "FluxLedgerMixer",
    "FluxLedgerState",
    "SimplCoreFluxLanguageModel",
    "BoundedSelfRewrite",
]


def __getattr__(name: str):
    # the rule-version ledger is NOT a flux_ledger symbol.
    if name == "BoundedSelfRewrite":
        from . import bounded_self_rewrite
        return getattr(bounded_self_rewrite, name)
    if name in __all__:
        from . import flux_ledger
        return getattr(flux_ledger, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
