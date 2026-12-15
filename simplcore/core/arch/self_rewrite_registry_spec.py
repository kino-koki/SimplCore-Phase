"""registry WIRING SPEC for BoundedSelfRewrite.

IMPORTANT: this is a SPEC, not a patch.  Nothing in this file modifies an
existing source line.  ``landed`` is always False; a maintenance-side PR must
apply the described edits.

Why this is NOT a mixer registration
------------------------------------
``simplcore/core/arch/registry.py`` is the single source of truth for *mixer
kinds*: every entry must provide ``init_state`` / ``step`` (O(1) streaming),
and ``purity.assert_registry_pure()`` walks the registry asserting no
attention class.  ``BoundedSelfRewrite`` is a RULE-VERSION LEDGER over theta,
not a sequence mixer: it edits named tensors between sessions, has no
per-token step, and must never appear in ``mixer_kinds()`` or
``_MIXER_CLASS_PATHS``.  Registering it as a mixer would be a category error
and would silently break the parameter-budget formula in
``config.analytic_params()``.

The correct wiring is three opt-in attachment points, all default-OFF.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[3]   # .../simplcore/core/arch -> repo

# ---------------------------------------------------------------------------
# 1) The spec, as PURE DATA.  No import of simplcore, no executable patch.
# ---------------------------------------------------------------------------
REGISTRY_SPEC: dict = {
    "module": "simplcore/core/arch/bounded_self_rewrite.py",
    "class": "BoundedSelfRewrite",
    "not_a_mixer": True,
    "must_not_appear_in": [
        "simplcore/core/arch/registry.py::_register_builtin",
        "simplcore/core/arch/registry.py::_MIXER_CLASS_PATHS",
        "simplcore/core/arch/registry.py::mixer_kinds",
        "config.analytic_params() mixer-family branches",
    ],
    "attachment_points": [
        {
            "id": "A",
            "file": "simplcore/core/model/config.py",
            "anchor": "@dataclass\nclass GateConfig:",
            "edit": (
                "add a frozen dataclass ``SelfRewriteConfig`` with "
                "``enabled: bool = False``, ``primitive_space_size: int = 6``, "
                "``graded_keys: tuple = ()``; add an optional field "
                "``self_rewrite: SelfRewriteConfig`` to ``SimplCoreConfig`` "
                "with ``field(default_factory=SelfRewriteConfig)``; in "
                "``validate()`` require ``graded_keys`` non-empty when "
                "``enabled`` is True.  Default-OFF keeps C(σ) unchanged."
            ),
        },
        {
            "id": "B",
            "file": "simplcore/core/model/model.py",
            "anchor": "class SimplCoreBlock",
            "edit": (
                "add ``attach_self_rewrite(self, ledger)`` which stores the "
                "ledger and calls ``ledger.attach(self.mixer)``; the hook is "
                "stateless-with-respect-to-V/P/F/B and cannot reach the "
                "verifier or the primitive space.  No per-token path change."
            ),
        },
        {
            "id": "C",
            "file": "simplcore/core/arch/__init__.py",
            "anchor": '__all__ = [',
            "edit": (
                "add ``\"BoundedSelfRewrite\"`` to ``__all__`` and extend "
                "``__getattr__`` with a lazy import of "
                "``bounded_self_rewrite`` (keeps config free of the tensor "
                "library)."
            ),
        },
    ],
    "invariants": {
        "default_off": True,
        "c_predicates_unchanged": True,
        "psi_domain_unchanged": True,
        "theta_bytes_independent_of_L": True,
        "zero_attention_identifiers": True,
        "registry_purity_unaffected": True,
    },
    "landed": False,
    "status": "SPEC_VERIFIED_NOT_LANDED",
}


# ---------------------------------------------------------------------------
# 2) Static verification: every anchor must exist VERBATIM in real HEAD.
# ---------------------------------------------------------------------------
def _head_text(rel: str) -> str:
    r = subprocess.run(
        ["git", "-c", "safe.directory=*", "show", f"HEAD:{rel}"],
        cwd=str(ROOT), capture_output=True, text=True,
        errors="replace", timeout=60)
    return r.stdout


def verify_against_head() -> dict:
    """Check patch CONTEXT against HEAD without applying anything.

    A missing anchor means the spec drifted from the real source; that is
    reported, never papered over.  This is context verification, NOT a
    compilation or integration test (earlier results landing still needs the maintenance
    PR + full-chain re-run).
    """
    rows = []
    for ap in REGISTRY_SPEC["attachment_points"]:
        text = _head_text(ap["file"])
        rows.append({
            "id": ap["id"], "file": ap["file"],
            "head_bytes": len(text),
            "anchor": ap["anchor"],
            "anchor_found": bool(text) and ap["anchor"] in text,
        })
    # Also assert the spec's "must not appear" list naming real symbols.
    reg = _head_text("simplcore/core/arch/registry.py")
    purity_ok = all(k in reg for k in ("_register_builtin",
                                       "_MIXER_CLASS_PATHS",
                                       "def mixer_kinds"))
    return {
        "format": "R69_B8_CONTEXT_VERIFY",
        "status": ("SPEC_CONTEXT_VERIFIED" if
                   all(r["anchor_found"] for r in rows) and purity_ok
                   else "SPEC_CONTEXT_DRIFT"),
        "rows": rows,
        "registry_symbols_present": purity_ok,
        "not_a_mixer": REGISTRY_SPEC["not_a_mixer"],
        "landed": False,
        "b8_status": REGISTRY_SPEC["status"],
        "limitation": ("上下文逐字匹配 ≠ 已接线；不改既有源码一行，"
                       "不编译、不跑全链、不声明 registry 已注册"),
    }
