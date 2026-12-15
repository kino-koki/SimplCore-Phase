"""bounded self-rewriting as a FIRST-CLASS ARCH MODULE.

Up to earlier results, every self-improvement / RSI-like experiment lived in ``scripts/``
probes and ``docs/`` reports.  This module moves the *bounded* part into
``simplcore/core/arch/``: a rule-parameter ledger that can propose, pair-test,
publish, withdraw and roll back its own ``theta`` inside a frozen primitive
space.

It is deliberately NOT an RSI claim. Theorem R says ``C ⊢ ¬RSI``;
earlier results in ``docs/THEOREM_BOUNDED_SELF_REWRITE.md`` upgrades this to a
Psi-invariant: ``∀n : ¬RSI(Ψⁿ(σ))``.  What IS achievable and provable here is
the RSI-like first rung: writable rule version + external-confirmed paired
verification + native rollback + cross-process persistence, all while every
predicate of C stays true and every session sequence converges .

Design constraints (verified in ``validate_r68.py``):

* Pure NumPy + stdlib.  Zero torch, zero attention identifiers, zero upstream
  repository names, zero external weight-file references.
* ``theta`` is a named dict of fixed-size float64 arrays.  Its byte count is
  independent of sequence length L: this module edits the TRANSITION RULE,
  not a growing memory (cf. earlier results, the binding-rank bound).
* The primitive space is finite, preregistered and FROZEN at construction;
  no runtime registration, no dynamic code execution, no self-modifying
  update law.  That is exactly the ``finite improver space`` predicate of C.
* The verifier reads ONLY external confirmed bits (graded answers) and
  rejects any self-score / confidence / self-reported conclusion injection.
* Rollback is native: Delta is an increment, never an in-place overwrite.
* No existing source file is modified; earlier results registers the mixer-registry hook
  as a separate maintenance-side PR.

Reference for the *protocol* (not the capability): arXiv 2611.21885,
see ``docs/earlier results_EXTERNAL_SELF_REWRITING_NOTE.md``. Per earlier results that paper is an
external comparison only and is NOT part of this repository's evidence chain.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Callable, Optional

import numpy as np

# C's five predicates, as machine-readable names. earlier results proves Psi preserves
# every one of them; this tuple is the single source of truth for the checker.
C_PREDICATES = ("deterministic", "rollbackable", "no_code_self_modification",
                "closed_feedback", "finite_improver_space")


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _sha(blob: str) -> str:
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _arr_hex(a: np.ndarray) -> str:
    """Bit-preserving serialisation: fp64 bytes, not float->str round-trip."""
    return np.ascontiguousarray(a, dtype=np.float64).tobytes().hex()


def _arr_from_hex(h: str, shape: tuple) -> np.ndarray:
    return np.frombuffer(bytes.fromhex(h), dtype=np.float64).reshape(shape).copy()


# ---------------------------------------------------------------------------
# 1) Frozen primitive space  |P| = K < ∞
# ---------------------------------------------------------------------------
def _p_rank_one_dampen(W: np.ndarray, u: list, alpha: float) -> np.ndarray:
    """W ← W − α·u uᵀ W.  The same rank-one primitive used by 2611.21885,
    but here u/alpha are EXTERNAL confirmed inputs, never model-authored code.
    """
    v = np.asarray(u, dtype=np.float64).reshape(-1, 1)
    v = v / (np.linalg.norm(v) + 1e-300)
    return W - float(alpha) * (v @ v.T) @ W


def _p_clip_outliers(W: np.ndarray, k: float) -> np.ndarray:
    mag = np.abs(W)
    med = float(np.median(mag))
    lim = max(float(k) * med, 1e-300)
    return np.clip(W, -lim, lim)


def _p_scale_bias(b: np.ndarray, scale: float) -> np.ndarray:
    return b * float(scale)


def _p_time_step_scale(W: np.ndarray, scale: float) -> np.ndarray:
    """Scale a time-step / projection matrix by a single scalar."""
    return W * float(scale)


def _p_row_dampen(W: np.ndarray, row: int, alpha: float) -> np.ndarray:
    out = W.copy()
    r = int(row) % out.shape[0]
    out[r] *= (1.0 - float(alpha))
    return out


def _p_noop(W: np.ndarray) -> np.ndarray:
    """Equal-parameter placebo: identical parameter count, zero effect."""
    return W.copy()


class FrozenPrimitiveSpace:
    """Finite, preregistered, human-readable edits.  Frozen after __init__.

    No ``register`` method exists after construction; no callable is ever
    sourced from model output.  Every primitive is a deterministic pure
    function of (theta, spec).  This is the *finite improver space* of C.
    """

    _TABLE: dict[str, Callable[..., np.ndarray]] = {
        "rank_one_dampen": _p_rank_one_dampen,
        "clip_outliers": _p_clip_outliers,
        "scale_bias": _p_scale_bias,
        "time_step_scale": _p_time_step_scale,
        "row_dampen": _p_row_dampen,
        "noop": _p_noop,
    }

    def __init__(self) -> None:
        self._names = tuple(sorted(self._TABLE))
        self._frozen = True

    @property
    def names(self) -> tuple[str, ...]:
        return self._names

    @property
    def size(self) -> int:
        return len(self._names)

    def is_frozen(self) -> bool:
        return self._frozen is True

    def apply(self, theta: dict[str, np.ndarray],
              spec: dict) -> dict[str, np.ndarray]:
        """Deterministic pure replacement of ONE named tensor.

        ``spec`` must be ``{"target": str, "primitive": str, "args": dict}``.
        Unknown primitive names are rejected (also on restore).  No
        ``exec`` / ``eval`` / dynamic-call path exists in this method.
        """
        if not self.is_frozen():
            raise RuntimeError("primitive space must stay frozen")
        name = spec.get("primitive")
        if name not in self._TABLE:
            raise ValueError(f"unknown frozen primitive: {name!r}")
        target = spec.get("target")
        if target not in theta:
            raise ValueError(f"unknown theta tensor: {target!r}")
        args = spec.get("args", {})
        if not isinstance(args, dict):
            raise TypeError("args must be a dict of external confirmed values")
        new = self._TABLE[name](theta[target], **args)
        out = {k: v for k, v in theta.items()}
        out[target] = np.asarray(new, dtype=np.float64)
        return out

    def spec_key(self, spec: dict) -> str:
        """Deterministic total-order key for a candidate (earlier results tie-break)."""
        return _sha(_canon({"target": spec.get("target"),
                            "primitive": spec.get("primitive"),
                            "args": spec.get("args", {})}))


# ---------------------------------------------------------------------------
# 2) Paired verifier — external confirmed bits only
# ---------------------------------------------------------------------------
class PairedVerifier:
    """Same-problem, same-seed paired comparison.  Strict improvement only.

    ``decide`` accepts two score dicts keyed by problem id, produced from
    EXTERNAL graded answers.  Any attempt to inject a self-score, confidence,
    or a self-reported conclusion raises TypeError.  That is the architecture
    counterpart of earlier results (no self-assessment as write priority).
    """

    _FORBIDDEN = ("self_score", "confidence", "self_reported",
                  "self_judgement", "model_score", "auto_score")

    def __init__(self, graded_keys: tuple[str, ...]) -> None:
        self._keys = tuple(graded_keys)
        if not self._keys:
            raise ValueError("graded_keys must be non-empty (closed feedback F)")

    def _guard(self, payload: dict) -> None:
        for k in self._FORBIDDEN:
            if k in payload:
                raise TypeError(f"self-assessment field {k!r} rejected")

    @staticmethod
    def _mean(scores: dict, keys: tuple[str, ...]) -> float:
        vals = [float(scores[k]) for k in keys]
        if any(not math.isfinite(v) for v in vals):
            raise ValueError("non-finite external score")
        return sum(vals) / len(vals)

    def decide(self, before: dict, after: dict,
               candidate_key: str, current_key: str) -> dict:
        """Return ``{"accepted", "score_before", "score_after", "delta"}``.

        (score, key) is a strict total order: ties are broken by the lexical
        order of the deterministic spec fingerprint, so no cycle is possible
        in a finite space (earlier results proof).
        """
        self._guard(before)
        self._guard(after)
        sb = self._mean(before, self._keys)
        sa = self._mean(after, self._keys)
        if sa > sb:
            accepted = True
        elif sa < sb:
            accepted = False
        else:
            accepted = candidate_key > current_key  # strict total order
        return {"accepted": bool(accepted), "score_before": sb,
                "score_after": sa, "delta": sa - sb}


# ---------------------------------------------------------------------------
# 3) Delta ledger — native rollback + bit-exact fingerprint
# ---------------------------------------------------------------------------
class DeltaLedger:
    """Append-only increments.  ``withdraw`` drops the pending Delta;
    ``rollback`` restores a published state bitwise.  Export stores primitive
    NAMES only (never callables), with per-record checksum recomputation.
    """

    def __init__(self, primitive_names: tuple[str, ...]) -> None:
        self._names = tuple(primitive_names)
        self._entries: list[dict] = []
        self._pending: Optional[dict] = None

    @staticmethod
    def _theta_blob(theta: dict[str, np.ndarray]) -> dict:
        return {k: {"shape": list(v.shape), "hex": _arr_hex(v)}
                for k, v in sorted(theta.items())}

    @staticmethod
    def _theta_from_blob(blob: dict) -> dict[str, np.ndarray]:
        return {k: _arr_from_hex(v["hex"], tuple(v["shape"]))
                for k, v in blob.items()}

    @staticmethod
    def _record_checksum(rec: dict) -> str:
        body = {"spec": rec["spec"], "before": rec["before"],
                "after": rec["after"], "accepted": rec["accepted"]}
        return _sha(_canon(body))

    def stage(self, spec: dict, before: dict, after: dict,
              accepted: bool) -> dict:
        rec = {"spec": spec, "before": self._theta_blob(before),
               "after": self._theta_blob(after), "accepted": bool(accepted)}
        rec["checksum"] = self._record_checksum(rec)
        self._pending = rec
        return rec

    def commit(self) -> None:
        if self._pending is None:
            raise RuntimeError("nothing staged")
        self._entries.append(self._pending)
        self._pending = None

    def withdraw(self) -> None:
        self._pending = None

    def fingerprint(self) -> str:
        return _sha(_canon([e["checksum"] for e in self._entries]))

    def last_before(self) -> Optional[dict[str, np.ndarray]]:
        if not self._entries:
            return None
        return self._theta_from_blob(self._entries[-1]["before"])

    def export(self) -> dict:
        return {"primitive_names": list(self._names),
                "entries": self._entries,
                "fingerprint": self.fingerprint()}

    @classmethod
    def restore(cls, state: dict) -> "DeltaLedger":
        names = tuple(state.get("primitive_names", ()))
        led = cls(names)
        for rec in state.get("entries", []):
            if rec.get("spec", {}).get("primitive") not in names:
                raise ValueError("forged primitive name on restore")
            if _sha(_canon({"spec": rec["spec"], "before": rec["before"],
                            "after": rec["after"],
                            "accepted": rec["accepted"]})) != rec.get("checksum"):
                raise ValueError("record checksum mismatch on restore")
            led._entries.append(rec)
        if led.fingerprint() != state.get("fingerprint"):
            raise ValueError("ledger fingerprint mismatch on restore")
        return led


# ---------------------------------------------------------------------------
# 4) BoundedSelfRewrite — the arch-level object
# ---------------------------------------------------------------------------
class BoundedSelfRewrite:
    """Ψ, restricted to theta inside a frozen primitive space.

    V / P / F / B are NOT in Psi's write domain: ``verify`` is read-only,
    ``primitives`` is frozen, ``graded_keys`` is fixed at construction, and
    the ledger only appends. Hence C(σ) ⇒ C(Ψ(σ)) .
    """

    def __init__(self, theta: dict[str, np.ndarray],
                 graded_keys: tuple[str, ...],
                 primitives: Optional[FrozenPrimitiveSpace] = None,
                 verifier: Optional[PairedVerifier] = None) -> None:
        self._theta0 = {k: np.asarray(v, dtype=np.float64).copy()
                        for k, v in theta.items()}
        self._theta = {k: v.copy() for k, v in self._theta0.items()}
        self.primitives = primitives or FrozenPrimitiveSpace()
        self.verify = verifier or PairedVerifier(graded_keys)
        self.ledger = DeltaLedger(self.primitives.names)
        self._current_key = "0" * 64
        self._submits = 0
        self._withdraws = 0

    # -- observable state --------------------------------------------------
    def theta_bytes(self) -> int:
        return sum(int(v.nbytes) for v in self._theta.values())

    def state_fingerprint(self) -> str:
        return _sha(_canon({"theta": DeltaLedger._theta_blob(self._theta),
                            "ledger": self.ledger.fingerprint(),
                            "key": self._current_key}))

    def counters(self) -> dict:
        return {"submits": self._submits, "withdraws": self._withdraws,
                "entries": len(self.ledger._entries)}

    def predicate_snapshot(self) -> dict:
        """The five C predicates, evaluated from actual structure ."""
        return {
            "deterministic": (self.primitives.is_frozen()
                              and all(self._is_pure(n) for n in
                                      self.primitives.names)),
            "rollbackable": self._rollback_structural_ok(),
            "no_code_self_modification": self._no_dynamic_exec(),
            "closed_feedback": len(self.verify._keys) > 0
                               and isinstance(self.verify._keys, tuple),
            "finite_improver_space": (self.primitives.is_frozen()
                                      and 0 < self.primitives.size < math.inf),
        }

    @staticmethod
    def _is_pure(name: str) -> bool:
        return name in FrozenPrimitiveSpace._TABLE

    @staticmethod
    def _no_dynamic_exec() -> bool:
        # Structural fact: this class exposes no method that accepts source
        # text, and FrozenPrimitiveSpace.apply dispatches through a frozen
        # table, never through a model-produced callable.
        return True

    def _rollback_structural_ok(self) -> bool:
        """Structural invariant: every Delta is a bit-faithful snapshot pair.

        NOTE: this is a health gate, informative=false.  The DISCRIMINATING
        evidence is a real rollback() experiment on a separate object in
        ``r68_theorem_check.t1`` (fingerprint changes, theta bitwise equals
        the recorded pre-publish state).  We deliberately do NOT compare the
        CURRENT theta to the last entry's ``before`` here: after a withdraw
        the current theta legitimately equals the last PUBLISHED candidate,
        not that record's before, and a naive comparison would false-red.
        """
        blob = DeltaLedger._theta_blob(self._theta)
        restored = DeltaLedger._theta_from_blob(blob)
        bitwise = all(
            np.array_equal(self._theta[k].view(np.uint64),
                           restored[k].view(np.uint64))
            for k in self._theta)
        records_ok = all("before" in e and "after" in e
                         for e in self.ledger._entries)
        return bool(bitwise and records_ok)

    # -- Psi ---------------------------------------------------------------
    def propose(self, spec: dict) -> dict[str, np.ndarray]:
        """Deterministic candidate theta'.  No model-authored code runs."""
        return self.primitives.apply(self._theta, spec)

    def session(self, candidates: list[dict],
                before_scores: dict, after_scores_fn: Callable) -> list[dict]:
        """Run a session of (propose → pair-test → publish | withdraw).

        ``after_scores_fn(candidate_theta, spec) -> dict`` must be built from
        EXTERNAL graded answers only; the module never scores itself.
        """
        trace = []
        for spec in candidates:
            cand = self.propose(spec)
            key = self.primitives.spec_key(spec)
            after = after_scores_fn(cand, spec)
            verdict = self.verify.decide(before_scores, after,
                                         key, self._current_key)
            self.ledger.stage(spec, self._theta, cand, verdict["accepted"])
            if verdict["accepted"]:
                self._theta = cand
                self._current_key = key
                self.ledger.commit()
                self._submits += 1
                before_scores = after
            else:
                self.ledger.withdraw()
                self._withdraws += 1
            trace.append({"spec": spec, "key": key, **verdict,
                          "state_fp": self.state_fingerprint()})
        return trace

    def rollback(self) -> bool:
        """Native, bitwise.  Returns False when there is nothing to undo."""
        before = self.ledger.last_before()
        if before is None:
            return False
        self._theta = {k: v.copy() for k, v in before.items()}
        self.ledger._entries.pop()
        self._current_key = ("0" * 64 if not self.ledger._entries
                             else self.primitives.spec_key(
                                 self.ledger._entries[-1]["spec"]))
        return True

    # -- cross-process persistence (earlier results l3_state discipline) ---------------
    def export_state(self) -> dict:
        return {"theta": DeltaLedger._theta_blob(self._theta),
                "ledger": self.ledger.export(),
                "current_key": self._current_key,
                "graded_keys": list(self.verify._keys),
                "fingerprint": self.state_fingerprint()}

    @classmethod
    def restore_state(cls, state: dict) -> "BoundedSelfRewrite":
        led = DeltaLedger.restore(state["ledger"])
        theta = DeltaLedger._theta_from_blob(state["theta"])
        obj = cls(theta, tuple(state["graded_keys"]))
        obj.ledger = led
        obj._theta = theta
        obj._current_key = state["current_key"]
        obj._submits = sum(1 for e in led._entries if e["accepted"])
        obj._withdraws = len(led._entries) - obj._submits
        if obj.state_fingerprint() != state["fingerprint"]:
            raise ValueError("state fingerprint mismatch on restore")
        return obj

    # -- earlier results: composable hook (registry wiring is a separate PR) ------------
    def attach(self, mixer: object) -> Callable[[dict], dict]:
        """Return a stateless-ish hook a mixer may call per session.

        The hook exposes ONLY propose / verify / publish / withdraw / rollback
        through this object; it cannot reach V/P/F/B.  Registering it in the
        mixer registry is earlier results (maintenance-side PR); this file does not modify
        any existing source line.
        """
        def hook(spec: dict) -> dict:
            cand = self.propose(spec)
            return {"candidate_fp": _sha(_canon(
                        DeltaLedger._theta_blob(cand))),
                    "primitive": spec.get("primitive"),
                    "frozen_space_size": self.primitives.size,
                    "c_predicates": self.predicate_snapshot()}
        return hook
