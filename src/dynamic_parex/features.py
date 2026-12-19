"""Paper v0.3 faithful raw states, empirical quantile hinge features, and observable request history.

Exact alignment with `apee_paper_v03_dev/src/apee/features.py`:
  * Raw state per checkpoint: (z, u, r)
      z = -log10(max(1 - clamp(C, 0, 1), 1e-6))   if valid else 0.0
      u = tokens / budget
      r = uncapped consecutive valid answer matches immediately preceding current checkpoint
  * Expanded K1 feature map with L knots kappa = (k_1, ..., k_L):
      phi(z, u, r; kappa) = ([z]_+, [z - k_1]_+, ..., [z - k_L]_+, u, r)
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Protocol

import numpy as np

from .types import Checkpoint

EPS = 1e-6
Z_MAX = 6.0
BASE = ("z", "u", "r")
FEATURE_SETS = ("K1", "conf", "conf+prog", "conf+pers", "K1-rep")


class LeakageError(RuntimeError):
    """Raised when a policy inspects unrevealed checkpoints or private labels."""


class AnswerChecker(Protocol):
    def same(self, i: int, j: int) -> bool:
        """Return True iff revealed checkpoints i and j have equivalent answers."""


class MatrixChecker:
    """Checker backed by a recorded pairwise equivalence matrix E, strictly guarding revealed indices."""

    def __init__(self, E: np.ndarray):
        self._E = np.asarray(E, dtype=bool)
        self._revealed: set[int] = set()
        self.calls: int = 0

    def reveal(self, i: int) -> None:
        self._revealed.add(int(i))

    def same(self, i: int, j: int) -> bool:
        if i not in self._revealed or j not in self._revealed:
            raise LeakageError(f"checker queried unrevealed checkpoint ({i}, {j})")
        self.calls += 1
        return bool(self._E[i, j])


class FunctionChecker:
    """Checker over live answer strings using a supplied equivalence function."""

    def __init__(self, fn: Callable[[Optional[str], Optional[str]], bool]):
        self.fn = fn
        self.answers: Dict[int, Optional[str]] = {}
        self.calls: int = 0

    def reveal(self, i: int, answer: Optional[str]) -> None:
        self.answers[int(i)] = answer

    def same(self, i: int, j: int) -> bool:
        if i not in self.answers or j not in self.answers:
            raise LeakageError(f"checker queried unrevealed checkpoint ({i}, {j})")
        self.calls += 1
        a, b = self.answers[i], self.answers[j]
        if a is None or b is None:
            return False
        return bool(self.fn(a, b))


def zc_of(C: Optional[float], valid: bool) -> float:
    if not valid or C is None or not np.isfinite(C):
        return 0.0
    c_clamped = min(max(float(C), 0.0), 1.0)
    return -float(np.log10(max(1.0 - c_clamped, EPS)))


def base_row(cp: Checkpoint, run: int) -> np.ndarray:
    return np.array([zc_of(cp.confidence, cp.valid), cp.tokens / float(cp.budget), float(run)], dtype=float)


def feature_names(feature_set: str = "K1", n_knots: int = 3) -> tuple[str, ...]:
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"unknown feature_set: {feature_set}")
    if not isinstance(n_knots, (int, np.integer)) or n_knots < 0:
        raise ValueError("n_knots must be a nonnegative integer")
    names = ("z",) + tuple(f"h{j}" for j in range(1, n_knots + 1))
    if feature_set in ("K1", "conf+prog", "K1-rep"):
        names += ("u",)
    if feature_set in ("K1", "conf+pers", "K1-rep"):
        names += ("rep" if feature_set == "K1-rep" else "r",)
    return names


def raw_states(raw_v) -> np.ndarray:
    v = np.asarray(raw_v, dtype=float)
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError("raw states must be a finite (N, 3) matrix of (z, u, r)")
    return v


def build_features(raw_v, kappa, feature_set: str = "K1") -> np.ndarray:
    v = raw_states(raw_v)
    kappa_arr = np.asarray(kappa, dtype=float)
    if (
        kappa_arr.ndim != 1
        or not np.isfinite(kappa_arr).all()
        or np.any(kappa_arr < 0.0)
        or np.any(kappa_arr > Z_MAX)
        or np.any(np.diff(kappa_arr) < 0.0)
    ):
        raise ValueError("kappa must be ordered finite knots in [0, 6]")
    feature_names(feature_set, len(kappa_arr))
    parts = [np.maximum(v[:, :1] - np.r_[0.0, kappa_arr], 0.0)]
    if feature_set in ("K1", "conf+prog", "K1-rep"):
        parts.append(v[:, 1:2])
    if feature_set in ("K1", "conf+pers", "K1-rep"):
        parts.append((v[:, 2:3] >= 1.0).astype(float) if feature_set == "K1-rep" else v[:, 2:3])
    return np.concatenate(parts, axis=1)


class RequestHistory:
    """Observable checkpoint history for a single in-flight request."""

    def __init__(self, checker: AnswerChecker):
        self.checker = checker
        self.cps: List[Checkpoint] = []
        self.rows: List[np.ndarray] = []
        self.match: Dict[int, Dict[int, bool]] = {}
        self.checker_calls: int = 0

    def add(self, cp: Checkpoint) -> np.ndarray:
        i = cp.index
        if i != len(self.cps):
            raise RuntimeError(f"checkpoints must be added in order: got {i}, expected {len(self.cps)}")
        self.cps.append(cp)
        run = 0
        if cp.valid:
            row: Dict[int, bool] = {}
            for j in range(i):
                if self.cps[j].valid:
                    row[j] = bool(self.checker.same(i, j))
                    self.checker_calls += 1
            self.match[i] = row
            for j in range(i - 1, -1, -1):
                if self.cps[j].valid and row.get(j, False):
                    run += 1
                else:
                    break
        r = base_row(cp, run)
        self.rows.append(r)
        return r

    def eligible(self, i: int) -> bool:
        cp = self.cps[i]
        return cp.valid and not cp.is_endpoint

    def labels_after_delivery(self, j: int):
        """Post-delivery self-supervision labels revealed by delivering checkpoint j."""
        cp = self.cps[j]
        kk = [k for k in range(j) if self.eligible(k)]
        if cp.valid:
            y = [0.0 if self.match[j].get(k, False) else 1.0 for k in kk]
        else:
            y = [1.0] * len(kk)
        return (
            np.array(kk, dtype=int),
            np.array(y, dtype=float),
            ("exact" if cp.is_endpoint else "proxy"),
        )
