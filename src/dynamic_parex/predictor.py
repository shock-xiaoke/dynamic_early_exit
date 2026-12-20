"""Online ridge-logistic risk predictor supporting freeze200, continual, and EWMA-forgetting modes.

In `mode="freeze"` with `freeze_after=200`, this module matches `apee_paper_v03_dev` (`cs-paper-v0.3`)
numerically: identical raw (z, u, r) store, empirical quartile knots (numpy linear), ddof=0 causal
standardization, Newton-Raphson with backtracking, and post-delivery self-supervision labels.

In `mode="ewma"`, the predictor maintains bounded sliding windows of visited states and labelled
requests and applies exponential forgetting weights w_j = forget_gamma^(age_j) during Newton fits.
This guarantees O(1) memory and O(1) refit CPU latency on infinite streams while rapidly tracking
cross-domain distribution shifts (e.g., GSM8K -> MATH-500 -> MMLU-Pro).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple, Union

import numpy as np

from .features import RequestHistory, build_features, feature_names, raw_states

SD_FLOOR = 1e-6


@dataclass
class FitDiagnostics:
    iterations: int
    converged: bool
    grad_inf: float
    objective: float
    n_rows: int
    n_requests: int
    eff_sample_size: float
    backtrack_fail: bool = False
    suboptimality: float = 0.0


class WeightedRidgeLogistic:
    """Weighted L2-regularized logistic regression solved via Newton-Raphson with backtracking."""

    def __init__(self, reg: float = 1.0):
        self.reg = float(reg)
        self.theta: Optional[np.ndarray] = None
        self.last: Optional[FitDiagnostics] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        w: Optional[np.ndarray] = None,
        iters: int = 50,
        theta0: Optional[np.ndarray] = None,
        n_requests: int = 0,
    ) -> "WeightedRidgeLogistic":
        n, d = X.shape
        w_arr = np.ones(n, dtype=float) if w is None else np.asarray(w, dtype=float)
        if theta0 is not None:
            th = np.asarray(theta0, dtype=float).copy()
        elif self.theta is None or len(self.theta) != d:
            th = np.zeros(d, dtype=float)
        else:
            th = self.theta.copy()

        def obj(t: np.ndarray) -> float:
            m = X @ t
            return float(np.sum(w_arr * (np.logaddexp(0.0, m) - y * m)) + 0.5 * self.reg * (t @ t))

        f = obj(th)
        used = 0
        bt_fail = False
        reg_eye = self.reg * np.eye(d, dtype=float)
        for _ in range(iters):
            p = 1.0 / (1.0 + np.exp(-np.clip(X @ th, -500.0, 500.0)))
            h = w_arr * p * (1.0 - p)
            H = (X * h[:, None]).T @ X + reg_eye
            grad = X.T @ (w_arr * (y - p)) - self.reg * th
            step = np.linalg.solve(H, grad)
            s = 1.0
            while True:
                tn = th + s * step
                fn = obj(tn)
                if fn <= f + 1e-10 or s < 1e-4:
                    break
                s *= 0.5
            used += 1
            if fn > f:
                bt_fail = True
                break
            done = (f - fn) < 1e-8 * (1.0 + abs(f))
            th, f = tn, fn
            if done:
                break

        p = 1.0 / (1.0 + np.exp(-np.clip(X @ th, -500.0, 500.0)))
        g = X.T @ (w_arr * (p - y)) + self.reg * th
        H = (X * (w_arr * p * (1.0 - p))[:, None]).T @ X + reg_eye
        dec2 = float(g @ np.linalg.solve(H, g))
        ginf = float(np.max(np.abs(g)))
        conv = bool(dec2 / 2.0 <= 1e-7 * (1.0 + abs(f)))
        w_sum = float(np.sum(w_arr))
        w_sq = float(np.sum(w_arr * w_arr))
        ess = (w_sum * w_sum / w_sq) if w_sq > 0.0 else 0.0
        self.theta = th
        self.last = FitDiagnostics(
            iterations=used,
            converged=conv,
            grad_inf=ginf,
            objective=float(f),
            n_rows=int(n),
            n_requests=int(n_requests),
            eff_sample_size=ess,
            backtrack_fail=bt_fail,
            suboptimality=dec2 / 2.0,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(X @ self.theta, -500.0, 500.0)))


@dataclass
class PredictorConfig:
    feature_set: str = "K1"
    n_knots: int = 3
    ridge: float = 1.0
    gate: bool = True
    min_labelled_requests: int = 10
    min_pos: int = 5
    min_neg: int = 5
    refit_every: int = 10
    first_iters: int = 50
    later_iters: int = 50
    # Non-stationarity mode: 'freeze' | 'continual' | 'ewma'
    mode: str = "ewma"
    freeze_after: Optional[int] = 200      # active only when mode == 'freeze'
    forget_gamma: float = 0.995            # per-labelled-request decay when mode == 'ewma'
    label_window: Optional[int] = 600      # max recent labelled requests kept when mode == 'ewma'
    obs_window: Optional[int] = 600        # max recent requests kept for causal knots/scales when mode == 'ewma'
    labels: str = "all"                    # 'all' (proxy + exact) | 'endpoint' (exact only)


class WeightedExampleStore:
    """Raw (z, u, r) example store supporting unbounded history or sliding-window EWMA."""

    def __init__(self, label_window: Optional[int] = None, obs_window: Optional[int] = None):
        self.label_window = label_window
        self.obs_window = obs_window
        self.X: Deque[np.ndarray] = deque(maxlen=label_window)
        self.y: Deque[np.ndarray] = deque(maxlen=label_window)
        self.src: Deque[str] = deque(maxlen=label_window)
        self.obs: Deque[np.ndarray] = deque(maxlen=obs_window)

    def add_labels(self, X: np.ndarray, y: np.ndarray, src: str) -> None:
        X_arr = raw_states(X)
        y_arr = np.asarray(y, dtype=float)
        if y_arr.shape != (len(X_arr),):
            raise ValueError("one label is required per raw state")
        self.X.append(X_arr.copy())
        self.y.append(y_arr.copy())
        self.src.append(src)

    def add_visited(self, X: np.ndarray) -> None:
        self.obs.append(raw_states(X).copy())

    def design_with_weights(self, forget_gamma: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.X:
            return np.empty((0, 3), dtype=float), np.empty(0, dtype=float), np.empty(0, dtype=float)
        n_req = len(self.X)
        X_all = np.concatenate(list(self.X), axis=0)
        y_all = np.concatenate(list(self.y), axis=0)
        if forget_gamma >= 1.0:
            w_all = np.ones(len(y_all), dtype=float)
        else:
            # Newest labelled request has weight 1.0; age k has weight gamma^k.
            w_parts = [
                np.full(len(yi), float(forget_gamma ** (n_req - 1 - idx)), dtype=float)
                for idx, yi in enumerate(self.y)
            ]
            w_all = np.concatenate(w_parts, axis=0)
        return X_all, y_all, w_all

    def causal_transform(
        self,
        n_knots: int = 3,
        feature_set: str = "K1",
        forget_gamma: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        feature_names(feature_set, n_knots)
        S = np.concatenate(list(self.obs), axis=0) if self.obs else np.empty((0, 3), dtype=float)
        if len(S) == 0:
            raise ValueError("causal transform requires at least one observed eligible state")
        qs = np.arange(1, n_knots + 1, dtype=float) / float(n_knots + 1)
        kappa = np.quantile(S[:, 0], qs, method="linear")
        phi_s = build_features(S, kappa, feature_set)
        mu = phi_s.mean(axis=0)
        sd = phi_s.std(axis=0, ddof=0)
        sd = np.where(sd < SD_FLOOR, 1.0, sd)
        raw_X, y, w = self.design_with_weights(forget_gamma=forget_gamma)
        X_feat = build_features(raw_X, kappa, feature_set)
        return kappa, mu, sd, X_feat, y, w


@dataclass(frozen=True)
class PredictorSnapshot:
    theta: np.ndarray
    kappa: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    feature_set: str
    gate_open: bool
    phase: int


class OnlineRiskPredictor:
    """Thread-safe / concurrency-friendly predictor managing immutable per-request snapshots."""

    def __init__(self, cfg: Optional[PredictorConfig] = None):
        self.cfg = cfg or PredictorConfig()
        if self.cfg.mode not in ("freeze", "continual", "ewma"):
            raise ValueError(f"unknown predictor mode: {self.cfg.mode}")
        self.names = feature_names(self.cfg.feature_set, self.cfg.n_knots)
        d = len(self.names)
        self.kappa = np.zeros(self.cfg.n_knots, dtype=float)
        self.mu = np.zeros(d, dtype=float)
        self.sd = np.ones(d, dtype=float)
        self.model = WeightedRidgeLogistic(self.cfg.ridge)
        self.model.theta = np.zeros(d + 1, dtype=float)

        lw = self.cfg.label_window if self.cfg.mode == "ewma" else None
        ow = self.cfg.obs_window if self.cfg.mode == "ewma" else None
        self.store = WeightedExampleStore(label_window=lw, obs_window=ow)

        self.fitted: bool = False
        self.frozen: bool = False
        self.n_completed: int = 0
        self.n_lab_req: int = 0
        self.pending: int = 0
        self.npos: int = 0
        self.nneg: int = 0
        self.first_fit: int = -1
        self.fits: Union[List[dict], Deque[dict]] = deque(maxlen=self.cfg.obs_window or 600) if self.cfg.mode == "ewma" else []

    def gate_open(self) -> bool:
        return self.fitted or not self.cfg.gate

    def current_phase(self) -> int:
        if not self.fitted and self.cfg.gate:
            return 0
        return 2 if self.frozen else 1

    def snapshot(self) -> PredictorSnapshot:
        """Capture an immutable predictor tuple at request dispatch time."""
        return PredictorSnapshot(
            theta=self.model.theta.copy(),
            kappa=self.kappa.copy(),
            mu=self.mu.copy(),
            sd=self.sd.copy(),
            feature_set=self.cfg.feature_set,
            gate_open=self.gate_open(),
            phase=self.current_phase(),
        )

    @staticmethod
    def score_row(snap: PredictorSnapshot, raw_row: np.ndarray) -> float:
        phi = build_features(raw_row[None, :], snap.kappa, snap.feature_set)
        m = float(snap.theta[0]) + float((((phi - snap.mu) / snap.sd) @ snap.theta[1:])[0])
        return float(1.0 / (1.0 + np.exp(-np.clip(m, -500.0, 500.0))))

    def observe_completion(self, hist: RequestHistory, delivered_index: int) -> Tuple[bool, Optional[FitDiagnostics]]:
        """Ingest revealed labels and visited eligible states after request delivery; refit if due."""
        cfg = self.cfg
        j = int(delivered_index)
        cpj = hist.cps[j]
        early = not cpj.is_endpoint
        kk, yy, src = hist.labels_after_delivery(j)
        if cfg.labels == "endpoint" and early:
            kk, yy = kk[:0], yy[:0]
        if len(kk) == 0:
            src = "none"

        raw = np.asarray(hist.rows, dtype=float)
        vis = [i for i in range(j + 1) if hist.eligible(i)]
        if not self.frozen:
            self.store.add_visited(raw[vis] if vis else np.zeros((0, 3), dtype=float))

        fit_done = False
        diag: Optional[FitDiagnostics] = None

        if len(kk) > 0 and not self.frozen:
            self.store.add_labels(raw[kk], yy, src)
            self.n_lab_req += 1
            self.pending += 1
            self.npos += int(yy.sum())
            self.nneg += int(len(yy) - yy.sum())
            if self.fitted:
                due = self.pending >= cfg.refit_every
            else:
                due = self.n_lab_req >= cfg.min_labelled_requests and (
                    not cfg.gate or (self.npos >= cfg.min_pos and self.nneg >= cfg.min_neg)
                )
                if not cfg.gate:
                    due = self.n_lab_req >= cfg.refit_every
            if due:
                diag = self._fit()
                fit_done = True
                if self.first_fit < 0:
                    self.first_fit = self.n_completed
                self.fitted = True
                self.pending = 0
        elif len(kk) > 0:
            self.npos += int(yy.sum())
            self.nneg += int(len(yy) - yy.sum())

        if (
            cfg.mode == "freeze"
            and self.fitted
            and cfg.freeze_after is not None
            and (self.n_completed + 1) >= cfg.freeze_after
        ):
            self.frozen = True

        self.n_completed += 1
        return fit_done, diag

    def _fit(self) -> FitDiagnostics:
        cfg = self.cfg
        gamma = cfg.forget_gamma if cfg.mode == "ewma" else 1.0
        kappa1, mu1, sd1, X, y, w = self.store.causal_transform(
            n_knots=cfg.n_knots,
            feature_set=cfg.feature_set,
            forget_gamma=gamma,
        )
        self.kappa, self.mu, self.sd = kappa1, mu1, sd1
        Z = np.concatenate([np.ones((len(X), 1), dtype=float), (X - self.mu) / self.sd], axis=1)
        self.model.fit(
            Z,
            y,
            w=w,
            iters=cfg.later_iters if self.fitted else cfg.first_iters,
            n_requests=len(self.store.X),
        )
        d = self.model.last
        self.fits.append(
            dict(
                t=self.n_completed,
                iters=d.iterations,
                converged=d.converged,
                subopt=d.suboptimality,
                grad_inf=d.grad_inf,
                n_rows=d.n_rows,
                n_requests=d.n_requests,
                ess=d.eff_sample_size,
                objective=d.objective,
                kappa=self.kappa.tolist(),
            )
        )
        return d
