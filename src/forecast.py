"""Wind forecasters for the MPC.

Every forecaster returns N numbers: the mean wind over each of the next N MPC
intervals. Interval 0 starts now. A forecaster only sees `est_hist`, the noisy
interval means of the past, except the oracle, which reads the truth and marks
the best case any forecaster could reach.
"""
from __future__ import annotations

import numpy as np


class OracleForecaster:
    """Perfect preview. Upper bound only; not a real sensor."""
    name = "oracle"

    def predict(self, kk, est_hist, truth, N):
        f = truth[kk:kk + N]
        if f.size < N:
            f = np.concatenate([f, np.full(N - f.size, f[-1] if f.size else truth[-1])])
        return f


class PersistenceForecaster:
    """Hold the recent wind constant over the horizon (mean of the last `window` estimates)."""

    def __init__(self, window: int = 1):
        self.window = window
        self.name = "persistence" if window == 1 else f"persistence{window}"

    def predict(self, kk, est_hist, truth, N):
        if not est_hist:
            return np.full(N, truth[0])     # first step: no history yet, use the true start value
        return np.full(N, float(np.mean(est_hist[-self.window:])))


# --------------------------------------------------------------------------- learned forecasters
from .wind import interval_means, rotor_effective_wind  # noqa: E402


def make_training_data(means, seeds, duration=1200.0, dt_sim=0.1, dt_mpc=0.5, est_noise=0.2,
                       lookback=24, horizon=16, radius=63.0, tau_factor=1.0, stride=2):
    """Windows of (noisy past interval means) -> (true future interval means).

    Returns X_hist (n, lookback), Y (n, horizon). Each row is one control step of one wind series.
    """
    xs, ys = [], []
    for mean in means:
        for seed in seeds:
            v = rotor_effective_wind(mean, duration, dt_sim, seed=seed, radius=radius, tau_factor=tau_factor)
            truth = interval_means(v, dt_sim, dt_mpc)
            rng = np.random.default_rng(seed * 7919 + int(mean * 10))
            est = truth + est_noise * rng.standard_normal(truth.size)
            # at control step kk the newest estimate is est[kk-1], covering interval kk-1
            for kk in range(lookback, truth.size - horizon, stride):
                xs.append(est[kk - lookback:kk]); ys.append(truth[kk:kk + horizon])
    return np.array(xs), np.array(ys)


def _features(hist: np.ndarray) -> np.ndarray:
    """Features of one or many histories (rows): deviations from their own mean, level, trend, spread."""
    hist = np.atleast_2d(hist)
    level = hist.mean(axis=1, keepdims=True)
    dev = hist - level
    trend = (hist[:, -4:].mean(axis=1) - hist[:, :-4].mean(axis=1))[:, None]
    spread = dev.std(axis=1, keepdims=True)
    return np.hstack([dev, level, trend, spread])


class _LearnedBase:
    def __init__(self, lookback=24, horizon=16):
        self.lookback, self.horizon = lookback, horizon
        self._fallback = PersistenceForecaster(window=4)

    def predict(self, kk, est_hist, truth, N):
        if len(est_hist) < self.lookback:
            return self._fallback.predict(kk, est_hist, truth, N)
        hist = np.asarray(est_hist[-self.lookback:])
        f = self._predict_dev(hist, N) + hist.mean()
        return np.maximum(f, 3.0)


class RidgeForecaster(_LearnedBase):
    """Linear autoregressive forecast of the deviation from the recent mean (one output per horizon)."""
    name = "ridge"

    def fit(self, X_hist, Y, alpha=10.0):
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        level = X_hist.mean(axis=1, keepdims=True)
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(_features(X_hist), Y - level)
        return self

    def _predict_dev(self, hist, N):
        return self.model.predict(_features(hist))[0][:N]


class GradientBoostingForecaster(_LearnedBase):
    """Gradient-boosted trees, one model for all horizons (horizon is a feature)."""
    name = "learned-gbm"

    def fit(self, X_hist, Y, max_iter=200, seed=0):
        from sklearn.ensemble import HistGradientBoostingRegressor
        n, H = Y.shape
        level = X_hist.mean(axis=1, keepdims=True)
        F = _features(X_hist)
        Xr = np.vstack([np.hstack([F, np.full((n, 1), h)]) for h in range(H)])
        yr = np.concatenate([(Y[:, h] - level[:, 0]) for h in range(H)])
        self.model = HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=0.08, max_leaf_nodes=15,
                                                   l2_regularization=1.0, random_state=seed).fit(Xr, yr)
        self.horizon = H
        return self

    def _predict_dev(self, hist, N):
        F = _features(hist)
        X = np.vstack([np.hstack([F, [[h]]]) for h in range(N)])
        return self.model.predict(X)
