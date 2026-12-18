"""Synthetic wind: Kaimal turbulence at one point, then a rotor-averaging filter.

The point series follows the IEC 61400-1 Kaimal spectrum with turbulence
intensity from class B (I_ref = 0.14). It is Gaussian. That matters for the
forecasting question: for a Gaussian signal a linear predictor is already
close to the best possible, so a learned model has little room to win on this
data. The README says so. Non-Gaussian wind was not tested.

Rotor-effective wind: a real rotor averages the turbulence over its disc. We
mimic that with a first-order low-pass of time constant tau = R / V
(tau_factor * R / V). This is a modelling choice, not a measured value.
"""
from __future__ import annotations

import numpy as np

HUB_LENGTH_SCALE = 8.1 * 42.0   # IEC Kaimal L_u = 8.1 * Lambda_u, Lambda_u = 42 m


def kaimal_point(mean: float, n: int, dt: float, rng: np.random.Generator,
                 i_ref: float = 0.14, length: float = HUB_LENGTH_SCALE) -> np.ndarray:
    """One-point longitudinal wind speed series of n samples (m/s)."""
    sigma = i_ref * (0.75 * mean + 5.6)
    n_gen = 4 * n                                   # generate longer, cut a window: keeps low frequencies
    f = np.fft.rfftfreq(n_gen, dt)
    df = f[1] - f[0]
    s = np.zeros_like(f)
    s[1:] = 4 * sigma ** 2 * (length / mean) / (1 + 6 * f[1:] * length / mean) ** (5.0 / 3.0)
    amp = np.sqrt(2 * s * df)
    z = (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)) / np.sqrt(2)
    series = np.fft.irfft(0.5 * n_gen * amp * z, n_gen)
    start = rng.integers(0, n_gen - n + 1)
    return mean + series[start:start + n]


def rotor_average(u: np.ndarray, dt: float, tau: float) -> np.ndarray:
    """First-order low-pass with exact discretisation."""
    a = np.exp(-dt / tau)
    out = np.empty_like(u)
    out[0] = u[0]
    for i in range(1, u.size):
        out[i] = a * out[i - 1] + (1 - a) * u[i]
    return out


def rotor_effective_wind(mean: float, duration: float, dt: float, seed: int,
                         radius: float = 63.0, tau_factor: float = 1.0,
                         i_ref: float = 0.14, warmup: float = 200.0) -> np.ndarray:
    """Rotor-effective wind speed series; the first `warmup` seconds of filter transient are dropped."""
    rng = np.random.default_rng(seed)
    n = int(round((duration + warmup) / dt))
    u = kaimal_point(mean, n, dt, rng, i_ref=i_ref)
    if tau_factor > 0:
        u = rotor_average(u, dt, tau_factor * radius / mean)
    u = np.maximum(u, 3.0)
    return u[int(round(warmup / dt)):]


def interval_means(v: np.ndarray, dt_sim: float, dt_mpc: float) -> np.ndarray:
    """Mean wind over consecutive MPC intervals (length dt_mpc), from a series sampled at dt_sim."""
    m = int(round(dt_mpc / dt_sim))
    n = v.size // m
    return v[:n * m].reshape(n, m).mean(axis=1)
