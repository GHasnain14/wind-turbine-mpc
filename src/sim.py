"""Closed-loop simulation and metrics."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .plant import Plant
from .wind import interval_means


@dataclass
class SimResult:
    t: np.ndarray
    v: np.ndarray
    omega: np.ndarray
    x: np.ndarray
    xd: np.ndarray
    beta: np.ndarray
    tg: np.ndarray
    power: np.ndarray
    thrust: np.ndarray
    mpc_failures: int = 0
    mpc_inaccurate: int = 0


def simulate(plant: Plant, controller, v: np.ndarray, dt_sim: float = 0.1,
             ctrl_dt: float | None = None, forecaster=None, est_noise: float = 0.2,
             seed: int = 0) -> SimResult:
    """Run one closed-loop simulation against the rotor-effective wind series v (sampled at dt_sim).

    Baseline controllers act every sim step. An MPC acts every ctrl_dt seconds and gets a wind
    forecast of N interval means from `forecaster`, which only sees noisy past interval means.
    """
    t = plant.t
    n = v.size
    is_mpc = hasattr(controller, "cfg")
    m = int(round(ctrl_dt / dt_sim)) if is_mpc else 1
    s = plant.initial_state(float(v[:int(round(10 / dt_sim))].mean()))
    if hasattr(controller, "reset"):
        controller.reset(s[3]) if not is_mpc else controller.reset()
    rng = np.random.default_rng(seed + 12345)
    out = {k: np.zeros(n) for k in ["omega", "x", "xd", "beta", "tg", "power", "thrust"]}
    # noisy interval-mean wind estimates, one per MPC interval, built as we go
    est_hist: list[float] = []
    v_means_true = interval_means(v, dt_sim, ctrl_dt) if is_mpc else None
    tg_cmd, b_cmd = s[4], s[3]
    for i in range(n):
        if i % m == 0:
            if is_mpc:
                kk = i // m
                if kk > 0:
                    est_hist.append(float(v_means_true[kk - 1] + est_noise * rng.standard_normal()))
                N = controller.N
                if forecaster is None:
                    raise ValueError("MPC needs a forecaster")
                vf = forecaster.predict(kk, est_hist, v_means_true, N)
                tg_cmd, b_cmd = controller.act(kk, s, vf)
            else:
                tg_cmd, b_cmd = controller.act(i, s[0], s[3])
        s = plant.step(s, tg_cmd, b_cmd, float(v[i]), dt_sim)
        out["omega"][i], out["x"][i], out["xd"][i], out["beta"][i], out["tg"][i] = s
        out["power"][i] = plant.electrical_power(s)
        out["thrust"][i] = plant.thrust_now(s, float(v[i]))
    return SimResult(t=np.arange(n) * dt_sim, v=v, mpc_failures=getattr(controller, "n_fail", 0),
                     mpc_inaccurate=getattr(controller, "n_inaccurate", 0), **out)


def metrics(res: SimResult, plant: Plant, dt_sim: float = 0.1, skip: float = 60.0) -> dict:
    """Metrics over the window after `skip` seconds (the start-up transient is dropped)."""
    t = plant.t
    i0 = int(round(skip / dt_sim))
    sl = slice(i0, None)
    om, x, xd, b, tg, pw, th = (getattr(res, k)[sl] for k in ["omega", "x", "xd", "beta", "tg", "power", "thrust"])
    T = om.size * dt_sim
    e_elec = pw.sum() * dt_sim                                        # J
    d_ke = 0.5 * t.inertia * (om[-1] ** 2 - om[0] ** 2)               # J stored in the rotor
    e_equiv = e_elec + t.efficiency * d_ke                            # count stored energy as captured
    over = np.maximum(om - t.rated_speed, 0.0) / t.rated_speed
    return {
        "energy_kWh": e_equiv / 3.6e6,
        "mean_power_MW": e_equiv / T / 1e6,
        "max_overspeed_pct": 100 * over.max(),
        "rms_overspeed_pct": 100 * np.sqrt(np.mean(over ** 2)),
        "std_omega": om.std(),
        "std_tower_x_m": x.std(),
        "std_thrust_kN": th.std() / 1e3,
        "tower_del_proxy": del_proxy(x),
        "pitch_travel_deg_per_s": np.degrees(np.abs(np.diff(b)).sum()) / T,
        "torque_travel_MNm_per_s": np.abs(np.diff(tg)).sum() / 1e6 / T,
        "std_power_MW": pw.std() / 1e6,
        "mpc_failures": res.mpc_failures,
        "mpc_inaccurate": res.mpc_inaccurate,
    }


def del_proxy(x: np.ndarray, m: float = 4.0, n_eq: float = 1e3) -> float:
    """Damage-equivalent range of the tower deflection (rainflow, Wohler exponent m, in metres).

    A tower-base bending moment is close to proportional to tower-top deflection in the first mode,
    so ranges of x stand in for moment ranges. Absolute values are not loads in kNm; use for ratios.
    """
    r, w = rainflow(x)
    if r.size == 0:
        return 0.0
    return float((np.sum(w * r ** m) / n_eq) ** (1.0 / m))


def _turning_points(x: np.ndarray) -> np.ndarray:
    d = np.diff(x)
    idx = np.concatenate(([0], np.where(d[1:] * d[:-1] < 0)[0] + 1, [x.size - 1]))
    return x[idx]


def rainflow(x: np.ndarray):
    """ASTM E1049 three-point rainflow. Returns (ranges, weights); a half cycle has weight 0.5."""
    stack: list[float] = []
    ranges: list[float] = []
    weights: list[float] = []
    for p in _turning_points(np.asarray(x, dtype=float)):
        stack.append(p)
        while len(stack) >= 3:
            a, b, c = stack[-3], stack[-2], stack[-1]
            r1, r2 = abs(b - a), abs(c - b)
            if r2 < r1:
                break
            if len(stack) == 3:
                ranges.append(r1); weights.append(0.5)
                stack.pop(0)
            else:
                ranges.append(r1); weights.append(1.0)
                del stack[-3:-1]
    for a, b in zip(stack[:-1], stack[1:]):
        ranges.append(abs(b - a)); weights.append(0.5)
    return np.array(ranges), np.array(weights)
