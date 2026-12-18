"""Experiment runner: forecaster training, weight tuning, paired evaluation, forecast error.

The protocol is fixed before the test seeds are run (see README):
  * forecasters are trained on seeds TRAIN_SEEDS only
  * MPC weights are chosen on TUNE_SEEDS using the persistence forecaster (no AI), with one rule
  * every controller runs on the same test wind series (paired comparison)
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .baseline import BaselineController
from .forecast import (GradientBoostingForecaster, OracleForecaster, PersistenceForecaster,
                       RidgeForecaster, make_training_data)
from .mpc import LinearTimeVaryingMPC, MPCConfig
from .plant import Plant
from .sim import metrics, simulate
from .turbine import Aero, Turbine
from .wind import interval_means, rotor_effective_wind

DT_SIM = 0.1
CTRL_DT = 0.5
TRAIN_SEEDS = list(range(100, 124))          # forecaster training
TUNE_SEEDS = [1000, 1001, 1002]              # MPC weight tuning
TEST_SEEDS = list(range(2000, 2008))         # final evaluation, never used for any choice
TRAIN_MEANS = [6.0, 8.0, 10.0, 12.0, 14.0, 17.0, 20.0]
TEST_MEANS = [8.0, 10.0, 11.4, 13.0, 16.0]

_FC: dict = {}


def _init_worker(forecasters):
    global _FC
    import warnings
    warnings.filterwarnings("ignore")      # cvxpy "solution may be inaccurate" warnings; the MPC counts them itself
    _FC = forecasters


def train_forecasters(tau_factor: float = 1.0, verbose: bool = True) -> dict:
    """Train both learned forecasters on training seeds. Returns name -> forecaster."""
    X, Y = make_training_data(TRAIN_MEANS, TRAIN_SEEDS, duration=900.0, tau_factor=tau_factor, stride=2)
    if verbose:
        print(f"forecaster training windows: {len(X)}")
    return {
        "persistence": PersistenceForecaster(window=4),
        "ridge": RidgeForecaster().fit(X, Y),
        "gbm": GradientBoostingForecaster().fit(X, Y),
        "oracle": OracleForecaster(),
    }


def run_case(task: dict) -> dict:
    """One closed-loop run. `task` keys: ctrl, mean, seed, duration, cfg (dict), tau_factor,
    plant_over (optional dict of Turbine constants to change, used by the sensitivity stage)."""
    plant = Plant(Aero(Turbine(**task["plant_over"]) if task.get("plant_over") else None))
    v = rotor_effective_wind(task["mean"], task["duration"], DT_SIM, seed=task["seed"],
                             tau_factor=task.get("tau_factor", 1.0))
    ctrl_name = task["ctrl"]
    if ctrl_name == "baseline":
        res = simulate(plant, BaselineController(plant, dt=DT_SIM), v, dt_sim=DT_SIM, seed=task["seed"])
    else:
        fc_name = ctrl_name.replace("mpc-", "")
        cfg = MPCConfig(**task.get("cfg", {}))
        mpc = LinearTimeVaryingMPC(plant, cfg, label=ctrl_name)
        res = simulate(plant, mpc, v, dt_sim=DT_SIM, ctrl_dt=cfg.dt, forecaster=_FC[fc_name], seed=task["seed"])
    out = metrics(res, plant, DT_SIM)
    out.update(controller=ctrl_name, mean=task["mean"], seed=task["seed"], **({"scenario": task["scenario"]} if "scenario" in task else {}), **{f"cfg_{k}": v_ for k, v_ in task.get("cfg", {}).items()})
    return out


def run_many(tasks, forecasters, n_jobs=2, checkpoint=None) -> pd.DataFrame:
    """Run closed-loop cases in parallel and return one row per task, in the order of `tasks`.

    Workers are started with "spawn" (works on Windows, and avoids a deadlock that appears when a
    process that already used OpenMP, as the boosted-tree forecaster does, is forked). Each worker is
    limited to one BLAS/OpenMP thread so that two workers use two cores.

    `checkpoint`: optional path of a JSON-lines file. Each finished run is appended to it, and runs
    already in it are not repeated, so an interrupted job can be restarted.
    """
    import json
    import multiprocessing as mp
    import os
    import warnings
    from concurrent.futures import as_completed
    from pathlib import Path

    warnings.filterwarnings("ignore")
    key = lambda t: json.dumps(t, sort_keys=True)  # noqa: E731
    done: dict[str, dict] = {}
    if checkpoint and Path(checkpoint).exists():
        for line in Path(checkpoint).read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:      # a run killed in mid-write leaves a cut last line: skip it
                continue
            done[rec["key"]] = rec["row"]
    todo = [t for t in tasks if key(t) not in done]

    def _save(t, row):
        done[key(t)] = row
        if checkpoint:
            with open(checkpoint, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key(t), "row": row}, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
                f.flush()

    if n_jobs <= 1:
        _init_worker(forecasters)
        for t in todo:
            _save(t, run_case(t))
    elif todo:
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(var, "1")
        with ProcessPoolExecutor(n_jobs, mp_context=mp.get_context("spawn"),
                                 initializer=_init_worker, initargs=(forecasters,)) as ex:
            futs = {ex.submit(run_case, t): t for t in todo}
            for i, f in enumerate(as_completed(futs), 1):
                _save(futs[f], f.result())
                if i % 10 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)} runs done", flush=True)
    return pd.DataFrame([done[key(t)] for t in tasks])


# ---------------------------------------------------------------------------- tuning
TUNE_GRID = [dict(w_tower=wt, w_speed=ws, w_rate_beta=0.3) for wt in (30.0, 300.0) for ws in (0.0, 30.0, 100.0, 300.0)]
TUNE_MEANS = [9.0, 11.4, 14.0]


def tuning_tasks(duration=300.0):
    tasks = []
    for mean in TUNE_MEANS:
        for seed in TUNE_SEEDS:
            tasks.append(dict(ctrl="baseline", mean=mean, seed=seed, duration=duration))
            for cfg in TUNE_GRID:
                tasks.append(dict(ctrl="mpc-persistence", mean=mean, seed=seed, duration=duration, cfg=cfg))
    return tasks


def choose_weights(df: pd.DataFrame, min_gain_pct=0.5, overspeed_tol_pp=0.1) -> tuple[dict, pd.DataFrame]:
    """Rule, written down before the tuning runs it is applied to (and before any test wind was run):

      1. keep settings whose mean energy gain over the baseline is at least `min_gain_pct` and whose worst
         overspeed exceeds the baseline's by at most `overspeed_tol_pp` percentage points;
      2. among those take the one with the lowest tower-fatigue ratio to the baseline;
      3. if none qualifies, take the one with the highest energy gain.

    The tuning runs use the persistence forecaster, i.e. the MPC without any learned part, so tuning
    cannot favour the learned forecasters. The same weights are then used for every MPC variant.
    The development history of this rule is in the README (two earlier versions were discarded before
    any test wind was run).
    """
    base = df[df.controller == "baseline"].set_index(["mean", "seed"])
    mpc = df[df.controller != "baseline"].copy()
    mpc["energy_gain_pct"] = [100 * (r.energy_kWh / base.loc[(r["mean"], r.seed), "energy_kWh"] - 1) for _, r in mpc.iterrows()]
    mpc["del_ratio"] = [r.tower_del_proxy / base.loc[(r["mean"], r.seed), "tower_del_proxy"] for _, r in mpc.iterrows()]
    mpc["overspeed_excess"] = [r.max_overspeed_pct - base.loc[(r["mean"], r.seed), "max_overspeed_pct"] for _, r in mpc.iterrows()]
    keys = ["cfg_w_tower", "cfg_w_speed", "cfg_w_rate_beta"]
    summ = mpc.groupby(keys).agg(energy_gain_pct=("energy_gain_pct", "mean"), del_ratio=("del_ratio", "mean"),
                                 overspeed_excess=("overspeed_excess", "max")).reset_index()
    ok = summ[(summ.energy_gain_pct >= min_gain_pct) & (summ.overspeed_excess <= overspeed_tol_pp)]
    pick = ok.sort_values("del_ratio").iloc[0] if len(ok) else summ.sort_values("energy_gain_pct", ascending=False).iloc[0]
    return dict(w_tower=float(pick.cfg_w_tower), w_speed=float(pick.cfg_w_speed), w_rate_beta=float(pick.cfg_w_rate_beta)), summ


# ---------------------------------------------------------------------------- evaluation
def evaluation_tasks(cfg: dict, duration=420.0, means=None, seeds=None, controllers=None, tau_factor=1.0):
    means = means or TEST_MEANS
    seeds = seeds or TEST_SEEDS
    controllers = controllers or ["baseline", "mpc-persistence", "mpc-ridge", "mpc-gbm", "mpc-oracle"]
    return [dict(ctrl=c, mean=m, seed=s, duration=duration, cfg=cfg if c != "baseline" else {}, tau_factor=tau_factor)
            for m in means for s in seeds for c in controllers]


def forecast_error(forecasters: dict, means=None, seeds=None, duration=420.0, est_noise=0.2, N=16, tau_factor=1.0) -> pd.DataFrame:
    """Mean squared error (m/s)^2 of each forecaster against the true interval means, by horizon (no MPC runs)."""
    means = means or TEST_MEANS
    seeds = seeds or TEST_SEEDS
    rows = []
    for mean in means:
        for seed in seeds:
            v = rotor_effective_wind(mean, duration, DT_SIM, seed=seed, tau_factor=tau_factor)
            truth = interval_means(v, DT_SIM, CTRL_DT)
            rng = np.random.default_rng(seed + 12345)
            est = truth + est_noise * rng.standard_normal(truth.size)
            for name, fc in forecasters.items():
                if name == "oracle":
                    continue
                errs = []
                for kk in range(120, truth.size - N):          # skip the first minute (history building)
                    f = fc.predict(kk, list(est[:kk]), truth, N)
                    errs.append(f - truth[kk:kk + N])
                e = np.array(errs)
                for h in range(N):
                    rows.append(dict(forecaster=name, mean=mean, seed=seed, horizon_s=(h + 0.5) * CTRL_DT,
                                     mse=float(np.mean(e[:, h] ** 2)), n=len(e)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- statistics
def _seed_matrix(df: pd.DataFrame, metric: str, a: str, b: str, absolute: bool) -> np.ndarray:
    """Paired change of controller a against b: rows = wind-speed bins, columns = seeds."""
    piv = df.pivot_table(index=["mean", "seed"], columns="controller", values=metric)
    rows = []
    for m in sorted(piv.index.get_level_values(0).unique()):
        x, y = piv.loc[m][a].to_numpy(), piv.loc[m][b].to_numpy()
        rows.append(x - y if absolute else 100 * (x / y - 1))
    return np.array(rows)


def _interval(mat: np.ndarray) -> tuple:
    """Point estimate and 95% t interval.

    Each seed gives one number: its mean change over the wind-speed bins (equal weight per bin).
    The same seed number produces nearly the same wind pattern at every mean speed (correlation
    0.9 or more between bins), so the seeds, not the 40 runs, are the independent units. The
    interval is a t interval over those per-seed numbers (n seeds, n-1 degrees of freedom).
    """
    from scipy import stats
    per_seed = mat.mean(axis=0)
    n = per_seed.size
    point = per_seed.mean()
    half = stats.t.ppf(0.975, n - 1) * per_seed.std(ddof=1) / np.sqrt(n)
    return point, point - half, point + half


def paired_summary(df: pd.DataFrame, metric: str, ref="baseline", absolute=False, **_) -> pd.DataFrame:
    """Percent change of `metric` against `ref` on the same wind series, with a 95% interval over seeds.

    With absolute=True the plain difference is used instead (for metrics where the reference can be 0,
    such as pitch travel below rated wind).
    """
    out = []
    for ctrl in [c for c in df.controller.unique() if c != ref]:
        point, lo, hi = _interval(_seed_matrix(df, metric, ctrl, ref, absolute))
        out.append(dict(controller=ctrl, metric=metric, change_pct=point, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(out)


def paired_difference(df: pd.DataFrame, metric: str, a: str, b: str, absolute=False, **_) -> dict:
    """Change of controller a against controller b (e.g. ridge vs persistence), same wind series."""
    point, lo, hi = _interval(_seed_matrix(df, metric, a, b, absolute))
    return dict(a=a, b=b, metric=metric, change_pct=point, ci_lo=lo, ci_hi=hi)


def per_bin_summary(df: pd.DataFrame, metric: str, a: str, b: str, absolute=False) -> pd.DataFrame:
    """The same comparison inside each wind-speed bin (t interval over the seeds of that bin)."""
    from scipy import stats
    mat = _seed_matrix(df, metric, a, b, absolute)
    means = sorted(df["mean"].unique())
    rows = []
    for m, r in zip(means, mat):
        half = stats.t.ppf(0.975, r.size - 1) * r.std(ddof=1) / np.sqrt(r.size)
        rows.append(dict(mean=m, a=a, b=b, metric=metric, change=r.mean(), ci_lo=r.mean() - half, ci_hi=r.mean() + half))
    return pd.DataFrame(rows)
