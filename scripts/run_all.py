"""Reproduce every number and figure in the README.

    python scripts/run_all.py --results results_rerun   # full run, 30 to 60 minutes on 2 cores
    python scripts/run_all.py --quick                    # smoke test, a few minutes (writes to results_quick/)
    python scripts/run_all.py --jobs 4                   # more parallel workers
    python scripts/run_all.py --force                    # redo every stage, also when its output exists

Do not point a full run at the shipped results/ folder unless you mean to replace it: stages whose
output file already exists are skipped (a message says so), and stage 4 redraws the figures.

Stages (each writes into the results folder and is skipped if its output exists; --force redoes it):
  1 forecast_error.csv   train forecasters on the training winds, score them on the test winds
  2 tuning_*.csv, chosen_weights.json   pick MPC weights on the tuning winds (persistence MPC, rule fixed in advance)
  3 eval_runs.csv        closed-loop runs, 5 controllers x 5 wind speeds x 8 seeds
  4 figures and summary  *.png, summary.md, summary.json
  5 sensitivity.csv      4 controllers on two modified plants (torque rate, tower frequency)
"""
from __future__ import annotations

import os

# One BLAS/OpenMP thread per process. Set before numpy is imported. The runs are parallel across
# processes, and extra threads only slow them down when cores are busy. Results do not depend on it.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from windmpc import experiments as ex  # noqa: E402
from windmpc import report  # noqa: E402
from windmpc.baseline import BaselineController  # noqa: E402
from windmpc.mpc import LinearTimeVaryingMPC, MPCConfig  # noqa: E402
from windmpc.plant import Plant  # noqa: E402
from windmpc.sim import simulate  # noqa: E402
from windmpc.turbine import Aero  # noqa: E402
from windmpc.wind import rotor_effective_wind  # noqa: E402

RES = ROOT / "results"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--results", default=str(RES))
    args = ap.parse_args()
    out = Path(args.results)
    if not out.is_absolute():
        out = ROOT / out
    if args.quick and out.resolve() == RES.resolve():
        out = ROOT / "results_quick"                       # never overwrite the shipped results with a smoke test
        log("--quick writes to results_quick/, not to results/")
    out.mkdir(parents=True, exist_ok=True)
    if args.force:                                         # also drop resume files, or --force would reuse old runs
        for f in list(out.glob("*_checkpoint.jsonl")) + [out / "sensitivity.csv"]:
            f.unlink(missing_ok=True)

    if args.quick:
        ex.TEST_MEANS[:] = [10.0, 14.0]
        ex.TEST_SEEDS[:] = [2000, 2001]
        ex.TRAIN_SEEDS[:] = list(range(100, 104))
        ex.TUNE_MEANS[:] = [11.4]
        ex.TUNE_SEEDS[:] = [1000]
        dur_eval, dur_tune = 150.0, 150.0
    else:
        dur_eval, dur_tune = 420.0, 300.0

    log("training forecasters")
    forecasters = ex.train_forecasters()

    # ---- stage 1: forecast error
    f1 = out / "forecast_error.csv"
    if args.force or not f1.exists():
        log("stage 1: forecast error on test winds")
        fe = ex.forecast_error(forecasters, duration=dur_eval)
        fe.to_csv(f1, index=False)
    else:
        log(f"stage 1 skipped: {f1.name} exists (use --force to redo)")
    fe = pd.read_csv(f1)

    # ---- stage 2: tuning
    f2 = out / "chosen_weights.json"
    if args.force or not f2.exists():
        log("stage 2: tuning MPC weights with the persistence forecast")
        df_t = ex.run_many(ex.tuning_tasks(dur_tune), forecasters, n_jobs=args.jobs, checkpoint=out / "tuning_checkpoint.jsonl")
        df_t.to_csv(out / "tuning_runs.csv", index=False)
        pick, summ = ex.choose_weights(df_t)
        summ.to_csv(out / "tuning_summary.csv", index=False)
        f2.write_text(json.dumps(pick, indent=2), encoding="utf-8")
    else:
        log(f"stage 2 skipped: {f2.name} exists (use --force to redo)")
    pick = json.loads(f2.read_text(encoding="utf-8"))
    summ = pd.read_csv(out / "tuning_summary.csv")
    log(f"chosen weights: {pick}")

    # ---- stage 3: evaluation
    f3 = out / "eval_runs.csv"
    if args.force or not f3.exists():
        tasks = ex.evaluation_tasks(pick, duration=dur_eval)
        log(f"stage 3: {len(tasks)} closed-loop runs")
        t0 = time.time()
        df = ex.run_many(tasks, forecasters, n_jobs=args.jobs, checkpoint=out / "eval_checkpoint.jsonl")
        df.to_csv(f3, index=False)
        log(f"stage 3 done in {time.time() - t0:.0f} s")
    else:
        log(f"stage 3 skipped: {f3.name} exists (use --force to redo)")
    df = pd.read_csv(f3)
    n_runs = len(df)
    fails = int(df.mpc_failures.sum())
    if fails > 0:
        log(f"WARNING: {fails} MPC solver failures in {n_runs} runs (the controller held its last inputs at those steps)")
        if fails > 0.01 * n_runs * 800:                   # more than 1% of control steps (about 800 per run)
            raise SystemExit("too many solver failures, results are not trustworthy")

    # ---- stage 4: figures and summary
    log("stage 4: figures and tables")
    plant = Plant(Aero())
    report.fig_forecast_error(fe, out / "fig_forecast_error.png")
    report.fig_tradeoff(summ, pick, out / "fig_tuning_tradeoff.png")

    ratio_metrics = {"energy_kWh": "Energy", "tower_del_proxy": "Tower fatigue proxy",
                     "pitch_travel_deg_per_s": "Pitch travel", "std_power_MW": "Power variability"}
    absolute = {"pitch_travel_deg_per_s"}                  # baseline pitch travel is 0 below rated wind: use a difference
    unit_of = {"Pitch travel": "deg/s"}
    rows, tables = [], []
    for m, lab in ratio_metrics.items():
        s = ex.paired_summary(df, m, absolute=m in absolute)
        tables.append(s)
        for _, r in s.iterrows():
            rows.append(dict(label=report.LABEL[r.controller], metric_label=lab, change_pct=r.change_pct,
                             ci_lo=r.ci_lo, ci_hi=r.ci_hi, color=report.COL[r.controller]))
    pd.concat(tables).to_csv(out / "paired_vs_baseline.csv", index=False)
    report.fig_forest(pd.DataFrame(rows), out / "fig_vs_baseline.png", "MPC against the baseline controller", "baseline", unit_of)

    pv = []
    for m in ratio_metrics:
        for a in ["mpc-ridge", "mpc-gbm", "mpc-oracle"]:
            pv.append(ex.paired_difference(df, m, a, "mpc-persistence", absolute=m in absolute))
    pv = pd.DataFrame(pv)
    pv.to_csv(out / "paired_vs_persistence.csv", index=False)
    rows2 = [dict(label={"mpc-ridge": "Ridge (linear)", "mpc-gbm": "Boosted trees", "mpc-oracle": "Oracle (limit)"}[r.a],
                  metric_label=ratio_metrics[r.metric], change_pct=r.change_pct, ci_lo=r.ci_lo, ci_hi=r.ci_hi,
                  color=report.COL[r.a]) for _, r in pv.iterrows()]
    report.fig_forest(pd.DataFrame(rows2), out / "fig_value_of_forecast.png",
                      "What a better wind forecast adds to the MPC", "MPC + persistence", unit_of)

    # absolute overspeed (percent of rated speed), per controller, mean over all runs and worst case
    ov = df.groupby("controller").agg(mean_max_overspeed_pct=("max_overspeed_pct", "mean"),
                                      worst_overspeed_pct=("max_overspeed_pct", "max"),
                                      mpc_failures=("mpc_failures", "sum")).reset_index()
    ov.to_csv(out / "overspeed_and_failures.csv", index=False)
    by_speed = df.pivot_table(index="mean", columns="controller", values="energy_kWh", aggfunc="mean")
    by_speed.to_csv(out / "energy_by_wind_speed.csv")

    # one example run for the time-trace figure
    mean_ex, seed_ex = (14.0 if args.quick else 13.0), ex.TEST_SEEDS[0]
    # same duration as the evaluation runs, so this wind is exactly one of the test winds
    v = rotor_effective_wind(mean_ex, dur_eval, ex.DT_SIM, seed=seed_ex)
    traces = {"baseline": simulate(plant, BaselineController(plant, dt=ex.DT_SIM), v, dt_sim=ex.DT_SIM, seed=seed_ex)}
    for c in ["mpc-persistence", "mpc-ridge", "mpc-gbm", "mpc-oracle"]:
        mpc = LinearTimeVaryingMPC(plant, MPCConfig(**pick), label=c)
        traces[c] = simulate(plant, mpc, v, dt_sim=ex.DT_SIM, ctrl_dt=mpc.cfg.dt,
                             forecaster=forecasters[c.replace("mpc-", "")], seed=seed_ex)
    report.fig_traces(traces, plant.t, out / "fig_time_traces.png")

    summary = dict(chosen_weights=pick, n_runs=int(len(df)), test_means=ex.TEST_MEANS, test_seeds=len(ex.TEST_SEEDS),
                   example_trace=dict(mean=mean_ex, seed=seed_ex), quick=bool(args.quick),
                   mpc_failures=int(df.mpc_failures.sum()))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ---- markdown tables for the README (every number in the README tables is copied from here)
    def md(table: pd.DataFrame, floatfmt="{:.2f}") -> str:
        cols = list(table.columns)
        lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
        for _, r in table.iterrows():
            lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, float) else str(v) for v in r.values) + " |")
        return "\n".join(lines)

    names = {"mpc-persistence": "MPC + persistence", "mpc-ridge": "MPC + ridge", "mpc-gbm": "MPC + boosted trees",
             "mpc-oracle": "MPC + oracle"}
    parts = [f"# Summary of results (generated by scripts/run_all.py)\n\nchosen weights: `{json.dumps(pick)}`; "
             f"{len(df)} runs; test wind speeds {ex.TEST_MEANS}; {len(ex.TEST_SEEDS)} seeds each.\n"]
    for m, lab in ratio_metrics.items():
        s_ = ex.paired_summary(df, m, absolute=m in absolute)
        u = "deg/s" if m in absolute else "%"
        t_ = pd.DataFrame({"controller": [names[c] for c in s_.controller], f"change vs baseline ({u})": s_.change_pct,
                           "95% CI low": s_.ci_lo, "95% CI high": s_.ci_hi})
        parts.append(f"## {lab}: change vs baseline ({u})\n\n" + md(t_) + "\n")
    for m, lab in ratio_metrics.items():
        r_ = pv[pv.metric == m]
        u = "deg/s" if m in absolute else "%"
        t_ = pd.DataFrame({"controller": [names[c] for c in r_.a], f"change vs MPC + persistence ({u})": r_.change_pct,
                           "95% CI low": r_.ci_lo, "95% CI high": r_.ci_hi})
        parts.append(f"## {lab}: change vs MPC + persistence ({u})\n\n" + md(t_) + "\n")
    e_ = by_speed.copy(); e_.columns = [names.get(c, c) for c in e_.columns]; e_ = e_.reset_index().rename(columns={"mean": "mean wind (m/s)"})
    parts.append("## Mean energy per run by wind speed (kWh)\n\n" + md(e_) + "\n")
    o_ = ov.copy(); o_["controller"] = [names.get(c, c) for c in o_.controller]
    parts.append("## Overspeed (percent of rated speed) and solver failures\n\n" + md(o_, "{:.3f}") + "\n")
    fe_h = fe.assign(se=fe.mse * fe.n).groupby(["forecaster", "horizon_s"]).apply(lambda g: g.se.sum() / g.n.sum()).unstack(0)
    fe_h = fe_h.loc[[0.25, 1.75, 3.75, 5.75, 7.75]].reset_index()
    parts.append("## Forecast mean squared error (m/s)^2 by lead time\n\n" + md(fe_h, "{:.3f}") + "\n")
    parts.append("## Per wind-speed energy change vs baseline (%), mean over seeds\n\n")
    piv = df.pivot_table(index=["mean", "seed"], columns="controller", values="energy_kWh")
    rows_ = []
    for mm in sorted(piv.index.get_level_values(0).unique()):
        rr = {"mean wind (m/s)": mm}
        for c in ["mpc-persistence", "mpc-ridge", "mpc-gbm", "mpc-oracle"]:
            rr[names[c]] = float((100 * (piv.loc[mm][c] / piv.loc[mm]["baseline"] - 1)).mean())
        rows_.append(rr)
    parts.append(md(pd.DataFrame(rows_)) + "\n")
    # ---- stage 5: sensitivity to two plant constants I could not confirm against the NREL report
    sens_path = out / "sensitivity.csv"
    if not sens_path.exists() or args.force:
        log("stage 5: sensitivity to torque rate and tower frequency")
        t0_ = ex.Turbine()
        scen = {"torque rate 15000 N m/s (HSS)": dict(max_torque_rate=97.0 * 1.5e4),
                "tower mode 0.324 Hz": dict(tower_stiff=t0_.tower_mass * (2 * np.pi * 0.324) ** 2)}
        s_means, s_seeds = ([14.0], [2000]) if args.quick else ([11.4, 16.0], ex.TEST_SEEDS[:4])
        s_tasks = []
        for name_, over in scen.items():
            for t_ in ex.evaluation_tasks(pick, duration=dur_eval, means=s_means, seeds=s_seeds,
                                          controllers=["baseline", "mpc-persistence", "mpc-ridge", "mpc-oracle"]):
                s_tasks.append({**t_, "plant_over": over, "scenario": name_})
        sdf = ex.run_many(s_tasks, forecasters, n_jobs=args.jobs, checkpoint=out / "sensitivity_checkpoint.jsonl")
        sdf.to_csv(sens_path, index=False)
    sdf = pd.read_csv(sens_path)
    sens_rows = []
    ref_runs = df[df["mean"].isin(sdf["mean"].unique()) & df.seed.isin(sdf.seed.unique())].assign(scenario="default plant (reference)")
    for sc, g in pd.concat([ref_runs, sdf]).groupby("scenario", sort=False):
        for m_, lab_ in [("energy_kWh", "energy (%)"), ("tower_del_proxy", "tower fatigue proxy (%)")]:
            for c_ in ["mpc-persistence", "mpc-ridge", "mpc-oracle"]:
                pt, lo_, hi_ = ex._interval(ex._seed_matrix(g, m_, c_, "baseline", False))
                sens_rows.append({"scenario": sc, "metric": lab_, "controller": c_,
                                  "change vs baseline": f"{pt:+.2f} [{lo_:+.2f}, {hi_:+.2f}]"})
    sens_tab = pd.DataFrame(sens_rows)

    # per wind-speed comparisons with their own 95% intervals (the pooled average hides differences between speeds)
    pb = pd.concat([ex.per_bin_summary(df, m, a, b)
                    for m in ["energy_kWh", "tower_del_proxy"]
                    for a, b in [("mpc-ridge", "mpc-persistence"), ("mpc-gbm", "mpc-persistence"),
                                 ("mpc-oracle", "mpc-persistence"), ("mpc-oracle", "baseline"),
                                 ("mpc-persistence", "baseline")]])
    pb.to_csv(out / "per_wind_speed_changes.csv", index=False)
    parts.append("## Per wind-speed changes (%), 95% t interval over the seeds of each speed\n\n")
    for m, lab in [("energy_kWh", "Energy"), ("tower_del_proxy", "Tower fatigue proxy")]:
        tab = []
        for (a, b), g in pb[pb.metric == m].groupby(["a", "b"], sort=False):
            tab.append({"comparison": f"{names.get(a, a)} vs {names.get(b, b)}",
                        **{f"{r['mean']:g} m/s": f"{r.change:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]" for _, r in g.iterrows()}})
        parts.append(f"### {lab}\n\n" + md(pd.DataFrame(tab)) + "\n")
    sens_tab["controller"] = [names.get(c, c) for c in sens_tab.controller]
    parts.append("## Sensitivity (mean wind 11.4 and 16 m/s, seeds 2000 to 2003; same MPC weights, not retuned)\n\n" + md(sens_tab) + "\n")
    (out / "summary.md").write_text("\n".join(parts), encoding="utf-8")
    log("done")


if __name__ == "__main__":
    main()
