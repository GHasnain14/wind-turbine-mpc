"""Figures and tables for the README. Plain matplotlib, no extra style package needed."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import experiments as ex

COL = {"baseline": "#4b5563", "mpc-persistence": "#0369a1", "mpc-ridge": "#15803d",
       "mpc-gbm": "#c2410c", "mpc-oracle": "#7c3aed"}
LABEL = {"baseline": "Baseline", "mpc-persistence": "MPC + persistence", "mpc-ridge": "MPC + ridge",
         "mpc-gbm": "MPC + boosted trees", "mpc-oracle": "MPC + oracle (limit)"}


def _style():
    plt.rcParams.update({
        "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120,
        "savefig.dpi": 200, "savefig.bbox": "tight", "axes.titleweight": "regular", "axes.titlelocation": "left",
    })


def fig_traces(traces: dict, plant_t, path):
    """traces: controller -> SimResult, all on the same wind. Shows a window after start-up."""
    _style()
    fig, axes = plt.subplots(5, 1, figsize=(7.2, 8.0), sharex=True)
    t0, t1 = 100, 220
    any_res = next(iter(traces.values()))
    sl = (any_res.t >= t0) & (any_res.t <= t1)
    axes[0].plot(any_res.t[sl], any_res.v[sl], color="#0c4a6e", lw=1.2)
    axes[0].set_ylabel("wind (m/s)"); axes[0].set_title("Rotor-effective wind the turbines see")
    for name, r in traces.items():
        kw = dict(color=COL[name], lw=1.3 if name != "baseline" else 1.6, alpha=0.95)
        axes[1].plot(r.t[sl], r.omega[sl] / plant_t.rated_speed, label=LABEL[name], **kw)
        axes[2].plot(r.t[sl], np.degrees(r.beta[sl]), **kw)
        axes[3].plot(r.t[sl], r.power[sl] / 1e6, **kw)
        axes[4].plot(r.t[sl], r.x[sl], **kw)
    axes[1].axhline(1.0, color="k", lw=0.6, ls=":")
    axes[1].set_ylabel("rotor speed / rated"); axes[1].set_title("Rotor speed")
    axes[2].set_ylabel("pitch (deg)"); axes[2].set_title("Blade pitch")
    axes[3].set_ylabel("power (MW)"); axes[3].set_title("Electrical power")
    axes[4].set_ylabel("tower top (m)"); axes[4].set_title("Tower-top fore-aft position"); axes[4].set_xlabel("time (s)")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path); plt.close(fig)


def fig_forecast_error(fe: pd.DataFrame, path):
    _style()
    g = fe.groupby(["forecaster", "horizon_s"]).mse.mean().reset_index()
    g["rmse"] = np.sqrt(g.mse)
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    names = {"persistence": ("Persistence (2 s mean)", COL["mpc-persistence"]),
             "ridge": ("Ridge (linear)", COL["mpc-ridge"]), "gbm": ("Boosted trees", COL["mpc-gbm"])}
    for k, (lab, c) in names.items():
        d = g[g.forecaster == k]
        ax.plot(d.horizon_s, d.rmse, color=c, lw=2, label=lab, marker="o", ms=3)
    ax.set_xlabel("how far ahead (s)"); ax.set_ylabel("forecast error, RMSE (m/s)")
    ax.set_title("Forecast error grows with look-ahead time")
    ax.legend(frameon=False); ax.set_ylim(bottom=0)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_forest(rows: pd.DataFrame, path, title, ref_label, unit_of=None):
    """rows: columns label, metric_label, change_pct, ci_lo, ci_hi, color. unit_of: metric_label -> axis unit."""
    _style()
    unit_of = unit_of or {}
    metrics = list(dict.fromkeys(rows.metric_label))
    fig, axes = plt.subplots(1, len(metrics), figsize=(2.6 * len(metrics) + 1.0, 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    labels = list(dict.fromkeys(rows.label))
    for ax, m in zip(axes, metrics):
        d = rows[rows.metric_label == m].set_index("label").loc[labels]
        y = np.arange(len(labels))[::-1]
        ax.errorbar(d.change_pct, y, xerr=[d.change_pct - d.ci_lo, d.ci_hi - d.change_pct], fmt="none",
                    ecolor="#6b7280", elinewidth=1.4, capsize=3, zorder=1)
        ax.scatter(d.change_pct, y, c=d.color, s=36, zorder=2)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(m); ax.set_xlabel("change (" + unit_of.get(m, "%") + ")")
        ax.set_yticks(y)
        ax.margins(x=0.15)
    axes[0].set_yticklabels(labels)
    fig.suptitle(title + f"  (vs {ref_label}, 95% interval over seeds)", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_tradeoff(summ: pd.DataFrame, picked: dict, path):
    """Tuning result: one dot per weight setting, persistence-MPC on the tuning winds."""
    _style()
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    is_pick = np.array([(r.cfg_w_tower == picked["w_tower"]) and (r.cfg_w_speed == picked["w_speed"]) for _, r in summ.iterrows()])
    ax.scatter(summ.del_ratio[~is_pick], summ.energy_gain_pct[~is_pick], s=40, c="#6b7280", zorder=3)
    ax.scatter(summ.del_ratio[is_pick], summ.energy_gain_pct[is_pick], s=70, c="#c2410c", zorder=4)
    for _, r in summ.iterrows():
        ax.annotate(f"{r.cfg_w_tower:g} / {r.cfg_w_speed:g}", (r.del_ratio, r.energy_gain_pct),
                    textcoords="offset points", xytext=(4, 3), fontsize=7.5, color="#374151")
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.set_ylim(top=1.2)
    ax.text(ax.get_xlim()[1], 0.55, "minimum gain required, 0.5%", fontsize=7.5, va="bottom", ha="right")
    ax.axvline(1.0, color="#9ca3af", lw=0.8)
    ax.set_xlabel("tower fatigue proxy, MPC / baseline (lower is better)")
    ax.set_ylabel("energy gain vs baseline (%)")
    ax.set_title("Weight tuning: orange = chosen (labels: tower weight / speed weight)", fontsize=9)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
