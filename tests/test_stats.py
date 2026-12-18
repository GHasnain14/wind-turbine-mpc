"""Tests for the statistics and the experiment plumbing (no MPC solves except one tiny resume test)."""
import numpy as np
import pandas as pd
import pytest

from windmpc import experiments as ex


def _runs(ratio=1.10, seeds=(1, 2, 3, 4), means=(8.0, 12.0)):
    rows = []
    for m in means:
        for s in seeds:
            base = 100.0 * m + s
            rows.append(dict(controller="baseline", mean=m, seed=s, energy_kWh=base))
            rows.append(dict(controller="mpc-x", mean=m, seed=s, energy_kWh=base * ratio))
    return pd.DataFrame(rows)


def test_paired_summary_constant_ratio_gives_that_percentage_with_zero_width_interval():
    out = ex.paired_summary(_runs(1.10), "energy_kWh")
    r = out[out.controller == "mpc-x"].iloc[0]
    assert r.change_pct == pytest.approx(10.0)
    assert r.ci_lo == pytest.approx(10.0) and r.ci_hi == pytest.approx(10.0)


def test_paired_summary_absolute_mode_uses_plain_differences():
    df = _runs(1.0)
    df.loc[df.controller == "mpc-x", "energy_kWh"] += 5.0
    out = ex.paired_summary(df, "energy_kWh", absolute=True)
    assert out.iloc[0].change_pct == pytest.approx(5.0)


def test_interval_widens_with_scatter_and_covers_the_mean():
    rng = np.random.default_rng(0)
    mat = rng.normal(2.0, 1.0, size=(5, 8))
    pt, lo, hi = ex._interval(mat)
    assert lo < pt < hi and hi - lo > 0.5


def _tuning_df(settings):
    """settings: list of (w_tower, energy gain %, tower ratio, overspeed excess pp). One wind, one baseline row."""
    rows = [dict(controller="baseline", mean=10.0, seed=1, energy_kWh=100.0, tower_del_proxy=1.0, max_overspeed_pct=1.0,
                 cfg_w_tower=np.nan, cfg_w_speed=np.nan, cfg_w_rate_beta=np.nan)]
    for wt, gain, ratio, over in settings:
        rows.append(dict(controller="mpc-persistence", mean=10.0, seed=1, energy_kWh=100.0 * (1 + gain / 100),
                         tower_del_proxy=ratio, max_overspeed_pct=1.0 + over, cfg_w_tower=wt, cfg_w_speed=0.0,
                         cfg_w_rate_beta=0.3))
    return pd.DataFrame(rows)


def test_choose_weights_prefers_lowest_tower_load_among_qualifying_settings():
    df = _tuning_df([(10, 1.0, 1.3, 0.0), (20, 0.8, 0.9, 0.0), (30, 2.0, 0.5, 1.0)])   # last one fails the overspeed rule
    pick, _ = ex.choose_weights(df)
    assert pick["w_tower"] == 20.0                      # qualifies and has the lowest tower load


def test_choose_weights_falls_back_to_highest_energy_when_nothing_qualifies():
    pick, _ = ex.choose_weights(_tuning_df([(10, 0.1, 1.0, 0.0), (20, 0.3, 1.0, 0.0)]))
    assert pick["w_tower"] == 20.0


def test_run_many_resumes_from_a_checkpoint_and_skips_a_cut_last_line(tmp_path):
    ck = tmp_path / "ck.jsonl"
    tasks = [dict(ctrl="baseline", mean=8.0, seed=s, duration=70.0, cfg={}) for s in (1, 2)]
    first = ex.run_many(tasks[:1], {}, n_jobs=1, checkpoint=ck)
    with open(ck, "a", encoding="utf-8") as f:
        f.write('{"key": "cut')                          # simulate a run killed in mid-write
    both = ex.run_many(tasks, {}, n_jobs=1, checkpoint=ck)
    assert len(both) == 2
    assert both.loc[0, "energy_kWh"] == first.loc[0, "energy_kWh"]     # the first run came from the checkpoint
