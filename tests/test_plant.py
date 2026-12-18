"""Physics and controller sanity tests. Run with:  python -m pytest -q"""
import numpy as np
import pytest

from windmpc.baseline import BaselineController
from windmpc.plant import Plant
from windmpc.sim import metrics, rainflow, simulate
from windmpc.turbine import Aero, RotorTable
from windmpc.wind import kaimal_point, rotor_effective_wind


@pytest.fixture(scope="module")
def plant():
    return Plant(Aero())


def test_cp_table_shape_and_peak():
    tab = RotorTable()
    assert tab.cp_table.shape == (26, 36)
    i, j = np.unravel_index(tab.cp_table.argmax(), tab.cp_table.shape)
    assert tab.tsr[i] == pytest.approx(7.5)
    assert tab.pitch[j] == pytest.approx(0.0)
    assert 0.46 < tab.cp_table.max() < 0.47


def test_region2_gain_matches_rosco(plant):
    # ROSCO: VS_Rgn2K = 2.31055 on the high-speed shaft -> times gear ratio cubed on the LSS
    assert plant.aero.k_region2() == pytest.approx(2.31055 * 97 ** 3, rel=1e-3)


def test_rated_power_at_rated_wind(plant):
    om, beta, tg = plant.steady_state(12.0)
    p = plant.t.efficiency * tg * om
    assert p == pytest.approx(5.0e6, rel=1e-3)
    assert beta > 0


def test_tower_frequency_is_in_the_published_range(plant):
    # Published NREL 5 MW first fore-aft mode is about 0.32 Hz. The model gives 0.346 Hz (see README, Limitations).
    assert 0.30 < plant.t.tower_freq_hz < 0.36


def test_analytic_derivatives_match_finite_differences(plant):
    a = plant.aero
    om, v, b = 1.2, 10.0, 0.05
    out = a.derivs(om, v, b)
    h = 1e-5
    fd = [
        (a.torque(om + h, v, b) - a.torque(om - h, v, b)) / (2 * h),
        (a.torque(om, v + h, b) - a.torque(om, v - h, b)) / (2 * h),
        (a.torque(om, v, b + h) - a.torque(om, v, b - h)) / (2 * h),
        (a.thrust(om + h, v, b) - a.thrust(om - h, v, b)) / (2 * h),
        (a.thrust(om, v + h, b) - a.thrust(om, v - h, b)) / (2 * h),
        (a.thrust(om, v, b + h) - a.thrust(om, v, b - h)) / (2 * h),
    ]
    got = [out[2], out[3], out[4], out[5], out[6], out[7]]
    for g, f in zip(got, fd):
        assert g == pytest.approx(f, rel=1e-3)


@pytest.mark.parametrize("v", [8.0, 14.0, 20.0])
def test_baseline_holds_steady_state_in_constant_wind(plant, v):
    dt = 0.1
    ctrl = BaselineController(plant, dt=dt)
    s = plant.initial_state(v)
    ctrl.reset(s[3])
    om0 = s[0]
    for k in range(int(200 / dt)):
        tg, b = ctrl.act(k, s[0], s[3])
        s = plant.step(s, tg, b, v, dt)
    assert s[0] == pytest.approx(om0, rel=0.01)


def test_actuator_rate_limits_are_respected(plant):
    s = plant.initial_state(14.0)
    s2 = plant.step(s, tg_cmd=0.0, beta_cmd=1.0, v=14.0, dt=0.1)
    assert abs(s2[3] - s[3]) <= plant.t.max_pitch_rate * 0.1 + 1e-12
    assert abs(s2[4] - s[4]) <= plant.t.max_torque_rate * 0.1 + 1e-6


def test_energy_balance_closes(plant):
    """Aero energy in = generator energy out + stored kinetic energy (no losses in the shaft model)."""
    dt = 0.1
    v = rotor_effective_wind(10.0, 120.0, dt, seed=3)
    ctrl = BaselineController(plant, dt=dt)
    res = simulate(plant, ctrl, v, dt_sim=dt)
    e_aero = 0.0
    for i in range(v.size):
        e_aero += plant.aero.torque(res.omega[i], max(v[i] - res.xd[i], 0.5), res.beta[i]) * res.omega[i] * dt
    e_gen = (res.tg * res.omega).sum() * dt
    d_ke = 0.5 * plant.t.inertia * (res.omega[-1] ** 2 - res.omega[0] ** 2)
    # the rotor moves between samples, so allow a small discretisation gap
    assert (e_aero - e_gen) == pytest.approx(d_ke, rel=0.05, abs=2e5)


def test_wind_statistics():
    rng = np.random.default_rng(0)
    u = kaimal_point(10.0, 40000, 0.1, rng)
    sigma_target = 0.14 * (0.75 * 10 + 5.6)
    assert u.mean() == pytest.approx(10.0, abs=0.3)
    assert u.std() == pytest.approx(sigma_target, rel=0.25)   # finite record misses some low frequencies


def test_rainflow_counts_known_sequences():
    r, w = rainflow(np.array([0, 2, 0, 2, 0], dtype=float))
    assert sorted(r.tolist()) == [2.0, 2.0, 2.0, 2.0] and w.sum() == pytest.approx(2.0)   # two full cycles of range 2
    r, w = rainflow(np.zeros(10))
    assert r.size == 0 or np.all(r == 0)
    # ASTM E1049 example sequence: ranges and weights from the standard's table
    r, w = rainflow(np.array([-2, 1, -3, 5, -1, 3, -4, 4, -2], dtype=float))
    got = sorted(zip(r.tolist(), w.tolist()))
    assert got == sorted([(3, 0.5), (4, 0.5), (4, 1.0), (6, 0.5), (8, 0.5), (8, 0.5), (9, 0.5)])


@pytest.mark.parametrize("om,v,b", [(1.0, 8.0, 0.0), (1.2, 10.0, 0.05), (1.267, 16.0, 0.2), (0.9, 6.0, 0.0)])
def test_power_derivatives_match_finite_differences(plant, om, v, b):
    """The MPC cost is built from power_derivs: check its first and second derivatives numerically."""
    a = plant.aero
    pa, d_om, d_b, d2_om, d2_b = a.power_derivs(om, v, b)
    h = 1e-4
    f = lambda o, bb: a.power_derivs(o, v, bb)  # noqa: E731
    assert d_om == pytest.approx((f(om + h, b)[0] - f(om - h, b)[0]) / (2 * h), rel=2e-3, abs=1e3)
    assert d_b == pytest.approx((f(om, b + h)[0] - f(om, b - h)[0]) / (2 * h), rel=2e-3, abs=1e3)
    assert d2_om == pytest.approx((f(om + h, b)[1] - f(om - h, b)[1]) / (2 * h), rel=5e-3, abs=1e4)
    assert d2_b == pytest.approx((f(om, b + h)[2] - f(om, b - h)[2]) / (2 * h), rel=5e-3, abs=1e4)


def test_torque_balance_at_rated_wind(plant):
    om, beta, tg = plant.steady_state(12.0)
    assert plant.aero.torque(om, 12.0, beta) == pytest.approx(tg, rel=1e-3)


def test_metrics_on_a_constant_run(plant):
    from windmpc.sim import SimResult
    n = 1200
    ones = np.ones(n)
    res = SimResult(t=np.arange(n) * 0.1, v=12.0 * ones, omega=plant.t.rated_speed * ones, x=0 * ones, xd=0 * ones,
                    beta=0.1 * ones, tg=plant.t.rated_torque * ones, power=5.0e6 * ones, thrust=4.0e5 * ones)
    m = metrics(res, plant, 0.1, skip=60.0)
    assert m["pitch_travel_deg_per_s"] == pytest.approx(0.0, abs=1e-9)
    assert m["energy_kWh"] == pytest.approx(5.0e6 * (n * 0.1 - 60.0) / 3.6e6, rel=1e-9)   # constant power: P x T
    assert m["max_overspeed_pct"] == pytest.approx(0.0, abs=1e-9)
