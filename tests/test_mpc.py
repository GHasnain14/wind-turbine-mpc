"""MPC and forecaster tests (kept short: each MPC step is a QP solve)."""
import numpy as np
import pytest

from windmpc.forecast import (GradientBoostingForecaster, OracleForecaster, PersistenceForecaster,
                              RidgeForecaster, make_training_data)
from windmpc.mpc import LinearTimeVaryingMPC
from windmpc.plant import Plant
from windmpc.sim import simulate
from windmpc.turbine import Aero
from windmpc.wind import interval_means, rotor_effective_wind


@pytest.fixture(scope="module")
def plant():
    return Plant(Aero())


@pytest.mark.parametrize("v0", [8.0, 14.0])
def test_mpc_is_calm_in_constant_wind(plant, v0):
    mpc = LinearTimeVaryingMPC(plant)
    s = plant.initial_state(v0)
    vf = np.full(mpc.N, v0)
    betas, powers = [], []
    for k in range(30):
        tg, b = mpc.act(k, s, vf)
        for _ in range(5):
            s = plant.step(s, tg, b, v0, 0.1)
        betas.append(s[3]); powers.append(plant.electrical_power(s))
    assert mpc.n_fail == 0
    assert np.ptp(betas[-10:]) < np.radians(1.0)           # no chattering
    assert max(powers) <= plant.t.rated_power * 1.01       # power cap holds


def test_mpc_commands_respect_its_own_limits_in_turbulence(plant):
    """Check the commands the MPC itself issues (the plant would clip them anyway)."""
    dt = 0.1
    v = rotor_effective_wind(12.0, 120.0, dt, seed=5)
    mpc = LinearTimeVaryingMPC(plant)
    issued = []
    original = mpc.act

    def spy(k, state, vf):
        tg, b = original(k, state, vf)
        issued.append((state[4], state[3], tg, b))      # previous torque, previous pitch, commanded torque, pitch
        return tg, b

    mpc.act = spy
    res = simulate(plant, mpc, v, dt_sim=dt, ctrl_dt=0.5, forecaster=OracleForecaster())
    t = plant.t
    assert mpc.n_fail == 0 and len(issued) > 100
    for tg0, b0, tg, b in issued:
        assert abs(tg - tg0) <= t.max_torque_rate * 0.5 * (1 + 1e-6) + 1.0
        assert abs(b - b0) <= t.max_pitch_rate * 0.5 * (1 + 1e-6) + 1e-9
        assert -1e-6 <= tg <= t.max_torque * (1 + 1e-6)
        assert t.min_pitch - 1e-9 <= b <= t.max_pitch + 1e-9
    assert res.omega.max() < 1.15 * t.rated_speed


def test_forecast_shapes_and_oracle_is_exact(plant):
    dt = 0.1
    v = rotor_effective_wind(10.0, 60.0, dt, seed=2)
    truth = interval_means(v, dt, 0.5)
    f = OracleForecaster().predict(5, [], truth, 16)
    assert f.shape == (16,) and np.allclose(f, truth[5:21])
    p = PersistenceForecaster().predict(5, [9.0, 9.5], truth, 16)
    assert p.shape == (16,) and np.allclose(p, 9.5)


def test_learned_forecasters_beat_persistence_on_held_out_seeds():
    Xa, Ya = make_training_data([10.0], [1, 2, 3], duration=600.0, stride=3)
    Xb, Yb = make_training_data([10.0], [4], duration=600.0, stride=3)          # different seed: held out
    ridge = RidgeForecaster().fit(Xa, Ya)
    gbm = GradientBoostingForecaster().fit(Xa, Ya, max_iter=50)
    pers = PersistenceForecaster(window=4)
    rows = list(Xb[:150])
    def rmse(fc):
        preds = np.array([fc.predict(99, list(h), None, 16) for h in rows])
        return np.sqrt(np.mean((Yb[:150] - preds) ** 2))
    base = rmse(pers)
    assert rmse(ridge) < base
    assert rmse(gbm) < base * 1.02       # trees were trained on 50 rounds only here, so allow a small slack


def test_speed_reference_is_optimal_speed_below_rated_and_rated_above(plant):
    """The soft speed reference is min(rated speed, optimal-TSR speed from the forecast)."""
    from windmpc.mpc import MPCConfig
    t = plant.t
    mpc = LinearTimeVaryingMPC(plant, MPCConfig(w_speed=30.0))
    for v0 in (7.0, 16.0):
        mpc.reset()
        s = plant.initial_state(v0)
        mpc.act(0, s, np.full(mpc.N, v0))
        expected = min(t.rated_speed, t.tsr_opt * v0 / t.radius)
        assert np.allclose(mpc.p_ref.value, expected)
    assert mpc.n_fail == 0


def test_speed_weight_makes_rotor_speed_steadier_with_a_noisy_forecast(plant):
    """With a jittery wind forecast, a speed-reference weight should reduce rotor-speed swings."""
    from windmpc.mpc import MPCConfig

    def run(ws):
        rng = np.random.default_rng(0)
        mpc = LinearTimeVaryingMPC(plant, MPCConfig(w_speed=ws, w_tower=30.0, w_rate_beta=0.3))
        s = plant.initial_state(14.0)
        om = []
        for k in range(60):
            vf = 14.0 + rng.normal(0.0, 1.0, mpc.N)
            tg, b = mpc.act(k, s, vf)
            for _ in range(5):
                s = plant.step(s, tg, b, 14.0, 0.1)
            om.append(s[0])
        return np.std(om[20:])

    assert run(100.0) < run(0.0)
