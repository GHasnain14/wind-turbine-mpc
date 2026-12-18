"""Linear time-varying MPC for one turbine, solved as a QP with cvxpy.

Each control step (one real-time-iteration of sequential QP):
  1. Roll the nonlinear model forward over the horizon with the previous
     solution (shifted) and the wind forecast. This is the nominal trajectory.
  2. Linearise around it (analytic aero derivatives, exact discretisation).
  3. Solve one QP for the deviations and apply the first move.

Model states   y = [omega, x, xdot]   (rotor speed, tower-top position, velocity)
Decisions      U_k = [tg_k, beta_k]   actuator values at the END of interval k
Actuator ramp  inside an interval is linear, so the model uses the interval
               average (U_{k-1} + U_k) / 2. The plant rate-limits per 0.1 s step and
               then holds, so the two agree for moves at the rate limit and differ a
               little for small moves (the plant is up to about 0.25 s ahead).
Model          The MPC model is the plant model itself (same equations, same Cp table,
               exact state feedback). There is no model mismatch. See README, Limitations.

Cost, per interval: -(aerodynamic power / rated power), using a concave quadratic model
                    + overspeed penalty + tower velocity penalty
                    + torque / pitch rate penalties
                    + soft penalty on distance from the speed reference
                      (optimal tip-speed ratio below rated, rated speed above)
                    + soft floor on rotor speed
The speed reference and floor stop the rotor from drifting when the wind
forecast is poor. There is no terminal energy term.
The power cap (rated power) is a constraint. Speed limits are soft.
"""
from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np
from scipy.linalg import expm

from .plant import Plant


@dataclass
class MPCConfig:
    dt: float = 0.5            # MPC interval, s
    horizon: int = 16          # intervals (8 s)
    n_sub: int = 5             # RK4 sub-steps per interval in the nominal rollout
    w_power: float = 1.0       # reward for power / rated power per interval
    w_overspeed: float = 3000.0 # on ((omega - rated)/rated)^2, per interval
    w_floor: float = 50.0      # on ((speed floor - omega)/rated)^2, floor = 0.95 x min(rated, optimal-TSR speed)
    floor_factor: float = 0.95
    w_speed: float = 0.0       # on ((omega - reference)/rated)^2; reference = min(rated, optimal-TSR speed from the forecast)
    w_tower: float = 1.0       # on (tower velocity, m/s)^2
    w_rate_tg: float = 0.02    # on (torque change / max change per interval)^2
    w_rate_beta: float = 0.02  # on (pitch change / max change per interval)^2
    w_prox: float = 1e-3       # on scaled deviation from the nominal inputs
    omega_hard: float = 1.25   # hard-ish speed ceiling, x rated
    curv_min_om: float = 0.05  # floor on aero-power curvature in omega, per (rad/s)^2, scaled by rated power
    curv_min_b: float = 0.5    # floor on aero-power curvature in beta, per rad^2
    solver: str = "CLARABEL"


class LinearTimeVaryingMPC:
    name = "mpc"

    def __init__(self, plant: Plant, config: MPCConfig | None = None, label: str = "mpc"):
        self.plant = plant
        self.aero = plant.aero
        self.t = plant.t
        self.cfg = config or MPCConfig()
        self.name = label
        c, t = self.cfg, self.t
        N = c.horizon
        self.N = N
        # scales for conditioning
        self.sz = np.array([t.rated_speed, 0.5, 0.5])
        self.su = np.array([t.rated_torque, 0.2])
        self._build()
        self.reset()
        self.n_fail = 0
        self.n_inaccurate = 0      # solves that returned status optimal_inaccurate (accepted, but counted)
        self.last_error = None

    # ---------------------------------------------------------------- problem
    def _build(self):
        c, N = self.cfg, self.N
        P = lambda *shape: cp.Parameter(shape)
        self.p_A = [P(3, 3) for _ in range(N)]
        self.p_B = [P(3, 2) for _ in range(N)]
        self.p_cw = P(N)        # d electrical power / d omega_end (power cap)
        self.p_ct = P(N)        # d electrical power / d tg_eff (power cap)
        self.p_P0 = P(N)        # nominal electrical power per interval (power cap)
        self.p_ga = P(N)        # d aero power / d omega (scaled by eta / rated power)
        self.p_gb = P(N)        # d aero power / d beta
        self.p_ca = cp.Parameter(N, nonneg=True)  # curvature of aero power in omega (>= 0 after clipping)
        self.p_cb = cp.Parameter(N, nonneg=True)  # curvature of aero power in beta (>= 0 after clipping)
        self.p_om = P(N)        # nominal omega at interval end
        self.p_xd = P(N)        # nominal tower velocity at interval end
        self.p_floor = P(N)     # speed floor at interval end
        self.p_ref = P(N)       # soft speed reference at interval end
        self.p_rate_lo = P(N, 2)
        self.p_rate_hi = P(N, 2)
        self.p_u_lo = P(N, 2)
        self.p_u_hi = P(N, 2)
        self.p_dr = P(N, 2)     # nominal input rate (end - start) per interval
        self.p_pcap = cp.Parameter()

        dZ = cp.Variable((N + 1, 3))
        dU = cp.Variable((N, 2))
        s_over = cp.Variable(N, nonneg=True)
        s_hard = cp.Variable(N, nonneg=True)
        s_pow = cp.Variable(N, nonneg=True)
        s_low = cp.Variable(N, nonneg=True)
        self.dZ, self.dU = dZ, dU

        t = self.t
        cons = [dZ[0] == 0]
        cost = 0
        for k in range(N):
            du_prev = dU[k - 1] if k > 0 else np.zeros(2)
            du_eff = 0.5 * (du_prev + dU[k])
            cons.append(dZ[k + 1] == self.p_A[k] @ dZ[k] + self.p_B[k] @ du_eff)
            # actuator bounds and rates (deviation form)
            cons.append(dU[k] >= self.p_u_lo[k]); cons.append(dU[k] <= self.p_u_hi[k])
            d_rate = self.p_dr[k] + cp.multiply(self.su, dU[k] - du_prev)
            cons.append(d_rate >= self.p_rate_lo[k]); cons.append(d_rate <= self.p_rate_hi[k])
            # linearised electrical power
            d_om = self.sz[0] * dZ[k + 1][0]
            d_tg = self.su[0] * du_eff[0]
            power = self.p_P0[k] + self.p_ct[k] * d_tg + self.p_cw[k] * d_om
            cons.append(power <= self.p_pcap + s_pow[k] * t.rated_power)
            # speed soft limits
            om = self.p_om[k] + d_om
            cons.append(om <= t.rated_speed + s_over[k] * t.rated_speed)
            cons.append(om <= c.omega_hard * t.rated_speed + s_hard[k] * t.rated_speed)
            cons.append(om >= self.p_floor[k] - s_low[k] * t.rated_speed)
            xd = self.p_xd[k] + self.sz[2] * dZ[k + 1][2]
            d_beta = self.su[1] * du_eff[1]
            reward = self.p_ga[k] * d_om + self.p_gb[k] * d_beta - 0.5 * self.p_ca[k] * cp.square(d_om) - 0.5 * self.p_cb[k] * cp.square(d_beta)
            cost += -c.w_power * reward
            cost += c.w_overspeed * cp.square(s_over[k]) + 1e4 * cp.square(s_hard[k]) + 1e4 * s_pow[k]
            cost += c.w_floor * cp.square(s_low[k])
            cost += c.w_speed * cp.square((om - self.p_ref[k]) / t.rated_speed)
            cost += c.w_tower * cp.square(xd)
            cost += c.w_rate_tg * cp.square(d_rate[0] / (t.max_torque_rate * c.dt))
            cost += c.w_rate_beta * cp.square(d_rate[1] / (t.max_pitch_rate * c.dt))
            cost += c.w_prox * cp.sum_squares(dU[k])
        self.problem = cp.Problem(cp.Minimize(cost), cons)

    def reset(self):
        self._U = None

    # -------------------------------------------------------------- rollout
    def _rollout(self, y0, u_prev, U, v_f):
        """Nonlinear rollout over the horizon. Returns nominal states and per-step linear models."""
        c, t, N = self.cfg, self.t, self.N
        h = c.dt / c.n_sub
        Y = np.zeros((N + 1, 3)); Y[0] = y0
        As, Bs, tg_eff, b_eff = [], [], np.zeros(N), np.zeros(N)
        prev = u_prev.copy()
        for k in range(N):
            ue = 0.5 * (prev + U[k]); tg_eff[k], b_eff[k] = ue
            y = Y[k].copy()
            v = v_f[k]
            # linearise at the start of the interval
            ta, th, dta_dom, dta_dv, dta_db, dth_dom, dth_dv, dth_db = self.aero.derivs(y[0], max(v - y[2], 0.5), ue[1])
            Ac = np.zeros((3, 3)); Bc = np.zeros((3, 2))
            Ac[0, 0] = dta_dom / t.inertia
            Ac[0, 2] = -dta_dv / t.inertia
            Ac[1, 2] = 1.0
            Ac[2, 0] = dth_dom / t.tower_mass
            Ac[2, 1] = -t.tower_stiff / t.tower_mass
            Ac[2, 2] = (-dth_dv - t.tower_damping) / t.tower_mass
            Bc[0, 0] = -1.0 / t.inertia; Bc[0, 1] = dta_db / t.inertia
            Bc[2, 1] = dth_db / t.tower_mass
            # exact discretisation of dz/dt = Ac z + Bc u over dt
            M = np.zeros((5, 5)); M[:3, :3] = Ac * c.dt; M[:3, 3:] = Bc * c.dt
            E = expm(M)
            Ad, Bd = E[:3, :3], E[:3, 3:]
            # scale: z_s = z / sz, u_s = u / su
            As.append((Ad * self.sz[None, :]) / self.sz[:, None])
            Bs.append((Bd * self.su[None, :]) / self.sz[:, None])
            for _ in range(c.n_sub):
                y = self._rk4(y, ue[1], ue[0], v, h)
            Y[k + 1] = y
            prev = U[k]
        return Y, As, Bs, tg_eff, b_eff

    def _rk4(self, y, beta, tg, v, h):
        d = self.plant.deriv
        k1 = d(y, beta, tg, v); k2 = d(y + 0.5 * h * k1, beta, tg, v)
        k3 = d(y + 0.5 * h * k2, beta, tg, v); k4 = d(y + h * k3, beta, tg, v)
        return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    # ------------------------------------------------------------------ act
    def act(self, k, state, v_forecast):
        """state = plant state [omega, x, xd, beta, tg]; v_forecast = interval-mean wind, length N."""
        c, t, N = self.cfg, self.t, self.N
        y0 = np.array(state[:3], dtype=float)
        u_prev = np.array([state[4], state[3]])
        if self._U is None:
            U = np.tile(u_prev, (N, 1))
        else:
            U = np.vstack([self._U[1:], self._U[-1:]])
        v_f = np.asarray(v_forecast, dtype=float)
        Y, As, Bs, tg_eff, b_eff = self._rollout(y0, u_prev, U, v_f)

        for i in range(N):
            self.p_A[i].value = As[i]; self.p_B[i].value = Bs[i]
        eta = t.efficiency
        om_end = Y[1:, 0]
        self.p_om.value = om_end
        self.p_xd.value = Y[1:, 2]
        om_ref = np.minimum(t.rated_speed, t.tsr_opt * v_f / t.radius)
        self.p_floor.value = c.floor_factor * om_ref
        self.p_ref.value = om_ref
        self.p_P0.value = eta * tg_eff * om_end
        self.p_cw.value = eta * tg_eff
        self.p_ct.value = eta * om_end
        self.p_pcap.value = t.rated_power
        U_all = np.vstack([u_prev[None, :], U])
        max_d = np.array([t.max_torque_rate, t.max_pitch_rate]) * c.dt
        rate = U_all[1:] - U_all[:-1]
        self.p_dr.value = rate
        self.p_rate_lo.value = -max_d[None, :] * np.ones((N, 2))
        self.p_rate_hi.value = max_d[None, :] * np.ones((N, 2))
        lo = np.array([0.0, t.min_pitch]); hi = np.array([t.max_torque, t.max_pitch])
        self.p_u_lo.value = (lo[None, :] - U) / self.su[None, :]
        self.p_u_hi.value = (hi[None, :] - U) / self.su[None, :]
        # separable concave model of aerodynamic power around the nominal trajectory
        ga = np.zeros(N); gb = np.zeros(N); ca = np.zeros(N); cb = np.zeros(N)
        scale = eta / t.rated_power
        for i in range(N):
            _, d_om, d_b, d2_om, d2_b = self.aero.power_derivs(Y[i + 1, 0], max(v_f[i] - Y[i + 1, 2], 0.5), b_eff[i])
            ga[i] = scale * d_om; gb[i] = scale * d_b
            ca[i] = max(-scale * d2_om, c.curv_min_om); cb[i] = max(-scale * d2_b, c.curv_min_b)
        self.p_ga.value = ga; self.p_gb.value = gb; self.p_ca.value = ca; self.p_cb.value = cb
        try:
            self.problem.solve(solver=c.solver)
            ok = self.problem.status in ("optimal", "optimal_inaccurate") and self.dU.value is not None
            if ok and self.problem.status == "optimal_inaccurate":
                self.n_inaccurate += 1
        except cp.error.SolverError as exc:   # solver trouble: fall back to holding the last inputs
            self.last_error = repr(exc)
            ok = False
        if not ok:
            self.n_fail += 1
            self._U = None
            return float(u_prev[0]), float(u_prev[1])
        Unew = U + self.dU.value * self.su[None, :]
        Unew[:, 0] = np.clip(Unew[:, 0], 0.0, t.max_torque)
        Unew[:, 1] = np.clip(Unew[:, 1], t.min_pitch, t.max_pitch)
        self._U = Unew
        return float(Unew[0, 0]), float(Unew[0, 1])
