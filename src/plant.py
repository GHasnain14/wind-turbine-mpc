"""Nonlinear plant: rotor speed + tower fore-aft mode + rate-limited actuators.

State vector  s = [omega, x, xdot, beta, tg]
    omega  rotor speed on the LSS, rad/s
    x      tower-top fore-aft displacement (first mode), m
    xdot   its velocity, m/s
    beta   blade pitch (collective), rad
    tg     generator torque on the LSS, N m

Inputs  tg_cmd, beta_cmd : commanded torque and pitch. Both pass through a
rate limiter (ROSCO limits) and are held constant over each simulation step.

Wind input v is the rotor-effective wind speed (m/s). The relative wind seen
by the rotor is v - xdot, so the tower motion feeds back into torque and thrust.
"""
from __future__ import annotations

import numpy as np

from .turbine import Aero, Turbine


class Plant:
    def __init__(self, aero: Aero | None = None):
        self.aero = aero or Aero()
        self.t = self.aero.t

    # continuous dynamics for fixed (beta, tg)
    def deriv(self, y, beta, tg, v):
        omega, x, xd = y
        v_rel = max(v - xd, 0.5)
        ta = self.aero.torque(omega, v_rel, beta)
        th = self.aero.thrust(omega, v_rel, beta)
        t = self.t
        domega = (ta - tg) / t.inertia
        dxd = (th - t.tower_damping * xd - t.tower_stiff * x) / t.tower_mass
        return np.array([domega, xd, dxd])

    def step(self, s, tg_cmd, beta_cmd, v, dt):
        """Advance one step of length dt with RK4. Returns the new state."""
        t = self.t
        omega, x, xd, beta, tg = s
        tg_new = tg + np.clip(tg_cmd - tg, -t.max_torque_rate * dt, t.max_torque_rate * dt)
        tg_new = float(np.clip(tg_new, 0.0, t.max_torque))
        b_new = beta + np.clip(beta_cmd - beta, -t.max_pitch_rate * dt, t.max_pitch_rate * dt)
        b_new = float(np.clip(b_new, t.min_pitch, t.max_pitch))
        y = np.array([omega, x, xd])
        k1 = self.deriv(y, b_new, tg_new, v)
        k2 = self.deriv(y + 0.5 * dt * k1, b_new, tg_new, v)
        k3 = self.deriv(y + 0.5 * dt * k2, b_new, tg_new, v)
        k4 = self.deriv(y + dt * k3, b_new, tg_new, v)
        y = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        y[0] = max(y[0], 0.05)
        return np.array([y[0], y[1], y[2], b_new, tg_new])

    def electrical_power(self, s):
        return self.t.efficiency * s[4] * s[0]

    def thrust_now(self, s, v):
        return self.aero.thrust(s[0], max(v - s[2], 0.5), s[3])

    def steady_state(self, v):
        """Operating point (omega, beta, tg) of a well-tuned turbine at constant wind v."""
        from scipy.optimize import brentq
        t = self.t
        omega_opt = t.tsr_opt * v / t.radius
        if omega_opt <= t.rated_speed:
            omega = max(omega_opt, t.min_speed)
            tg = self.aero.k_region2() * omega ** 2
            return omega, 0.0, min(tg, t.rated_torque)
        omega = t.rated_speed
        f = lambda b: self.aero.torque(omega, v, b) - t.rated_torque
        if f(0.0) <= 0:       # not enough wind for rated torque at this speed
            return omega, 0.0, self.aero.torque(omega, v, 0.0)
        beta = brentq(f, 0.0, 0.52)
        return omega, beta, t.rated_torque

    def initial_state(self, v):
        omega, beta, tg = self.steady_state(v)
        # tower rest position under steady thrust
        th = self.aero.thrust(omega, v, beta)
        return np.array([omega, th / self.t.tower_stiff, 0.0, beta, tg])
