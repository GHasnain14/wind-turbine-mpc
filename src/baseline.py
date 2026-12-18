"""Simplified, ROSCO-inspired baseline controller (not the ROSCO code).

Torque:  Region 2 uses T = K w^2, a linear Region 2.5 ramp joins it to rated
         torque, Region 3 holds rated power (T = P / w, as in ROSCO's NREL 5 MW case).
Pitch:   gain-scheduled PI on rotor speed error, anti-windup by clamping the
         integrator, active only above rated speed (pitch stays at its
         minimum otherwise).

It uses only the measured rotor speed. It does not see the wind.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .plant import Plant


class BaselineController:
    name = "baseline"

    def __init__(self, plant: Plant, wn: float = 0.6, zeta: float = 0.7, dt: float = 0.1,
                 constant_power: bool = True):
        self.plant = plant
        self.t = plant.t
        self.dt = dt
        self.constant_power = constant_power   # constant-power Region 3 (my simplification; check ROSCO's own VS_ControlMode numbering)
        self.k2 = plant.aero.k_region2()
        self.omega_2 = 0.9 * self.t.rated_speed        # start of Region 2.5
        t2 = self.k2 * self.omega_2 ** 2
        self.slope25 = (self.t.rated_torque - t2) / (self.t.rated_speed - self.omega_2)
        self.t2 = t2
        self._schedule(wn, zeta)
        self.reset()

    def _schedule(self, wn, zeta):
        """Tabulate PI gains against the steady Region-3 pitch angle."""
        t = self.t
        aero = self.plant.aero
        betas, kps, kis = [], [], []
        for v in np.linspace(t.v_rated + 0.05, 25.0, 40):
            f = lambda b: aero.torque(t.rated_speed, v, b) - t.rated_torque
            if f(0.0) <= 0:
                continue
            b = brentq(f, 0.0, 0.52)
            h = 1e-3
            dta_db = (aero.torque(t.rated_speed, v, b + h) - aero.torque(t.rated_speed, v, b - h)) / (2 * h)
            s = abs(dta_db)
            betas.append(b)
            kps.append(2 * zeta * wn * t.inertia / s)
            kis.append(wn ** 2 * t.inertia / s)
        self.sched_beta = np.array(betas)
        self.sched_kp = np.array(kps)
        self.sched_ki = np.array(kis)

    def reset(self, beta0: float = 0.0):
        self.integral = beta0

    def torque_curve(self, omega):
        t = self.t
        if omega <= self.omega_2:
            return self.k2 * max(omega, t.min_speed) ** 2
        if omega < t.rated_speed:
            return self.t2 + self.slope25 * (omega - self.omega_2)
        if self.constant_power:
            return min(t.rated_power / (t.efficiency * omega), t.max_torque)
        return t.rated_torque

    def act(self, k, omega, beta_now, **_):
        t = self.t
        tg = self.torque_curve(omega)
        kp = float(np.interp(beta_now, self.sched_beta, self.sched_kp))
        ki = float(np.interp(beta_now, self.sched_beta, self.sched_ki))
        err = omega - t.rated_speed
        self.integral = float(np.clip(self.integral + ki * err * self.dt, t.min_pitch, t.max_pitch))
        beta = float(np.clip(kp * err + self.integral, t.min_pitch, t.max_pitch))
        return tg, beta
