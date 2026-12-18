"""NREL 5 MW reference turbine: constants, rotor tables and aerodynamics.

Sources (all open):
  * Cp/Ct table: ROSCO toolbox, Examples/Test_Cases/NREL-5MW/Cp_Ct_Cq.NREL5MW.txt
    (Apache-2.0, copy in data/nrel5mw). Its peak Cp is 0.4659 at TSR 7.5, which
    is lower than the 0.482 in the original NREL report. We use the table as is.
  * Inertia, gearbox, rated values, rate limits: ROSCO NREL5MW.yaml / DISCON.IN
  * Tower first fore-aft mode: computed from the NREL ElastoDyn tower files
    (modal mass 4.04e5 kg, stiffness 1.91e6 N/m, 0.346 Hz).

All rotor quantities are on the low-speed shaft (LSS).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "nrel5mw"


@dataclass(frozen=True)
class Turbine:
    radius: float = 63.0            # m
    rho: float = 1.225              # kg/m3
    inertia: float = 43_702_538.0   # kg m2, total drivetrain on the LSS
    gear_ratio: float = 97.0
    efficiency: float = 0.944       # generator and converter, applied to power only
    rated_power: float = 5.0e6      # W, electrical
    rated_speed: float = 1.26711    # rad/s, LSS
    rated_torque: float = 97.0 * 4.30935e4   # N m, LSS (43,093.5 N m on the HSS)
    max_torque: float = 97.0 * 4.74029e4     # N m, LSS, hard limit
    max_torque_rate: float = 97.0 * 4.0e4    # N m/s on the LSS (4e4 N m/s on the HSS). Source not confirmed; the NREL baseline DISCON is reported as 15000. See sensitivity stage.
    max_pitch_rate: float = 0.1745  # rad/s (10 deg/s)
    min_pitch: float = 0.0          # rad
    max_pitch: float = 1.57         # rad
    min_speed: float = 0.7          # rad/s, lowest speed we ask the rotor to hold
    v_rated: float = 11.4           # m/s
    tsr_opt: float = 7.5
    # tower first fore-aft mode, from NREL ElastoDyn files
    tower_mass: float = 403_982.8   # kg, generalised
    tower_stiff: float = 1_912_686.4  # N/m, generalised
    tower_damping_ratio: float = 0.01
    hub_height: float = 87.6        # m

    @property
    def area(self) -> float:
        return np.pi * self.radius ** 2

    @property
    def tower_damping(self) -> float:
        return 2.0 * self.tower_damping_ratio * np.sqrt(self.tower_stiff * self.tower_mass)

    @property
    def tower_freq_hz(self) -> float:
        return np.sqrt(self.tower_stiff / self.tower_mass) / (2 * np.pi)


class RotorTable:
    """Cubic-spline Cp(tsr, pitch) and Ct(tsr, pitch). Pitch in radians."""

    def __init__(self, path: Path | None = None):
        path = Path(path) if path else DATA_DIR / "Cp_Ct_Cq.NREL5MW.txt"
        lines = path.read_text(encoding="utf-8").splitlines()

        def vec_after(tag):
            i = next(k for k, l in enumerate(lines) if tag in l)
            return np.array(lines[i + 1].split(), dtype=float)

        def block_after(tag, n_rows):
            i = next(k for k, l in enumerate(lines) if tag in l)
            rows = []
            for l in lines[i + 1:]:
                if l.strip() and not l.startswith("#"):
                    rows.append([float(x) for x in l.split()])
                    if len(rows) == n_rows:
                        break
            return np.array(rows)

        pitch_deg = vec_after("Pitch angle vector")
        tsr = vec_after("TSR vector")
        self.pitch = np.deg2rad(pitch_deg)
        self.tsr = tsr
        self.cp_table = block_after("Power coefficient", len(tsr))
        self.ct_table = block_after("Thrust coefficient", len(tsr))
        assert self.cp_table.shape == (len(tsr), len(pitch_deg))
        self._cp = RectBivariateSpline(tsr, self.pitch, self.cp_table, kx=3, ky=3)
        self._ct = RectBivariateSpline(tsr, self.pitch, self.ct_table, kx=3, ky=3)

    def _clip(self, tsr, pitch):
        return (np.clip(tsr, self.tsr[0], self.tsr[-1]),
                np.clip(pitch, self.pitch[0], self.pitch[-1]))

    def cp(self, tsr, pitch):
        t, b = self._clip(tsr, pitch)
        return float(self._cp.ev(t, b))

    def ct(self, tsr, pitch):
        t, b = self._clip(tsr, pitch)
        return float(self._ct.ev(t, b))


class Aero:
    """Aerodynamic power, torque and thrust for given rotor speed, wind and pitch."""

    def __init__(self, turbine: Turbine | None = None, table: RotorTable | None = None):
        self.t = turbine or Turbine()
        self.table = table or RotorTable()

    def tsr(self, omega, v):
        return omega * self.t.radius / max(v, 0.5)

    def torque(self, omega, v, pitch):
        """Aerodynamic torque on the LSS, N m."""
        t = self.t
        om = max(omega, 0.05)
        cp = self.table.cp(self.tsr(om, v), pitch)
        return 0.5 * t.rho * t.area * v ** 3 * cp / om

    def thrust(self, omega, v, pitch):
        """Rotor thrust, N."""
        t = self.t
        ct = self.table.ct(self.tsr(omega, v), pitch)
        return 0.5 * t.rho * t.area * v ** 2 * ct

    def derivs(self, omega, v, beta):
        """Aero torque Ta and thrust Th with their partial derivatives.

        Returns (ta, th, dta_dom, dta_dv, dta_db, dth_dom, dth_dv, dth_db), where v is
        the relative wind seen by the rotor. Used to linearise the plant for the MPC.
        """
        t, tab = self.t, self.table
        om = max(omega, 0.05)
        v = max(v, 0.5)
        lam = om * t.radius / v
        lc, bc = tab._clip(lam, beta)
        cp = float(tab._cp.ev(lc, bc)); cp_l = float(tab._cp.ev(lc, bc, dx=1)); cp_b = float(tab._cp.ev(lc, bc, dy=1))
        ct = float(tab._ct.ev(lc, bc)); ct_l = float(tab._ct.ev(lc, bc, dx=1)); ct_b = float(tab._ct.ev(lc, bc, dy=1))
        q = 0.5 * t.rho * t.area
        ta = q * v ** 3 * cp / om
        th = q * v ** 2 * ct
        dlam_dom = t.radius / v
        dlam_dv = -om * t.radius / v ** 2
        dta_dom = q * v ** 3 * (cp_l * dlam_dom / om - cp / om ** 2)
        dta_dv = q * (3 * v ** 2 * cp + v ** 3 * cp_l * dlam_dv) / om
        dta_db = q * v ** 3 * cp_b / om
        dth_dom = q * v ** 2 * ct_l * dlam_dom
        dth_dv = q * (2 * v * ct + v ** 2 * ct_l * dlam_dv)
        dth_db = q * v ** 2 * ct_b
        return ta, th, dta_dom, dta_dv, dta_db, dth_dom, dth_dv, dth_db

    def power_derivs(self, omega, v, beta):
        """Aero power Pa = 0.5 rho A v^3 Cp and its first and second derivatives in omega and beta.

        Returns (pa, d_om, d_b, d2_om, d2_b). Cross terms are left out on purpose: the MPC uses a
        separable concave model of power, which stays a convex QP.
        """
        t, tab = self.t, self.table
        v = max(v, 0.5)
        lam = max(omega, 0.05) * t.radius / v
        lc, bc = tab._clip(lam, beta)
        cp = float(tab._cp.ev(lc, bc))
        cp_l = float(tab._cp.ev(lc, bc, dx=1)); cp_b = float(tab._cp.ev(lc, bc, dy=1))
        cp_ll = float(tab._cp.ev(lc, bc, dx=2)); cp_bb = float(tab._cp.ev(lc, bc, dy=2))
        q = 0.5 * t.rho * t.area
        pa = q * v ** 3 * cp
        d_om = q * v ** 2 * t.radius * cp_l
        d_b = q * v ** 3 * cp_b
        d2_om = q * v * t.radius ** 2 * cp_ll
        d2_b = q * v ** 3 * cp_bb
        return pa, d_om, d_b, d2_om, d2_b

    def k_region2(self):
        """Optimal-mode-gain torque constant, T = K w^2 (LSS), from the table's own Cp peak."""
        t = self.t
        cp_max = self.table.cp_table.max()
        return 0.5 * t.rho * np.pi * t.radius ** 5 * cp_max / t.tsr_opt ** 3
