"""Tier-1 swarm simulator: vectorised point-mass tracking model.

Each drone is a point mass flown by a PID controller with feed-forward on the
reference acceleration, velocity and drag. Disturbances:

- position-estimate error b: Ornstein-Uhlenbeck per axis (pos_noise_sigma, pos_noise_tau);
  the controller sees p + b, so b shows up as a slowly wandering true position.
- wind = wind_mean + shared gust (one per swarm) + per-drone gust, each gust an OU process
  with correlation time gust_tau; gust_shared of the gust variance is common to the swarm.

    command = ref_acc + kp (ref_pos - p - b) + kd (ref_vel - v) + ki * I + drag * ref_vel
              (norm clipped to a_max * accel_authority, I clamped to |ki * I| <= a_max)
    accel   = command + drag * (wind - v)

Integration: semi-implicit Euler with substeps <= 0.02 s; speed norm clipped to
v_max * speed_authority. OU processes use the exact discretisation, so their statistics
do not depend on the step size.

Timing convention: `step(ref_pos, ref_vel, ref_acc, dt)` advances the simulation from t to
t + dt and the reference describes time t + dt (the time of the returned positions), so
`ref - returned positions` is the tracking error at that instant. Inside the step the
reference is extrapolated backwards with its own velocity and acceleration (second-order
Taylor), so the substeps see a smoothly moving target rather than a held one.
"""

from __future__ import annotations

import math

import numpy as np

from .types import Limits, SimParams

MAX_SUBSTEP_S = 0.02


def _ou_coeffs(h: float, tau: float, sigma: float) -> tuple[float, float]:
    """Exact OU step x' = a x + s n, n ~ N(0, 1), with stationary std `sigma`."""
    if tau <= 0.0:
        return 0.0, sigma  # white limit: fresh sample every step
    a = math.exp(-h / tau)
    return a, sigma * math.sqrt(max(0.0, 1.0 - a * a))


def _clip_norm(x: np.ndarray, max_norm: float) -> np.ndarray:
    """Clip each row of (N, 3) to norm <= max_norm (in place, returns x)."""
    n = np.linalg.norm(x, axis=1)
    over = n > max_norm
    if np.any(over):
        x[over] *= (max_norm / n[over])[:, None]
    return x


class SwarmSim:
    def __init__(self, positions0: np.ndarray, limits: Limits, params: SimParams = SimParams(), seed: int = 0):
        p0 = np.asarray(positions0, dtype=np.float64)
        if p0.ndim != 2 or p0.shape[1] != 3:
            raise ValueError(f"positions0 must be (N, 3), got {p0.shape}")
        self.limits = limits
        self.params = params
        self.n = p0.shape[0]
        self.rng = np.random.default_rng(seed)
        self.t = 0.0

        self.positions = p0.copy()
        self.velocities = np.zeros_like(p0)
        self.integral = np.zeros_like(p0)

        pr = params
        self.a_cmd_max = limits.a_max * pr.accel_authority
        self.v_cap = limits.v_max * pr.speed_authority
        self.i_max = limits.a_max / pr.ki if pr.ki > 0 else 0.0
        self.wind_mean = np.asarray(pr.wind_mean, dtype=np.float64)

        share = float(np.clip(pr.gust_shared, 0.0, 1.0))
        self.sig_shared = pr.gust_sigma * math.sqrt(share)
        self.sig_drone = pr.gust_sigma * math.sqrt(1.0 - share)

        # Start every OU process in its stationary distribution.
        self.est_err = pr.pos_noise_sigma * self.rng.standard_normal((self.n, 3))
        self.gust_shared = self.sig_shared * self.rng.standard_normal(3)
        self.gust_drone = self.sig_drone * self.rng.standard_normal((self.n, 3))

    @property
    def wind(self) -> np.ndarray:
        """Current wind velocity per drone, (N, 3) m/s."""
        return self.wind_mean + self.gust_shared + self.gust_drone

    def step(self, ref_pos, ref_vel=None, ref_acc=None, dt: float = 0.05) -> np.ndarray:
        """Advance by dt toward the reference at time t + dt. Returns a copy of the positions."""
        if dt <= 0:
            return self.positions.copy()
        rp = np.asarray(ref_pos, dtype=np.float64)
        rv = np.zeros_like(rp) if ref_vel is None else np.asarray(ref_vel, dtype=np.float64)
        ra = np.zeros_like(rp) if ref_acc is None else np.asarray(ref_acc, dtype=np.float64)

        pr = self.params
        n_sub = max(1, math.ceil(dt / MAX_SUBSTEP_S - 1e-9))
        h = dt / n_sub
        a_b, s_b = _ou_coeffs(h, pr.pos_noise_tau, pr.pos_noise_sigma)
        a_gs, s_gs = _ou_coeffs(h, pr.gust_tau, self.sig_shared)
        a_gd, s_gd = _ou_coeffs(h, pr.gust_tau, self.sig_drone)

        p, v, integ = self.positions, self.velocities, self.integral
        for k in range(n_sub):
            # Reference at the start of this substep, extrapolated back from t + dt.
            tau = -(dt - k * h)
            r_p = rp + rv * tau + 0.5 * ra * tau * tau
            r_v = rv + ra * tau

            # Disturbances (draws happen even when sigma = 0 so the random stream does not
            # depend on which disturbances are switched on).
            self.est_err = a_b * self.est_err + s_b * self.rng.standard_normal((self.n, 3))
            self.gust_shared = a_gs * self.gust_shared + s_gs * self.rng.standard_normal(3)
            self.gust_drone = a_gd * self.gust_drone + s_gd * self.rng.standard_normal((self.n, 3))

            err = r_p - p - self.est_err
            integ += err * h
            if pr.ki > 0:
                _clip_norm(integ, self.i_max)
            else:
                integ[:] = 0.0

            cmd = ra + pr.kp * err + pr.kd * (r_v - v) + pr.ki * integ + pr.drag * r_v
            _clip_norm(cmd, self.a_cmd_max)
            acc = cmd + pr.drag * (self.wind - v)

            v += acc * h
            _clip_norm(v, self.v_cap)
            p += v * h

        self.t += dt
        return p.copy()
