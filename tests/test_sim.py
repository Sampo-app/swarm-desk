import numpy as np
import pytest

from swarmshow.geom import MINJERK_PEAK_ACCEL, MINJERK_PEAK_SPEED, minjerk
from swarmshow.sim import SwarmSim, _ou_coeffs
from swarmshow.types import Limits, SimParams

L = Limits()
DT = 0.05


def _move(n=500, seed=1):
    """Random start/goal pairs and a min-jerk duration that respects Limits (planner formula)."""
    rng = np.random.default_rng(seed)
    lo, hi = [-60, -30, 20], [60, 30, 100]
    start = rng.uniform(lo, hi, (n, 3))
    goal = rng.uniform(lo, hi, (n, 3))
    dmax = np.linalg.norm(goal - start, axis=1).max()
    T = max(MINJERK_PEAK_SPEED * dmax / L.v_max, np.sqrt(MINJERK_PEAK_ACCEL * dmax / L.a_max))

    def ref(t):
        s, ds, dds = minjerk(t / T)
        d = goal - start
        return start + s * d, ds / T * d, dds / T**2 * d

    return start, ref, T


def _track(params, seed=0, n=500, extra=3.0, dt=DT):
    start, ref, T = _move(n)
    sim = SwarmSim(start, L, params, seed=seed)
    errs, poss = [], []
    for k in range(int(round((T + extra) / dt))):
        p, v, a = ref((k + 1) * dt)
        x = sim.step(p, v, a, dt)
        errs.append(np.linalg.norm(x - p, axis=1))
        poss.append(x)
    return np.array(errs), np.array(poss), sim


def test_hover_is_perfectly_still():
    p0 = np.random.default_rng(0).uniform(-50, 50, (500, 3))
    sim = SwarmSim(p0, L, SimParams(), seed=5)
    zero = np.zeros_like(p0)
    for _ in range(400):
        x = sim.step(p0, zero, zero, DT)
    assert np.array_equal(x, p0)
    assert np.array_equal(sim.velocities, zero)


def test_minjerk_tracking_no_wind():
    err, _, _ = _track(SimParams())
    assert err.max() < 0.15
    assert err.mean() < 0.01


def test_minjerk_tracking_coarse_step_still_fine():
    err, _, _ = _track(SimParams(), dt=0.1, n=100)
    assert err.max() < 0.15


def test_steady_wind_integral_removes_offset():
    p0 = np.random.default_rng(2).uniform(-50, 50, (200, 3)) + [0, 0, 60]
    zero = np.zeros_like(p0)

    def mean_offset(params):
        sim = SwarmSim(p0, L, params, seed=0)
        offs = []
        for k in range(int(40 / DT)):
            x = sim.step(p0, zero, zero, DT)
            if k * DT > 35:
                offs.append((x - p0).mean(axis=0))
        return np.linalg.norm(np.mean(offs, axis=0))

    wind = (3.0, -2.0, 0.5)
    with_i = mean_offset(SimParams(wind_mean=wind))
    without_i = mean_offset(SimParams(wind_mean=wind, ki=0.0))
    # Pure PD settles at drag * |wind| / kp, about 0.21 m here.
    assert without_i > 0.15
    assert with_i < 0.01


def test_determinism_and_seed_matters():
    params = SimParams(gust_sigma=1.0, pos_noise_sigma=0.2, wind_mean=(1.0, 0.0, 0.0))
    _, a, _ = _track(params, seed=7, n=50, extra=0.0)
    _, b, _ = _track(params, seed=7, n=50, extra=0.0)
    _, c, _ = _track(params, seed=8, n=50, extra=0.0)
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)


def test_gusts_raise_error_monotonically():
    means = [_track(SimParams(gust_sigma=g), n=100)[0].mean() for g in (0.0, 0.5, 1.0, 2.0, 3.0)]
    assert all(b > a for a, b in zip(means, means[1:])), means


def test_speed_and_accel_saturate():
    p0 = np.zeros((20, 3))
    far = p0 + [500.0, 0.0, 0.0]
    zero = np.zeros_like(p0)
    sim = SwarmSim(p0, L, SimParams(), seed=0)
    prev_v = sim.velocities.copy()
    vcap = L.v_max * SimParams().speed_authority
    acap = L.a_max * SimParams().accel_authority
    for _ in range(200):
        sim.step(far, zero, zero, DT)
        speed = np.linalg.norm(sim.velocities, axis=1)
        assert speed.max() <= vcap + 1e-9
        dv = np.linalg.norm(sim.velocities - prev_v, axis=1) / DT
        assert dv.max() <= acap + SimParams().drag * vcap + 1e-9
        prev_v = sim.velocities.copy()
    assert speed.max() == pytest.approx(vcap)


@pytest.mark.parametrize("h", [0.001, 0.02, 0.5])
def test_ou_discretisation_is_step_independent(h):
    # Stationary variance and the autocorrelation over 1 s must not depend on h.
    tau, sigma = 3.0, 2.0
    a, s = _ou_coeffs(h, tau, sigma)
    assert a**2 * sigma**2 + s**2 == pytest.approx(sigma**2)
    k = round(1.0 / h)
    assert a**k == pytest.approx(np.exp(-1.0 / tau), rel=1e-9)


def test_noise_stationary_spread():
    p0 = np.zeros((2000, 3))
    zero = np.zeros_like(p0)
    sim = SwarmSim(p0, L, SimParams(pos_noise_sigma=0.4), seed=1)
    for _ in range(100):
        sim.step(p0, zero, zero, DT)
    assert sim.est_err.std() == pytest.approx(0.4, rel=0.05)
