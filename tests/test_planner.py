"""Tests for Module B (planner). Every guarantee in docs/PLAN.md is checked numerically."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from swarmdesk import geom
from swarmdesk.planner import (
    RAMP_MAX_S,
    RAMP_S,
    TRANSITION_MARGIN,
    HoldPlan,
    Transition,
    assign,
    exact_min_clearance,
    plan_hold,
    plan_transition,
    verify_frames,
)
from swarmdesk.types import Limits, Motion, PlanError

L = Limits()
DT = 0.05


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def jittered_lattice(rng, n=500, spacing=2.2, jitter=0.3, planar=False, center=(0.0, 0.0, 60.0),
                     max_extent=(150.0, 70.0, 100.0)):
    """n points with pairwise distance >= spacing, by jittered lattice sampling.

    Lattice pitch p = spacing + 2 * jitter. Distinct sites differ by >= p along at
    least one axis and per-axis jitter changes that difference by <= 2 * jitter, so
    every pair stays >= spacing apart. A random subset of sites is taken, then the
    whole set gets a random yaw (rigid, keeps spacing) and is placed at `center`.
    """
    p = spacing + 2.0 * jitter
    if planar:
        cols = int(rng.integers(25, 50))
        rows = int(math.ceil(1.3 * n / cols)) + 1
        ii, kk = np.meshgrid(np.arange(cols), np.arange(rows))
        sites = np.stack([ii.ravel(), np.zeros(ii.size), kk.ravel()], axis=1).astype(float)
    else:
        a, b = int(rng.integers(8, 14)), int(rng.integers(5, 9))
        c = int(math.ceil(1.3 * n / (a * b))) + 1
        ii, jj, kk = np.meshgrid(np.arange(a), np.arange(b), np.arange(c))
        sites = np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1).astype(float)
    sites = sites[rng.choice(len(sites), size=n, replace=False)]
    pts = sites * p + rng.uniform(-jitter, jitter, size=sites.shape)
    if planar:
        pts[:, 1] = 0.0
    pts -= (pts.min(0) + pts.max(0)) / 2.0
    yaw = rng.uniform(-0.4, 0.4) if planar else rng.uniform(-math.pi, math.pi)
    pts = pts @ geom.rot_z(yaw).T
    ext = pts.max(0) - pts.min(0)
    assert np.all(ext <= np.asarray(max_extent)), ext
    return pts + np.asarray(center)


def random_center(rng, pts_half_extent):
    lo = np.asarray(L.fence_min) + pts_half_extent + 1.0
    hi = np.asarray(L.fence_max) - pts_half_extent - 1.0
    return np.where(lo < hi, rng.uniform(np.minimum(lo, hi), np.maximum(lo, hi)), (lo + hi) / 2)


def random_formation(rng, n=500):
    planar = bool(rng.integers(0, 2))
    pts = jittered_lattice(rng, n=n, planar=planar)
    half = (pts.max(0) - pts.min(0)) / 2
    pts = pts - pts.mean(0) + random_center(rng, half)
    if not np.all(geom.in_fence(pts, L)):
        pts = pts - pts.mean(0) + np.asarray(L.show_center)
    return pts


def grid_xz(nx, nz, pitch, center=(0.0, 0.0, 60.0), n=500):
    ix, iz = np.meshgrid(np.arange(nx), np.arange(nz))
    pts = np.zeros((ix.size, 3))
    pts[:, 0] = (ix.ravel() - (nx - 1) / 2) * pitch
    pts[:, 2] = (iz.ravel() - (nz - 1) / 2) * pitch
    return pts[:n] + np.asarray(center)


def sampled_min_clearance(start, goal, n_s):
    """Brute force: minimum pairwise distance on n_s evenly spaced s values."""
    best = np.inf
    for s in np.linspace(0.0, 1.0, n_s):
        best = min(best, geom.min_pairwise_distance((1 - s) * start + s * goal))
    return best


def run_hold(plan: HoldPlan, hold_s: float, dt: float = DT, max_down_s: float | None = None):
    """Engine-like: rest frames, hold for hold_s, leave, run to done, then rest frames."""
    if max_down_s is None:
        max_down_s = 2.0 * plan.ramp_s + 1.0
    plan.reset()
    frames = [plan.positions, plan.positions]
    for _ in range(int(round(hold_s / dt))):
        pos, done = plan.step(dt, False)
        assert not done
        frames.append(pos)
    done = False
    for _ in range(int(max_down_s / dt)):
        pos, done = plan.step(dt, True)
        frames.append(pos)
        if done:
            break
    assert done, "hold never came back to rest"
    for _ in range(3):
        pos, d = plan.step(dt, True)
        assert d
        frames.append(pos)
    return np.stack(frames)


# --------------------------------------------------------------------------
# assignment and exact clearance
# --------------------------------------------------------------------------


def test_assign_is_optimal_permutation():
    rng = np.random.default_rng(1)
    a = rng.uniform(-20, 20, (60, 3))
    b = rng.uniform(-20, 20, (60, 3))
    perm = assign(a, b)
    assert sorted(perm.tolist()) == list(range(60))
    cost = np.sum((b[perm] - a) ** 2)
    # no pairwise swap improves the sum of squared distances (2-opt optimality)
    g = b[perm]
    d_ii = np.sum((a - g) ** 2, axis=1)
    cross = np.sum((a[:, None, :] - g[None, :, :]) ** 2, axis=2)
    gain = d_ii[:, None] + d_ii[None, :] - cross - cross.T
    assert gain.max() <= 1e-9
    # and better than random permutations
    for _ in range(20):
        assert cost <= np.sum((b[rng.permutation(60)] - a) ** 2) + 1e-9


def test_assign_identity_and_shuffle():
    rng = np.random.default_rng(2)
    a = jittered_lattice(rng, n=500)
    shuffle = rng.permutation(500)
    perm = assign(a, a[shuffle])
    assert np.allclose(a[shuffle][perm], a)


@pytest.mark.parametrize("seed", range(6))
def test_exact_min_clearance_matches_dense_sampling(seed):
    rng = np.random.default_rng(100 + seed)
    n = 12
    start = rng.uniform(0, 6, (n, 3))
    goal = rng.uniform(0, 6, (n, 3))  # arbitrary assignment: crossings and near misses happen
    exact = exact_min_clearance(start, goal)
    n_s = 20001
    s = np.linspace(0.0, 1.0, n_s)[:, None]
    sampled = np.inf
    for i in range(n):
        for j in range(i + 1, n):
            da, db = start[i] - start[j], goal[i] - goal[j]
            sampled = min(sampled, float(np.linalg.norm((1 - s) * da + s * db, axis=1).min()))
    assert exact <= sampled + 1e-12
    assert sampled - exact < 1e-3


def test_exact_min_clearance_special_cases():
    # head-on swap passes through each other
    s = np.array([[0.0, 0, 0], [10.0, 0, 0]])
    assert exact_min_clearance(s, s[::-1]) == pytest.approx(0.0, abs=1e-12)
    # parallel motion keeps the distance (e = 0)
    assert exact_min_clearance(s, s + [0, 5, 0]) == pytest.approx(10.0)
    # diverging: minimum at the start
    assert exact_min_clearance(s, np.array([[-5.0, 0, 0], [20.0, 0, 0]])) == pytest.approx(10.0)
    # perpendicular offset: closest at s = 0.5
    a = np.array([[0.0, 0, 0], [1.6, 0, 0]])
    b = np.array([[0.0, 0, 0], [0.0, 1.6, 0]])
    assert exact_min_clearance(a, b) == pytest.approx(1.6 / math.sqrt(2))
    assert exact_min_clearance(a[:1], b[:1]) == math.inf


def test_exact_min_clearance_n500_against_sampling():
    rng = np.random.default_rng(7)
    start = jittered_lattice(rng, n=500)
    goal = jittered_lattice(rng, n=500)
    goal = goal[assign(start, goal)]
    exact = exact_min_clearance(start, goal)
    n_s = 2001
    sampled = sampled_min_clearance(start, goal, n_s)
    # relative speed (per unit s) bounds how far the sampled minimum can sit above the true one
    lip = 2.0 * np.linalg.norm(goal - start, axis=1).max()
    assert exact <= sampled + 1e-9
    assert sampled - exact <= lip / (n_s - 1) / 2 + 1e-9


# --------------------------------------------------------------------------
# transitions
# --------------------------------------------------------------------------

WORST_CLEARANCE: list[float] = []


@pytest.mark.parametrize("seed", range(40))
def test_random_formation_pairs_keep_clearance(seed):
    rng = np.random.default_rng(seed)
    a = random_formation(rng)
    b = random_formation(rng)
    assert geom.min_pairwise_distance(a) >= 2.2 - 1e-9
    assert geom.min_pairwise_distance(b) >= 2.2 - 1e-9
    tr = plan_transition(a, b, L, 5.0)
    WORST_CLEARANCE.append(tr.min_clearance)
    assert tr.min_clearance >= 1.5
    assert tr.min_clearance == pytest.approx(exact_min_clearance(tr.start, tr.goal))
    assert sorted(tr.slot.tolist()) == list(range(500))
    assert np.allclose(tr.goal, b[tr.slot])


@pytest.mark.parametrize("variant", ["rotate180", "mirror_x", "half_shift", "same_shuffled", "takeoff", "landing"])
def test_adversarial_formation_pairs_keep_clearance(variant):
    rng = np.random.default_rng(42)
    a = jittered_lattice(rng, n=500, planar=True)
    c = np.asarray(L.show_center)
    if variant == "rotate180":
        b = (a - c) @ geom.rot_z(math.pi).T + c  # every drone wants to cross the middle
    elif variant == "mirror_x":
        b = a.copy()
        b[:, 0] = 2 * c[0] - b[:, 0]
    elif variant == "half_shift":
        b = a + np.array([1.4, 0.0, 1.4])
    elif variant == "same_shuffled":
        b = a[rng.permutation(500)]
    elif variant == "takeoff":
        a, b = geom.ground_grid(L), a
    else:
        a, b = a, geom.ground_grid(L)
    tr = plan_transition(a, b, L, 0.0)
    WORST_CLEARANCE.append(tr.min_clearance)
    assert tr.min_clearance >= 1.5


@pytest.mark.parametrize("requested", [2.0, 25.0, 60.0, 200.0])
def test_transition_state_endpoints_and_limits(requested):
    rng = np.random.default_rng(3)
    a = geom.ground_grid(L)
    b = jittered_lattice(rng, n=500, planar=True)
    tr = plan_transition(a, b, L, requested)
    p0, v0, a0 = tr.state(0.0)
    p1, v1, a1 = tr.state(tr.duration)
    assert np.allclose(p0, tr.start) and np.allclose(p1, tr.goal)
    assert np.allclose(v0, 0) and np.allclose(v1, 0) and np.allclose(a0, 0) and np.allclose(a1, 0)
    assert np.allclose(tr.state(-5.0)[0], tr.start) and np.allclose(tr.state(tr.duration + 9)[0], tr.goal)
    assert tr.max_speed <= L.v_max + 1e-9 and tr.max_accel <= L.a_max + 1e-9
    # analytic velocity / acceleration from state() over a dense time grid
    ts = np.linspace(0, tr.duration, 801)
    vmax = max(np.linalg.norm(tr.state(t)[1], axis=1).max() for t in ts)
    amax = max(np.linalg.norm(tr.state(t)[2], axis=1).max() for t in ts)
    assert vmax <= L.v_max * (1 + 1e-9) and amax <= L.a_max * (1 + 1e-9)
    assert vmax == pytest.approx(tr.max_speed, rel=1e-3)
    # sampled at 20 Hz, the frames pass verify_frames (z floor off: take-off from the ground)
    frames = np.stack([tr.state(t)[0] for t in np.arange(0, tr.duration + DT, DT)] + [tr.goal] * 2)
    rep = verify_frames(frames, DT, L, fence_z_min=False)
    assert rep["ok"], rep
    assert rep["min_separation"] >= tr.min_clearance - 1e-9
    assert rep["max_speed"] <= L.v_max and rep["max_accel"] <= L.a_max


def _two(d):
    a = np.array([[0.0, 0, 0], [10.0, 0, 0]])
    return a, a + np.array([0.0, 0.0, d])


def test_takeoff_uses_cruise_profile():
    a, b = _two(75.0)
    tr = plan_transition(a, b, L, 0.0)
    old = 1.875 * 75 / L.v_max  # min-jerk: 28.1 s
    # cruise: 75 / v + 1.5 v / a = 17.5 s at the full limits; 99% planning margin -> 17.65 s
    v, acc = L.v_max * TRANSITION_MARGIN, L.a_max * TRANSITION_MARGIN
    assert tr.profile == "cruise"
    assert tr.duration == pytest.approx(75 / v + 1.5 * v / acc)
    assert 17.5 <= tr.duration < 17.8 < old
    assert tr.max_speed == pytest.approx(v) and tr.max_accel == pytest.approx(acc)
    assert tr.notes and "stretched" in tr.notes[0]
    # 109 m landing: was 41 s
    tr = plan_transition(*_two(109.0), L, 0.0)
    assert tr.profile == "cruise" and tr.duration < 25.0


@pytest.mark.parametrize("d", [0.5, 2.0, 5.0, 10.0])
def test_short_hops_use_minjerk(d):
    tr = plan_transition(*_two(d), L, 0.1)
    v, acc = L.v_max * TRANSITION_MARGIN, L.a_max * TRANSITION_MARGIN
    t_mj = max(1.875 * d / v, math.sqrt(10 / math.sqrt(3) * d / acc))
    t_cr = 2 * math.sqrt(1.5 * d / acc)  # best cruise profile when the ramps meet
    assert t_mj < t_cr
    assert tr.profile == "minjerk" and tr.duration == pytest.approx(t_mj)
    assert tr.max_accel == pytest.approx(acc) and tr.notes


@pytest.mark.parametrize("d,req,profile", [(75.0, 20.0, "cruise"), (75.0, 25.0, "cruise"), (75.0, 60.0, "minjerk"),
                                           (2.0, 20.0, "minjerk"), (40.0, 13.0, "cruise")])
def test_longer_requests_are_honoured_exactly(d, req, profile):
    tr = plan_transition(*_two(d), L, req)
    assert tr.duration == req and tr.requested == req and tr.notes == []
    assert tr.profile == profile
    assert tr.max_speed <= L.v_max and tr.max_accel <= L.a_max * (1 + 1e-12)
    if profile == "cruise":
        # smaller root of T = D / vc + 1.5 vc / a
        assert d / tr.cruise_speed + 1.5 * tr.cruise_speed / (L.a_max * TRANSITION_MARGIN) == pytest.approx(req)
        assert tr.cruise_speed < L.v_max * TRANSITION_MARGIN
    p1 = tr.state(req)[0]
    assert np.allclose(p1, tr.goal, atol=1e-9)


@pytest.mark.parametrize("d,req", [(75.0, 0.0), (75.0, 25.0), (13.0, 0.0), (2.0, 0.0), (75.0, 60.0), (40.0, 13.0)])
def test_transition_profile_is_consistent(d, req):
    """pos/vel/acc agree under finite differences; starts and ends at rest; true peaks reported."""
    tr = plan_transition(*_two(d), L, req)
    T = tr.duration
    h = 1e-4
    ts = np.linspace(0, T, 2001)
    vmax = amax = 0.0
    for t in ts:
        p, v, a = tr.state(t)
        vmax = max(vmax, np.linalg.norm(v, axis=1).max())
        amax = max(amax, np.linalg.norm(a, axis=1).max())
        if h < t < T - h:
            pp, vp, _ = tr.state(t + h)
            pm, vm, _ = tr.state(t - h)
            assert np.allclose((pp - pm) / (2 * h), v, atol=1e-5)
            assert np.allclose((vp - vm) / (2 * h), a, atol=1e-3)
    for t in (0.0, T):
        _, v, a = tr.state(t)
        assert np.allclose(v, 0, atol=1e-12) and np.allclose(a, 0, atol=1e-12)
    assert vmax == pytest.approx(tr.max_speed, rel=1e-3)
    assert amax == pytest.approx(tr.max_accel, rel=1e-3)
    # path parameter is monotone: drones never back up along their line
    s_vals = [tr.path(t)[0] for t in ts]
    assert np.all(np.diff(s_vals) >= -1e-12) and s_vals[0] == 0.0 and s_vals[-1] == pytest.approx(1.0)
    frames = np.stack([tr.state(t)[0] for t in np.arange(0, T + DT, DT)] + [tr.goal] * 2)
    rep = verify_frames(frames, DT, L, fence_z_min=False)
    assert rep["ok"] and rep["max_speed"] <= L.v_max and rep["max_accel"] <= L.a_max, rep


def test_duration_edge_cases():
    a, _ = _two(0.0)
    lim = Limits(n_drones=2)
    # invalid request: minimum safe time and a note
    tr = plan_transition(a, a + [2.0, 0, 0], lim, float("nan"))
    assert tr.duration > 0 and tr.notes
    # no motion at all
    tr = plan_transition(a, a, lim, 0.0)
    assert tr.duration == 0.0 and np.allclose(tr.state(0.0)[0], a)
    tr = plan_transition(a, a, lim, 5.0)
    assert tr.duration == 5.0 and tr.max_speed == 0.0 and np.allclose(tr.state(2.0)[1], 0)


def test_plan_error_when_clearance_too_small():
    lim = Limits(n_drones=2)
    start = np.array([[0.0, 0, 60], [1.6, 0, 60]])
    goal = np.array([[0.8, 0.8, 60], [0.8, -0.8, 60]])  # best assignment still passes at 1.13 m
    with pytest.raises(PlanError):
        plan_transition(start, goal, lim, 5.0)
    with pytest.raises(PlanError):
        plan_transition(start, goal[:1], lim, 5.0)
    with pytest.raises(PlanError):
        plan_transition(start, np.array([[np.nan, 0, 0], [0, 0, 0]]), lim, 5.0)


def test_plan_transition_timing():
    rng = np.random.default_rng(5)
    a, b = random_formation(rng), random_formation(rng)
    plan_transition(a, b, L, 5.0)
    t = time.perf_counter()
    plan_transition(a, b, L, 5.0)
    elapsed = time.perf_counter() - t
    print(f"plan_transition N=500: {elapsed * 1000:.0f} ms")
    assert elapsed < 1.0


# --------------------------------------------------------------------------
# verify_frames
# --------------------------------------------------------------------------


def test_verify_frames_detects_each_violation():
    lim = Limits(n_drones=2)
    t = np.arange(0, 4, DT)
    # two drones closing from 4 m to 1.0 m along a smooth min-jerk profile (within speed/accel)
    s = geom.minjerk(t / 4.0)[0]
    a = np.stack([np.stack([-2 + 1.5 * s, 0 * t, 60 + 0 * t], 1),
                  np.stack([2 - 1.5 * s, 0 * t, 60 + 0 * t], 1)], axis=1)
    rep = verify_frames(a, DT, lim)
    assert rep["min_separation"] == pytest.approx(1.0, abs=1e-3) and not rep["ok"]
    assert rep["max_speed"] < lim.v_max and rep["max_accel"] < lim.a_max and rep["fence_violations"] == 0
    # constant 6 m/s
    p = np.stack([np.stack([6 * t, 0 * t, 60 + 0 * t], 1), np.stack([6 * t, 10 + 0 * t, 60 + 0 * t], 1)], 1)
    rep = verify_frames(p, DT, lim)
    assert rep["max_speed"] == pytest.approx(6.0) and rep["max_accel"] == pytest.approx(0, abs=1e-6)
    assert not rep["ok"]
    # constant 4 m/s^2 from rest
    p = np.stack([np.stack([2 * t**2, 0 * t, 60 + 0 * t], 1), np.stack([2 * t**2, 10 + 0 * t, 60 + 0 * t], 1)], 1)
    p = p[:20]  # stays under v_max
    rep = verify_frames(p, DT, lim)
    assert rep["max_accel"] == pytest.approx(4.0) and not rep["ok"]
    # fence: one drone below the floor for every frame
    p = np.zeros((10, 2, 3))
    p[:, 1] = [0, 0, 60]
    p[:, 0] = [10, 0, 2.0]
    rep = verify_frames(p, DT, lim)
    assert rep["fence_violations"] == 10 and not rep["ok"]
    rep = verify_frames(p, DT, lim, fence_z_min=False)
    assert rep["fence_violations"] == 0 and rep["ok"]
    rep = verify_frames(p, DT, lim, check_fence=False)
    assert rep["fence_violations"] == 0 and rep["ok"]
    # chunking does not double count or miss frames across chunk boundaries
    p = np.zeros((700, 2, 3))
    p[:, 1] = [0, 0, 60]
    p[:, 0] = [0, 0, 200]
    p[300:302, 1] = [0, 0, 60.5]  # one 0.5 m jump -> huge speed and accel at 300
    rep = verify_frames(p, DT, lim)
    assert rep["fence_violations"] == 700
    assert rep["max_speed"] == pytest.approx(10.0) and rep["max_accel"] == pytest.approx(200.0)
    # NaN never passes
    p[5, 0, 0] = np.nan
    assert not verify_frames(p, DT, lim, check_fence=False)["ok"]


# --------------------------------------------------------------------------
# holds
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def wall():
    """500 drones, planar jittered lattice facing the audience, ~70 m wide."""
    rng = np.random.default_rng(11)
    pts = jittered_lattice(rng, n=500, planar=True, center=L.show_center)
    assert np.all(geom.in_fence(pts, L))
    return pts


@pytest.fixture(scope="module")
def blob():
    """500 drones in a compact 3D lattice (fits a spin), near the show centre."""
    rng = np.random.default_rng(12)
    a = np.stack(np.meshgrid(np.arange(10), np.arange(10), np.arange(5)), -1).reshape(-1, 3).astype(float)
    pts = a * 2.6 + rng.uniform(-0.2, 0.2, a.shape)
    pts = pts - pts.mean(0) + np.asarray(L.show_center)
    assert geom.min_pairwise_distance(pts) >= 2.2
    return pts


AGGRESSIVE = [
    ("spin", 2.0, 0.0),
    ("spin", 10.0, 0.0),
    ("sway", 2.0, 90.0),
    ("sway", 10.0, 30.0),
    ("pulse", 2.0, 1.0),
    ("pulse", 6.0, 0.5),
    ("wave", 2.0, 40.0),
    ("wave", 8.0, 6.0),
    ("bob", 2.0, 40.0),
    ("bob", 6.0, 5.0),
]

MODERATE = [  # gentle enough to be kept (possibly weakened), so the motion itself gets exercised
    ("spin", 60.0, 0.0),
    ("sway", 20.0, 1.5),
    ("pulse", 12.0, 0.03),
    ("wave", 12.0, 0.8),
    ("bob", 10.0, 1.0),
]


def _check_plan_frames(plan, dts=(DT,), holds=(0.3, 1.0, 1.9, 4.37, 11.1)):
    for dt in dts:
        for hold_s in holds:
            frames = run_hold(plan, hold_s, dt=dt)
            rep = verify_frames(frames, dt, L)
            assert rep["ok"], (plan.kind, plan.period_s, plan.amplitude, dt, hold_s, rep, plan.notes)


@pytest.mark.parametrize("kind,period,amp", AGGRESSIVE)
@pytest.mark.parametrize("which", ["wall", "blob"])
def test_aggressive_holds_pass_verify(kind, period, amp, which, request):
    base = request.getfixturevalue(which)
    plan = plan_hold(base, base.mean(0), Motion(kind=kind, period_s=period, amplitude=amp), L)
    if (plan.kind, plan.period_s, plan.amplitude) != (kind, period, amp):
        assert plan.notes, "a changed motion must say why"
    _check_plan_frames(plan)


@pytest.mark.parametrize("kind,period,amp", MODERATE)
def test_moderate_holds_kept_and_pass_verify(kind, period, amp, blob, wall):
    base = blob if kind == "spin" else wall
    plan = plan_hold(base, base.mean(0), Motion(kind=kind, period_s=period, amplitude=amp), L)
    assert plan.kind == kind, plan.notes
    frames = run_hold(plan, 2 * period)
    assert np.abs(frames - base).max() > 0.1  # it really moves
    _check_plan_frames(plan, dts=(DT, 0.02))


def test_wave_separation_is_checked():
    """A diagonal lattice where a big wave shears neighbours below 1.5 m.

    With the default limits the 2 s envelope ramp caps a wave at ~1.9 m amplitude for
    acceleration, which can never squeeze a 2.2 m formation below 1.5 m, so speed and
    acceleration limits are raised here to make separation the binding check.
    """
    lim = Limits(v_max=50.0, a_max=50.0)
    pts = [[i * 1.2 - 24, 0.0, 60 + k * 3.7 + (1.85 if i % 2 else 0.0)] for i in range(40) for k in range(13)]
    base = np.array(pts)[:500]
    assert geom.min_pairwise_distance(base) >= 2.2 and np.all(geom.in_fence(base, lim))
    raw = HoldPlan(base, base.mean(0), "wave", 20.0, 8.0)
    assert verify_frames(run_hold(raw, 30.0), DT, lim)["min_separation"] < 1.5
    plan = plan_hold(base, base.mean(0), Motion(kind="wave", period_s=20.0, amplitude=8.0), lim)
    assert len(plan.notes) == 1 and "spacing" in plan.notes[0], plan.notes
    for hold_s in (3.0, 13.0, 30.0):
        rep = verify_frames(run_hold(plan, hold_s), DT, lim)
        assert rep["ok"] and rep["min_separation"] >= 1.5, rep


def test_wide_spin_is_weakened_or_dropped():
    base = grid_xz(61, 9, 2.5)  # 150 m wide, fence is 80 m deep
    assert np.all(geom.in_fence(base, L)) and np.ptp(base[:, 0]) >= 149
    plan = plan_hold(base, base.mean(0), Motion(kind="spin", period_s=60.0, amplitude=0.0), L)
    assert plan.notes
    if plan.kind == "spin":
        assert plan.period_s > 60.0
    _check_plan_frames(plan, holds=(1.0, 30.0, 200.0))
    # the requested spin itself would leave the fence
    raw = HoldPlan(base, base.mean(0), "spin", 60.0, 0.0)
    assert verify_frames(run_hold(raw, 30.0), DT, L)["fence_violations"] > 0


def test_fast_spin_that_fits_is_slowed_not_dropped(blob):
    plan = plan_hold(blob, blob.mean(0), Motion(kind="spin", period_s=4.0, amplitude=0.0), L)
    assert plan.kind == "spin" and plan.period_s > 4.0 and plan.notes
    _check_plan_frames(plan)


@pytest.mark.parametrize("kind", ["spin", "sway", "pulse", "wave", "bob"])
def test_hold_returns_to_rest(kind, blob):
    plan = plan_hold(blob, blob.mean(0), Motion(kind=kind, period_s=30.0, amplitude=0.5), L)
    assert plan.kind == kind, plan.notes
    plan.reset()
    for _ in range(250):
        pos, done = plan.step(DT, False)
        assert not done
    moving = pos.copy()
    frames = []
    n = 0
    while True:
        pos, done = plan.step(DT, True)
        frames.append(pos)
        n += 1
        if done:
            break
        assert n < plan.ramp_s / DT + 2
    assert plan.envelope == 0.0
    last_speed = np.linalg.norm(frames[-1] - frames[-2], axis=1).max() / DT
    assert last_speed < 0.1 * L.v_max
    for _ in range(20):
        p, d = plan.step(DT, bool(_ % 2))  # done stays done even if leaving flips back
        assert d and np.array_equal(p, pos)
    if kind == "spin":
        # rest pose stays rotated: same shape about the centre, different place
        assert not np.allclose(pos, blob)
        assert np.allclose(np.linalg.norm((pos - blob.mean(0))[:, :2], axis=1),
                           np.linalg.norm((blob - blob.mean(0))[:, :2], axis=1))
        assert np.allclose(pos[:, 2], blob[:, 2])
    else:
        assert np.allclose(pos, blob, atol=1e-9)
        assert np.abs(moving - blob).max() > 0.01


def test_hold_none_done_when_leaving_and_reset_is_deterministic(blob):
    plan = plan_hold(blob, blob.mean(0), Motion(kind="none", period_s=10.0, amplitude=0.0), L)
    assert plan.kind == "none"
    assert plan.step(DT, False)[1] is False
    pos, done = plan.step(DT, True)
    assert done and np.array_equal(pos, blob)
    p = plan_hold(blob, blob.mean(0), Motion(kind="sway", period_s=20.0, amplitude=1.0), L)
    a = run_hold(p, 5.0)
    b = run_hold(p, 5.0)
    assert np.array_equal(a, b)
    # leaving at the very first step: done immediately, never moved
    p.reset()
    pos, done = p.step(DT, True)
    assert done and np.allclose(pos, blob)


@pytest.mark.parametrize(
    "motion",
    [
        Motion(kind="bob", period_s=float("nan"), amplitude=1.0),
        Motion(kind="spin", period_s=0.0, amplitude=0.0),
        Motion(kind="sway", period_s=-5.0, amplitude=10.0),
        Motion(kind="wave", period_s=10.0, amplitude=float("nan")),
        Motion.model_construct(kind="twirl", period_s=5.0, amplitude=1.0),
        Motion(kind="bob", period_s=10.0, amplitude=0.0),
    ],
)
def test_bad_motion_input_falls_back_to_none(motion, blob):
    plan = plan_hold(blob, blob.mean(0), motion, L)
    assert plan.kind == "none" and plan.notes
    _check_plan_frames(plan, holds=(1.0,))


@pytest.mark.parametrize("kind", ["sway", "pulse", "wave", "bob"])
def test_huge_amplitude_is_clamped_and_safe(kind, wall):
    plan = plan_hold(wall, wall.mean(0), Motion(kind=kind, period_s=20.0, amplitude=1e9), L)
    assert len(plan.notes) == 1 and "1000000000" in plan.notes[0], plan.notes
    if plan.kind == kind:
        from swarmdesk.planner import HOLD_MAX_AMPLITUDE

        assert plan.amplitude <= HOLD_MAX_AMPLITUDE[kind]
    _check_plan_frames(plan)


def test_negative_pulse_never_shrinks(wall):
    plan = plan_hold(wall, wall.mean(0), Motion(kind="pulse", period_s=12.0, amplitude=-0.03), L)
    assert plan.amplitude >= 0 and plan.notes
    frames = run_hold(plan, 20.0)
    r0 = np.linalg.norm(wall - wall.mean(0), axis=1)
    for f in frames:
        assert np.all(np.linalg.norm(f - wall.mean(0), axis=1) >= r0 - 1e-9)


def test_bad_center_uses_centroid(blob):
    plan = plan_hold(blob, np.array([np.nan, 0, 0]), Motion(kind="bob", period_s=10.0, amplitude=0.5), L)
    assert np.allclose(plan.center, blob.mean(0)) and plan.notes


# --------------------------------------------------------------------------
# examples from the real show: weakened motions must stay clearly visible
# --------------------------------------------------------------------------

SHOW_EXAMPLES = [
    # kind, period, amplitude, formation width (m)
    ("sway", 8.0, 12.0, 62.0),
    ("pulse", 2.4, 0.12, 70.0),
    ("bob", 5.0, 3.0, 70.0),
    ("wave", 6.0, 3.0, 120.0),
]


@pytest.mark.parametrize("kind,period,amp,width", SHOW_EXAMPLES)
def test_show_examples_stay_visible(kind, period, amp, width):
    nx = int(round(width / 2.5)) + 1
    base = grid_xz(nx, int(math.ceil(500 / nx)), 2.5)
    assert np.ptp(base[:, 0]) == pytest.approx(width, abs=2.5) and len(base) == 500
    plan = plan_hold(base, base.mean(0), Motion(kind=kind, period_s=period, amplitude=amp), L)
    print(f"{kind} {period} s / {amp} -> {plan.kind} {plan.period_s:.2f} s / {plan.amplitude:.3g}, ramp {plan.ramp_s:.2f} s; {plan.notes}")
    assert plan.kind == kind, plan.notes
    assert plan.amplitude >= 0.5 * amp
    assert plan.period_s <= 3.0 * period + 1e-9
    assert RAMP_S <= plan.ramp_s <= RAMP_MAX_S
    # one plain note with requested and final values
    assert len(plan.notes) == 1
    note = plan.notes[0]
    assert note.startswith(kind) and "limits 5 m/s, 3 m/s^2" in note
    assert f"from {period:g} s" in note
    # leave at many phases of the cycle and during the ramp-up
    holds = [0.5, plan.ramp_s * 0.7] + [plan.ramp_s + plan.period_s * (1 + k / 8) for k in range(8)]
    _check_plan_frames(plan, holds=holds)


def test_weakening_slows_before_shrinking(wall):
    # bob 3 m: slowing alone fixes it, so the amplitude must stay as requested
    plan = plan_hold(wall, wall.mean(0), Motion(kind="bob", period_s=5.0, amplitude=3.0), L)
    assert plan.kind == "bob" and plan.amplitude == 3.0 and 5.0 < plan.period_s <= 15.0
    assert "slowed from 5 s to" in plan.notes[0] and "reduced" not in plan.notes[0]
    # bob 30 m at 2 s cannot be fixed by 3x slowing: slowed to the cap, then reduced
    plan = plan_hold(wall, wall.mean(0), Motion(kind="bob", period_s=2.0, amplitude=30.0), L)
    if plan.kind == "bob":
        assert plan.period_s == pytest.approx(6.0) and plan.amplitude < 30.0
        assert "slowed from 2 s to 6 s" in plan.notes[0] and "reduced from 30 m" in plan.notes[0]
        _check_plan_frames(plan)
    else:
        assert "dropped" in plan.notes[-1]


def test_ramp_adapts_to_amplitude(wall):
    small = plan_hold(wall, wall.mean(0), Motion(kind="bob", period_s=12.0, amplitude=0.3), L)
    big = plan_hold(wall, wall.mean(0), Motion(kind="bob", period_s=12.0, amplitude=4.0), L)
    assert small.ramp_s == RAMP_S
    assert RAMP_S < big.ramp_s <= RAMP_MAX_S


# --------------------------------------------------------------------------
# transition styles
# --------------------------------------------------------------------------

from swarmdesk import planner as _planner  # noqa: E402
from swarmdesk.planner import (  # noqa: E402
    BURST_MAX_FACTOR,
    BurstTransition,
    RippleTransition,
    plan_styled_transition,
)

STYLES = ["morph", "blackout", "burst", "ripple"]


def _frames(tr, dt=DT):
    ts = np.arange(0.0, tr.duration + dt, dt)
    return np.stack([tr.state(t)[0] for t in ts] + [tr.goal, tr.goal])


def _check_styled(tr, start, target, lim=L, fence_z_min=True):
    """Independent checks every styled transition must pass."""
    assert tr.style in STYLES
    assert sorted(tr.slot.tolist()) == list(range(len(start)))
    p0, v0, a0 = tr.state(0.0)
    p1, v1, a1 = tr.state(tr.duration)
    assert np.allclose(p0, start, atol=1e-9)
    assert np.array_equal(tr.goal, target[tr.slot])
    assert np.allclose(p1, target[tr.slot], atol=1e-9)
    for v in (v0, a0, v1, a1):
        assert np.allclose(v, 0.0, atol=1e-9)
    rep = verify_frames(_frames(tr), DT, lim, fence_z_min=fence_z_min)
    assert rep["ok"], (tr.style, rep, tr.notes)
    assert rep["min_separation"] >= lim.min_separation
    assert rep["max_speed"] <= lim.v_max and rep["max_accel"] <= lim.a_max
    assert tr.max_speed <= lim.v_max and tr.max_accel <= lim.a_max * (1 + 1e-12)
    # the reported clearance is never above what the frames show
    assert tr.min_clearance <= rep["min_separation"] + 1e-9
    return rep


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("style", STYLES)
def test_styles_on_random_formation_pairs(style, seed):
    rng = np.random.default_rng(700 + seed)
    a, b = random_formation(rng), random_formation(rng)
    tr = plan_styled_transition(a, b, L, 0.0, style)
    _check_styled(tr, a, b)
    if tr.style != style:
        assert style in ("burst", "ripple")
        assert any("morphed instead" in n for n in tr.notes), tr.notes
    if tr.style == "ripple":
        assert isinstance(tr, RippleTransition) and tr.min_clearance >= L.min_separation
    if tr.style == "burst":
        assert isinstance(tr, BurstTransition) and tr.min_clearance >= L.min_separation


def test_morph_and_blackout_match_plan_transition():
    rng = np.random.default_rng(31)
    a, b = random_formation(rng), random_formation(rng)
    ref = plan_transition(a, b, L, 3.0)
    for style in ("morph", "blackout"):
        tr = plan_styled_transition(a, b, L, 3.0, style)
        assert tr.style == style
        assert tr.duration == ref.duration and np.array_equal(tr.slot, ref.slot)
        for t in (0.0, 1.3, ref.duration / 2, ref.duration):
            assert np.allclose(tr.state(t)[0], ref.state(t)[0])
    assert ref.style == "morph"
    tr = plan_styled_transition(a, b, L, 3.0, "zigzag")
    assert tr.style == "morph" and any("unknown transition style" in n for n in tr.notes)


def test_styles_raise_only_when_morph_is_unsafe():
    lim = Limits(n_drones=2)
    start = np.array([[0.0, 0, 60], [1.6, 0, 60]])
    goal = np.array([[0.8, 0.8, 60], [0.8, -0.8, 60]])
    for style in STYLES:
        with pytest.raises(PlanError):
            plan_styled_transition(start, goal, lim, 5.0, style)


def test_styled_state_is_consistent():
    rng = np.random.default_rng(32)
    a, b = random_formation(rng), random_formation(rng)
    for style in ("burst", "ripple"):
        tr = plan_styled_transition(a, b, L, 0.0, style)
        assert tr.style == style, tr.notes
        h = 1e-4
        for t in np.linspace(h, tr.duration - h, 157):
            pp, vp, _ = tr.state(t + h)
            pm, vm, _ = tr.state(t - h)
            _, v, acc = tr.state(t)
            assert np.allclose((pp - pm) / (2 * h), v, atol=1e-4)
            assert np.allclose((vp - vm) / (2 * h), acc, atol=2e-3)


# --- burst -------------------------------------------------------------------


def test_burst_expands_then_flies_in():
    rng = np.random.default_rng(33)
    a = jittered_lattice(rng, n=500)  # compact, at the show centre: room to expand fully
    b = random_formation(rng)
    tr = plan_styled_transition(a, b, L, 0.0, "burst")
    assert tr.style == "burst" and isinstance(tr, BurstTransition)
    c = a.mean(0)
    mid = tr.leg1.goal
    f = np.linalg.norm(mid - c, axis=1).max() / np.linalg.norm(a - c, axis=1).max()
    assert f == pytest.approx(BURST_MAX_FACTOR)
    assert np.allclose(mid, c + f * (a - c))  # leg 1 is a pure scaling, drone identity kept
    assert np.allclose(tr.state(tr.leg1.duration)[0], mid)
    assert np.allclose(tr.state(tr.leg1.duration)[1], 0)  # at rest between the legs
    assert np.all(geom.in_fence(mid, L))
    assert tr.duration == pytest.approx(tr.leg1.duration + tr.leg2.duration)
    assert tr.min_clearance == pytest.approx(min(exact_min_clearance(a, mid), exact_min_clearance(mid, tr.goal)))
    assert tr.leg1.min_clearance >= geom.min_pairwise_distance(a) - 1e-9  # scaling up never shrinks spacing
    # given centre
    tr2 = plan_styled_transition(a, b, L, 0.0, "burst", center=c + [3.0, 0, 0])
    assert tr2.style == "burst"
    assert np.allclose(tr2.leg1.goal - (c + [3.0, 0, 0]), (a - (c + [3.0, 0, 0])) * BURST_MAX_FACTOR)
    # a longer wished total is honoured exactly
    tr3 = plan_styled_transition(a, b, L, tr.duration + 10.0, "burst")
    assert tr3.duration == pytest.approx(tr.duration + 10.0) and tr3.notes == []
    _check_styled(tr3, a, b)


def test_burst_clamps_to_fence():
    rng = np.random.default_rng(34)
    a = grid_xz(25, 20, 2.5)  # 60 m wide wall
    a = a - a.mean(0) + [0, 0, 60]
    a[:, 0] += 80 - 5 - a[:, 0].max()  # 5 m from the +x fence: factor clamped but > 1.1
    half_x = a[:, 0].max() - a.mean(0)[0]
    assert 1.1 < 1 + 5 / half_x < BURST_MAX_FACTOR
    b = random_formation(rng)
    tr = plan_styled_transition(a, b, L, 0.0, "burst")
    assert tr.style == "burst"
    mid = tr.leg1.goal
    assert np.all(geom.in_fence(mid, L)) and mid[:, 0].max() == pytest.approx(80 - 0.1)
    _check_styled(tr, a, b)


def test_burst_falls_back_near_fence_and_on_the_ground():
    rng = np.random.default_rng(35)
    a = jittered_lattice(rng, n=500)
    a = a - a.mean(0) + [0, 0, 60]
    a[:, 0] += 80 - 0.5 - a[:, 0].max()  # touching the fence
    b = random_formation(rng)
    tr = plan_styled_transition(a, b, L, 0.0, "burst")
    assert tr.style == "morph" and type(tr) is Transition
    assert any("burst skipped" in n and "geofence" in n for n in tr.notes), tr.notes
    _check_styled(tr, a, b)
    g = geom.ground_grid(L)
    tr = plan_styled_transition(g, b, L, 0.0, "burst")
    assert tr.style == "morph" and any("on the ground" in n for n in tr.notes), tr.notes
    _check_styled(tr, g, b, fence_z_min=False)


# --- ripple ------------------------------------------------------------------


def test_ripple_sweeps_left_to_right():
    rng = np.random.default_rng(36)
    a = jittered_lattice(rng)
    b = a + [0.0, 10.0, 10.0]  # moving across the sweep direction: no convoy effect
    tr = plan_styled_transition(a, b, L, 0.0, "ripple")
    assert tr.style == "ripple", tr.notes
    order = np.argsort(a[:, 0], kind="stable")
    assert np.all(np.diff(tr.delays[order]) >= 0) and tr.delays[order[0]] == 0.0
    assert tr.duration == pytest.approx(tr.base_duration + tr.delays.max())
    # early on, the leftmost drone has moved and the rightmost has not
    t = tr.delays.max() / 2
    p = tr.state(t)[0]
    assert not np.allclose(p[order[0]], a[order[0]]) and np.allclose(p[order[-1]], a[order[-1]])


def test_ripple_clearance_bound_is_conservative():
    rng = np.random.default_rng(37)
    a = jittered_lattice(rng)
    b = (a - a.mean(0)) @ geom.rot_z(0.6).T + a.mean(0) + [0.0, 5.0, 8.0]
    tr = plan_styled_transition(a, b, L, 0.0, "ripple")
    assert tr.style == "ripple"
    dense = verify_frames(_frames(tr, dt=0.005), 0.005, L)["min_separation"]
    assert tr.min_clearance <= dense + 1e-9
    assert dense - tr.min_clearance < 0.2  # conservative, not absurdly so


def convoy(n, gap=2.2, move=20.0):
    """n drones in a row along x, all moving +x: synchronised flight keeps the gap,
    staggered left-to-right departures make each drone run into the one ahead."""
    a = np.zeros((n, 3))
    a[:, 0] = np.arange(n) * gap - (n - 1) * gap / 2
    a[:, 2] = 60.0
    return a, a + [move, 0.0, 0.0]


def test_ripple_check_bites_and_shrinks_sweep():
    a, b = convoy(10)
    lim = Limits(n_drones=10)
    morph = plan_transition(a, b, lim, 0.0)
    assert morph.min_clearance == pytest.approx(2.2)
    raw = _planner._make_ripple(morph, _planner.RIPPLE_SWEEP * morph.duration, lim)
    assert verify_frames(_frames(raw), DT, lim, check_fence=False)["min_separation"] < 1.5  # really collides
    assert raw.min_clearance < 1.5
    tr = plan_styled_transition(a, b, lim, 0.0, "ripple")
    assert tr.style == "ripple"
    assert tr.delays.max() < raw.delays.max()
    assert any("ripple sweep shortened" in n for n in tr.notes), tr.notes
    _check_styled(tr, a, b, lim)


def test_ripple_falls_back_when_every_sweep_collides():
    a, b = convoy(2)
    lim = Limits(n_drones=2)
    morph = plan_transition(a, b, lim, 0.0)
    smallest = _planner.RIPPLE_SWEEP * morph.duration * 0.5**_planner.RIPPLE_RETRIES
    assert verify_frames(_frames(_planner._make_ripple(morph, smallest, lim)), DT, lim)["min_separation"] < 1.5
    tr = plan_styled_transition(a, b, lim, 0.0, "ripple")
    assert tr.style == "morph" and type(tr) is Transition
    assert any("ripple skipped" in n for n in tr.notes), tr.notes
    _check_styled(tr, a, b, lim)


# --- durations and timing ------------------------------------------------------


def test_styled_durations_and_plan_time():
    rng = np.random.default_rng(1)
    a = jittered_lattice(rng)
    a = a - a.mean(0) + [-25.0, 0.0, 60.0]
    b = a + [50.0, 0.0, 0.0]  # a 50 m move
    out = {}
    for style in STYLES:
        t = time.perf_counter()
        tr = plan_styled_transition(a, b, L, 0.0, style)
        el = time.perf_counter() - t
        out[style] = (tr.style, tr.duration, el)
        print(f"50 m move, {style}: flown as {tr.style}, {tr.duration:.1f} s, planned in {el * 1000:.0f} ms")
        _check_styled(tr, a, b)
        assert el < 3.0
    assert out["morph"][1] == pytest.approx(50 / (L.v_max * 0.99) + 1.5 * L.v_max / L.a_max)
    assert out["blackout"][1] == out["morph"][1]
    assert out["morph"][1] < out["burst"][1] < 2.5 * out["morph"][1]
    assert out["morph"][1] <= out["ripple"][1] <= 1.4 * out["morph"][1] + 1e-9
