"""Module B: planner. The safety-critical core.

Turns formations into trajectories that keep every pair of drones at least
``limits.min_separation`` apart and every planned speed and acceleration within
``limits.v_max`` / ``limits.a_max``:

- ``plan_transition``: optimal (sum of squared distances) assignment, then
  synchronised straight lines with one shared min-jerk time scaling. Clearance is
  computed exactly in closed form and the plan is refused (PlanError) if too small.
- ``plan_hold``: a whole-formation motion (spin, sway, pulse, wave, bob) that is
  verified by simulation and weakened, or dropped, until it passes.
- ``verify_frames``: numerical check of any sampled trajectory.

Arrays are (N, 3) float64 in drone order unless a docstring says slot order.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from . import geom
from .types import Limits, Motion, PlanError

# --- hold motion -----------------------------------------------------------
RAMP_S = 2.0  # shortest envelope ramp at the start and at the end of a hold
RAMP_MAX_S = 6.0  # longest envelope ramp
RAMP_SHARE = 0.5  # the ramp alone may use at most this share of the acceleration limit
HOLD_DT = 0.05  # verification step for plan_hold (the engine runs at 20 Hz)
HOLD_MARGIN = 0.95  # plan_hold accepts a motion only if speed/accel stay under 95% of the limits
HOLD_PERIOD_MIN = 2.0  # s; shorter periods are clamped (40 samples per cycle at 20 Hz)
HOLD_PERIOD_MAX = 120.0  # s; longer periods are clamped (keeps verification bounded)
HOLD_MAX_AMPLITUDE = {"sway": 90.0, "pulse": 1.0, "wave": 40.0, "bob": 40.0}
HOLD_WEAKEN_TRIES = 6
HOLD_SLOW_MAX = 3.0  # weakening may lengthen a period up to this factor before shrinking amplitude
HOLD_UNITS = {"sway": "degrees", "pulse": "", "wave": "m", "bob": "m"}
HOLD_LEAVE_PHASES = 6  # leave points spread over one period (spec asks for at least 3)
WAVE_LENGTH_M = 40.0
HOLD_KINDS = ("none", "spin", "sway", "pulse", "wave", "bob")

# --- verify_frames tolerances ---------------------------------------------
# Finite differences of a smooth path never exceed the true peak, but sampled
# trajectories with a kink in velocity or acceleration (e.g. a hold envelope
# that reverses mid-ramp, or a plan sampled at another rate than it was planned)
# can overshoot slightly. Accepted overshoot:
SPEED_TOL = 0.02  # max_speed <= v_max * 1.02
ACCEL_TOL = 0.05  # max_accel <= a_max * 1.05
DIST_TOL = 1e-6  # metres, for separation and fence comparisons

_CHUNK_FRAMES = 256  # frames processed at once inside the verifiers (bounds memory)


# ==========================================================================
# Assignment and exact clearance
# ==========================================================================


def _points(a, name: str) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 3:
        raise PlanError(f"{name} must have shape (N, 3), got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise PlanError(f"{name} contains NaN or infinite coordinates")
    return a


def assign(start: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Optimal assignment minimising the sum of squared distances.

    Returns ``perm`` such that drone i (start[i]) goes to goal[perm[i]].
    """
    start = np.asarray(start, dtype=np.float64)
    goal = np.asarray(goal, dtype=np.float64)
    if start.shape != goal.shape:
        raise PlanError(f"assign: start {start.shape} and goal {goal.shape} differ")
    n = len(start)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    cost = cdist(start, goal, "sqeuclidean")
    rows, cols = linear_sum_assignment(cost)
    perm = np.empty(n, dtype=np.int64)
    perm[rows] = cols
    return perm


def exact_min_clearance(start: np.ndarray, goal: np.ndarray) -> float:
    """Exact minimum pairwise distance over synchronised straight-line motion.

    p_i(s) = (1 - s) start_i + s goal_i, s in [0, 1]. For a pair the relative
    position is d(s) = da + s (db - da), whose norm is minimised in closed form at
    s* = clip(-da.e / e.e, 0, 1) with e = db - da. Pairs are processed in row
    blocks of the upper triangle so memory stays around a few MB for N = 500.
    """
    start = np.asarray(start, dtype=np.float64)
    goal = np.asarray(goal, dtype=np.float64)
    if start.shape != goal.shape:
        raise PlanError(f"exact_min_clearance: start {start.shape} and goal {goal.shape} differ")
    n = len(start)
    if n < 2:
        return float("inf")
    block = max(1, min(n, 200_000 // n))
    best = np.inf
    for a in range(0, n, block):
        b = min(n, a + block)
        da = start[a:b, None, :] - start[None, a:, :]  # (B, n-a, 3)
        db = goal[a:b, None, :] - goal[None, a:, :]
        e = db - da
        ee = np.einsum("ijk,ijk->ij", e, e)
        de = np.einsum("ijk,ijk->ij", da, e)
        s = np.zeros_like(ee)
        np.divide(-de, ee, out=s, where=ee > 0.0)
        np.clip(s, 0.0, 1.0, out=s)
        d = da + s[..., None] * e
        d2 = np.einsum("ijk,ijk->ij", d, d)
        # keep only j > i (column index j - a, row index i - a)
        ii = np.arange(a, b)[:, None]
        jj = np.arange(a, n)[None, :]
        d2 = np.where(jj > ii, d2, np.inf)
        best = min(best, float(d2.min()))
    return math.sqrt(best)


# ==========================================================================
# Transition
# ==========================================================================


TRANSITION_MARGIN = 0.99  # transitions are planned against 99% of v_max / a_max
TRANSITION_STYLES = ("morph", "burst", "ripple", "blackout")
BURST_MAX_FACTOR = 1.35  # burst leg 1 scales the formation by up to this factor
BURST_MIN_FACTOR = 1.1  # below this the burst is not worth flying: morph instead
BURST_FENCE_MARGIN = 0.1  # metres kept from the fence by the burst's expanded formation
RIPPLE_SWEEP = 0.4  # initial sweep (last departure delay) as a share of the base duration
RIPPLE_RETRIES = 3  # halvings of the sweep before falling back to morph
RIPPLE_CHECK_DT = 0.05  # sampling step of the ripple clearance check (20 Hz)
RIPPLE_REFINE = 26  # fine samples per coarse step for close pairs (2 ms apart)


def _path_eval(profile: str, T: float, D: float, vc: float, tr: float, t):
    """Vectorised shared path parameter: (s, ds/dt, d2s/dt2) at times t (clamped to [0, T])."""
    t = np.asarray(t, dtype=np.float64)
    if T <= 0.0 or not math.isfinite(T):
        return np.ones_like(t), np.zeros_like(t), np.zeros_like(t)
    t = np.clip(np.nan_to_num(t, nan=0.0, posinf=T, neginf=0.0), 0.0, T)
    if profile == "cruise" and D > 0.0 and tr > 0.0:
        def up(t_):
            u = np.clip(t_ / tr, 0.0, 1.0)
            return vc * tr * (u**3 - 0.5 * u**4), vc * u * u * (3.0 - 2.0 * u), vc * 6.0 * u * (1.0 - u) / tr

        xu, vu, au = up(t)
        xd, vd, ad = up(T - t)
        first, last = t <= tr, t >= T - tr
        x = np.where(first, xu, np.where(last, D - xd, 0.5 * vc * tr + vc * (t - tr)))
        v = np.where(first, vu, np.where(last, vd, vc))
        a = np.where(first, au, np.where(last, -ad, 0.0))
        return np.clip(x / D, 0.0, 1.0), v / D, a / D
    s, ds, dds = geom.minjerk(t / T)
    return s, ds / T, dds / (T * T)


@dataclass
class Transition:
    """Synchronised straight-line move. Every drone follows p_i = start_i + s(t) (goal_i - start_i)
    with one shared, monotone path parameter s(t) in [0, 1]:

    - profile "minjerk": s = geom.minjerk(t / duration).
    - profile "cruise": the longest path (path_length metres) is flown with a speed that
      ramps up as a smoothstep over ramp_s seconds to cruise_speed, holds, and ramps down
      symmetrically. ramp_s = 1.5 * cruise_speed / a, so the ramp's peak acceleration is a.

    `style` is the transition style actually flown (see plan_styled_transition).
    """

    start: np.ndarray  # (N, 3) drone order
    goal: np.ndarray  # (N, 3) drone order
    slot: np.ndarray  # (N,) int: drone i takes formation slot slot[i]
    duration: float  # seconds actually used
    requested: float
    min_clearance: float
    max_speed: float
    max_accel: float
    notes: list[str] = field(default_factory=list)
    profile: str = "minjerk"  # "minjerk" | "cruise"
    cruise_speed: float = 0.0  # m/s of the longest path (cruise profile only)
    ramp_s: float = 0.0  # seconds of each speed ramp (cruise profile only)
    path_length: float = 0.0  # metres, longest drone path
    style: str = "morph"

    def path(self, tau: float) -> tuple[float, float, float]:
        """(s, ds/dt, d2s/dt2) of the shared path parameter at tau, clamped to [0, duration]."""
        try:
            tau = float(tau)
        except (TypeError, ValueError):
            tau = 0.0
        s, sd, sdd = _path_eval(self.profile, float(self.duration), self.path_length,
                                self.cruise_speed, self.ramp_s, tau)
        return float(s), float(sd), float(sdd)

    def state(self, tau: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(pos, vel, acc) at tau seconds after departure, tau clamped to [0, duration]."""
        s, sd, sdd = self.path(tau)
        d = self.goal - self.start
        return self.start + s * d, sd * d, sdd * d


def _cruise_speed_for(T: float, D: float, a: float) -> float:
    """Smaller root of T = D / vc + 1.5 * vc / a (needs T >= sqrt(6 D / a))."""
    disc = max(0.0, T * T - 6.0 * D / a)
    return 2.0 * D / (T + math.sqrt(disc))


@dataclass
class _Timing:
    duration: float
    profile: str
    vc: float
    tr: float
    max_speed: float
    max_accel: float
    min_duration: float
    why: str  # binding limit at the minimum duration


def _timing(D: float, req: float, limits: Limits) -> _Timing:
    """Time scaling for a longest path of D metres and a wished duration req (>= 0).

    The minimum duration is the shorter of the min-jerk and cruise profiles, both against
    TRANSITION_MARGIN * limits. A longer req is honoured exactly: min-jerk if it fits the
    limits over req, otherwise the cruise profile at a lower cruise speed.
    """
    v_lim = limits.v_max * TRANSITION_MARGIN
    a_lim = limits.a_max * TRANSITION_MARGIN
    if D <= 0.0:
        return _Timing(req, "minjerk", 0.0, 0.0, 0.0, 0.0, 0.0, "")
    t_speed = geom.MINJERK_PEAK_SPEED * D / v_lim
    t_accel = math.sqrt(geom.MINJERK_PEAK_ACCEL * D / a_lim)
    t_mj = max(t_speed, t_accel)
    vc_min = min(v_lim, math.sqrt(a_lim * D / 1.5))
    t_cr = D / vc_min + 1.5 * vc_min / a_lim
    t_min = min(t_mj, t_cr)
    profile, vc = "minjerk", 0.0
    if t_cr < t_mj:
        why = "speed" if vc_min >= v_lim else "acceleration"
    else:
        why = "speed" if t_speed >= t_accel else "acceleration"
    if req <= t_min + 1e-9:
        duration = t_min
        if t_cr < t_mj:
            profile, vc = "cruise", vc_min
    else:
        duration = req
        fits_mj = (geom.MINJERK_PEAK_SPEED * D / req <= v_lim
                   and geom.MINJERK_PEAK_ACCEL * D / req**2 <= a_lim)
        if not fits_mj:
            profile, vc = "cruise", _cruise_speed_for(req, D, a_lim)
    if profile == "cruise":
        tr = 1.5 * vc / a_lim
        return _Timing(duration, profile, vc, tr, vc, 1.5 * vc / tr, t_min, why)
    return _Timing(duration, profile, 0.0, 0.0, geom.MINJERK_PEAK_SPEED * D / duration,
                   geom.MINJERK_PEAK_ACCEL * D / duration**2, t_min, why)


def _requested(requested_s, notes: list[str]) -> float:
    try:
        req = float(requested_s)
    except (TypeError, ValueError):
        req = float("nan")
    if not math.isfinite(req) or req < 0.0:
        notes.append(f"requested transition time {requested_s!r} is invalid; using the minimum safe time")
        req = 0.0
    return req


def _straight(start: np.ndarray, goal: np.ndarray, slot: np.ndarray, limits: Limits, req: float) -> Transition:
    """Synchronised straight-line Transition start -> goal (both drone order); no safety check."""
    D = float(np.linalg.norm(goal - start, axis=1).max()) if len(start) else 0.0
    tm = _timing(D, req, limits)
    return Transition(
        start=start.copy(), goal=goal.copy(), slot=np.asarray(slot), duration=float(tm.duration),
        requested=float(req), min_clearance=float(exact_min_clearance(start, goal)),
        max_speed=float(tm.max_speed), max_accel=float(tm.max_accel), notes=[],
        profile=tm.profile, cruise_speed=float(tm.vc), ramp_s=float(tm.tr), path_length=D,
    )


def plan_transition(start: np.ndarray, target_positions: np.ndarray, limits: Limits,
                    requested_s: float) -> Transition:
    """Plan a synchronised straight-line move from `start` (drone order) to the
    formation `target_positions` (slot order).

    Timing: see _timing (shorter of min-jerk and cruise; longer requests honoured exactly).

    Raises PlanError if the exact in-flight clearance is below limits.min_separation.
    The geofence is not checked here: straight lines between in-fence points stay in
    the (convex, box) fence, and take-off starts from the ground below it.
    """
    start = _points(start, "start")
    target = _points(target_positions, "target_positions")
    if start.shape != target.shape:
        raise PlanError(f"start has {len(start)} drones but the formation has {len(target)} slots")
    notes: list[str] = []
    req = _requested(requested_s, notes)
    perm = assign(start, target)
    tr = _straight(start, target[perm], perm, limits, req)
    if tr.duration > req + 1e-9:
        tm = _timing(tr.path_length, req, limits)
        notes.append(f"transition stretched from {req:.1f} s to {tr.duration:.1f} s "
                     f"({tm.why} limit, longest path {tr.path_length:.1f} m)")
    tr.notes = notes
    if tr.min_clearance < limits.min_separation:
        raise PlanError(
            f"transition clearance {tr.min_clearance:.2f} m is below the {limits.min_separation:.2f} m minimum"
        )
    return tr


# --------------------------------------------------------------------------
# Transition styles
# --------------------------------------------------------------------------


@dataclass
class BurstTransition(Transition):
    """Two legs, both ending at rest: leg1 scales the formation outward about a centre
    (drone i keeps its identity), leg2 is an optimal-assignment straight-line move to the
    target. state(tau) runs leg1 for leg1.duration seconds, then leg2."""

    leg1: Transition | None = None
    leg2: Transition | None = None

    def state(self, tau: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t1 = self.leg1.duration
        try:
            tau = float(tau)
        except (TypeError, ValueError):
            tau = 0.0
        if not tau > t1:  # also catches NaN
            return self.leg1.state(tau)
        return self.leg2.state(tau - t1)


@dataclass
class RippleTransition(Transition):
    """Same assignment and straight paths as morph, but drone i departs delays[i] seconds
    late and then flies its own path with the shared profile of length base_duration.
    duration = base_duration + max(delays)."""

    base_duration: float = 0.0
    delays: np.ndarray | None = None

    def state(self, tau: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        try:
            tau = float(tau)
        except (TypeError, ValueError):
            tau = 0.0
        if not math.isfinite(tau):
            tau = self.duration if tau == math.inf else 0.0
        t = np.clip(tau - self.delays, 0.0, self.base_duration)
        s, sd, sdd = _path_eval(self.profile, self.base_duration, self.path_length,
                                self.cruise_speed, self.ramp_s, t)
        d = self.goal - self.start
        return self.start + s[:, None] * d, sd[:, None] * d, sdd[:, None] * d


def _burst(start, target, limits, req, center) -> tuple[BurstTransition | None, str]:
    """Burst plan, or (None, reason) when it cannot be flown safely."""
    lo = np.asarray(limits.fence_min, dtype=np.float64)
    hi = np.asarray(limits.fence_max, dtype=np.float64)
    if np.any(start[:, 2] < lo[2] - DIST_TOL):
        return None, "the drones are on the ground"
    c = start.mean(axis=0) if center is None else np.asarray(center, dtype=np.float64).reshape(-1)
    if c.shape != (3,) or not np.all(np.isfinite(c)):
        c = start.mean(axis=0)
    rel = start - c
    # largest factor f with lo + m <= c + f * rel <= hi - m for every drone and axis (f >= 1)
    lo_m, hi_m = lo + BURST_FENCE_MARGIN, hi - BURST_FENCE_MARGIN
    f = BURST_MAX_FACTOR
    with np.errstate(divide="ignore", invalid="ignore"):
        f_hi = np.where(rel > 1e-12, (hi_m - c) / rel, np.inf)
        f_lo = np.where(rel < -1e-12, (lo_m - c) / rel, np.inf)
    f = float(min(f, np.min(f_hi), np.min(f_lo)))
    if not f >= BURST_MIN_FACTOR:
        return None, "the formation is too close to the geofence to expand"
    mid = c + f * rel
    if not np.all(geom.in_fence(mid, limits, margin=-DIST_TOL)):
        return None, "the formation is too close to the geofence to expand"
    perm = assign(mid, target)
    leg1 = _straight(start, mid, np.arange(len(start)), limits, 0.0)
    leg2 = _straight(mid, target[perm], perm, limits, 0.0)
    clearance = min(leg1.min_clearance, leg2.min_clearance)
    if clearance < limits.min_separation:
        return None, f"flying back in from the expanded formation would pass within {clearance:.2f} m"
    t_min = leg1.duration + leg2.duration
    notes = []
    if req > t_min + 1e-9:  # spread the wished total over both legs, in proportion
        k = req / t_min
        leg1 = _straight(start, mid, np.arange(len(start)), limits, leg1.duration * k)
        leg2 = _straight(mid, target[perm], perm, limits, req - leg1.duration)
    elif req < t_min - 1e-9:
        notes.append(f"transition stretched from {req:.1f} s to {t_min:.1f} s (burst out by {f:.2f}x, "
                     f"then in; longest paths {leg1.path_length:.1f} m and {leg2.path_length:.1f} m)")
    out = BurstTransition(
        start=start.copy(), goal=leg2.goal.copy(), slot=perm, duration=leg1.duration + leg2.duration,
        requested=req, min_clearance=clearance, max_speed=max(leg1.max_speed, leg2.max_speed),
        max_accel=max(leg1.max_accel, leg2.max_accel), notes=notes, profile=leg2.profile,
        cruise_speed=leg2.cruise_speed, ramp_s=leg2.ramp_s, path_length=leg2.path_length,
        style="burst", leg1=leg1, leg2=leg2,
    )
    return out, ""


def _ripple_delays(start: np.ndarray, sweep: float) -> np.ndarray:
    n = len(start)
    order = np.argsort(start[:, 0], kind="stable")  # audience-left (low x) first
    rank = np.empty(n, dtype=np.float64)
    rank[order] = np.arange(n)
    return sweep * rank / max(n, 1)


def _ripple_check(rt: RippleTransition, limits: Limits) -> float:
    """Conservative lower bound on the true minimum pairwise distance of a ripple.

    1. Sample every RIPPLE_CHECK_DT (20 Hz); m = smallest sampled distance.
    2. A pair's distance changes at most at their relative speed L <= 2 * max_speed, so
       a pair that is ever closer than R = max(min_separation, m) at some time t was
       closer than R + L * h / 2 at the nearest sample. Those (pair, sample) candidates
       are refined on a fine grid (RIPPLE_REFINE points over the sample's +-h/2 window)
       and the fine minimum, minus L * h_fine / 2, bounds them. Every other pair stays
       >= R >= m >= that bound. Pairs where neither drone moves inside the window keep
       a constant distance and need no refinement.
    """
    h = RIPPLE_CHECK_DT
    T = rt.duration
    n = len(rt.start)
    ts = np.minimum(np.arange(int(math.ceil(T / h)) + 1) * h, T)
    d = rt.goal - rt.start
    frames = _ripple_points(rt, np.arange(n), np.broadcast_to(ts, (n, len(ts))), d).transpose(1, 0, 2)
    trees = [cKDTree(f) for f in frames]
    m = math.inf
    for f, tree in zip(frames, trees):
        nn, _ = tree.query(f, k=2)
        m = min(m, float(nn[:, 1].min()))
    vmax = rt.max_speed
    radius = max(limits.min_separation, m) + vmax * h
    dep = rt.delays
    arr = rt.delays + rt.base_duration
    best = m
    ks, iis, jjs = [], [], []
    for k, (t, tree) in enumerate(zip(ts, trees)):
        pairs = tree.query_pairs(radius, output_type="ndarray")
        if len(pairs) == 0:
            continue
        i, j = pairs[:, 0], pairs[:, 1]
        lo_t, hi_t = t - h / 2, t + h / 2
        moving = ((dep[i] < hi_t) & (arr[i] > lo_t)) | ((dep[j] < hi_t) & (arr[j] > lo_t))
        if np.any(moving):
            ks.append(np.full(int(moving.sum()), t))
            iis.append(i[moving])
            jjs.append(j[moving])
    if ks:
        tk, ii, jj = np.concatenate(ks), np.concatenate(iis), np.concatenate(jjs)
        offs = np.linspace(-h / 2, h / 2, RIPPLE_REFINE)
        h_f = h / (RIPPLE_REFINE - 1)
        for b in range(0, len(tk), 4096):
            tt = np.clip(tk[b : b + 4096, None] + offs[None, :], 0.0, T)
            pi_ = _ripple_points(rt, ii[b : b + 4096], tt, d)
            pj_ = _ripple_points(rt, jj[b : b + 4096], tt, d)
            dist = np.linalg.norm(pi_ - pj_, axis=-1)
            best = min(best, float(dist.min()) - vmax * h_f)
    return best


def _ripple_points(rt: RippleTransition, idx: np.ndarray, tt: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Positions (M, K, 3) of drones idx (M,) at times tt (M, K)."""
    loc = np.clip(tt - rt.delays[idx][:, None], 0.0, rt.base_duration)
    s, _, _ = _path_eval(rt.profile, rt.base_duration, rt.path_length, rt.cruise_speed, rt.ramp_s, loc)
    return rt.start[idx][:, None, :] + s[..., None] * d[idx][:, None, :]


def _make_ripple(morph: Transition, sweep: float, limits: Limits) -> RippleTransition:
    """Ripple with a given sweep (seconds between first and last departure); no safety check."""
    delays = _ripple_delays(morph.start, sweep)
    rt = RippleTransition(
        start=morph.start, goal=morph.goal, slot=morph.slot, duration=morph.duration + float(delays.max(initial=0.0)),
        requested=morph.requested, min_clearance=0.0, max_speed=morph.max_speed, max_accel=morph.max_accel,
        notes=[], profile=morph.profile, cruise_speed=morph.cruise_speed, ramp_s=morph.ramp_s,
        path_length=morph.path_length, style="ripple", base_duration=morph.duration, delays=delays,
    )
    rt.min_clearance = _ripple_check(rt, limits)
    return rt


def plan_styled_transition(start: np.ndarray, target_positions: np.ndarray, limits: Limits,
                           requested_s: float, style: str = "morph",
                           center: np.ndarray | None = None) -> Transition:
    """Transition in a given style; same contract as plan_transition plus `.style`.

    - morph: plan_transition.
    - blackout: the morph trajectory, style "blackout" (the engine handles the lights).
    - burst: expand about `center` (default: start centroid) by up to BURST_MAX_FACTOR,
      clamped to the fence, then fly in to the target; both legs end at rest.
    - ripple: morph paths with departures staggered from audience-left to audience-right.
    A style that cannot be flown safely falls back to morph with one note saying why.
    Raises PlanError only when morph itself is unsafe.
    """
    start = _points(start, "start")
    target = _points(target_positions, "target_positions")
    if start.shape != target.shape:
        raise PlanError(f"start has {len(start)} drones but the formation has {len(target)} slots")
    style = str(style).strip().lower() if style is not None else "morph"
    fallback = ""
    if style not in TRANSITION_STYLES:
        fallback = f"unknown transition style '{style}'; morphed instead"
        style = "morph"

    if style == "burst":
        notes: list[str] = []
        req = _requested(requested_s, notes)
        bt, why = _burst(start, target, limits, req, center)
        if bt is not None:
            bt.notes = notes + bt.notes
            return bt
        fallback = f"burst skipped: {why}; morphed instead"

    morph = plan_transition(start, target, limits, requested_s)  # raises if even morph is unsafe
    if style == "blackout":
        morph.style = "blackout"
        return morph

    if style == "ripple" and len(start) >= 2:
        # base profile: the wished total includes the sweep (total = base * (1 + RIPPLE_SWEEP))
        req = morph.requested
        base = morph
        if req > 0:
            base = _straight(start, morph.goal, morph.slot, limits, req / (1.0 + RIPPLE_SWEEP))
            base.requested = req
        sweep0 = RIPPLE_SWEEP * base.duration
        sweep = sweep0
        worst = math.inf
        for attempt in range(RIPPLE_RETRIES + 1):
            rt = _make_ripple(base, sweep, limits)
            worst = min(worst, rt.min_clearance)
            if rt.min_clearance >= limits.min_separation:
                rt.notes = [n for n in morph.notes if not n.startswith("transition stretched")]
                if rt.duration > req + 1e-9:
                    rt.notes.append(f"transition stretched from {req:.1f} s to {rt.duration:.1f} s "
                                    f"(ripple of a {base.duration:.1f} s move, longest path {base.path_length:.1f} m)")
                if attempt:
                    rt.notes.append(f"ripple sweep shortened from {sweep0:.1f} s to {sweep:.1f} s "
                                    f"(staggered departures would pass within {worst:.2f} m)")
                return rt
            sweep *= 0.5
        fallback = (f"ripple skipped: staggered departures would bring drones within {worst:.2f} m "
                    f"of each other; morphed instead")

    if fallback:
        morph.notes.append(fallback)
    morph.style = "morph"
    return morph


# ==========================================================================
# Frame verification
# ==========================================================================


class _FrameStats:
    """Streaming min-separation / speed / accel / fence statistics.

    Frames are fed in chunks; the last two frames are kept so finite differences
    across chunk boundaries are exact. Each frame's separation and fence status is
    counted exactly once.
    """

    def __init__(self, dt: float, limits: Limits, check_fence: bool = True,
                 fence_z_min: bool = True, check_sep: bool = True, prev: np.ndarray | None = None):
        self.dt = float(dt)
        self.check_fence = check_fence
        self.check_sep = check_sep
        lo = np.asarray(limits.fence_min, dtype=np.float64) - DIST_TOL
        if not fence_z_min:
            lo[2] = -np.inf
        self.lo = lo
        self.hi = np.asarray(limits.fence_max, dtype=np.float64) + DIST_TOL
        self.prev = None if prev is None else np.asarray(prev, dtype=np.float64)[-2:]
        self.min_sep = float("inf")
        self.max_speed = 0.0
        self.max_accel = 0.0
        self.fence_violations = 0
        self.finite = True

    def add(self, chunk: np.ndarray) -> None:
        chunk = np.asarray(chunk, dtype=np.float64)
        if chunk.ndim == 2:
            chunk = chunk[None]
        if len(chunk) == 0:
            return
        if not np.all(np.isfinite(chunk)):
            self.finite = False
            self.prev = None
            return
        if self.check_sep and chunk.shape[1] >= 2:
            for f in chunk:
                d, _ = cKDTree(f).query(f, k=2)
                self.min_sep = min(self.min_sep, float(d[:, 1].min()))
        if self.check_fence:
            inside = np.all((chunk >= self.lo) & (chunk <= self.hi), axis=-1)
            self.fence_violations += int((~inside).sum())
        ctx = chunk if self.prev is None else np.concatenate([self.prev, chunk], axis=0)
        if len(ctx) >= 2 and self.dt > 0:
            v = np.diff(ctx, axis=0)
            self.max_speed = max(self.max_speed, float(np.sqrt(np.einsum("fnk,fnk->fn", v, v).max())) / self.dt)
        if len(ctx) >= 3 and self.dt > 0:
            a = ctx[2:] - 2.0 * ctx[1:-1] + ctx[:-2]
            self.max_accel = max(self.max_accel, float(np.sqrt(np.einsum("fnk,fnk->fn", a, a).max())) / self.dt**2)
        self.prev = ctx[-2:].copy()

    def failures(self, limits: Limits, v_lim: float, a_lim: float, known_sep: float | None = None) -> list[str]:
        out = []
        if not self.finite:
            out.append("non-finite positions")
        sep = self.min_sep if known_sep is None else known_sep
        if sep < limits.min_separation - DIST_TOL:
            out.append(f"separation {sep:.2f} m")
        if self.max_speed > v_lim:
            out.append(f"speed {self.max_speed:.1f} m/s")
        if self.max_accel > a_lim:
            out.append(f"acceleration {self.max_accel:.1f} m/s^2")
        if self.fence_violations:
            out.append("leaves the geofence")
        return out


def verify_frames(frames: np.ndarray, dt: float, limits: Limits, *, check_fence: bool = True,
                  fence_z_min: bool = True) -> dict:
    """Check a sampled trajectory, frames (F, N, 3) at spacing dt seconds.

    Returns min_separation (over all frames), max_speed and max_accel (finite
    differences), fence_violations (number of drone-frames outside the fence;
    the z floor is skipped when fence_z_min is False) and ok.
    ok allows a numerical tolerance of SPEED_TOL (2%) on speed, ACCEL_TOL (5%) on
    acceleration and DIST_TOL (1e-6 m) on separation and fence.
    """
    frames = np.asarray(frames, dtype=np.float64)
    if frames.ndim != 3 or frames.shape[-1] != 3:
        raise ValueError(f"frames must have shape (F, N, 3), got {frames.shape}")
    st = _FrameStats(dt, limits, check_fence=check_fence, fence_z_min=fence_z_min)
    for i in range(0, len(frames), _CHUNK_FRAMES):
        st.add(frames[i : i + _CHUNK_FRAMES])
    fails = st.failures(limits, limits.v_max * (1.0 + SPEED_TOL), limits.a_max * (1.0 + ACCEL_TOL))
    return {
        "min_separation": st.min_sep,
        "max_speed": st.max_speed,
        "max_accel": st.max_accel,
        "fence_violations": st.fence_violations,
        "ok": not fails,
    }


# ==========================================================================
# Hold
# ==========================================================================


class HoldPlan:
    """Whole-formation motion during a hold. Stateful: call reset() then step().

    Envelope e: ramps 0 -> 1 as geom.smoothstep(t / ramp_s) from the start of the
    hold. Once `leaving` is requested (it latches) e goes back to 0 as
    1 - smoothstep over ramp_s. If leaving comes during the ramp-up, the ramp-up is
    finished first: e is then always the same C2 up-hold-down curve, and the
    envelope's derivatives never exceed those of a full ramp (reversing mid-ramp
    would kink de/dt or overshoot; both spike the acceleration). So done comes at
    most 2 * ramp_s after leaving. Leaving before the first step: done at once.
    The phase advances at 2*pi/period_s. When e is back to 0 the formation is at
    rest, step() returns done=True and positions stop changing.
    ramp_s is chosen per plan by plan_hold (RAMP_S .. RAMP_MAX_S).
    """

    def __init__(self, base: np.ndarray, center: np.ndarray, kind: str = "none",
                 period_s: float = 0.0, amplitude: float = 0.0, notes: list[str] | None = None,
                 ramp_s: float = RAMP_S):
        self.base = np.array(base, dtype=np.float64)
        self.center = np.array(center, dtype=np.float64).reshape(3)
        self.kind = kind
        self.period_s = float(period_s)
        self.amplitude = float(amplitude)
        self.notes = list(notes or [])
        self.ramp_s = float(ramp_s) if math.isfinite(float(ramp_s)) and ramp_s > 0 else RAMP_S
        self._rel = self.base - self.center
        self._wave_kx = 2.0 * math.pi * self.base[:, 0] / WAVE_LENGTH_M
        self.reset()

    def reset(self) -> None:
        self._t = 0.0  # time since the hold started
        self._t_down = math.inf  # time the ramp-down starts (set when leaving)
        self._e = 0.0
        self._phase = 0.0
        self._angle = 0.0
        self._leaving = False
        self._done = False
        self._pos = self.base.copy()

    @property
    def envelope(self) -> float:
        return self._e

    @property
    def positions(self) -> np.ndarray:
        """Current pose (N, 3), drone order."""
        return self._pos.copy()

    @property
    def done(self) -> bool:
        return self._done

    def _envelope_at(self) -> float:
        if self._t <= self._t_down:
            return float(geom.smoothstep(self._t / self.ramp_s))
        return 1.0 - float(geom.smoothstep((self._t - self._t_down) / self.ramp_s))

    def _rotated(self, angle: float) -> np.ndarray:
        c, s = math.cos(angle), math.sin(angle)
        out = self._rel.copy()
        out[:, 0] = c * self._rel[:, 0] - s * self._rel[:, 1]
        out[:, 1] = s * self._rel[:, 0] + c * self._rel[:, 1]
        return out + self.center

    def _pose(self, e: float) -> np.ndarray:
        k, A, ph = self.kind, self.amplitude, self._phase
        if k == "spin":
            return self._rotated(self._angle)
        if k == "sway":
            return self._rotated(math.radians(A) * e * math.sin(ph))
        if k == "pulse":
            return self.center + self._rel * (1.0 + A * e * (1.0 - math.cos(ph)) / 2.0)
        if k == "wave":
            out = self.base.copy()
            out[:, 2] += A * e * np.sin(ph - self._wave_kx)
            return out
        if k == "bob":
            out = self.base.copy()
            out[:, 2] += A * e * math.sin(ph)
            return out
        return self.base.copy()

    def step(self, dt: float, leaving: bool) -> tuple[np.ndarray, bool]:
        """Advance dt seconds; returns (positions (N, 3) drone order, done)."""
        try:
            dt = float(dt)
        except (TypeError, ValueError):
            dt = 0.0
        if not math.isfinite(dt) or dt < 0.0:
            dt = 0.0
        if self.kind not in HOLD_KINDS[1:]:
            self._leaving = self._leaving or bool(leaving)
            self._done = self._leaving
            return self._pos.copy(), self._done
        if self._done:
            return self._pos.copy(), True
        if leaving and not self._leaving:
            self._leaving = True
            if self._t <= 0.0:  # never started moving
                self._done = True
                return self._pos.copy(), True
            self._t_down = max(self._t, self.ramp_s)
        e0 = self._e
        self._t += dt
        e1 = self._envelope_at()
        self._e = e1
        omega = 2.0 * math.pi / self.period_s
        if self.kind == "spin":
            self._angle = (self._angle + omega * 0.5 * (e0 + e1) * dt) % (2.0 * math.pi)
        else:
            self._phase = (self._phase + omega * dt) % (2.0 * math.pi)
        self._pos = self._pose(e1)
        if self._leaving and self._t >= self._t_down + self.ramp_s - 1e-9:
            self._done = True
            self._e = 0.0
            self._pos = self._pose(0.0)
        return self._pos.copy(), self._done


def _simulate_hold(plan: HoldPlan, limits: Limits, base_sep: float) -> tuple[list[str], dict]:
    """Simulate a hold at HOLD_DT: rest, ramp up, 1.25 periods, then leave at several
    phases (plus once mid ramp-up), each followed to rest.

    Returns (failure reasons, peaks). Empty reasons = passes, with speed/accel under
    HOLD_MARGIN of the limits. peaks = {"max_speed", "max_accel", "geometry"} over the
    whole run ("geometry" = separation, fence or rest failure); the run stops early
    only on a geometry failure, so speed/accel peaks are complete otherwise.

    Separation is computed per frame only for "wave". spin, sway and bob are rigid
    motions (pairwise distances unchanged) and pulse scales by >= 1 about the
    centre (distances never shrink), so base_sep is exact / a lower bound for them.
    """
    dt = HOLD_DT
    v_lim, a_lim = limits.v_max * HOLD_MARGIN, limits.a_max * HOLD_MARGIN
    check_sep = plan.kind == "wave"
    known_sep = None if check_sep else base_sep
    P, R = plan.period_s, plan.ramp_s
    steady_end = R + 1.25 * P
    leave_t = [0.5 * R] + [steady_end + k * P / HOLD_LEAVE_PHASES for k in range(HOLD_LEAVE_PHASES)]
    leave_steps = sorted({max(1, int(round(t / dt))) for t in leave_t})
    last = leave_steps[-1]
    max_down = int(math.ceil(2.0 * R / dt)) + 5
    peaks = {"max_speed": 0.0, "max_accel": 0.0, "geometry": False}
    reasons: list[str] = []

    def new_stats(prev=None):
        return _FrameStats(dt, limits, check_fence=True, fence_z_min=True, check_sep=check_sep, prev=prev)

    def absorb(st: _FrameStats) -> bool:
        """Merge peaks and reasons; True if a geometry failure means we can stop."""
        peaks["max_speed"] = max(peaks["max_speed"], st.max_speed)
        peaks["max_accel"] = max(peaks["max_accel"], st.max_accel)
        geo = False
        for f in st.failures(limits, v_lim, a_lim, known_sep):
            key = f.split(" ")[0]
            if key not in ("speed", "acceleration"):
                geo = True
            if not any(r.split(" ")[0] == key for r in reasons):
                reasons.append(f)
        peaks["geometry"] = peaks["geometry"] or geo
        return geo

    def result():
        out = [r for r in reasons if r.split(" ")[0] not in ("speed", "acceleration")]
        if peaks["max_speed"] > v_lim:
            out.append(f"speed {peaks['max_speed']:.1f} m/s")
        if peaks["max_accel"] > a_lim:
            out.append(f"acceleration {peaks['max_accel']:.1f} m/s^2")
        return out, peaks

    plan.reset()
    main = new_stats()
    buf = [plan.positions, plan.positions]  # at rest before the hold starts
    for i in range(1, last + 1):
        pos, _ = plan.step(dt, False)
        buf.append(pos)
        branch = i in leave_steps
        if branch or len(buf) >= _CHUNK_FRAMES:
            main.add(np.stack(buf))
            buf = []
            if absorb(main):
                return result()
        if branch:
            b = copy.copy(plan)
            bs = new_stats(prev=main.prev)
            frames = []
            for _ in range(max_down):
                pos, done = b.step(dt, True)
                frames.append(pos)
                if done:
                    break
            if not b.done:
                reasons.append("rest: does not come back to rest")
                peaks["geometry"] = True
                return result()
            frames += [b.positions, b.positions]  # stays at rest
            bs.add(np.stack(frames))
            if absorb(bs):
                return result()
    return result()


def _spin_fits_fence(base: np.ndarray, center: np.ndarray, limits: Limits) -> bool:
    """Every drone's full circle about the vertical axis through center stays inside the fence."""
    rel = base[:, :2] - center[:2]
    r = np.hypot(rel[:, 0], rel[:, 1])
    lo = np.asarray(limits.fence_min[:2]) - DIST_TOL
    hi = np.asarray(limits.fence_max[:2]) + DIST_TOL
    return bool(np.all(center[:2] - r[:, None] >= lo) and np.all(center[:2] + r[:, None] <= hi))


def _fmt(x: float) -> str:
    return f"{x:.1f}".rstrip("0").rstrip(".") if abs(x) >= 0.95 else f"{x:.2g}"


def _fmt_amp(kind: str, a: float) -> str:
    if kind == "pulse":
        return f"{_fmt(100.0 * a)}%"
    return f"{_fmt(a)} {HOLD_UNITS[kind]}"


def _ramp_time(kind: str, rel: np.ndarray, period: float, amp: float, a_lim: float) -> float:
    """Envelope ramp long enough that the ramp alone uses at most RAMP_SHARE of a_lim.

    Displacement-type motions: the envelope's second derivative peaks at 6 / R^2, so a
    peak displacement `disp` contributes about 6 * disp / R^2. Spin: the angular rate
    ramps up, tangential acceleration peaks at 1.5 * r * omega / R.
    """
    r_xy = float(np.hypot(rel[:, 0], rel[:, 1]).max()) if len(rel) else 0.0
    budget = RAMP_SHARE * a_lim
    if kind == "spin":
        R = 1.5 * r_xy * (2.0 * math.pi / period) / budget
    else:
        if kind == "sway":
            disp = r_xy * math.radians(amp)
        elif kind == "pulse":
            disp = float(np.linalg.norm(rel, axis=1).max()) * amp if len(rel) else 0.0
        else:
            disp = amp
        R = math.sqrt(6.0 * disp / budget)
    return float(min(max(R, RAMP_S), RAMP_MAX_S))


def plan_hold(base: np.ndarray, center: np.ndarray, motion: Motion, limits: Limits) -> HoldPlan:
    """Verified whole-formation hold motion around `base` (drone order).

    Bad motion parameters never raise: they are clamped, or the motion falls back
    to "none", with a note. The envelope ramp is sized per plan (_ramp_time). An
    unsafe motion is weakened using the peaks measured in the verification run:
    first the period is lengthened (up to HOLD_SLOW_MAX x the request), then the
    amplitude shrinks; spin only slows (period * 1.4). After HOLD_WEAKEN_TRIES
    retries it is dropped. Any change is reported in one plain note per hold,
    with the requested and final values and the limits that forced it.
    """
    base = _points(base, "base")
    notes: list[str] = []
    c = np.asarray(center, dtype=np.float64).reshape(-1) if center is not None else np.zeros(0)
    if c.shape != (3,) or not np.all(np.isfinite(c)):
        c = base.mean(axis=0) if len(base) else np.zeros(3)
        notes.append("invalid motion centre; using the formation centroid")

    def still(note: str | None = None) -> HoldPlan:
        if note:
            notes.append(note)
        return HoldPlan(base, c, "none", 0.0, 0.0, notes)

    kind = str(getattr(motion, "kind", "none"))
    if kind not in HOLD_KINDS:
        return still(f"unknown motion '{kind}'; holding still")
    if kind == "none" or len(base) == 0:
        return still()
    try:
        period = float(getattr(motion, "period_s", float("nan")))
    except (TypeError, ValueError):
        period = float("nan")
    if not math.isfinite(period) or period <= 0.0:
        return still(f"{kind} period {getattr(motion, 'period_s', None)!r} is invalid; holding still")
    amp = 0.0
    req_amp_raw = None
    if kind != "spin":
        try:
            amp = float(getattr(motion, "amplitude", float("nan")))
        except (TypeError, ValueError):
            amp = float("nan")
        if not math.isfinite(amp):
            return still(f"{kind} amplitude is invalid; holding still")
        req_amp_raw = amp
        amp = abs(amp)
        if amp == 0.0:
            return still(f"{kind} amplitude is 0; holding still")
    req_period, req_amp = period, amp  # as requested; the single summary note compares against these
    if kind != "spin":
        amp = min(amp, HOLD_MAX_AMPLITUDE[kind])  # out-of-range values are clamped first
    if period < HOLD_PERIOD_MIN:
        period = HOLD_PERIOD_MIN
    elif period > HOLD_PERIOD_MAX:
        period = HOLD_PERIOD_MAX

    if not np.all(geom.in_fence(base, limits, margin=-DIST_TOL)):
        return still("formation is not inside the geofence; holding still")
    base_sep = geom.min_pairwise_distance(base)
    if base_sep < limits.min_separation - DIST_TOL:
        return still(f"formation spacing {base_sep:.2f} m is below the minimum; holding still")
    if kind == "spin" and not _spin_fits_fence(base, c, limits):
        return still("spin dropped: the formation is too wide to rotate inside the geofence; holding still")

    v_lim, a_lim = limits.v_max * HOLD_MARGIN, limits.a_max * HOLD_MARGIN
    rel = base - c
    period_cap = min(max(HOLD_SLOW_MAX * period, period), HOLD_PERIOD_MAX)
    seen: set[str] = set()
    fails: list[str] = []
    plan = None
    for attempt in range(HOLD_WEAKEN_TRIES + 1):
        ramp = _ramp_time(kind, rel, period, amp, a_lim)
        plan = HoldPlan(base, c, kind, period, amp, notes, ramp_s=ramp)
        fails, peaks = _simulate_hold(plan, limits, base_sep)
        seen.update(f.split(" ")[0] for f in fails)
        if not fails or attempt == HOLD_WEAKEN_TRIES:
            break
        if kind == "spin":
            if period * 1.4 > HOLD_PERIOD_MAX:
                break
            period *= 1.4
            continue
        # speed ~ amplitude / period, acceleration ~ amplitude / period^2: slow down first
        kv = peaks["max_speed"] / v_lim
        ka = peaks["max_accel"] / a_lim
        need = max(kv, math.sqrt(max(ka, 0.0)))
        if need > 1.0:
            new_p = min(period * need * 1.05, period_cap)
            slowed = new_p / period
            shrink = max(kv / slowed, ka / slowed**2)
            if shrink > 1.0:
                amp /= shrink * 1.05
            period = new_p
        if peaks["geometry"]:
            amp *= 0.7

    limits_txt = f"limits {_fmt(limits.v_max)} m/s, {_fmt(limits.a_max)} m/s^2"
    if "separation" in seen:
        limits_txt += f", {_fmt(limits.min_separation)} m spacing"
    if "leaves" in seen:
        limits_txt += ", geofence"
    unit = "turn" if kind == "spin" else "cycle"
    if fails:
        what = f"{_fmt(period)} s per {unit}" + ("" if kind == "spin" else f" and {_fmt_amp(kind, amp)}")
        return still(f"{kind} dropped: still over the {limits_txt} at {what}; holding still")

    changes = []
    if req_amp_raw is not None and req_amp_raw < 0:
        changes.append(f"amplitude {req_amp_raw:g} used as {-req_amp_raw:g}")
    if abs(period - req_period) > 1e-9:
        verb = "slowed" if period > req_period else "sped up"
        changes.append(f"{verb} from {_fmt(req_period)} s to {_fmt(period)} s per {unit}")
    if kind != "spin" and abs(amp - req_amp) > 1e-12:
        verb = "reduced" if amp < req_amp else "increased"
        changes.append(f"{verb} from {_fmt_amp(kind, req_amp)} to {_fmt_amp(kind, amp)}")
    if changes:
        notes.append(f"{kind} " + " and ".join(changes) + f" ({limits_txt})")
    plan.notes = list(notes)
    plan.reset()
    return plan
