"""Show metrics from a Recording, plus short markdown reports.

Definitions (all distances in metres, times in seconds of show clock):

- min_separation_*: smallest centre-to-centre distance between any two drones over all
  frames (cKDTree per frame); *_t is the frame time where it happened.
- frames_below_min_*: frames whose minimum separation is below limits.min_separation.
- max_speed_* / max_accel_*: first / second finite differences of rec.ref (planned) or rec.pos
  (simulated) over the frame times; maximum of the vector norm over drones and frames.
- tracking_error_*: |pos - ref| over every drone and every frame.
- fence_violations_*: (frame, drone) samples outside the geofence (1 mm tolerance for float32
  storage). The z floor is only checked between the first event's t_arrive and the landing
  event's t_depart (drones sit on the ground before and after).
- path_length_mean: mean over drones of the planned (ref) path length.
- latency_* / late_total_s / override_rate: from scene events (kind != "landing").
- prompt_delay_*: t_first_motion - t over rec.meta["prompt_log"] entries that got a response.
Undefined values (no events, no prompts, fewer than 2 frames) are None.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from .types import Limits, Recording

FENCE_TOL = 1e-3  # m, float32 positions are stored with ~1e-5 m error at 100 m
_CHUNK = 256  # frames per chunk for the finite differences

SCENE_FIELDS = (
    "index", "kind", "name", "caption", "responds_to", "source", "model", "t_request", "t_ready",
    "latency_s", "plan_s", "t_depart", "t_arrive", "transition_requested_s", "transition_s",
    "hold_requested_s", "t_leave", "late_s", "min_clearance", "max_speed", "max_accel", "n_parked",
    "ideal_error", "notes", "rejected", "error", "usage",
)


# ----------------------------------------------------------------------------- helpers


def _num(x) -> float | None:
    """Float or None (None, NaN, inf, non-numeric -> None)."""
    if x is None or isinstance(x, bool):
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _stats(values) -> tuple[float | None, float | None, float | None]:
    """(mean, p95, max) of a list of numbers, or Nones when empty."""
    v = np.array([x for x in values if x is not None], dtype=np.float64)
    if v.size == 0:
        return None, None, None
    return float(v.mean()), float(np.percentile(v, 95)), float(v.max())


def _min_sep_per_frame(x: np.ndarray) -> np.ndarray:
    """(F,) minimum pairwise distance per frame; inf when fewer than 2 drones."""
    out = np.full(x.shape[0], np.inf)
    if x.shape[1] < 2:
        return out
    for f in range(x.shape[0]):
        p = np.asarray(x[f], dtype=np.float64)
        d, _ = cKDTree(p).query(p, k=2)
        out[f] = d[:, 1].min()
    return out


def _kinematics(x: np.ndarray, t: np.ndarray) -> tuple[float | None, float | None, float]:
    """(max speed, max accel, mean path length) by finite differences, chunked over frames."""
    F, N = x.shape[0], x.shape[1]
    if F < 2 or N == 0:
        return None, None, 0.0
    t = np.asarray(t, dtype=np.float64)
    vmax, amax = 0.0, None
    path = np.zeros(N)
    prev_v = None  # velocity of the last interval of the previous chunk, (N, 3)
    prev_tm = None  # its midpoint time
    for s in range(0, F - 1, _CHUNK):
        e = min(F, s + _CHUNK + 1)
        p = np.asarray(x[s:e], dtype=np.float64)
        dt = np.diff(t[s:e])
        dp = np.diff(p, axis=0)
        step = np.linalg.norm(dp, axis=2)  # (k, N)
        path += step.sum(axis=0)
        ok = dt > 0
        if not np.any(ok):
            continue
        v = dp[ok] / dt[ok][:, None, None]
        tm = 0.5 * (t[s:e][:-1] + t[s:e][1:])[ok]
        vmax = max(vmax, float(np.linalg.norm(v, axis=2).max()))
        if prev_v is not None:
            v = np.concatenate([prev_v[None], v])
            tm = np.concatenate([[prev_tm], tm])
        if v.shape[0] >= 2:
            dtm = np.diff(tm)
            a = np.diff(v, axis=0) / dtm[:, None, None]
            am = float(np.linalg.norm(a, axis=2).max())
            amax = am if amax is None else max(amax, am)
        prev_v, prev_tm = v[-1], tm[-1]
    return vmax, amax, float(path.mean())


def _fence_violations(x: np.ndarray, t: np.ndarray, limits: Limits, z_from, z_until) -> int:
    lo = np.asarray(limits.fence_min, dtype=np.float64) - FENCE_TOL
    hi = np.asarray(limits.fence_max, dtype=np.float64) + FENCE_TOL
    check_z = np.zeros(len(t), dtype=bool)
    if z_from is not None:
        check_z = t >= z_from - 1e-9
        if z_until is not None:
            check_z &= t <= z_until + 1e-9
    total = 0
    for s in range(0, x.shape[0], _CHUNK):
        p = np.asarray(x[s : s + _CHUNK], dtype=np.float64)
        bad = np.any(p > hi, axis=2)
        bad |= np.any(p[..., :2] < lo[:2], axis=2)
        bad |= (p[..., 2] < lo[2]) & check_z[s : s + _CHUNK, None]
        total += int(bad.sum())
    return total


def _has_notes(n) -> bool:
    if n is None:
        return False
    if isinstance(n, str):
        return bool(n.strip())
    try:
        return len(n) > 0
    except TypeError:
        return bool(n)


# ----------------------------------------------------------------------------- metrics


def compute_metrics(rec: Recording, limits: Limits) -> dict:
    t = np.asarray(rec.t, dtype=np.float64)
    F = int(t.shape[0])
    N = int(rec.pos.shape[1]) if rec.pos.ndim == 3 else 0
    events = [e if isinstance(e, dict) else {} for e in (rec.events or [])]
    meta = rec.meta if isinstance(rec.meta, dict) else {}

    m: dict = {
        "duration_s": float(t[-1] - t[0]) if F > 1 else 0.0,
        "n_drones": N,
        "min_separation_limit": float(limits.min_separation),
    }

    scene_ev = [e for e in events if e.get("kind") != "landing"]
    m["n_scenes"] = len(scene_ev)
    m["n_rejected"] = sum(1 for e in scene_ev if e.get("rejected"))

    # Separation, per frame.
    for tag, arr in (("ref", rec.ref), ("actual", rec.pos)):
        if F > 0 and N >= 2:
            sep = _min_sep_per_frame(arr)
            i = int(np.argmin(sep))
            m[f"min_separation_{tag}"] = float(sep[i])
            m[f"min_separation_{tag}_t"] = float(t[i])
            m[f"frames_below_min_{tag}"] = int((sep < limits.min_separation).sum())
        else:
            m[f"min_separation_{tag}"] = None
            m[f"min_separation_{tag}_t"] = None
            m[f"frames_below_min_{tag}"] = 0

    # Speeds, accelerations, path length.
    vr, ar, path_ref = _kinematics(rec.ref, t) if F > 0 else (None, None, 0.0)
    va, aa, _ = _kinematics(rec.pos, t) if F > 0 else (None, None, 0.0)
    m["max_speed_ref"], m["max_speed_actual"] = vr, va
    m["max_accel_ref"], m["max_accel_actual"] = ar, aa

    # Tracking error.
    if F > 0 and N > 0:
        err = np.concatenate([
            np.linalg.norm(
                np.asarray(rec.pos[s : s + _CHUNK], np.float64) - np.asarray(rec.ref[s : s + _CHUNK], np.float64),
                axis=2,
            ).ravel()
            for s in range(0, F, _CHUNK)
        ])
        m["tracking_error_mean"] = float(err.mean())
        m["tracking_error_p95"] = float(np.percentile(err, 95))
        m["tracking_error_max"] = float(err.max())
    else:
        m["tracking_error_mean"] = m["tracking_error_p95"] = m["tracking_error_max"] = None

    # Geofence. z floor only checked between first arrival and landing departure.
    arrivals = [_num(e.get("t_arrive")) for e in events]
    arrivals = [a for a in arrivals if a is not None]
    z_from = min(arrivals) if arrivals else None
    landings = [_num(e.get("t_depart")) for e in events if e.get("kind") == "landing"]
    landings = [a for a in landings if a is not None]
    z_until = min(landings) if landings else None
    for tag, arr in (("ref", rec.ref), ("actual", rec.pos)):
        m[f"fence_violations_{tag}"] = _fence_violations(arr, t, limits, z_from, z_until) if F > 0 and N > 0 else 0

    # Flown separation is judged against the hard floor; the planning floor is stricter by the
    # tracking-error budget (limits.min_separation - limits.hard_separation).
    hard = float(getattr(limits, "hard_separation", limits.min_separation))
    m["hard_separation_limit"] = hard
    if F > 0 and N > 1:
        from scipy.spatial import cKDTree as _Tree

        below = 0
        for f in rec.pos:
            f64 = np.asarray(f, dtype=np.float64)
            if f64[:, 2].max() <= 0.5:
                continue  # everyone on the ground
            if _Tree(f64).query(f64, k=2)[0][:, 1].min() < hard:
                below += 1
        m["frames_below_hard_actual"] = below
    else:
        m["frames_below_hard_actual"] = 0

    m["path_length_mean"] = path_ref if N > 0 else None

    # Choreographer.
    lat_mean, lat_p95, lat_max = _stats([_num(e.get("latency_s")) for e in scene_ev])
    m["latency_mean"], m["latency_p95"], m["latency_max"] = lat_mean, lat_p95, lat_max
    m["late_total_s"] = float(sum(x for x in (_num(e.get("late_s")) for e in events) if x is not None))
    m["override_rate"] = (
        sum(1 for e in scene_ev if e.get("rejected") or _has_notes(e.get("notes"))) / len(scene_ev)
        if scene_ev else None
    )
    # Split of the above: the safety layer changed timing or motion (or refused the scene),
    # versus the layout step only re-drew a shape to fit the drone count.
    # Only scenes that reached the safety layer count: flown ones and refused ones. A scene
    # replaced by a newer audience request before departure was never planned.
    judged = [e for e in scene_ev if e.get("rejected") or _num(e.get("t_depart")) is not None]
    m["safety_override_rate"] = (
        sum(1 for e in judged if e.get("rejected") or _has_notes(e.get("safety_notes"))) / len(judged)
        if judged else None
    )
    m["layout_adjust_rate"] = (
        sum(1 for e in scene_ev if _has_notes(e.get("layout_notes"))) / len(scene_ev) if scene_ev else None
    )
    m["n_preempted"] = sum(1 for e in scene_ev if e.get("preempted"))
    m["n_flown"] = sum(1 for e in scene_ev if _num(e.get("t_depart")) is not None)

    prompts = [p for p in (meta.get("prompt_log") or []) if isinstance(p, dict)]
    delays = []
    for p in prompts:
        t0, t1 = _num(p.get("t")), _num(p.get("t_first_motion"))
        if t0 is not None and t1 is not None:
            delays.append(t1 - t0)
    m["n_prompts"] = len(prompts)
    m["prompts_unanswered"] = len(prompts) - len(delays)
    m["prompt_delay_mean"] = float(np.mean(delays)) if delays else None
    m["prompt_delay_max"] = float(np.max(delays)) if delays else None

    m["scenes"] = [_jsonable({k: e.get(k) for k in SCENE_FIELDS}) for e in events]
    return _jsonable(m)


# ----------------------------------------------------------------------------- reports

# key -> (label, unit). Unit "%" means the value is a fraction shown as a percentage.
LABELS: dict[str, tuple[str, str]] = {
    "duration_s": ("Duration", "s"),
    "n_drones": ("Drones", "drones"),
    "n_scenes": ("Scenes requested", "scenes"),
    "n_rejected": ("Scenes rejected", "scenes"),
    "min_separation_limit": ("Separation floor", "m"),
    "hard_separation_limit": ("Hard floor for flown separation", "m"),
    "frames_below_hard_actual": ("Frames below the hard floor, simulated", "frames"),
    "min_separation_ref": ("Min separation, planned", "m"),
    "min_separation_ref_t": ("  at time", "s"),
    "min_separation_actual": ("Min separation, simulated", "m"),
    "min_separation_actual_t": ("  at time", "s"),
    "frames_below_min_ref": ("Frames below floor, planned", "frames"),
    "frames_below_min_actual": ("Frames below floor, simulated", "frames"),
    "fence_violations_ref": ("Geofence violations, planned", "drone-frames"),
    "fence_violations_actual": ("Geofence violations, simulated", "drone-frames"),
    "max_speed_ref": ("Max speed, planned", "m/s"),
    "max_speed_actual": ("Max speed, simulated", "m/s"),
    "max_accel_ref": ("Max acceleration, planned", "m/s²"),
    "max_accel_actual": ("Max acceleration, simulated", "m/s²"),
    "path_length_mean": ("Mean path length per drone", "m"),
    "tracking_error_mean": ("Tracking error, mean", "m"),
    "tracking_error_p95": ("Tracking error, p95", "m"),
    "tracking_error_max": ("Tracking error, max", "m"),
    "latency_mean": ("Model latency, mean", "s"),
    "latency_p95": ("Model latency, p95", "s"),
    "latency_max": ("Model latency, max", "s"),
    "late_total_s": ("Time late in total", "s"),
    "override_rate": ("Scenes changed in any way before flying", "%"),
    "safety_override_rate": ("Scenes where the safety layer changed timing or motion, or refused", "%"),
    "layout_adjust_rate": ("Scenes re-drawn to fit the drone count", "%"),
    "n_flown": ("Scenes flown", "scenes"),
    "n_preempted": ("Scenes replaced by a newer audience request", "scenes"),
    "n_prompts": ("Audience prompts", "prompts"),
    "prompts_unanswered": ("Prompts with no motion yet", "prompts"),
    "prompt_delay_mean": ("Prompt to first motion, mean", "s"),
    "prompt_delay_max": ("Prompt to first motion, max", "s"),
}

_INT_UNITS = {"drones", "scenes", "frames", "drone-frames", "prompts"}


def _fmt(v, unit: str, signed: bool = False) -> str:
    v = _num(v)
    if v is None:
        return "n/a"
    sign = "+" if signed else ""
    if unit == "%":
        return f"{v * 100:{sign}.1f} {'pp' if signed else '%'}"
    if unit in _INT_UNITS:
        return f"{int(round(v)):{sign}d} {unit}"
    if unit == "s" and abs(v) >= 100:
        return f"{v:{sign}.1f} s"
    if unit == "m" and abs(v) < 1:  # centimetre-level tracking errors need the third digit
        return f"{v:{sign}.3f} m"
    return f"{v:{sign}.2f} {unit}"


def _line(m: dict, key: str) -> str:
    label, unit = LABELS[key]
    return f"- {label.strip()}: {_fmt(m.get(key), unit)}"


def format_report(metrics: dict, title: str = "") -> str:
    m = metrics or {}
    g = m.get
    out = [f"# {title or 'Show metrics'}", ""]
    out.append(
        f"{_fmt(g('n_drones'), 'drones')}, {_fmt(g('duration_s'), 's')}, "
        f"{_fmt(g('n_scenes'), 'scenes')} requested ({_fmt(g('n_rejected'), 'scenes')} rejected), "
        f"{_fmt(g('n_prompts'), 'prompts')} from the audience."
    )
    out += ["", "## Safety", ""]
    out.append(f"- Separation floor: {_fmt(g('min_separation_limit'), 'm')}")
    for tag, name in (("ref", "planned"), ("actual", "simulated")):
        out.append(
            f"- Min separation, {name}: {_fmt(g(f'min_separation_{tag}'), 'm')} "
            f"at t = {_fmt(g(f'min_separation_{tag}_t'), 's')}; "
            f"{_fmt(g(f'frames_below_min_{tag}'), 'frames')} below the floor"
        )
    out.append(
        f"- Hard floor for flown separation: {_fmt(g('hard_separation_limit'), 'm')}; "
        f"{_fmt(g('frames_below_hard_actual'), 'frames')} simulated below it"
    )
    out.append(
        f"- Geofence violations: {_fmt(g('fence_violations_ref'), 'drone-frames')} planned, "
        f"{_fmt(g('fence_violations_actual'), 'drone-frames')} simulated"
    )
    out += ["", "## Flight", ""]
    out.append(f"- Max speed: {_fmt(g('max_speed_ref'), 'm/s')} planned, {_fmt(g('max_speed_actual'), 'm/s')} simulated")
    out.append(
        f"- Max acceleration: {_fmt(g('max_accel_ref'), 'm/s²')} planned, "
        f"{_fmt(g('max_accel_actual'), 'm/s²')} simulated"
    )
    out.append(_line(m, "path_length_mean"))
    out.append(
        f"- Tracking error: mean {_fmt(g('tracking_error_mean'), 'm')}, p95 {_fmt(g('tracking_error_p95'), 'm')}, "
        f"max {_fmt(g('tracking_error_max'), 'm')}"
    )
    out += ["", "## Choreography", ""]
    out.append(
        f"- Model latency: mean {_fmt(g('latency_mean'), 's')}, p95 {_fmt(g('latency_p95'), 's')}, "
        f"max {_fmt(g('latency_max'), 's')}"
    )
    out.append(_line(m, "late_total_s"))
    out.append(_line(m, "n_flown"))
    out.append(_line(m, "n_preempted"))
    out.append(_line(m, "override_rate"))
    out.append(_line(m, "safety_override_rate"))
    out.append(_line(m, "layout_adjust_rate"))
    out.append(
        f"- Prompt to first motion: mean {_fmt(g('prompt_delay_mean'), 's')}, max {_fmt(g('prompt_delay_max'), 's')}; "
        f"{_fmt(g('prompts_unanswered'), 'prompts')} never answered"
    )

    scenes = m.get("scenes") or []
    if scenes:
        out += ["", "## Scenes", ""]
        for i, s in enumerate(scenes):
            s = s if isinstance(s, dict) else {}
            idx = s.get("index") if s.get("index") is not None else i
            name = s.get("name") or "(unnamed)"
            kind = s.get("kind") or "scene"
            head = f"{idx}. {name}" + (" (landing)" if kind == "landing" else "")
            if s.get("rejected"):
                err = s.get("error") or "no reason given"
                out.append(f"{head}: rejected ({err}); latency {_fmt(s.get('latency_s'), 's')}")
                continue
            bits = [
                f"transition {_fmt(s.get('transition_s'), 's')} (asked {_fmt(s.get('transition_requested_s'), 's')})",
                f"clearance {_fmt(s.get('min_clearance'), 'm')}",
            ]
            if kind != "landing":
                bits.append(f"latency {_fmt(s.get('latency_s'), 's')}")
            late = _num(s.get("late_s"))
            if late:
                bits.append(f"late {_fmt(late, 's')}")
            parked = _num(s.get("n_parked"))
            if parked:
                bits.append(f"{_fmt(parked, 'drones')} parked")
            line = f"{head}: " + ", ".join(bits)
            notes = s.get("notes")
            if _has_notes(notes):
                line += "; notes: " + (notes if isinstance(notes, str) else "; ".join(str(n) for n in notes))
            out.append(line)
    return "\n".join(out) + "\n"


def compare(a: dict, b: dict, name_a: str, name_b: str) -> str:
    """One line per metric: both values and the difference (b - a)."""
    a, b = a or {}, b or {}
    out = [f"# {name_a} vs {name_b}", "", f"Difference is {name_b} minus {name_a}.", ""]
    for key, (label, unit) in LABELS.items():
        if key not in a and key not in b:
            continue
        va, vb = _num(a.get(key)), _num(b.get(key))
        diff = vb - va if va is not None and vb is not None else None
        lbl = label.strip() if not label.startswith(" ") else f"{LABELS[key[:-2]][0]}, time"
        out.append(
            f"- {lbl}: {name_a} {_fmt(va, unit)}, {name_b} {_fmt(vb, unit)}, "
            f"difference {_fmt(diff, unit, signed=True)}"
        )
    return "\n".join(out) + "\n"
