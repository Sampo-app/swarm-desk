import json
import re

import numpy as np
import pytest

from swarmshow.metrics import compare, compute_metrics, format_report
from swarmshow.types import Limits, Recording

L = Limits()
FPS = 20.0
DT = 1.0 / FPS


def _grid(n=50, spacing=3.0):
    cols = 10
    i = np.arange(n)
    return np.stack([(i % cols) * spacing - 15.0, (i // cols) * spacing - 6.0, np.full(n, 60.0)], axis=1)


def _clean(n=50, seconds=10.0, speed=2.0, offset_z=0.1):
    """Grid of drones flying +x at constant speed; sim sits offset_z above the plan."""
    t = np.arange(int(round(seconds * FPS)) + 1) * DT
    base = _grid(n)
    ref = base[None] + (speed * t)[:, None, None] * np.array([1.0, 0.0, 0.0])
    pos = ref + np.array([0.0, 0.0, offset_z])
    rgb = np.full(ref.shape, 255, dtype=np.uint8)
    return Recording(fps=FPS, t=t, ref=ref.astype(np.float32), pos=pos.astype(np.float32), rgb=rgb)


def test_clean_recording():
    m = compute_metrics(_clean(), L)
    assert m["duration_s"] == pytest.approx(10.0)
    assert m["n_drones"] == 50
    assert m["n_scenes"] == 0 and m["n_rejected"] == 0
    assert m["min_separation_ref"] == pytest.approx(3.0, abs=1e-4)
    assert m["min_separation_actual"] == pytest.approx(3.0, abs=1e-4)
    assert m["frames_below_min_ref"] == 0 and m["frames_below_min_actual"] == 0
    assert m["max_speed_ref"] == pytest.approx(2.0, abs=1e-3)
    assert m["max_speed_actual"] == pytest.approx(2.0, abs=1e-3)
    assert m["max_accel_ref"] == pytest.approx(0.0, abs=0.05)  # float32 storage noise only
    for k in ("tracking_error_mean", "tracking_error_p95", "tracking_error_max"):
        assert m[k] == pytest.approx(0.1, abs=1e-4)
    assert m["fence_violations_ref"] == 0 and m["fence_violations_actual"] == 0
    assert m["path_length_mean"] == pytest.approx(20.0, abs=1e-3)
    # No events, no prompts: everything choreographic is undefined, nothing crashes.
    assert m["latency_mean"] is None and m["latency_max"] is None
    assert m["override_rate"] is None and m["prompt_delay_mean"] is None
    assert m["late_total_s"] == 0.0 and m["n_prompts"] == 0
    assert m["scenes"] == []
    json.dumps(m)  # must be serialisable
    assert "Show metrics" in format_report(m)


def test_constant_acceleration_and_long_recording_chunks():
    # x = 0.5 a t^2 over 30 s (600+ frames, spans several chunks): finite differences are exact.
    a = 0.4
    t = np.arange(601) * DT
    base = _grid(10)
    ref = base[None] + (0.5 * a * t**2)[:, None, None] * np.array([0.0, 0.0, 1.0]) / 100.0
    rec = Recording(fps=FPS, t=t, ref=ref, pos=ref.copy(), rgb=np.zeros(ref.shape, np.uint8))
    m = compute_metrics(rec, L)
    assert m["max_accel_ref"] == pytest.approx(a / 100.0, rel=1e-6)
    assert m["max_speed_ref"] == pytest.approx(a / 100.0 * (t[-1] - DT / 2), rel=1e-6)
    assert m["path_length_mean"] == pytest.approx(0.5 * a * t[-1] ** 2 / 100.0, rel=1e-6)
    assert m["tracking_error_max"] == 0.0


def test_injected_near_collision():
    rec = _clean()
    k = 87
    pos = rec.pos.astype(np.float64)
    pos[k, 1] = pos[k, 0] + [0.6, 0.8, 0.0]  # 1.0 m from drone 0, only in simulation
    pos[k + 1, 1] = pos[k + 1, 0] + [1.2, 0.0, 0.0]  # 1.2 m next frame
    rec.pos = pos.astype(np.float32)
    m = compute_metrics(rec, L)
    assert m["min_separation_ref"] == pytest.approx(3.0, abs=1e-4)
    assert m["frames_below_min_ref"] == 0
    assert m["min_separation_actual"] == pytest.approx(1.0, abs=1e-4)
    assert m["min_separation_actual_t"] == pytest.approx(rec.t[k])
    assert m["frames_below_min_actual"] == 2
    # The jump itself shows up in the simulated speed / accel and tracking error.
    assert m["max_speed_actual"] > 10.0
    assert m["tracking_error_max"] > 2.0


def test_out_of_fence_excursion_and_z_floor_rule():
    rec = _clean(seconds=10.0, speed=0.0, offset_z=0.0)
    ref = rec.ref.astype(np.float64)
    pos = rec.pos.astype(np.float64)
    # Whole swarm on the ground (z = 0) for the first 2 s and after 8 s: not a violation.
    ground = (rec.t < 2.0) | (rec.t > 8.0)
    ref[ground, :, 2] = 0.0
    pos[ground, :, 2] = 0.0
    # Simulated drone 3 pokes out of the x fence for 3 frames, drone 4 dips under the floor for 2.
    pos[100:103, 3, 0] = 81.0
    pos[120:122, 4, 2] = 7.0
    # Planned position sits exactly on the fence edge (float32 rounding must not count).
    ref[50, 5, 1] = 40.0
    pos[50, 5, 1] = 40.0
    rec.ref, rec.pos = ref.astype(np.float32), pos.astype(np.float32)
    rec.events = [
        {"index": 0, "kind": "scene", "t_depart": 0.0, "t_arrive": 2.0},
        {"index": 1, "kind": "landing", "t_depart": 8.0, "t_arrive": 10.0},
    ]
    m = compute_metrics(rec, L)
    assert m["fence_violations_ref"] == 0
    assert m["fence_violations_actual"] == 5

    # Without events the z floor is never checked, the x excursion still is.
    rec.events = []
    m = compute_metrics(rec, L)
    assert m["fence_violations_actual"] == 3


def _events():
    return [
        {  # on time, safety layer stretched it
            "index": 0, "kind": "scene", "name": "Opening Ring", "caption": "hello", "responds_to": "",
            "source": "llm", "model": "m", "t_request": 0.0, "t_ready": 2.0, "latency_s": 2.0, "plan_s": 0.3,
            "t_depart": 5.0, "t_arrive": 15.0, "transition_requested_s": 6.0, "transition_s": 10.0,
            "hold_requested_s": 10.0, "t_leave": 25.0, "late_s": 0.0, "min_clearance": 1.62,
            "max_speed": 4.1, "max_accel": 2.2, "n_parked": 0, "ideal_error": 0.1,
            "notes": ["transition stretched to 10.0 s"], "rejected": False, "error": "", "usage": {"in": 10},
        },
        {  # rejected, null times
            "index": 1, "kind": "scene", "name": "Bad Idea", "latency_s": 4.0, "t_depart": None,
            "t_arrive": None, "notes": [], "rejected": True, "error": "too many parts",
        },
        {  # late, clean
            "index": 2, "kind": "scene", "name": "Heart", "latency_s": 9.0, "t_depart": 27.5,
            "t_arrive": 35.0, "transition_s": 7.5, "transition_requested_s": 7.5, "late_s": 2.5,
            "notes": [], "rejected": False, "min_clearance": 1.8,
        },
        {"index": 3, "kind": "landing", "name": "Landing", "t_depart": 45.0, "t_arrive": 55.0, "late_s": 0.5},
        {},  # missing everything: treated as a scene with nulls
    ]


def test_events_and_prompts():
    rec = _clean()
    rec.events = _events()
    rec.meta = {
        "prompt_log": [
            {"t": 1.0, "text": "a heart", "t_first_motion": 27.5},
            {"t": 20.0, "text": "a cat", "t_first_motion": 25.0},
            {"t": 30.0, "text": "fireworks", "t_first_motion": None},
            {"t": 31.0, "text": "no key"},
        ]
    }
    m = compute_metrics(rec, L)
    assert m["n_scenes"] == 4  # 3 scenes + the empty dict; landing excluded
    assert m["n_rejected"] == 1
    assert m["latency_mean"] == pytest.approx(5.0)
    assert m["latency_max"] == pytest.approx(9.0)
    assert m["latency_p95"] == pytest.approx(np.percentile([2.0, 4.0, 9.0], 95))
    assert m["late_total_s"] == pytest.approx(3.0)
    assert m["override_rate"] == pytest.approx(2 / 4)  # notes on #0, rejected #1
    assert m["n_prompts"] == 4 and m["prompts_unanswered"] == 2
    assert m["prompt_delay_mean"] == pytest.approx((26.5 + 5.0) / 2)
    assert m["prompt_delay_max"] == pytest.approx(26.5)
    assert len(m["scenes"]) == 5
    assert m["scenes"][1]["t_depart"] is None and m["scenes"][4]["name"] is None
    json.dumps(m)

    rep = format_report(m, title="Test show")
    assert rep.startswith("# Test show")
    assert "Bad Idea: rejected (too many parts)" in rep
    assert "late 2.50 s" in rep and "transition stretched" in rep
    assert "50.0 %" in rep and "26.50 s" in rep
    assert len(rep.splitlines()) < 40


def test_format_report_units_on_every_number():
    rec = _clean()
    rec.events = _events()
    m = compute_metrics(rec, L)
    rep = format_report(m)
    for line in rep.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        body = re.sub(r"^\d+\. ", "", line)  # scene list numbering
        body = re.sub(r"t = ", "", body)
        for num in re.finditer(r"(?<![\w.])[-+]?\d+(?:\.\d+)?", body):
            after = body[num.end() : num.end() + 14]
            # digits inside free-text notes (e.g. "10.0 s") already carry units
            assert re.match(r" ?(m/s²|m/s|m\b|s\b|%|pp|drones|scenes|frames|drone-frames|prompts)", after), (line, num.group())


def test_zero_everything_does_not_crash():
    rec = Recording(fps=FPS, t=np.zeros(0), ref=np.zeros((0, 0, 3), np.float32),
                    pos=np.zeros((0, 0, 3), np.float32), rgb=np.zeros((0, 0, 3), np.uint8))
    m = compute_metrics(rec, L)
    assert m["min_separation_actual"] is None and m["tracking_error_mean"] is None
    format_report(m)
    compare(m, m, "a", "b")
    one = _clean(n=1, seconds=0.0)
    m1 = compute_metrics(one, L)
    assert m1["min_separation_ref"] is None and m1["max_speed_ref"] is None
    format_report(m1)


def test_compare():
    a = compute_metrics(_clean(), L)
    rec = _clean(offset_z=0.3)
    rec.events = _events()
    b = compute_metrics(rec, L)
    out = compare(a, b, "baseline", "llm")
    lines = [ln for ln in out.splitlines() if ln.startswith("- ")]
    assert any(ln.startswith("- Tracking error, mean: baseline 0.100 m, llm 0.300 m, difference +0.200 m") for ln in lines)
    assert any("Model latency, mean: baseline n/a, llm 5.00 s, difference n/a" in ln for ln in lines)
    assert any("Scenes changed in any way before flying: baseline n/a" in ln for ln in lines)
    # Tables, if any, stay narrow.
    for ln in out.splitlines():
        if ln.startswith("|"):
            assert ln.count("|") <= 4
    # Missing keys do not crash.
    assert "n/a" in compare({}, {"duration_s": 3.0}, "x", "y")
