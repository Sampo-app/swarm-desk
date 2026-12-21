import json
from pathlib import Path

import numpy as np
import pytest

from swarmdesk.export_web import export_web
from swarmdesk.types import Limits, Recording

REPO = Path(__file__).resolve().parents[1]


def synthetic_recording(n_drones: int = 50, duration_s: float = 12.05, fps: float = 20.0) -> Recording:
    """Drones rise from a ground line into a ring, then the ring spins. A few stay dark."""
    limits = Limits(n_drones=n_drones)
    t = np.arange(int(round(duration_s * fps)) + 1) / fps
    F, N = len(t), n_drones
    ang0 = np.linspace(0, 2 * np.pi, N, endpoint=False)
    ground = np.stack([np.linspace(-30, 30, N), np.zeros(N), np.zeros(N)], axis=1)
    pos = np.zeros((F, N, 3), np.float32)
    rgb = np.zeros((F, N, 3), np.uint8)
    for f, tt in enumerate(t):
        s = min(tt / 5.0, 1.0)
        s = s * s * (3 - 2 * s)
        ang = ang0 + max(tt - 5.0, 0.0) * 0.4
        ring = np.stack([20 * np.cos(ang), 5 * np.sin(ang), 60 + 20 * np.sin(ang)], axis=1)
        pos[f] = (1 - s) * ground + s * ring
        hue = (ang0 / (2 * np.pi) + tt * 0.05) % 1.0
        rgb[f, :, 0] = (255 * hue).astype(np.uint8)
        rgb[f, :, 1] = (255 * (1 - hue)).astype(np.uint8)
        rgb[f, :, 2] = 200
    rgb[:, -5:] = 0  # parked / dark drones
    events = [
        {"index": 0, "kind": "scene", "name": "Rise", "caption": "Lift off", "t_request": 0.0,
         "t_ready": 1.5, "t_depart": 0.0, "t_arrive": 5.0, "rejected": False, "notes": [],
         "min_clearance": float("nan"), "latency_s": np.float64(1.5)},
        {"index": 1, "kind": "scene", "name": "Bad idea", "caption": None, "t_request": 4.0,
         "t_ready": 6.0, "t_depart": None, "t_arrive": None, "rejected": True, "error": "too big"},
        {"index": 2, "kind": "scene", "name": "Spin", "caption": "Round and round",
         "t_request": 4.0, "t_ready": 5.5, "t_depart": np.float32(6.0), "t_arrive": 9.0,
         "rejected": False, "n_parked": np.int64(5), "usage": {"in": np.int32(100)}},
        {"index": 3, "kind": "landing", "name": "Landing"},  # most keys missing
    ]
    meta = {
        "limits": limits.to_dict(),
        "prompt_log": [{"t": 3.0, "text": "make it spin", "t_first_motion": 6.0},
                       {"t": 8.0, "text": "more colour", "t_first_motion": None}],
        "model": "synthetic",
        "sim": {"gust_sigma": np.float32(0.5), "vec": np.array([1.0, np.inf, 2.0])},
    }
    return Recording(fps=fps, t=t, ref=pos.copy(), pos=pos, rgb=rgb, events=events, meta=meta)


@pytest.fixture
def rec():
    return synthetic_recording()


def test_export_files_and_sizes(rec, tmp_path):
    out = export_web(rec, tmp_path / "web", hz=10.0)
    assert out == tmp_path / "web"
    show = json.loads((out / "show.json").read_text())
    F, N = show["n_frames"], show["n_drones"]
    assert N == rec.n_drones
    assert (out / "pos.bin").stat().st_size == F * N * 3 * 4
    assert (out / "rgb.bin").stat().st_size == F * N * 3
    assert show["fps"] == 10.0
    assert len(show["t"]) == F
    assert show["duration_s"] == pytest.approx(rec.t[-1] - rec.t[0])
    assert len(show["events"]) == 4
    assert [p["text"] for p in show["prompt_log"]] == ["make it spin", "more colour"]
    assert show["limits"]["audience"] == [0.0, -170.0, 1.7]
    assert show["meta"]["model"] == "synthetic"
    assert "limits" not in show["meta"] and "prompt_log" not in show["meta"]
    for name in ("index.html", "viewer.js"):
        assert (out / name).read_bytes() == (REPO / "viewer" / name).read_bytes()


def test_json_is_strict(rec, tmp_path):
    out = export_web(rec, tmp_path, hz=10.0)
    text = (out / "show.json").read_text()

    def reject(c):
        raise ValueError(c)

    show = json.loads(text, parse_constant=reject)  # NaN / Infinity would raise
    assert show["events"][0]["min_clearance"] is None
    assert show["events"][2]["t_depart"] == 6.0
    assert show["events"][2]["usage"] == {"in": 100}
    assert show["meta"]["sim"]["vec"] == [1.0, None, 2.0]


def test_resample_keeps_first_and_last(rec, tmp_path):
    out = export_web(rec, tmp_path, hz=10.0)
    show = json.loads((out / "show.json").read_text())
    F, N = show["n_frames"], show["n_drones"]
    pos = np.fromfile(out / "pos.bin", dtype="<f4").reshape(F, N, 3)
    rgb = np.fromfile(out / "rgb.bin", dtype=np.uint8).reshape(F, N, 3)
    # 12.05 s at 10 Hz: 0.0 .. 12.0 on the grid, plus the final 12.05 frame
    assert F == 122
    assert show["t"][0] == pytest.approx(rec.t[0])
    assert show["t"][-1] == pytest.approx(rec.t[-1])
    np.testing.assert_allclose(pos[0], rec.pos[0], atol=1e-5)
    np.testing.assert_allclose(pos[-1], rec.pos[-1], atol=1e-5)
    np.testing.assert_array_equal(rgb[0], rec.rgb[0])
    np.testing.assert_array_equal(rgb[-1], rec.rgb[-1])
    # grid frames coincide with every other source frame
    np.testing.assert_allclose(pos[37], rec.pos[74], atol=1e-5)


def test_missing_meta_is_fine(tmp_path):
    rec = synthetic_recording(n_drones=8, duration_s=2.0)
    rec.meta = {}
    rec.events = []
    out = export_web(rec, tmp_path, hz=10.0)
    show = json.loads((out / "show.json").read_text())
    assert show["limits"] is None
    assert show["prompt_log"] == []
    assert show["n_frames"] == 21


def test_write_sample_export():
    """Leave a sample export in out/viewer_sample/ for manual inspection."""
    rec = synthetic_recording(n_drones=500, duration_s=30.0)
    out = export_web(rec, REPO / "out" / "viewer_sample", hz=10.0)
    assert (out / "show.json").exists()
