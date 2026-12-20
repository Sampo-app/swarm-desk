"""Tests for Module D: render."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from swarmshow import render
from swarmshow.render import make_camera, project, render_frame, render_video
from swarmshow.types import Limits, Recording

LIMITS = Limits()
OUT_DIR = Path(__file__).resolve().parents[1] / "out"


def helix_recording(n: int = 200, dur: float = 3.0, hz: float = 20.0, with_events: bool = True) -> Recording:
    nf = int(round(dur * hz)) + 1
    t = np.arange(nf) / hz
    s = np.arange(n) / (n - 1)
    pos = np.zeros((nf, n, 3), np.float32)
    rgb = np.zeros((nf, n, 3), np.uint8)
    hue = s * 6.0
    base = np.stack(
        [np.clip(np.abs(hue - 3) - 1, 0, 1), np.clip(2 - np.abs(hue - 2), 0, 1), np.clip(2 - np.abs(hue - 4), 0, 1)],
        axis=1,
    )
    for f in range(nf):
        a = 2 * np.pi * 3 * s + 0.8 * t[f]
        pos[f, :, 0] = 25 * np.cos(a)
        pos[f, :, 1] = 25 * np.sin(a)
        pos[f, :, 2] = 30 + 60 * s
        rgb[f] = (base * 255).astype(np.uint8)
        rgb[f, ::10] = 0  # every 10th drone dark
    events = []
    meta: dict = {}
    if with_events:
        events = [
            {"index": 0, "kind": "scene", "name": "Helix", "caption": "A rotating rainbow helix",
             "t_request": 0.0, "t_ready": 0.6, "t_depart": 0.8, "t_arrive": 1.5, "rejected": False},
            {"index": 1, "kind": "scene", "name": "Bad idea", "caption": "rejected", "t_request": 1.0,
             "t_ready": 1.4, "t_depart": None, "t_arrive": None, "rejected": True},
            {"index": 2, "kind": "scene", "name": "Spin", "caption": None, "t_request": 1.8, "t_ready": 2.4,
             "t_depart": 2.5},
        ]
        meta = {"prompt_log": [{"t": 1.2, "text": "make it spin faster", "t_first_motion": None}]}
    return Recording(fps=hz, t=t, ref=pos.copy(), pos=pos, rgb=rgb, events=events, meta=meta)


def test_render_frame_size_and_bright_points():
    rec = helix_recording()
    t = 1.5
    img = render_frame(rec, t, LIMITS, hud=False)
    assert img.size == (1280, 720)
    assert img.mode == "RGB"
    a = np.asarray(img).astype(int)
    pos, rgb = render._interp(rec, t)
    lit = rgb.any(axis=1)
    cam = make_camera(LIMITS, "audience", t, 1280, 720)
    xs, ys, d = project(pos[lit], cam)
    inside = (d > 0) & (xs >= 2) & (xs < 1278) & (ys >= 2) & (ys < 718)
    assert inside.sum() > 0.9 * lit.sum()
    hits = 0
    for x, y in zip(np.rint(xs[inside]).astype(int), np.rint(ys[inside]).astype(int)):
        if a[y - 1 : y + 2, x - 1 : x + 2].max() > 140:
            hits += 1
    assert hits >= 0.95 * inside.sum()
    # the sky far from the helix stays dark
    assert a[20:80, 20:200].max() < 60
    # the helix is far brighter than the background on average
    assert a.max() >= 230


def test_dark_drones_not_drawn():
    t = np.array([0.0, 0.05])
    pos = np.array([[[-30.0, 0.0, 60.0], [30.0, 0.0, 60.0]]] * 2, np.float32)
    rgb = np.array([[[255, 255, 255], [0, 0, 0]]] * 2, np.uint8)
    rec = Recording(fps=20, t=t, ref=pos, pos=pos, rgb=rgb)
    a = np.asarray(render_frame(rec, 0.0, LIMITS, hud=False)).astype(int)
    cam = make_camera(LIMITS, "audience", 0.0, 1280, 720)
    xs, ys, _ = project(pos[0], cam)
    lx, ly = int(round(xs[0])), int(round(ys[0]))
    dx, dy = int(round(xs[1])), int(round(ys[1]))
    assert a[ly - 1 : ly + 2, lx - 1 : lx + 2].max() > 200
    assert a[dy - 8 : dy + 9, dx - 8 : dx + 9].max() < 40


def test_interpolation_linear_positions_nearest_colours():
    rec = helix_recording()
    pos, rgb = render._interp(rec, 0.025 + 0.5)  # between frames 10 and 11
    expect = 0.5 * (rec.pos[10].astype(float) + rec.pos[11].astype(float))
    np.testing.assert_allclose(pos, expect, atol=1e-4)
    pos_a, _ = render._interp(rec, 0.5 + 0.01)
    np.testing.assert_allclose(pos_a, rec.pos[10] * 0.8 + rec.pos[11] * 0.2, atol=1e-4)
    # outside the range: clamped
    np.testing.assert_allclose(render._interp(rec, -5.0)[0], rec.pos[0], atol=1e-6)
    np.testing.assert_allclose(render._interp(rec, 99.0)[0], rec.pos[-1], atol=1e-6)
    # colours come from the nearest frame
    rec.rgb[11] = 7
    assert (render._interp(rec, 0.5 + 0.04)[1] == 7).all()
    assert not (render._interp(rec, 0.5 + 0.01)[1] == 7).all()


@pytest.mark.parametrize("camera", ["audience", "orbit", "top"])
def test_cameras_render(camera):
    rec = helix_recording()
    img = render_frame(rec, 2.0, LIMITS, width=640, height=360, camera=camera)
    assert img.size == (640, 360)
    a = np.asarray(img)
    assert a.max() > 200  # drones visible
    assert (a.sum(axis=2) > 300).mean() < 0.2  # still a night sky


def test_bad_camera_raises():
    rec = helix_recording()
    with pytest.raises(ValueError):
        render_frame(rec, 0.0, LIMITS, camera="drone-pov")


def test_hud_draws_and_tracks_events():
    rec = helix_recording()
    hud = render._HudData(rec)
    assert hud.scene(0.5) is None
    assert hud.scene(1.0) == ("Helix", "A rotating rainbow helix")
    assert hud.scene(2.0) == ("Helix", "A rotating rainbow helix")  # rejected event skipped
    assert hud.scene(2.6) == ("Spin", "")
    assert hud.is_thinking(0.3) and hud.is_thinking(1.1) and hud.is_thinking(2.0)
    assert not hud.is_thinking(0.7) and not hud.is_thinking(2.45)
    assert hud.prompt(1.0) is None
    assert hud.prompt(1.3)[1] == "make it spin faster"
    assert hud.prompt(7.3) is None
    on = np.asarray(render_frame(rec, 1.5, LIMITS, hud=True)).astype(int)
    off = np.asarray(render_frame(rec, 1.5, LIMITS, hud=False)).astype(int)
    assert np.abs(on - off).sum() > 0
    # top-left (scene name) and bottom-left (prompt) regions changed
    assert np.abs(on[10:60, 10:200] - off[10:60, 10:200]).max() > 80
    assert np.abs(on[660:715, 10:300] - off[660:715, 10:300]).max() > 80


def test_hud_robust_to_missing_fields():
    rec = helix_recording(with_events=False)
    for t in (-1.0, 0.0, 1.0, 10.0):
        render_frame(rec, t, LIMITS, width=320, height=180)
    rec.events = [
        {},
        {"name": None, "caption": None, "t_depart": None, "rejected": None},
        {"t_depart": 0.5},
        {"t_request": 0.2, "t_ready": None},
        {"t_request": None, "t_ready": 1.0, "t_depart": "bogus"},
        {"name": "x", "t_depart": 0.1, "t_request": 0.0, "t_ready": 0.05, "notes": None},
    ]
    rec.meta = {"prompt_log": [{"t": None, "text": "?"}, {"text": "no time"}, {"t": 0.5}, {"t": 0.7, "text": None}, "junk"]}
    for cam in ("audience", "orbit", "top"):
        for t in (0.0, 0.3, 0.6, 2.0):
            img = render_frame(rec, t, LIMITS, width=320, height=180, camera=cam)
            assert img.size == (320, 180)
    rec.meta = {"prompt_log": None}
    render_frame(rec, 1.0, LIMITS, width=320, height=180)


def test_all_dark_recording_renders_background():
    rec = helix_recording()
    rec.rgb[:] = 0
    a = np.asarray(render_frame(rec, 1.0, LIMITS, hud=False))
    assert a.shape == (720, 1280, 3)
    assert a.max() < 200  # only sky, a few stars, ground
    assert (a.sum(axis=2) > 150).sum() < 50


def test_save_frame_png():
    rec = helix_recording()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "render_test_frame.png"
    render_frame(rec, 1.5, LIMITS, hud=True).save(path)
    assert path.exists() and path.stat().st_size > 10_000


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg binary not installed")
def test_render_video_clip(tmp_path):
    rec = helix_recording()
    out = render_video(rec, tmp_path / "clip.mp4", LIMITS, fps=30, width=640, height=360, t0=0.5, t1=2.5)
    assert isinstance(out, Path)
    assert out.exists() and out.stat().st_size > 1000
    with open(out, "rb") as f:
        head = f.read(64)
    assert b"ftyp" in head
