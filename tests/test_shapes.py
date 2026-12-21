import time

import numpy as np
import pytest

from swarmdesk.geom import in_fence, min_pairwise_distance
from swarmdesk.shapes import build_formation
from swarmdesk.types import Formation, Limits, LightFx, Motion, Part, Scene, SceneError

LIM = Limits()
KINDS = ["ring", "disc", "sphere", "line", "polyline", "polygon", "helix", "box", "torus", "text", "heart", "star", "spiral"]
TRI = [[-1.0, -1.0], [1.0, -1.0], [0.0, 1.0]]


def part(kind, **kw):
    d = dict(kind=kind, weight=1.0, center=[0.0, 0.0, 0.0], size=40.0, yaw_deg=0.0, tilt_deg=0.0, roll_deg=0.0,
             filled=False, points=[], text="", color="#ff0000", color2="", gradient="none")
    if kind in ("polyline", "polygon"):
        d["points"] = TRI
    if kind == "text":
        d["text"] = "HI"
    d.update(kw)
    return Part(**d)


def scene(*parts):
    return Scene(name="t", caption="", responds_to="", parts=list(parts),
                 motion=Motion(kind="none", period_s=10.0, amplitude=0.0),
                 light_fx=LightFx(kind="none", period_s=1.0), transition_s=5.0, hold_s=5.0)


def check(f: Formation, lim: Limits = LIM, n_parts: int | None = None):
    n = lim.n_drones
    assert isinstance(f, Formation)
    assert f.positions.shape == (n, 3) and f.colors.shape == (n, 3) and f.part.shape == (n,)
    assert f.part.dtype == np.int16 and f.colors.dtype == np.float32
    assert np.all(np.isfinite(f.positions))
    assert min_pairwise_distance(f.positions) >= lim.formation_spacing
    assert in_fence(f.positions, lim).all()
    parked = f.part == -1
    assert np.all(f.colors[parked] == 0)
    if n_parts is not None and n > 0:
        assert f.part.min() >= -1 and f.part.max() < n_parts
    assert f.center.shape == (3,) and np.all(np.isfinite(f.center))
    assert np.isfinite(f.ideal_error) and f.ideal_error >= 0
    assert all(isinstance(s, str) for s in f.notes)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("filled", [False, True])
def test_each_primitive(kind, filled):
    f = build_formation(scene(part(kind, filled=filled)), LIM)
    check(f, n_parts=1)
    assert (f.part == 0).sum() > 0


@pytest.mark.parametrize("kind", ["ring", "sphere", "torus", "text", "heart", "box"])
def test_primitive_rotated_large(kind):
    f = build_formation(scene(part(kind, size=120, yaw_deg=30, tilt_deg=60, roll_deg=15, text="OK")), LIM)
    check(f, n_parts=1)


def mixed():
    return scene(
        part("ring", size=100, center=[0, 0, 10], color="#00ffff"),
        part("text", text="HI", size=40, color="#ffffff"),
        part("star", size=30, center=[-50, 0, 30], filled=True, color="#ffff00", color2="#ff0000", gradient="vertical"),
        part("sphere", size=20, center=[50, 0, 30], color="#0000ff", color2="#00ff00", gradient="radial"),
        part("line", size=120, center=[0, 0, -40], color="#ff00ff", color2="#00ff00", gradient="horizontal"),
    )


def test_mixed_scene_and_timing():
    t0 = time.perf_counter()
    f = build_formation(mixed(), LIM)
    dt = time.perf_counter() - t0
    check(f, n_parts=5)
    assert dt < 1.5, dt
    for i in range(5):
        assert (f.part == i).sum() >= 90  # quota is 100 each; overlaps may cost a few
    # vertical gradient: star colour changes with height
    star = f.part == 2
    z = f.positions[star, 2]
    g = f.colors[star, 1]
    assert np.corrcoef(z, g)[0, 1] < -0.9  # yellow (g=1) at the bottom, red (g=0) at the top


def test_quotas_follow_weights():
    f = build_formation(scene(part("ring", size=120, weight=3), part("disc", size=40, weight=1, center=[0, 30, 0])), LIM)
    check(f, n_parts=2)
    assert (f.part == 0).sum() == 375 and (f.part == 1).sum() == 125


def test_overlapping_parts():
    parts = [part(k, size=40) for k in ["ring", "disc", "sphere", "star", "text", "heart", "box", "torus"]]
    f = build_formation(scene(*parts), LIM)
    check(f, n_parts=8)


def test_500_on_10m_ring():
    f = build_formation(scene(part("ring", size=10)), LIM)
    check(f, n_parts=1)
    assert any("lanes" in s or "parked" in s for s in f.notes)


def test_text_hello():
    f = build_formation(scene(part("text", text="HELLO", size=120)), LIM)
    check(f, n_parts=1)
    lit = f.positions[f.part == 0]
    assert len(lit) >= 450
    width = np.ptp(lit[:, 0])
    assert 110 <= width <= 121
    assert np.ptp(lit[:, 2]) < width / 2  # wide, not tall


def _quadrant_counts(xy):
    ang = np.arctan2(xy[:, 1], xy[:, 0])
    return np.histogram(ang, bins=4, range=(-np.pi, np.pi))[0]


def test_underfilled_ring_spreads_evenly():
    # ring 70 m across holds ~100 drones; it gets 40 and must cover the whole circle
    sc = scene(part("ring", size=70, weight=40), part("disc", size=40, weight=460, center=[0, 30, 0], tilt_deg=90))
    f = build_formation(sc, LIM)
    check(f, n_parts=2)
    ring = f.positions[f.part == 0] - (np.array(LIM.show_center))
    assert len(ring) == 40
    counts = _quadrant_counts(ring[:, [0, 2]])
    assert counts.min() >= 8 and counts.max() <= 12, counts
    ang = np.sort(np.arctan2(ring[:, 2], ring[:, 0]))
    gaps = np.diff(np.concatenate([ang, ang[:1] + 2 * np.pi]))
    assert gaps.max() < 1.5 * (2 * np.pi / 40)


def test_underfilled_sphere_spreads_evenly():
    sc = scene(part("sphere", size=40, weight=60), part("disc", size=60, weight=440, center=[0, 30, 0], tilt_deg=90))
    f = build_formation(sc, LIM)
    check(f, n_parts=2)
    s = f.positions[f.part == 0] - np.array(LIM.show_center)
    assert len(s) == 60
    r = np.linalg.norm(s, axis=1)
    assert np.allclose(r, 20, atol=0.1)  # all on the shell, no extra lanes
    for axis in range(3):  # both halves along each axis roughly equal
        pos = (s[:, axis] > 1e-6).sum()
        neg = (s[:, axis] < -1e-6).sum()
        assert abs(pos - neg) <= 12, (axis, pos, neg)
    counts = _quadrant_counts(s[:, [0, 2]])
    assert counts.min() >= 10, counts


def test_underfilled_disc_spreads_evenly():
    sc = scene(part("disc", size=60, weight=50), part("disc", size=60, weight=450, center=[0, 30, 0], tilt_deg=90))
    f = build_formation(sc, LIM)
    check(f, n_parts=2)
    d = f.positions[f.part == 0] - np.array(LIM.show_center)
    counts = _quadrant_counts(d[:, [0, 2]])
    assert counts.min() >= 9, counts
    assert np.abs(d[:, 1]).max() < 1e-6  # single layer


@pytest.mark.parametrize("kw", [
    dict(size=0.0), dict(size=10000.0), dict(size=-5.0), dict(size=float("nan")), dict(size=float("inf")),
    dict(center=[1e6, -1e6, 1e6]), dict(center=[]), dict(center=[float("nan"), 0, 0]),
    dict(yaw_deg=float("nan"), tilt_deg=1e9, roll_deg=-720),
    dict(color="not a colour", color2="#zzz", gradient="radial"),
])
@pytest.mark.parametrize("kind", ["ring", "text", "polygon", "sphere", "box"])
def test_degenerate_numbers(kind, kw):
    f = build_formation(scene(part(kind, **kw)), LIM)
    check(f, n_parts=1)


def test_size_clamp_note():
    f = build_formation(scene(part("ring", size=10000)), LIM)
    check(f)
    assert any("size clamped" in s for s in f.notes)


@pytest.mark.parametrize("kind,points", [
    ("polygon", []), ("polyline", []), ("polygon", [[0.5, 0.5]]), ("polyline", [[0.2, 0.2]]),
    ("polygon", [[0, 0], [0, 0], [0, 0]]), ("polyline", [[1, 1], [1, 1]]), ("polygon", [[5, 5], [-7, 3], [], [1]]),
    ("polygon", [[-1, 0], [1, 0], [0, 0]]),
])
@pytest.mark.parametrize("filled", [False, True])
def test_degenerate_points(kind, points, filled):
    f = build_formation(scene(part(kind, points=points, filled=filled)), LIM)
    check(f, n_parts=1)


@pytest.mark.parametrize("text", ["", "   ", "\n", "A" * 300, "Hello, world! 123", "ÆØÅ ☃"])
def test_degenerate_text(text):
    f = build_formation(scene(part("text", text=text), part("ring", size=60, center=[0, 20, 0])), LIM)
    check(f, n_parts=2)
    if not text.strip():
        assert (f.part == 0).sum() == 0
        assert any("parked" in s for s in f.notes)


def test_stacked_identical_parts():
    f = build_formation(scene(*[part("ring", size=20) for _ in range(8)]), LIM)
    check(f, n_parts=8)


def test_zero_weight_part_skipped():
    f = build_formation(scene(part("ring", weight=0), part("disc", weight=float("nan")), part("star", weight=2)), LIM)
    check(f, n_parts=3)
    assert (f.part == 0).sum() == 0 and (f.part == 1).sum() == 0


def test_whole_part_outside_fence_parks():
    lim = Limits(n_drones=100)
    f = build_formation(scene(part("ring", size=20, center=[0, 0, -1000])), lim)
    check(f, lim)


@pytest.mark.parametrize("parts", [[], [part("ring")] * 9, [part("ring", weight=0), part("disc", weight=-1)]])
def test_unusable_scene_raises(parts):
    sc = scene(part("ring"))
    sc.parts = parts
    with pytest.raises(SceneError):
        build_formation(sc, LIM)


@pytest.mark.parametrize("n", [0, 1, 2, 37, 1000])
def test_other_drone_counts(n):
    lim = Limits(n_drones=n)
    f = build_formation(mixed(), lim)
    check(f, lim, n_parts=5)


def test_small_fence_and_wide_spacing():
    lim = Limits(n_drones=200, formation_spacing=3.0, fence_min=(-30, -20, 5), fence_max=(30, 20, 50),
                 show_center=(0, 0, 25))
    f = build_formation(mixed(), lim)
    check(f, lim, n_parts=5)


def test_determinism():
    a = build_formation(mixed(), LIM, seed=0)
    b = build_formation(mixed(), LIM, seed=0)
    assert np.array_equal(a.positions, b.positions)
    assert np.array_equal(a.colors, b.colors)
    assert np.array_equal(a.part, b.part)
    assert a.notes == b.notes and a.ideal_error == b.ideal_error


def test_center_and_ideal_error():
    f = build_formation(scene(part("ring", size=100, weight=1)), Limits(n_drones=100))
    assert np.allclose(f.center, LIM.show_center, atol=0.5)
    assert f.ideal_error < 0.2  # bounded by the shell-0 sample step (spacing / 8)
    thick = build_formation(scene(part("ring", size=20)), LIM)
    assert thick.ideal_error > 1.0  # extra lanes show up as error


def test_worst_case_timing():
    parts = [part(k, size=10000, filled=True, text="WWWWWWWW") for k in ["text", "sphere", "box", "disc", "torus", "heart", "star", "polygon"]]
    t0 = time.perf_counter()
    f = build_formation(scene(*parts), LIM)
    check(f, n_parts=8)
    assert time.perf_counter() - t0 < 5.0
