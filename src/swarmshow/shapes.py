"""Module A: turn a Scene into a Formation of exactly limits.n_drones safe slots.

Method: every part is a candidate generator in local (u, v, w) coordinates
(u right, v up, w away from the audience), organised in shells. One global
greedy acceptor with a spatial hash (cell = spacing) takes a candidate only if
it is inside the geofence and at least `formation_spacing` from every slot
already accepted. Parts are served round-robin, first their "primary" shells
(the ideal geometry, spread evenly over the whole shape for the part's quota,
plus just enough extra lanes/layers when the quota exceeds what the ideal
geometry can hold), then "fallback" shells (dense candidates and further lanes,
up to SHELL_CAP). Whatever is left is parked dark on the back plane.

Under-filled parts are spread out, never truncated: curves are sampled at
exactly `quota` points evenly along their length, regions/surfaces/solids use
the largest lattice pitch that still holds the quota, and any batch that has
more usable candidates than the remaining quota is taken in an evenly strided
order (see _spread_order).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

import numpy as np
from scipy.spatial import cKDTree

from .geom import hex_to_rgb, local_to_world
from .types import Formation, Limits, Part, Scene, SceneError

SHELL_CAP = 40  # lanes / layers / shells per part
MAX_PARTS = 8
MAX_TEXT_CHARS = 64
GEN_PAD = 1.0005  # generators use spacing * GEN_PAD so float noise never trips the acceptor
ACC_EPS = 1e-9  # acceptor rejects d < spacing * (1 + ACC_EPS)
FONT_PX = 128
FONT_PATHS = ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc")

Thunk = Callable[[], np.ndarray]


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------


def _alt(k: int) -> int:
    """0, +1, -1, +2, -2, ..."""
    return 0 if k == 0 else ((k + 1) // 2) * (1 if k % 2 else -1)


def _spread_order(m: int, r: int) -> np.ndarray:
    """Order of m candidates so the first r are evenly strided over all m."""
    if r >= m:
        return np.arange(m)
    first = np.unique(np.round(np.linspace(0, m - 1, max(r, 1))).astype(np.int64))
    mask = np.ones(m, dtype=bool)
    mask[first] = False
    return np.concatenate([first, np.nonzero(mask)[0]])


def _finite(x, default: float) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _fmt(x: float) -> str:
    return f"{x:.4g}"


def _fit_pitch(count: Callable[[float], int], q: int, sp: float, hi: float) -> float:
    """Largest pitch >= sp whose candidate count still reaches q (sp if none does)."""
    if count(sp) <= q:
        return sp
    hi = max(hi, sp * 1.01)
    if count(hi) >= q:
        return hi
    lo = sp
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        if count(mid) >= q:
            lo = mid
        else:
            hi = mid
    return lo


def _alloc(q: int, caps: list[int]) -> list[int]:
    """Split q over entries proportional to caps, never above a cap (largest remainder)."""
    total = sum(caps)
    if total <= 0:
        return [0] * len(caps)
    if q >= total:
        return list(caps)
    raw = [q * c / total for c in caps]
    t = [int(math.floor(x)) for x in raw]
    rem = q - sum(t)
    order = sorted(range(len(caps)), key=lambda i: (-(raw[i] - t[i]), i))
    for i in order:
        if rem <= 0:
            break
        if t[i] < caps[i]:
            t[i] += 1
            rem -= 1
    return t


# --------------------------------------------------------------------------
# polylines
# --------------------------------------------------------------------------


@dataclass
class _Poly:
    pts: np.ndarray  # (K, 3), consecutive duplicates removed, closing point appended if closed
    cum: np.ndarray  # (K,) arc length
    closed: bool

    @property
    def length(self) -> float:
        return float(self.cum[-1])


def _poly(pts, closed: bool) -> _Poly:
    p = np.asarray(pts, dtype=np.float64)
    if p.shape[1] == 2:
        p = np.column_stack([p, np.zeros(len(p))])
    if len(p) > 1:
        keep = np.concatenate([[True], np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-12])
        p = p[keep]
    if closed and len(p) > 2:
        if np.linalg.norm(p[0] - p[-1]) > 1e-12:
            p = np.vstack([p, p[:1]])
    else:
        closed = False if len(p) <= 2 else closed
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1) if len(p) > 1 else np.zeros(0)
    return _Poly(p, np.concatenate([[0.0], np.cumsum(seg)]), closed)


def _at(poly: _Poly, s: np.ndarray) -> np.ndarray:
    if poly.length < 1e-12:
        return np.repeat(poly.pts[:1], len(s), axis=0)
    return np.column_stack([np.interp(s, poly.cum, poly.pts[:, d]) for d in range(3)])


def _dense(poly: _Poly, step: float) -> np.ndarray:
    L = poly.length
    if L < 1e-12:
        return poly.pts[:1].copy()
    n = max(2, int(math.ceil(L / step)) + 1)
    s = np.linspace(0.0, L, n)
    if poly.closed:
        s = s[:-1]
    return _at(poly, s)


def _even(poly: _Poly, n: int) -> np.ndarray:
    if n <= 0:
        return np.zeros((0, 3))
    L = poly.length
    if poly.closed:
        s = np.arange(n) * (L / n)
    elif n == 1:
        s = np.array([L / 2])
    else:
        s = np.linspace(0.0, L, n)
    return _at(poly, s)


def _cap(poly: _Poly, sp: float) -> int:
    c = int(math.floor(poly.length / (sp * 1.05)))
    return max(1, c) if poly.closed else c + 1


def _normals2d(p: np.ndarray, closed: bool) -> np.ndarray:
    if len(p) < 2:
        return np.zeros((len(p), 2))
    if closed:
        t = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    else:
        t = np.gradient(p, axis=0)
    n = np.column_stack([-t[:, 1], t[:, 0]])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(ln > 1e-12, n / np.maximum(ln, 1e-12), 0.0)


# --------------------------------------------------------------------------
# generators
# --------------------------------------------------------------------------


@dataclass
class _Gen:
    ideal: np.ndarray  # local (M, 3) dense ideal geometry, for ideal_error
    primary: list[tuple[int, Thunk]] = field(default_factory=list)  # (lane index, thunk -> local (K, 3))
    fallback: list[tuple[int, Thunk]] = field(default_factory=list)
    word: str = "lanes"


def _curve_gen(lane_fn: Callable[[int], list[_Poly] | None], q: int, sp: float) -> _Gen:
    lanes: list[list[_Poly]] = []
    k = 0
    while len(lanes) < SHELL_CAP and k < 6 * SHELL_CAP:
        polys = lane_fn(k)
        k += 1
        if polys:
            lanes.append(polys)
    dense_step = sp / 8.0
    ideal = np.vstack([_dense(p, dense_step) for p in lanes[0]])

    # primary: lanes until their capacity holds the quota, quota split evenly by capacity
    caps, owners = [], []
    total = 0
    for li, polys in enumerate(lanes):
        for pi, p in enumerate(polys):
            c = _cap(p, sp)
            caps.append(c)
            owners.append((li, pi))
            total += c
        if total >= q:
            break
    alloc = _alloc(q, caps)
    per_lane: dict[int, list[tuple[_Poly, int]]] = {}
    for (li, pi), t in zip(owners, alloc):
        per_lane.setdefault(li, []).append((lanes[li][pi], t))

    gen = _Gen(ideal=ideal, word="lanes")
    for li, items in per_lane.items():
        if sum(t for _, t in items) > 0:
            gen.primary.append((li, lambda items=items: np.vstack([_even(p, t) for p, t in items])))
    for li, polys in enumerate(lanes):
        gen.fallback.append((li, lambda polys=polys: np.vstack([_dense(p, dense_step) for p in polys])))
    return gen


def _planar_curve_gen(pts2: np.ndarray, closed: bool, q: int, sp: float) -> _Gen:
    base = _poly(pts2, closed)
    dense = _dense(base, sp / 8.0)[:, :2]
    nrm = _normals2d(dense, base.closed)
    K = 8
    offsets = [(i, j) for i in range(-K, K + 1) for j in range(-K, K + 1)]
    offsets.sort(key=lambda ij: (max(abs(ij[0]), abs(ij[1])), abs(ij[1]), abs(ij[0]), -ij[0], -ij[1]))

    def lane(k: int):
        if k >= len(offsets):
            return None
        if k == 0:
            return [base]
        i, j = offsets[k]
        uv = dense + i * sp * nrm
        w = np.full((len(uv), 1), j * sp)
        return [_poly(np.hstack([uv, w]), base.closed)]

    return _curve_gen(lane, q, sp)


def _hex(p: float, bbox) -> np.ndarray:
    u0, u1, v0, v1 = bbox
    dv = p * math.sqrt(3.0) / 2.0
    j = np.arange(math.floor(v0 / dv) - 1, math.ceil(v1 / dv) + 2)
    i = np.arange(math.floor(u0 / p) - 1, math.ceil(u1 / p) + 2)
    I, J = np.meshgrid(i, j)
    u = I * p + (J % 2) * (p / 2.0)
    v = J * dv
    pts = np.column_stack([u.ravel(), v.ravel()])
    ok = (pts[:, 0] >= u0) & (pts[:, 0] <= u1) & (pts[:, 1] >= v0) & (pts[:, 1] <= v1)
    return pts[ok]


def _region_gen(mask_fn: Callable[[np.ndarray], np.ndarray], bbox, q: int, sp: float) -> _Gen:
    u0, u1, v0, v1 = bbox
    cache: dict[float, np.ndarray] = {}

    def lat(p: float) -> np.ndarray:
        if p not in cache:
            pts = _hex(p, bbox)
            cache[p] = pts[mask_fn(pts)] if len(pts) else pts
        return cache[p]

    def at_w(pts2: np.ndarray, w: float) -> np.ndarray:
        return np.column_stack([pts2, np.full(len(pts2), w)])

    p = _fit_pitch(lambda x: len(lat(x)), q, sp, max(u1 - u0, v1 - v0) + sp)
    c0 = len(lat(sp))
    ws = [_alt(k) * sp for k in range(SHELL_CAP)]
    area = max((u1 - u0) * (v1 - v0), 1e-6)
    ideal2 = lat(max(sp / 4.0, math.sqrt(area / 20000.0)))
    if len(ideal2) == 0:
        ideal2 = np.zeros((1, 2))
    gen = _Gen(ideal=at_w(ideal2, 0.0), word="depth layers")
    gen.primary.append((0, lambda: at_w(lat(p), 0.0)))
    if 0 < c0 < q:
        m = min(SHELL_CAP, int(math.ceil(q / c0)))
        for k in range(1, m):
            gen.primary.append((k, lambda w=ws[k]: at_w(lat(sp), w)))
    for k in range(SHELL_CAP):
        gen.fallback.append((k, lambda w=ws[k]: at_w(lat(sp), w)))
        gen.fallback.append((k, lambda w=ws[k]: at_w(lat(sp / 3.0), w)))
    return gen


def _surface_gen(sampler: Callable[[float, int], np.ndarray | None], q: int, sp: float, size: float, area: float) -> _Gen:
    p = _fit_pitch(lambda x: len(sampler(x, 0)), q, sp, size + sp)
    gen = _Gen(ideal=sampler(max(sp / 4.0, math.sqrt(max(area, 1e-6) / 20000.0)), 0), word="shells")
    gen.primary.append((0, lambda: sampler(p, 0)))
    shells = []
    k = 0
    while len(shells) < SHELL_CAP and k < 4 * SHELL_CAP:
        if sampler(sp, k) is not None:
            shells.append(k)
        k += 1
    if len(sampler(sp, 0)) < q:
        total = 0
        for idx, k in enumerate(shells):
            total += len(sampler(sp, k))
            if idx > 0:
                gen.primary.append((idx, lambda k=k: sampler(sp, k)))
            if total >= q:
                break
    for idx, k in enumerate(shells):
        gen.fallback.append((idx, lambda k=k: sampler(sp, k)))
    return gen


def _solid_gen(inside: Callable[[np.ndarray, float], np.ndarray], half: float, q: int, sp: float, vol: float) -> _Gen:
    def lat(p: float, grow: float, inner: float | None = None) -> np.ndarray:
        H = half + grow
        n = int(math.floor(H / p))
        a = np.arange(-n, n + 1) * p
        X, Y, Z = np.meshgrid(a, a, a, indexing="ij")
        pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
        ok = inside(pts, grow)
        if inner is not None:
            ok &= ~inside(pts, inner)
        return pts[ok]

    cnt_cache: dict[float, int] = {}

    def cnt(p: float) -> int:
        if p not in cnt_cache:
            cnt_cache[p] = len(lat(p, 0.0))
        return cnt_cache[p]

    p = _fit_pitch(cnt, q, sp, 2 * half + sp)
    ideal = lat(max(sp / 4.0, (max(vol, 1e-6) / 20000.0) ** (1 / 3)), 0.0)
    if len(ideal) == 0:
        ideal = np.zeros((1, 3))
    gen = _Gen(ideal=ideal, word="shells")
    gen.primary.append((0, lambda: lat(p, 0.0)))
    if cnt(sp) < q:
        total = cnt(sp)
        for k in range(1, SHELL_CAP):
            gen.primary.append((k, lambda k=k: lat(sp, k * sp, (k - 1) * sp)))
            total += len(lat(sp, k * sp, (k - 1) * sp))
            if total >= q:
                break
    gen.fallback.append((0, lambda: lat(sp, 0.0)))
    for k in range(1, SHELL_CAP):
        gen.fallback.append((k, lambda k=k: lat(sp, k * sp, (k - 1) * sp)))
    return gen


# --------------------------------------------------------------------------
# primitive geometry
# --------------------------------------------------------------------------


def _circle(r: float, n: int = 720) -> np.ndarray:
    t = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def _normalise(pts: np.ndarray, size: float) -> np.ndarray:
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    ext = float((hi - lo).max())
    if ext < 1e-12:
        return pts - (lo + hi) / 2
    return (pts - (lo + hi) / 2) * (size / ext)


def _heart(size: float) -> np.ndarray:
    t = np.linspace(0.0, 2 * np.pi, 400, endpoint=False)
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    return _normalise(np.column_stack([x, y]), size)


def _star(size: float) -> np.ndarray:
    k = np.arange(10)
    ang = np.pi / 2 + k * np.pi / 5
    r = np.where(k % 2 == 0, 1.0, 0.381966)
    return _normalise(np.column_stack([r * np.cos(ang), r * np.sin(ang)]), size)


def _pip(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Even-odd point-in-polygon, vectorised over points."""
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), dtype=bool)
    xs, ys = poly[:, 0], poly[:, 1]
    xj, yj = np.roll(xs, 1), np.roll(ys, 1)
    for xi_, yi_, xj_, yj_ in zip(xs, ys, xj, yj):
        if yi_ == yj_:
            continue
        cond = ((yi_ > y) != (yj_ > y)) & (x < (xj_ - xi_) * (y - yi_) / (yj_ - yi_) + xi_)
        inside ^= cond
    return inside


def _bbox2(poly: np.ndarray):
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    return (float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]))


@lru_cache(maxsize=1)
def _font():
    from PIL import ImageFont

    for path in FONT_PATHS:
        try:
            return ImageFont.truetype(path, FONT_PX)
        except (OSError, ValueError):
            continue
    try:
        return ImageFont.load_default(size=FONT_PX)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


@lru_cache(maxsize=64)
def _text_bitmap(text: str) -> np.ndarray | None:
    from PIL import Image, ImageDraw

    font = _font()
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    l, t, r, b = probe.textbbox((0, 0), text, font=font)
    w, h = int(r - l) + 8, int(b - t) + 8
    if w <= 8 or h <= 8:
        return None
    img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(img).text((4 - l, 4 - t), text, fill=255, font=font)
    a = np.asarray(img) > 127
    rows, cols = np.nonzero(a.any(axis=1))[0], np.nonzero(a.any(axis=0))[0]
    if len(rows) == 0:
        return None
    a = a[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    a.setflags(write=False)
    return a


def _text_region(text: str, size: float):
    bm = _text_bitmap(text)
    if bm is None:
        return None
    hp, wp = bm.shape
    m = size / wp
    H = hp * m

    def mask(pts: np.ndarray) -> np.ndarray:
        col = np.floor((pts[:, 0] + size / 2) / m).astype(np.int64)
        row = np.floor((H / 2 - pts[:, 1]) / m).astype(np.int64)
        ok = (col >= 0) & (col < wp) & (row >= 0) & (row < hp)
        out = np.zeros(len(pts), dtype=bool)
        out[ok] = bm[row[ok], col[ok]]
        return out

    return mask, (-size / 2, size / 2, -H / 2, H / 2)


def _sphere_pts(R: float, p: float) -> np.ndarray:
    if R < p / 2:
        return np.zeros((1, 3))
    dphi = 2 * math.asin(min(1.0, p / (2 * R)))
    n_lat = max(1, int(math.floor(math.pi / dphi)))
    out = []
    for i in range(n_lat + 1):
        phi = i * math.pi / n_lat
        rho = R * math.sin(phi)
        y = R * math.cos(phi)
        if rho < 1e-9:
            out.append(np.array([[0.0, y, 0.0]]))
            continue
        n = 1 if rho < p / 2 else max(1, int(math.floor(math.pi / math.asin(min(1.0, p / (2 * rho))))))
        th = (np.arange(n) + 0.5 * (i % 2)) * (2 * math.pi / n)
        out.append(np.column_stack([rho * np.cos(th), np.full(n, y), rho * np.sin(th)]))
    return np.vstack(out)


def _torus_pts(Rm: float, r: float, p: float) -> np.ndarray:
    n_phi = 1 if r < p / 2 else max(1, int(math.floor(math.pi / math.asin(min(1.0, p / (2 * r))))))
    out = []
    for i in range(n_phi):
        phi = i * 2 * math.pi / n_phi
        rho = Rm + r * math.cos(phi)
        w = r * math.sin(phi)
        if abs(rho) < p / 2:
            out.append(np.array([[0.0, 0.0, w]]))
            continue
        n = max(1, int(math.floor(math.pi / math.asin(min(1.0, p / (2 * abs(rho)))))))
        th = (np.arange(n) + 0.5 * (i % 2)) * (2 * math.pi / n)
        out.append(np.column_stack([rho * np.cos(th), rho * np.sin(th), np.full(n, w)]))
    return np.vstack(out)


def _make_gen(kind: str, part: Part, size: float, pts: np.ndarray, sp: float, q: int, label: str, notes: list[str]) -> _Gen | None:
    h = size / 2.0
    filled = bool(part.filled)

    if kind == "polyline" and len(pts) < 2:
        notes.append(f"{label} had fewer than 2 points, drawn as a line")
        kind = "line"
    if kind == "polygon" and len(pts) < 3:
        notes.append(f"{label} had fewer than 3 points, drawn as a ring")
        kind = "ring"

    if kind == "disc" or (kind == "ring" and filled):
        return _region_gen(lambda x: (x * x).sum(axis=1) <= h * h, (-h, h, -h, h), q, sp)
    if kind == "ring":
        return _planar_curve_gen(_circle(h), True, q, sp)
    if kind == "line":
        return _planar_curve_gen(np.array([[-h, 0.0], [h, 0.0]]), False, q, sp)
    if kind == "polyline":
        return _planar_curve_gen(pts * h, False, q, sp)
    if kind in ("polygon", "heart", "star"):
        outline = pts * h if kind == "polygon" else (_heart(size) if kind == "heart" else _star(size))
        if filled:
            if np.ptp(outline[:, 0]) < 1e-9 or np.ptp(outline[:, 1]) < 1e-9:
                notes.append(f"{label} has no interior, drawn as an outline")
            else:
                return _region_gen(lambda x, o=outline: _pip(x, o), _bbox2(outline), q, sp)
        return _planar_curve_gen(outline, True, q, sp)
    if kind == "spiral":
        th = np.linspace(0.0, 6 * np.pi, 3000)
        r = h * th / (6 * np.pi)
        return _planar_curve_gen(np.column_stack([r * np.cos(th), r * np.sin(th)]), False, q, sp)
    if kind == "helix":
        R = size / 4.0
        th = np.linspace(0.0, 6 * np.pi, 3000)

        def helix_lane(k: int):
            Rk = R + _alt(k) * sp
            if Rk < 0:
                return None
            return [_poly(np.column_stack([Rk * np.cos(th), -h + size * th / (6 * np.pi), Rk * np.sin(th)]), False)]

        return _curve_gen(helix_lane, q, sp)
    if kind == "box":
        if filled:
            return _solid_gen(lambda x, g: np.abs(x).max(axis=1) <= h + g + 1e-9, h, q, sp, size**3)

        def box_lane(k: int):
            hk = h + _alt(k) * sp
            if hk < 0:
                return None
            c = np.array([[sx, sy, sz] for sx in (-hk, hk) for sy in (-hk, hk) for sz in (-hk, hk)])
            edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.count_nonzero(c[a] != c[b]) == 1]
            if hk < 1e-9:
                return [_poly(c[:1], False)]
            return [_poly(c[[a, b]], False) for a, b in edges]

        return _curve_gen(box_lane, q, sp)
    if kind == "sphere":
        if filled:
            return _solid_gen(lambda x, g: (x * x).sum(axis=1) <= (h + g) ** 2 + 1e-9, h, q, sp, 4 / 3 * np.pi * h**3)

        def sph(p: float, k: int):
            Rk = h + _alt(k) * sp
            return None if Rk < 0 else _sphere_pts(Rk, p)

        return _surface_gen(sph, q, sp, size, 4 * np.pi * h * h)
    if kind == "torus":
        Rm, rm = 0.35 * size, 0.15 * size

        def tor(p: float, k: int):
            rk = rm + _alt(k) * sp
            return None if rk < 0 else _torus_pts(Rm, rk, p)

        return _surface_gen(tor, q, sp, size, 4 * np.pi**2 * Rm * rm)
    if kind == "text":
        text = (part.text or "").strip()
        if len(text) > MAX_TEXT_CHARS:
            text = text[:MAX_TEXT_CHARS]
            notes.append(f"{label} shortened to {MAX_TEXT_CHARS} characters")
        reg = _text_region(text, size) if text else None
        if reg is None:
            notes.append(f"{label} has no visible characters")
            return None
        return _region_gen(reg[0], reg[1], q, sp)
    notes.append(f"{label} has unknown kind {kind!r}")
    return None


# --------------------------------------------------------------------------
# acceptor
# --------------------------------------------------------------------------


class _Acceptor:
    """Global greedy acceptor: fence check + min spacing, spatial hash with cell = spacing."""

    def __init__(self, spacing: float, limits: Limits):
        self.s = spacing
        self.s_acc = spacing * (1.0 + ACC_EPS)
        self.s2 = self.s_acc * self.s_acc
        self.inv = 1.0 / spacing
        self.lo = np.asarray(limits.fence_min, dtype=np.float64)
        self.hi = np.asarray(limits.fence_max, dtype=np.float64)
        self.grid: dict[tuple[int, int, int], list[tuple[float, float, float]]] = {}
        self.pts: list[tuple[float, float, float]] = []
        self.part: list[int] = []
        self.lane: list[int] = []
        self.n_outside = 0

    def add(self, cands: np.ndarray, limit: int, part: int, lane: int) -> int:
        if limit <= 0 or cands is None or len(cands) == 0:
            return 0
        c = np.asarray(cands, dtype=np.float64).reshape(-1, 3)
        fin = np.all(np.isfinite(c), axis=1)
        inside = fin & np.all((c >= self.lo) & (c <= self.hi), axis=1)
        self.n_outside = int((~inside).sum())
        c = c[inside]
        if len(c) and self.pts:
            d, _ = cKDTree(np.asarray(self.pts)).query(c, k=1, distance_upper_bound=self.s_acc)
            c = c[~(d < self.s_acc)]
        if len(c) == 0:
            return 0
        if len(c) > limit:
            c = c[_spread_order(len(c), limit)]
        keys = np.floor(c * self.inv).astype(np.int64).tolist()
        grid, s2, n = self.grid, self.s2, 0
        for (x, y, z), (i, j, k) in zip(c.tolist(), keys):
            ok = True
            for a in (i - 1, i, i + 1):
                for b in (j - 1, j, j + 1):
                    for e in (k - 1, k, k + 1):
                        cell = grid.get((a, b, e))
                        if cell:
                            for px, py, pz in cell:
                                dx, dy, dz = px - x, py - y, pz - z
                                if dx * dx + dy * dy + dz * dz < s2:
                                    ok = False
                                    break
                        if not ok:
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if ok:
                grid.setdefault((i, j, k), []).append((x, y, z))
                self.pts.append((x, y, z))
                self.part.append(part)
                self.lane.append(lane)
                n += 1
                if n >= limit:
                    break
        return n


def _park(acc: _Acceptor, n: int, limits: Limits, sp: float) -> int:
    """Place n dark drones on grids in the back plane(s), filling from low altitude upward."""
    placed = 0
    lo, hi = acc.lo, acc.hi
    cx = float(np.clip(limits.show_center[0], lo[0], hi[0]))
    for margin in (1.0, 0.0):
        m = min(margin, 0.25 * float((hi - lo).min()))
        x0, x1, z0, z1 = lo[0] + m, hi[0] - m, lo[2] + m, hi[2] - m
        if x1 < x0 or z1 < z0:
            continue
        xs = cx + np.arange(math.floor((x0 - cx) / sp), math.floor((x1 - cx) / sp) + 1) * sp
        xs = xs[(xs >= x0) & (xs <= x1)]
        zs = z0 + np.arange(int(math.floor((z1 - z0) / sp)) + 1) * sp
        if len(xs) == 0 or len(zs) == 0:
            continue
        Z, X = np.meshgrid(zs, xs, indexing="ij")
        order = np.lexsort((np.abs(X.ravel() - cx), Z.ravel()))
        xz = np.column_stack([X.ravel()[order], Z.ravel()[order]])
        y = hi[1] - m
        while y >= lo[1] + m - 1e-9 and placed < n:
            cand = np.column_stack([xz[:, 0], np.full(len(xz), y), xz[:, 1]])
            placed += acc.add(cand, n - placed, -1, 0)
            y -= sp
        if placed >= n:
            break
    return placed


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------


@dataclass
class _PartSpec:
    idx: int
    kind: str
    label: str
    quota: int
    origin: np.ndarray  # world position of the part centre (clamped)
    angles: tuple[float, float, float]
    color: np.ndarray
    color2: np.ndarray | None
    gradient: str
    gen: _Gen | None = None


def _quotas(weights: list[float], n: int) -> list[int]:
    w = np.asarray(weights, dtype=np.float64)
    pos = [i for i in range(len(w)) if w[i] > 0]
    total = float(w[pos].sum())
    raw = np.zeros(len(w))
    raw[pos] = w[pos] / total * n
    base = np.floor(raw).astype(np.int64)
    rem = int(n - base.sum())
    order = sorted(pos, key=lambda i: (-(raw[i] - base[i]), i))
    for i in order[: max(rem, 0)]:
        base[i] += 1
    return [int(x) for x in base]


def build_formation(scene: Scene, limits: Limits, seed: int = 0) -> Formation:
    """Turn a Scene into exactly limits.n_drones slots, spaced and inside the fence.

    Deterministic; `seed` is accepted for API symmetry but the builder uses no randomness.
    """
    del seed
    parts = list(scene.parts or [])
    if not parts:
        raise SceneError("scene has no parts")
    if len(parts) > MAX_PARTS:
        raise SceneError(f"scene has {len(parts)} parts; at most {MAX_PARTS} are allowed")
    weights = []
    for p in parts:
        w = _finite(p.weight, 0.0) if p.weight != float("inf") else 1e9
        weights.append(max(w, 0.0))
    if not any(w > 0 for w in weights):
        raise SceneError("no part has a positive weight")

    n = max(int(limits.n_drones), 0)
    s = float(limits.formation_spacing)
    sp = s * GEN_PAD
    lo = np.asarray(limits.fence_min, dtype=np.float64)
    hi = np.asarray(limits.fence_max, dtype=np.float64)
    show_c = np.asarray(limits.show_center, dtype=np.float64)
    max_size = float((hi - lo).max())
    notes: list[str] = []

    quotas = _quotas(weights, n)
    kinds = [p.kind for p in parts]
    specs: list[_PartSpec] = []
    for i, p in enumerate(parts):
        label = p.kind if kinds.count(p.kind) == 1 else f"{p.kind} {i + 1}"
        if weights[i] <= 0:
            notes.append(f"{label} has no positive weight and was skipped")
        size = _finite(p.size, max_size / 4)
        if size != p.size:
            notes.append(f"{label} size was not a number, set to {_fmt(size)} m")
        cl = float(np.clip(size, s, max_size))
        if cl != size:
            notes.append(f"{label} size clamped to {_fmt(cl)} m")
        size = cl
        c = [_finite(x, 0.0) for x in list(p.center or [])[:3]]
        c += [0.0] * (3 - len(c))
        origin = show_c + np.asarray(c)
        oc = np.clip(origin, lo, hi)
        if not np.allclose(oc, origin):
            notes.append(f"{label} centre moved inside the fence")
        angles = tuple(_finite(a, 0.0) % 360.0 for a in (p.yaw_deg, p.tilt_deg, p.roll_deg))
        pts = np.zeros((0, 2))
        if p.kind in ("polyline", "polygon"):
            rows = []
            for pt in p.points or []:
                v = [_finite(x, 0.0) for x in list(pt)[:2]]
                if v:
                    rows.append(v + [0.0] * (2 - len(v)))
            pts = np.asarray(rows, dtype=np.float64).reshape(-1, 2)
            cp = np.clip(pts, -1.0, 1.0)
            if not np.array_equal(cp, pts):
                notes.append(f"{label} points clamped to -1..1")
            pts = cp
        col2 = hex_to_rgb(p.color2) if (p.color2 or "").strip() and p.gradient != "none" else None
        spec = _PartSpec(i, p.kind, label, quotas[i], oc, angles, hex_to_rgb(p.color), col2, p.gradient)
        if spec.quota > 0:
            spec.gen = _make_gen(p.kind, p, size, pts, sp, spec.quota, label, notes)
        specs.append(spec)

    acc = _Acceptor(s, limits)
    got = [0] * len(specs)
    outside = [False] * len(specs)

    def to_world(sp_: _PartSpec, local: np.ndarray) -> np.ndarray:
        yaw, tilt, roll = sp_.angles
        return local_to_world(np.asarray(local, dtype=np.float64).reshape(-1, 3), yaw, tilt, roll) + sp_.origin

    for phase in ("primary", "fallback"):
        r = 0
        while True:
            active = False
            for i, spec in enumerate(specs):
                if spec.gen is None or got[i] >= spec.quota:
                    continue
                batches = getattr(spec.gen, phase)
                if r >= len(batches):
                    continue
                active = True
                lane, thunk = batches[r]
                got[i] += acc.add(to_world(spec, thunk()), spec.quota - got[i], i, lane)
                if phase == "primary" and r == 0 and acc.n_outside:
                    outside[i] = True
            if not active:
                break
            r += 1

    for i, spec in enumerate(specs):
        if spec.quota <= 0:
            continue
        if outside[i]:
            notes.append(f"{spec.label} is partly outside the fence")
        lanes = {acc.lane[j] for j in range(len(acc.pts)) if acc.part[j] == i}
        if spec.gen is not None and len(lanes) > 1:
            notes.append(f"{spec.label} drawn as {len(lanes)} {spec.gen.word}")
        if got[i] < spec.quota:
            notes.append(f"{spec.label} got {got[i]} of {spec.quota} drones")

    n_lit = len(acc.pts)
    n_park = n - n_lit
    if n_park > 0:
        placed = _park(acc, n_park, limits, s * GEN_PAD)
        if placed < n_park:
            raise SceneError(f"the fence cannot hold {n} drones at {s} m spacing")
        notes.append(f"{n_park} drones parked")

    pos = np.asarray(acc.pts, dtype=np.float64).reshape(-1, 3)
    part_ids = np.asarray(acc.part, dtype=np.int16).reshape(-1)
    colors = np.zeros((len(pos), 3), dtype=np.float32)
    lit_err = []
    for i, spec in enumerate(specs):
        m = part_ids == i
        if not m.any():
            continue
        P = pos[m]
        if spec.color2 is None:
            colors[m] = spec.color
        else:
            if spec.gradient == "vertical":
                val = P[:, 2]
            elif spec.gradient == "horizontal":
                val = P[:, 0]
            else:
                val = np.linalg.norm(P - spec.origin, axis=1)
            lo_v, hi_v = float(val.min()), float(val.max())
            t = (val - lo_v) / (hi_v - lo_v) if hi_v - lo_v > 1e-9 else np.zeros(len(val))
            colors[m] = ((1 - t)[:, None] * spec.color + t[:, None] * spec.color2).astype(np.float32)
        ideal_w = to_world(spec, spec.gen.ideal)
        d, _ = cKDTree(ideal_w).query(P, k=1)
        lit_err.append(d)

    lit = part_ids >= 0
    center = pos[lit].mean(axis=0) if lit.any() else show_c.copy()
    ideal_error = float(np.concatenate(lit_err).mean()) if lit_err else 0.0
    seen: set[str] = set()
    notes = [x for x in notes if not (x in seen or seen.add(x))]
    return Formation(positions=pos, colors=colors, part=part_ids, center=center, notes=notes, ideal_error=ideal_error)
