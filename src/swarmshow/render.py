"""Module D: software renderer that turns a Recording into a night-sky video.

numpy + PIL only. Each lit drone is an additive Gaussian glow (plus a faint
halo and a small white core) splatted into a float buffer, tone-mapped over a
cached night-sky background. Frames are piped to the `ffmpeg` binary as
rawvideo rgb24 and encoded with libx264 / yuv420p.

Cameras:
  audience  pinhole at limits.audience looking at limits.show_center, fov fits the geofence
  orbit     circles the show centre at 200 m, one turn per 60 s, starting on the audience side
  top       looking straight down, audience at the bottom of the image
"""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .geom import min_pairwise_distance
from .types import Limits, Recording

ORBIT_RADIUS = 200.0  # m, horizontal distance from the show centre
ORBIT_PERIOD = 60.0  # s per turn
ORBIT_HEIGHT = 25.0  # m above ground
TOP_HEIGHT_ABOVE_FENCE = 180.0  # m
PROMPT_SHOW_S = 6.0  # an audience prompt stays on screen this long

LED_SIGMA_M = 0.35  # world-space size of the glow core
SIGMA_MIN_PX, SIGMA_MAX_PX = 0.6, 4.5
N_SIGMA_LEVELS = 20
SUBPIX = 4  # sub-pixel kernel offsets per axis (reduces shimmer)
HALO_SCALE, HALO_WEIGHT = 3.0, 0.10
CORE_SCALE, CORE_WEIGHT = 0.6, 0.35
GLOW_GAIN = 1.7  # peak HDR intensity of a full-brightness LED at the reference distance
WHITEN = 0.9  # how fast overexposed overlaps bloom to white

_rng_stars = np.random.default_rng(7)
_STAR_AZ = _rng_stars.uniform(0.0, 2.0 * np.pi, 170)
_STAR_EL = np.arcsin(_rng_stars.uniform(np.sin(np.radians(3.0)), 1.0, 170))
_STAR_B = (0.10 + 0.55 * _rng_stars.random(170) ** 5).astype(np.float32)
_STAR_DIRS = np.stack(
    [np.cos(_STAR_EL) * np.sin(_STAR_AZ), np.cos(_STAR_EL) * np.cos(_STAR_AZ), np.sin(_STAR_EL)], axis=1
)


# --------------------------------------------------------------------------
# Camera
# --------------------------------------------------------------------------


@dataclass
class Camera:
    kind: str
    pos: np.ndarray  # (3,)
    right: np.ndarray  # (3,) unit
    up: np.ndarray  # (3,) unit
    fwd: np.ndarray  # (3,) unit
    focal: float  # pixels
    width: int
    height: int
    ref_dist: float  # distance at which a drone gets the nominal glow

    @property
    def yaw(self) -> float:
        """Azimuth of the forward vector, radians, 0 = +y, clockwise toward +x."""
        return math.atan2(float(self.fwd[0]), float(self.fwd[1]))

    def bg_key(self) -> tuple:
        if self.kind == "top":
            return ("top", self.width, self.height, round(self.focal, 4), tuple(np.round(self.pos, 4)))
        return (
            "sky", self.width, self.height, round(self.focal, 4),
            round(float(self.fwd[2]), 6), round(self.yaw, 6),
        )


def _look_at(pos, target, up_hint=(0.0, 0.0, 1.0)):
    pos = np.asarray(pos, dtype=np.float64)
    f = np.asarray(target, dtype=np.float64) - pos
    f /= np.linalg.norm(f)
    r = np.cross(f, np.asarray(up_hint, dtype=np.float64))
    if np.linalg.norm(r) < 1e-9:
        r = np.cross(f, np.array([0.0, 1.0, 0.0]))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return f, r, u


def _fence_corners(limits: Limits) -> np.ndarray:
    lo, hi = np.asarray(limits.fence_min, float), np.asarray(limits.fence_max, float)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def _fit_focal(points, pos, f, r, u, width, height, margin=1.1) -> float:
    rel = np.asarray(points, float) - pos
    d = np.maximum(rel @ f, 1e-3)
    mx = np.max(np.abs(rel @ r) / d) * margin
    my = np.max(np.abs(rel @ u) / d) * margin
    return float(min(width / 2.0 / max(mx, 1e-6), height / 2.0 / max(my, 1e-6)))


@lru_cache(maxsize=32)
def _orbit_focal(limits: Limits, width: int, height: int) -> float:
    corners = _fence_corners(limits)
    c = np.asarray(limits.show_center, float)
    best = np.inf
    for th in np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False):
        pos = np.array([c[0] + ORBIT_RADIUS * np.cos(th), c[1] + ORBIT_RADIUS * np.sin(th), ORBIT_HEIGHT])
        f, r, u = _look_at(pos, c)
        best = min(best, _fit_focal(corners, pos, f, r, u, width, height, margin=1.05))
    return best


def make_camera(limits: Limits, camera: str, t: float, width: int, height: int) -> Camera:
    """Build the camera for show time t. camera in {"audience", "orbit", "top"}."""
    c = np.asarray(limits.show_center, float)
    corners = _fence_corners(limits)
    if camera == "audience":
        pos = np.asarray(limits.audience, float)
        f, r, u = _look_at(pos, c)
        focal = _fit_focal(corners, pos, f, r, u, width, height)
    elif camera == "orbit":
        th = -np.pi / 2.0 + 2.0 * np.pi * float(t) / ORBIT_PERIOD
        pos = np.array([c[0] + ORBIT_RADIUS * np.cos(th), c[1] + ORBIT_RADIUS * np.sin(th), ORBIT_HEIGHT])
        f, r, u = _look_at(pos, c)
        focal = _orbit_focal(limits, width, height)
    elif camera == "top":
        pos = np.array([c[0], c[1], float(limits.fence_max[2]) + TOP_HEIGHT_ABOVE_FENCE])
        f, r, u = _look_at(pos, (c[0], c[1], 0.0), up_hint=(0.0, 1.0, 0.0))
        focal = _fit_focal(corners, pos, f, r, u, width, height, margin=1.08)
    else:
        raise ValueError(f"unknown camera {camera!r}; use 'audience', 'orbit' or 'top'")
    return Camera(camera, pos, r, u, f, focal, int(width), int(height), float(np.linalg.norm(c - pos)))


def project(points: np.ndarray, cam: Camera) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World (N, 3) -> pixel x (N,), pixel y (N,), depth (N,). Pixel (i, j) has its centre at (i, j)."""
    rel = np.asarray(points, dtype=np.float64) - cam.pos
    d = rel @ cam.fwd
    safe = np.where(d > 1e-6, d, 1e-6)
    xs = (cam.width - 1) / 2.0 + cam.focal * (rel @ cam.right) / safe
    ys = (cam.height - 1) / 2.0 - cam.focal * (rel @ cam.up) / safe
    return xs, ys, d


# --------------------------------------------------------------------------
# Background
# --------------------------------------------------------------------------


def _ridge_elev(az: np.ndarray) -> np.ndarray:
    """Elevation (rad) of a distant tree / hill line as a function of azimuth."""
    deg = 0.55 + 0.35 * np.sin(3 * az + 1.0) + 0.22 * np.sin(7 * az + 2.0) + 0.12 * np.sin(19 * az + 0.4)
    deg += 0.05 * np.sin(53 * az + 1.3)
    return np.radians(np.maximum(deg, 0.12))


@lru_cache(maxsize=8)
def _sky_fields(width: int, height: int, focal: float, fz: float):
    """Elevation field and dithered sky/ground colours for a zero-roll camera with forward z = fz.

    Elevation of every pixel ray depends only on the camera pitch (not on its yaw),
    so the orbit camera reuses this for every frame.
    """
    pitch = math.asin(max(-1.0, min(1.0, fz)))
    # camera basis in a yaw-free frame: fwd = (0, cos p, sin p), up = (0, -sin p, cos p)
    px = (np.arange(width, dtype=np.float32) - (width - 1) / 2.0) / focal
    py = ((height - 1) / 2.0 - np.arange(height, dtype=np.float32)) / focal
    dz = math.sin(pitch) + py[:, None] * math.cos(pitch)  # (H, 1)
    dy = math.cos(pitch) - py[:, None] * math.sin(pitch)
    norm = np.sqrt(px[None, :] ** 2 + dy**2 + dz**2)
    elev = np.arcsin(np.clip(dz / norm, -1.0, 1.0)).astype(np.float32)  # (H, W)
    az_rel = np.arctan2(px, math.cos(pitch)).astype(np.float32)  # (W,) approximate, exact on the horizon

    e = np.maximum(elev, 0.0)[..., None]
    zenith = np.array([0.006, 0.009, 0.026], np.float32)
    horizon = np.array([0.040, 0.052, 0.105], np.float32)
    glow = np.array([0.075, 0.055, 0.060], np.float32)  # faint light pollution near the horizon
    mix = np.exp(-e / 0.38)
    sky = zenith + (horizon - zenith) * mix + glow * np.exp(-e / 0.045)

    below = np.maximum(-elev, 0.0)[..., None]  # angle below the horizon
    ground = np.array([0.010, 0.012, 0.014], np.float32) + np.array([0.020, 0.020, 0.024], np.float32) * np.exp(
        -below / 0.05
    )
    rng = np.random.default_rng(3)
    dither = rng.uniform(-0.5, 0.5, size=(height, width, 1)).astype(np.float32)
    sky_u8 = np.clip(sky * 255.0 + dither, 0, 255).astype(np.uint8)
    ground_u8 = np.clip(ground * 255.0 + dither, 0, 255).astype(np.uint8)
    return elev, az_rel, sky_u8, ground_u8


def _sky_background(cam: Camera) -> np.ndarray:
    elev, az_rel, sky_u8, ground_u8 = _sky_fields(cam.width, cam.height, round(cam.focal, 4), round(float(cam.fwd[2]), 6))
    out = sky_u8.copy()
    # stars (fixed on the sky sphere)
    sx, sy, sd = project(cam.pos + _STAR_DIRS * 1e6, cam)
    ok = (sd > 0) & (sx >= 0) & (sx < cam.width - 1) & (sy >= 0) & (sy < cam.height - 1)
    if ok.any():
        xi, yi, b = sx[ok].astype(int), sy[ok].astype(int), _STAR_B[ok]
        val = (b * 255.0).astype(np.int32)
        for dx, dy, w in ((0, 0, 1.0), (1, 0, 0.3), (0, 1, 0.3)):
            add = (val * w).astype(np.int32)[:, None] * np.array([[0.92, 0.95, 1.0]])
            cur = out[yi + dy, xi + dx].astype(np.int32)
            out[yi + dy, xi + dx] = np.clip(cur + add.astype(np.int32), 0, 255).astype(np.uint8)
    # horizon line: dark hills against the glowing sky, faint warm lights along the ridge
    ridge = _ridge_elev(cam.yaw + az_rel)  # (W,)
    mask = elev < ridge[None, :]
    out = np.where(mask[..., None], ground_u8, out)
    return out


def _top_background(cam: Camera, limits: Limits) -> np.ndarray:
    w, h = cam.width, cam.height
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    vign = 1.0 - 0.35 * (xx**2 + (2 * yy - 1) ** 2) / 2.0
    base = np.array([0.020, 0.026, 0.030], np.float32)
    img = (base[None, None, :] * vign[..., None]) * 255.0
    rng = np.random.default_rng(3)
    img += rng.uniform(-0.5, 0.5, size=(h, w, 1)).astype(np.float32)
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(pil)
    c = np.asarray(limits.show_center, float)
    lo, hi = np.asarray(limits.fence_min, float), np.asarray(limits.fence_max, float)
    # 20 m ground grid
    span = max(hi[0] - lo[0], hi[1] - lo[1]) * 0.8
    for k in np.arange(-span, span + 1e-6, 20.0):
        for a, b in (((c[0] + k, c[1] - span, 0), (c[0] + k, c[1] + span, 0)), ((c[0] - span, c[1] + k, 0), (c[0] + span, c[1] + k, 0))):
            x, y, _ = project(np.array([a, b]), cam)
            dr.line([(x[0], y[0]), (x[1], y[1])], fill=(14, 19, 24), width=1)
    # geofence footprint
    rect = np.array([[lo[0], lo[1], 0], [hi[0], lo[1], 0], [hi[0], hi[1], 0], [lo[0], hi[1], 0], [lo[0], lo[1], 0]])
    x, y, _ = project(rect, cam)
    dr.line(list(zip(x.tolist(), y.tolist())), fill=(40, 52, 66), width=1)
    # audience marker
    ax, ay, _ = project(np.array([limits.audience]), cam)
    if 0 <= ax[0] < w and 0 <= ay[0] < h:
        dr.ellipse([ax[0] - 3, ay[0] - 3, ax[0] + 3, ay[0] + 3], outline=(70, 80, 95))
    return np.asarray(pil, dtype=np.uint8).copy()


# --------------------------------------------------------------------------
# Glow kernels
# --------------------------------------------------------------------------

_SIGMAS = np.geomspace(SIGMA_MIN_PX, SIGMA_MAX_PX, N_SIGMA_LEVELS)
_LOG_S0 = math.log(SIGMA_MIN_PX)
_LOG_STEP = (math.log(SIGMA_MAX_PX) - math.log(SIGMA_MIN_PX)) / (N_SIGMA_LEVELS - 1)


@lru_cache(maxsize=None)
def _kernel(level: int, qx: int, qy: int) -> tuple[np.ndarray, int]:
    """(2R+1, 2R+1, 2) float32 stack [colour glow, white core], and R, for a sub-pixel offset."""
    s = float(_SIGMAS[level])
    sh = HALO_SCALE * s
    rad = int(math.ceil(2.6 * sh))
    fx, fy = (qx + 0.5) / SUBPIX, (qy + 0.5) / SUBPIX
    ax = np.arange(-rad, rad + 1, dtype=np.float32)
    dx2 = (ax - fx) ** 2
    dy2 = (ax - fy) ** 2
    r2 = dy2[:, None] + dx2[None, :]
    glow = np.exp(-r2 / (2 * s * s)) + HALO_WEIGHT * np.exp(-r2 / (2 * sh * sh))
    sc = max(CORE_SCALE * s, 0.45)
    core = CORE_WEIGHT * np.exp(-r2 / (2 * sc * sc))
    return np.ascontiguousarray(np.stack([glow, core], axis=-1).astype(np.float32)), rad


# --------------------------------------------------------------------------
# Recording helpers
# --------------------------------------------------------------------------


def _num(v) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _interp(rec: Recording, t: float, use_actual: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Positions (N, 3) float64 linearly interpolated at t, colours (N, 3) uint8 from the nearest frame."""
    arr = rec.pos if use_actual else rec.ref
    if arr is None or np.size(arr) == 0:
        arr = rec.ref if use_actual else rec.pos
    ts = np.asarray(rec.t, dtype=np.float64)
    nf = len(ts)
    if nf == 0:
        raise ValueError("Recording has no frames")
    if nf == 1 or t <= ts[0]:
        i, a = 0, 0.0
    elif t >= ts[-1]:
        i, a = nf - 1, 0.0
    else:
        i = int(np.searchsorted(ts, t, side="right")) - 1
        i = min(max(i, 0), nf - 2)
        dt = ts[i + 1] - ts[i]
        a = float((t - ts[i]) / dt) if dt > 0 else 0.0
    p0 = np.asarray(arr[i], dtype=np.float64)
    if a > 0.0:
        pos = p0 + (np.asarray(arr[i + 1], dtype=np.float64) - p0) * a
        j = i + 1 if a >= 0.5 else i
    else:
        pos, j = p0, i
    return pos, np.asarray(rec.rgb[j])


class _HudData:
    """Pre-parsed events and prompts; every field may be missing or null."""

    def __init__(self, rec: Recording):
        self.departs: list[tuple[float, str, str]] = []
        self.thinking: list[tuple[float, float]] = []
        for ev in rec.events or []:
            if not isinstance(ev, dict):
                continue
            tr, tdy = _num(ev.get("t_request")), _num(ev.get("t_ready"))
            if tr is not None and tdy is not None and tdy > tr:
                self.thinking.append((tr, tdy))
            if ev.get("rejected"):
                continue
            td = _num(ev.get("t_depart"))
            if td is None:
                continue
            self.departs.append((td, str(ev.get("name") or ""), str(ev.get("caption") or "")))
        self.departs.sort(key=lambda e: e[0])
        meta = rec.meta if isinstance(rec.meta, dict) else {}
        self.prompts: list[tuple[float, str]] = []
        for p in meta.get("prompt_log") or []:
            if not isinstance(p, dict):
                continue
            pt = _num(p.get("t"))
            text = p.get("text")
            if pt is not None and text:
                self.prompts.append((pt, str(text)))
        self.prompts.sort(key=lambda e: e[0])

    def scene(self, t: float):
        cur = None
        for td, name, cap in self.departs:
            if td <= t:
                cur = (name, cap)
            else:
                break
        return cur

    def prompt(self, t: float):
        cur = None
        for pt, text in self.prompts:
            if pt <= t:
                cur = (pt, text)
            else:
                break
        if cur is None or t - cur[0] >= PROMPT_SHOW_S:
            return None
        return cur

    def is_thinking(self, t: float) -> bool:
        return any(a <= t < b for a, b in self.thinking)


# --------------------------------------------------------------------------
# HUD
# --------------------------------------------------------------------------

_FONT_CANDIDATES = (
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/SFNS.ttf",
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "DejaVuSans.ttf",
)


@lru_cache(maxsize=16)
def _font(size: int):
    for path in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, max_w: float, max_lines: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if draw.textlength(trial, font=font) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        last = lines[-1]
        while last and draw.textlength(last + "…", font=font) > max_w:
            last = last[:-1]
        lines[-1] = last.rstrip() + "…"
    return lines


def _fmt_clock(t: float) -> str:
    sign = "-" if t < 0 else ""
    t = abs(t)
    m = int(t // 60)
    return f"{sign}{m:02d}:{t - 60 * m:04.1f}"


def _draw_hud(img: Image.Image, t: float, hud: _HudData, min_sep: float, limits: Limits) -> None:
    w, h = img.size
    dr = ImageDraw.Draw(img)
    m = round(h * 0.03)
    f_title, f_body, f_small = _font(max(10, round(h * 0.030))), _font(max(9, round(h * 0.022))), _font(max(8, round(h * 0.019)))
    shadow = (0, 0, 0)

    def text(xy, s, font, fill, anchor="la"):
        dr.text(xy, s, font=font, fill=fill, anchor=anchor, stroke_width=1, stroke_fill=shadow)

    # scene name and caption, top-left
    sc = hud.scene(t)
    if sc is not None:
        name, cap = sc
        y = m
        if name:
            text((m, y), name, f_title, (236, 238, 248))
            y += round(h * 0.030 * 1.35)
        if cap:
            for line in _wrap(dr, cap, f_body, w * 0.55, 2):
                text((m, y), line, f_body, (182, 190, 210))
                y += round(h * 0.022 * 1.35)

    # clock, min separation, thinking marker, top-right
    x = w - m
    y = m
    text((x, y), _fmt_clock(t), f_body, (210, 214, 226), anchor="ra")
    y += round(h * 0.022 * 1.45)
    if math.isfinite(min_sep):
        col = (255, 110, 100) if min_sep < limits.min_separation else (150, 160, 180)
        text((x, y), f"min sep {min_sep:.2f} m", f_small, col, anchor="ra")
    else:
        text((x, y), "min sep -", f_small, (150, 160, 180), anchor="ra")
    y += round(h * 0.019 * 1.5)
    if hud.is_thinking(t):
        pulse = 0.55 + 0.45 * (0.5 + 0.5 * math.sin(2 * math.pi * t * 1.2))
        col = (int(255 * pulse), int(196 * pulse), int(90 * pulse))
        label = "model thinking"
        tw = dr.textlength(label, font=f_small)
        r = max(2, round(h * 0.006))
        cy = y + round(h * 0.019 * 0.55)
        cx = x - tw - r * 3
        dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
        text((x, y), label, f_small, col, anchor="ra")

    # audience prompt, bottom-left, fading out
    pr = hud.prompt(t)
    if pr is not None:
        pt, ptext = pr
        age = t - pt
        fade = min(1.0, (PROMPT_SHOW_S - age) / 1.0, age / 0.3 if age < 0.3 else 1.0)
        fade = max(0.0, fade)
        label = "audience:"
        lw = dr.textlength(label + " ", font=f_small)
        lines = _wrap(dr, f"\u201c{ptext}\u201d", f_body, w * 0.6, 2)
        lh = round(h * 0.022 * 1.35)
        y = h - m - lh * len(lines)
        text((m, y + 2), label, f_small, tuple(int(c * fade) for c in (150, 175, 220)))
        for line in lines:
            text((m + lw, y), line, f_body, tuple(int(c * fade) for c in (232, 236, 246)))
            y += lh


# --------------------------------------------------------------------------
# Renderer
# --------------------------------------------------------------------------


class _Renderer:
    def __init__(self, rec: Recording, limits: Limits, width: int, height: int, camera: str, use_actual: bool, hud: bool):
        if camera not in ("audience", "orbit", "top"):
            raise ValueError(f"unknown camera {camera!r}; use 'audience', 'orbit' or 'top'")
        self.rec, self.limits = rec, limits
        self.width, self.height = int(width), int(height)
        self.camera, self.use_actual, self.hud = camera, use_actual, hud
        self.hud_data = _HudData(rec) if hud else None
        self._bg_key = None
        self._bg = None

    def background(self, cam: Camera) -> np.ndarray:
        key = cam.bg_key()
        if key != self._bg_key:
            self._bg = _top_background(cam, self.limits) if cam.kind == "top" else _sky_background(cam)
            self._bg_key = key
        return self._bg

    def frame(self, t: float) -> np.ndarray:
        """(H, W, 3) uint8 frame at show time t."""
        w, h = self.width, self.height
        cam = make_camera(self.limits, self.camera, t, w, h)
        bg = self.background(cam)
        pos, rgb = _interp(self.rec, t, self.use_actual)
        out = self._splat(bg, cam, pos, rgb)
        if self.hud:
            img = Image.fromarray(out)
            min_sep = min_pairwise_distance(pos)
            _draw_hud(img, t, self.hud_data, min_sep, self.limits)
            out = np.asarray(img)
        return out

    def _splat(self, bg: np.ndarray, cam: Camera, pos: np.ndarray, rgb: np.ndarray) -> np.ndarray:
        w, h = self.width, self.height
        rgb = np.asarray(rgb)
        lit = np.any(rgb > 0, axis=1)
        if not lit.any():
            return bg.copy()
        p = pos[lit]
        col = rgb[lit].astype(np.float32) / 255.0
        xs, ys, d = project(p, cam)
        vis = (d > 1.0) & (xs > -60) & (xs < w + 60) & (ys > -60) & (ys < h + 60)
        if not vis.any():
            return bg.copy()
        xs, ys, d, col = xs[vis], ys[vis], d[vis], col[vis]
        # far to near does not matter (additive), but sort for cache-friendly memory access
        sigma = np.clip(LED_SIGMA_M * cam.focal / d, SIGMA_MIN_PX, SIGMA_MAX_PX)
        level = np.clip(np.rint((np.log(sigma) - _LOG_S0) / _LOG_STEP), 0, N_SIGMA_LEVELS - 1).astype(np.int64)
        bright = GLOW_GAIN * np.clip(cam.ref_dist / d, 0.45, 2.2)
        # colour glow weight per channel, plus white core weighted by LED luminance
        lum = col.max(axis=1)
        mats = np.empty((len(xs), 2, 3), np.float32)
        mats[:, 0, :] = col * bright[:, None]
        mats[:, 1, :] = (lum * bright)[:, None]
        xi = np.floor(xs).astype(np.int64)
        yi = np.floor(ys).astype(np.int64)
        qx = np.minimum(((xs - xi) * SUBPIX).astype(np.int64), SUBPIX - 1)
        qy = np.minimum(((ys - yi) * SUBPIX).astype(np.int64), SUBPIX - 1)

        hdr = np.zeros((h, w, 3), np.float32)
        bx0, by0, bx1, by1 = w, h, 0, 0
        kern = _kernel
        for k, lv, ax, ay, ix, iy in zip(range(len(xi)), level.tolist(), qx.tolist(), qy.tolist(), xi.tolist(), yi.tolist()):
            kk, rad = kern(lv, ax, ay)
            x0, y0 = ix - rad, iy - rad
            x1, y1 = ix + rad + 1, iy + rad + 1
            cx0, cy0 = max(x0, 0), max(y0, 0)
            cx1, cy1 = min(x1, w), min(y1, h)
            if cx0 >= cx1 or cy0 >= cy1:
                continue
            hdr[cy0:cy1, cx0:cx1] += kk[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0] @ mats[k]
            if cx0 < bx0:
                bx0 = cx0
            if cy0 < by0:
                by0 = cy0
            if cx1 > bx1:
                bx1 = cx1
            if cy1 > by1:
                by1 = cy1
        out = bg.copy()
        if bx0 >= bx1 or by0 >= by1:
            return out
        hv = hdr[by0:by1, bx0:bx1]
        # overexposed overlaps bleed into the other channels -> white bloom
        excess = np.maximum(hv.max(axis=2, keepdims=True) - 1.0, 0.0)
        hv += WHITEN * excess * (0.35 + 0.65 * hv.mean(axis=2, keepdims=True) / (hv.max(axis=2, keepdims=True) + 1e-6))
        lin = 1.0 - np.exp(-hv)
        b = out[by0:by1, bx0:bx1].astype(np.float32)
        b += (255.0 - b) * lin
        out[by0:by1, bx0:bx1] = (b + 0.5).astype(np.uint8)
        return out


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


def render_frame(
    rec: Recording,
    t: float,
    limits: Limits,
    *,
    width: int = 1280,
    height: int = 720,
    camera: str = "audience",
    use_actual: bool = True,
    hud: bool = True,
) -> Image.Image:
    """Render one frame of the show at time t (seconds) as an RGB PIL image."""
    r = _Renderer(rec, limits, width, height, camera, use_actual, hud)
    return Image.fromarray(r.frame(float(t)), mode="RGB")


def render_video(
    rec: Recording,
    out_path,
    limits: Limits,
    *,
    fps: int = 30,
    width: int = 1280,
    height: int = 720,
    camera: str = "audience",
    use_actual: bool = True,
    hud: bool = True,
    t0: float | None = None,
    t1: float | None = None,
) -> Path:
    """Render [t0, t1] (default: the whole recording) to an H.264 mp4 via the ffmpeg binary.

    Odd width/height are rounded up to even numbers (yuv420p needs even sizes).
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg binary not found on PATH")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    width += width % 2
    height += height % 2
    ts = np.asarray(rec.t, dtype=np.float64)
    if len(ts) == 0:
        raise ValueError("Recording has no frames")
    t0 = float(ts[0]) if t0 is None else float(t0)
    t1 = float(ts[-1]) if t1 is None else float(t1)
    n = max(1, int(math.floor((t1 - t0) * fps + 1e-9)) + 1)

    r = _Renderer(rec, limits, width, height, camera, use_actual, hud)
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(out_path),
    ]
    with tempfile.TemporaryFile() as errf:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errf)
        try:
            for k in range(n):
                frame = r.frame(t0 + k / fps)
                proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            pass
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        rc = proc.wait()
        if rc != 0:
            errf.seek(0)
            raise RuntimeError(f"ffmpeg failed ({rc}): {errf.read().decode(errors='replace')[-2000:]}")
    return out_path
