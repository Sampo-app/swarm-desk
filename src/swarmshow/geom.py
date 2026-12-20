"""Small geometry helpers shared by every module. Owned by the lead."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .types import Limits

MINJERK_PEAK_SPEED = 1.875  # max of ds/du for the min-jerk profile
MINJERK_PEAK_ACCEL = 10.0 / np.sqrt(3.0)  # max of |d2s/du2|, about 5.7735


def minjerk(u):
    """Min-jerk time scaling on u in [0, 1]. Returns (s, ds/du, d2s/du2); clamps u."""
    u = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    s = u**3 * (10.0 - 15.0 * u + 6.0 * u**2)
    ds = 30.0 * u**2 * (1.0 - u) ** 2
    dds = 60.0 * u * (1.0 - u) * (1.0 - 2.0 * u)
    return s, ds, dds


def smoothstep(u):
    """C1 ramp 0 -> 1 on u in [0, 1]; clamps."""
    u = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def min_pairwise_distance(points: np.ndarray) -> float:
    """Smallest centre-to-centre distance in an (N, 3) point set."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        return float("inf")
    d, _ = cKDTree(points).query(points, k=2)
    return float(d[:, 1].min())


def rot_z(angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def local_to_world(uvw: np.ndarray, yaw_deg: float = 0.0, tilt_deg: float = 0.0, roll_deg: float = 0.0) -> np.ndarray:
    """Rotate part-local points into world axes (no translation).

    Local frame: u = right, v = up, w = away from the audience, so an untilted
    part is drawn in the x-z plane facing the audience. Order: roll in the
    facing plane (counter-clockwise as the audience sees it), then tilt (top
    leans away; 90 = flat), then yaw about the vertical axis.
    """
    uvw = np.asarray(uvw, dtype=np.float64)
    r, t, y = np.radians([roll_deg, tilt_deg, yaw_deg])
    u = uvw[..., 0] * np.cos(r) - uvw[..., 1] * np.sin(r)
    v = uvw[..., 0] * np.sin(r) + uvw[..., 1] * np.cos(r)
    w = uvw[..., 2]
    x0, y0, z0 = u, w, v
    y1 = y0 * np.cos(t) + z0 * np.sin(t)
    z1 = -y0 * np.sin(t) + z0 * np.cos(t)
    x2 = x0 * np.cos(y) - y1 * np.sin(y)
    y2 = x0 * np.sin(y) + y1 * np.cos(y)
    return np.stack([x2, y2, z1], axis=-1)


def in_fence(points: np.ndarray, limits: Limits, margin: float = 0.0) -> np.ndarray:
    """Boolean mask of points inside the geofence shrunk by `margin`."""
    lo = np.asarray(limits.fence_min) + margin
    hi = np.asarray(limits.fence_max) - margin
    p = np.asarray(points)
    return np.all((p >= lo) & (p <= hi), axis=-1)


def ground_grid(limits: Limits) -> np.ndarray:
    """Take-off positions: a near-square grid on z = 0 under the show centre, drone order."""
    n = limits.n_drones
    cols = int(np.ceil(np.sqrt(n * 1.25)))
    rows = int(np.ceil(n / cols))
    ix, iy = np.meshgrid(np.arange(cols), np.arange(rows))
    xy = np.stack([ix.ravel(), iy.ravel()], axis=1)[:n].astype(np.float64)
    xy -= xy.mean(axis=0)
    xy *= limits.ground_spacing
    out = np.zeros((n, 3))
    out[:, 0] = xy[:, 0] + limits.show_center[0]
    out[:, 1] = xy[:, 1] + limits.show_center[1]
    return out


def hex_to_rgb(color: str, default=(1.0, 1.0, 1.0)) -> np.ndarray:
    """'#rrggbb' -> float32 (3,) in 0..1. Falls back to `default` on bad input."""
    c = (color or "").strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    try:
        if len(c) != 6:
            raise ValueError
        return np.array([int(c[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)
    except ValueError:
        return np.array(default, dtype=np.float32)
