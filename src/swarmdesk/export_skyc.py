"""Export a flown show as a Skybrush compiled show (.skyc).

Layout follows Skybrush's own loader (skybrush.js, packages/show-format) and
the published schema: a ZIP archive holding `show.json` with `version: 1`,
`swarm.drones[].settings.trajectory` (version 1, straight-line keypoints) and
`.lights` (version 1, base64 ledctrl bytecode at 50 frames per second).

Skybrush coordinates are x = front, y = left, z = up. Ours are x = audience's
right, y = away from the audience, z = up, so (x, y, z) -> (y, -x, z).
"""

from __future__ import annotations

import base64
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from .types import Limits, Recording

LIGHT_FPS = 50  # ledctrl frame rate
OP_END, OP_SLEEP, OP_SET_COLOR, OP_FADE_TO_COLOR = 0x00, 0x02, 0x04, 0x08


def to_skybrush_axes(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    return np.stack([p[..., 1], -p[..., 0], p[..., 2]], axis=-1)


def varuint(value: int) -> bytes:
    """7 data bits per byte, least significant group first, top bit set when more follow."""
    value = int(value)
    if value < 0:
        raise ValueError("varuint cannot encode a negative number")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def light_program(rgb: np.ndarray, step_frames: int) -> bytes:
    """Bytecode for one drone from colours (K, 3) uint8 sampled every `step_frames` frames.

    Colour changes become linear fades over one step; unchanged stretches become sleeps.
    """
    code = bytearray([OP_SET_COLOR, *(int(c) for c in rgb[0])]) + varuint(0)
    idle = 0
    for prev, cur in zip(rgb[:-1], rgb[1:]):
        if np.array_equal(prev, cur):
            idle += step_frames
            continue
        if idle:
            code += bytes([OP_SLEEP]) + varuint(idle)
            idle = 0
        code += bytes([OP_FADE_TO_COLOR, *(int(c) for c in cur)]) + varuint(step_frames)
    if idle:
        code += bytes([OP_SLEEP]) + varuint(idle)
    code.append(OP_END)
    return bytes(code)


def _keypoints(t: np.ndarray, p: np.ndarray, tol: float = 1e-3) -> list:
    """Straight-line keypoints for one drone, dropping samples that lie on the line between neighbours."""
    keep = [0]
    for i in range(1, len(t) - 1):
        a, b = keep[-1], i + 1
        w = (t[i] - t[a]) / (t[b] - t[a])
        if np.linalg.norm(p[a] + w * (p[b] - p[a]) - p[i]) > tol:
            keep.append(i)
    if len(t) > 1:
        keep.append(len(t) - 1)
    return [[round(float(t[i]), 3), [round(float(v), 3) for v in p[i]], []] for i in keep]


def build_show(rec: Recording, limits: Limits, *, traj_hz: float = 4.0, light_hz: float = 10.0,
               title: str = "swarm-desk", use_reference: bool = True) -> dict:
    """The show.json content as a dict."""
    if rec.n_frames < 2:
        raise ValueError("recording has fewer than two frames")
    src = rec.ref if use_reference else rec.pos
    t0, t1 = float(rec.t[0]), float(rec.t[-1])

    def sample_times(hz: float) -> np.ndarray:
        n = int(np.floor((t1 - t0) * hz + 1e-9)) + 1
        return t0 + np.arange(n) / hz

    def frame_index(ts: np.ndarray) -> np.ndarray:
        return np.clip(np.rint((ts - t0) * rec.fps).astype(int), 0, rec.n_frames - 1)

    step_frames = max(1, int(round(LIGHT_FPS / light_hz)))
    t_light = sample_times(LIGHT_FPS / step_frames)
    t_traj = sample_times(traj_hz)
    if t_traj[-1] < t1 - 1e-6:
        t_traj = np.append(t_traj, t1)
    pos = to_skybrush_axes(src[frame_index(t_traj)])  # (K, N, 3)
    rgb = rec.rgb[frame_index(t_light)]  # (L, N, 3)

    drones = []
    for i in range(rec.n_drones):
        points = _keypoints(t_traj - t0, pos[:, i])
        drones.append({
            "type": "generic",
            "settings": {
                "name": f"Drone {i + 1}",
                "home": points[0][1],
                "landAt": points[-1][1],
                "trajectory": {"version": 1, "takeoffTime": 0, "points": points},
                "lights": {"version": 1, "data": base64.b64encode(light_program(rgb[:, i], step_frames)).decode("ascii")},
            },
        })

    cues = [
        {"name": str(e.get("name") or f"Scene {e.get('index')}"), "time": round(float(e["t_depart"]) - t0, 3)}
        for e in rec.events
        if e.get("t_depart") is not None
    ]
    return {
        "version": 1,
        "meta": {"title": title},
        "environment": {"type": "outdoor"},
        "settings": {
            "cues": {"version": 1, "items": cues},
            "validation": {
                "maxAltitude": float(limits.fence_max[2]),
                "maxVelocityXY": float(limits.v_max),
                "maxVelocityZ": float(limits.v_max),
                "maxAccelerationXY": float(limits.a_max),
                "maxAccelerationZ": float(limits.a_max),
                "minDistance": float(limits.min_separation),
            },
        },
        "swarm": {"drones": drones},
    }


def skyc_bytes(rec: Recording, limits: Limits, **kwargs) -> bytes:
    """The .skyc file content, for callers that send it somewhere other than a file."""
    show = build_show(rec, limits, **kwargs)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("show.json", json.dumps(show, separators=(",", ":"), allow_nan=False))
    return buf.getvalue()


def export_skyc(rec: Recording, out_path: str | Path, limits: Limits, **kwargs) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(skyc_bytes(rec, limits, **kwargs))
    return out_path
