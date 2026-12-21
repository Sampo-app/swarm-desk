"""Export a Recording for the browser viewer (viewer/index.html + viewer/viewer.js).

Output folder layout (self-contained, open it through a static server):
    show.json   metadata: fps, counts, frame times, limits, events, prompt_log, meta
    pos.bin     little-endian float32, frame-major, F * N * 3 (simulated positions, metres)
    rgb.bin     uint8, frame-major, F * N * 3
    index.html, viewer.js   copied from the repo's viewer/ folder
"""

from __future__ import annotations

import dataclasses
import functools
import http.server
import json
import math
import shutil
from pathlib import Path

import numpy as np

VIEWER_DIR = Path(__file__).resolve().parents[2] / "viewer"
VIEWER_FILES = ("index.html", "viewer.js")


def _jsonable(x):
    """Recursively convert to strict-JSON-safe Python types (NaN/inf -> None)."""
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        f = float(x)
        return f if math.isfinite(f) else None
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return _jsonable(dataclasses.asdict(x))
    if hasattr(x, "model_dump"):  # pydantic models
        return _jsonable(x.model_dump())
    if isinstance(x, Path):
        return str(x)
    return str(x)


def _resample(t: np.ndarray, pos: np.ndarray, rgb: np.ndarray, hz: float):
    """Resample to a uniform grid at `hz` starting at t[0]; the last source frame is always kept.

    Positions are interpolated linearly, colours take the nearest source frame.
    """
    t = np.asarray(t, dtype=np.float64)
    if len(t) < 2 or not hz or hz <= 0:
        return t, pos, rgb
    t0, t1 = float(t[0]), float(t[-1])
    n = int(math.floor((t1 - t0) * hz + 1e-6)) + 1
    tn = t0 + np.arange(n) / hz
    if t1 - tn[-1] > 1e-6:
        tn = np.append(tn, t1)
    tn[-1] = min(tn[-1], t1)

    hi = np.clip(np.searchsorted(t, tn, side="right"), 1, len(t) - 1)
    lo = hi - 1
    span = t[hi] - t[lo]
    w = np.where(span > 0, (tn - t[lo]) / np.where(span > 0, span, 1.0), 0.0)
    w = np.clip(w, 0.0, 1.0)[:, None, None]
    p = pos[lo].astype(np.float64) * (1.0 - w) + pos[hi].astype(np.float64) * w
    nearest = np.where(w[:, 0, 0] >= 0.5, hi, lo)
    return tn, p, rgb[nearest]


def export_web(rec, out_dir, hz: float = 10.0) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t, pos, rgb = _resample(rec.t, np.asarray(rec.pos), np.asarray(rec.rgb), hz)
    n_frames, n_drones = int(pos.shape[0]), int(pos.shape[1])

    np.ascontiguousarray(pos, dtype="<f4").tofile(out_dir / "pos.bin")
    np.ascontiguousarray(rgb, dtype=np.uint8).tofile(out_dir / "rgb.bin")

    meta = dict(rec.meta or {})
    limits = meta.pop("limits", None)
    prompt_log = meta.pop("prompt_log", None) or []
    fps = float(hz) if hz and hz > 0 else float(rec.fps)
    show = {
        "fps": fps,
        "n_drones": n_drones,
        "n_frames": n_frames,
        "t0": float(t[0]) if n_frames else 0.0,
        "duration_s": float(t[-1] - t[0]) if n_frames else 0.0,
        "t": [round(float(x), 4) for x in t],
        "limits": limits,
        "events": list(rec.events or []),
        "prompt_log": list(prompt_log),
        "meta": meta,
    }
    (out_dir / "show.json").write_text(json.dumps(_jsonable(show), allow_nan=False))

    for name in VIEWER_FILES:
        src = VIEWER_DIR / name
        if not src.exists():
            raise FileNotFoundError(f"viewer file missing: {src}")
        shutil.copyfile(src, out_dir / name)
    return out_dir


class _Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".json": "application/json",
        ".bin": "application/octet-stream",
    }

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def serve(directory, port: int = 8765) -> None:
    """Blocking static server on 127.0.0.1. Ctrl-C to stop."""
    directory = Path(directory).resolve()
    handler = functools.partial(_Handler, directory=str(directory))
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as httpd:
        print(f"Serving {directory} at http://127.0.0.1:{port}/  (Ctrl-C to stop)", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
