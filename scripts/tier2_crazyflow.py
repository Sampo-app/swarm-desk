"""Tier-2 check: fly part of a recorded show through Crazyflow's quadrotor physics.

Crazyflow simulates Crazyflie 2.1 micro-quadrotors (first-principles dynamics,
Mellinger controller). This replays the planned reference of a subset of drones
as state setpoints and reports how well real quadrotor dynamics track it.

Run with the separate Crazyflow environment:
    .venv-cf/bin/python scripts/tier2_crazyflow.py out/scripted.npz --drones 40 --t0 28 --t1 75

It reads the .npz directly (numpy only), so it does not need swarmdesk installed.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")


def pick_cluster(ref_frame: np.ndarray, k: int) -> np.ndarray:
    """The k drones nearest the busiest drone at one instant, so neighbours stay neighbours."""
    d = np.linalg.norm(ref_frame[:, None, :] - ref_frame[None, :, :], axis=-1)
    seed = int(np.argmin(np.sort(d, axis=1)[:, 1:7].sum(axis=1)))
    return np.sort(np.argsort(d[seed])[:k])


def min_pairwise(p: np.ndarray) -> float:
    d = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1)
    d[np.diag_indices_from(d)] = np.inf
    return float(d.min())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("recording")
    ap.add_argument("--drones", type=int, default=40)
    ap.add_argument("--t0", type=float, default=None, help="start of the window, show seconds")
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from crazyflow.control import Control
    from crazyflow.sim import Sim

    with np.load(args.recording, allow_pickle=False) as z:
        fps = float(z["fps"])
        t = z["t"]
        ref = z["ref"].astype(np.float64)

    i0 = 0 if args.t0 is None else int(np.searchsorted(t, args.t0))
    i1 = len(t) - 1 if args.t1 is None else int(np.searchsorted(t, args.t1))
    mid = (i0 + i1) // 2
    ids = pick_cluster(ref[mid], min(args.drones, ref.shape[1]))
    seg = ref[i0 : i1 + 1, ids]  # (F, K, 3)
    k = len(ids)

    sim = Sim(n_worlds=1, n_drones=k, control=Control.state)
    sim.reset()
    ctrl_hz = sim.control_freq
    steps_per_ctrl = sim.freq // ctrl_hz
    cmd_dim = int(sim.data.controls.state.cmd.shape[-1])

    # start every drone exactly on its reference, at rest
    states = sim.data.states
    sim.data = sim.data.replace(states=states.replace(pos=states.pos.at[0].set(seg[0]), vel=states.vel.at[0].set(0.0)))

    n_ctrl = int(round((len(seg) - 1) / fps * ctrl_hz))
    tc = np.arange(n_ctrl + 1) / ctrl_hz
    tf = np.arange(len(seg)) / fps
    ref_c = np.stack([[np.interp(tc, tf, seg[:, j, a]) for a in range(3)] for j in range(k)], axis=0).transpose(2, 0, 1)
    vel_c = np.gradient(ref_c, 1.0 / ctrl_hz, axis=0)
    acc_c = np.gradient(vel_c, 1.0 / ctrl_hz, axis=0)

    err = np.zeros((n_ctrl + 1, k))
    sep = np.zeros(n_ctrl + 1)
    wall = time.perf_counter()
    for i in range(n_ctrl + 1):
        cmd = np.zeros((1, k, cmd_dim), dtype=np.float32)
        cmd[0, :, 0:3] = ref_c[i]
        cmd[0, :, 3:6] = vel_c[i]
        cmd[0, :, 6:9] = acc_c[i]
        cmd[0, :, 12] = 1.0  # elements 9..12 are the attitude quaternion (x, y, z, w): level, yaw 0
        sim.state_control(cmd)
        sim.step(steps_per_ctrl)
        pos = np.asarray(sim.data.states.pos[0])
        target = ref_c[min(i + 1, n_ctrl)]
        err[i] = np.linalg.norm(pos - target, axis=1)
        sep[i] = min_pairwise(pos)
    wall = time.perf_counter() - wall
    sim.close()

    settle = int(1.0 * ctrl_hz)  # ignore the first second while the controller spins up from rest
    speed = np.linalg.norm(vel_c, axis=-1)
    result = {
        "recording": str(args.recording),
        "simulator": "crazyflow (Crazyflie 2.1, first-principles dynamics, state control)",
        "drones": int(k),
        "drone_ids": [int(v) for v in ids],
        "window_s": [float(t[i0]), float(t[i1])],
        "control_hz": int(ctrl_hz),
        "physics_hz": int(sim.freq),
        "ref_max_speed": float(speed.max()),
        "ref_min_separation": float(min(min_pairwise(f) for f in seg)),
        "sim_min_separation": float(sep[settle:].min()),
        "tracking_error_mean": float(err[settle:].mean()),
        "tracking_error_p95": float(np.percentile(err[settle:], 95)),
        "tracking_error_max": float(err[settle:].max()),
        "all_finite": bool(np.isfinite(err).all()),
        "wall_s": round(wall, 1),
    }
    print(json.dumps(result, indent=2))
    out = Path(args.out) if args.out else Path(args.recording).with_suffix(".tier2.json")
    out.write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
