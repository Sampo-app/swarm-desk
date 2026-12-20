import base64
import json
import zipfile

import numpy as np

from swarmshow.export_skyc import build_show, export_skyc, light_program, to_skybrush_axes, varuint
from swarmshow.types import Limits, Recording

L = Limits()


def make_recording(n=3, seconds=10.0, fps=20.0):
    t = np.arange(int(seconds * fps) + 1) / fps
    ref = np.zeros((len(t), n, 3), dtype=np.float32)
    ref[:, 0] = [5.0, 7.0, 0.0]  # drone 0 never moves
    ref[:, 1, 0] = np.clip(t - 2.0, 0, 5) * 2.0  # drone 1: wait 2 s, fly +x at 2 m/s for 5 s, stop
    ref[:, 1, 2] = 30.0
    ref[:, 2, 1] = 10.0 * np.sin(t)  # drone 2: curved in time
    ref[:, 2, 2] = 40.0
    rgb = np.zeros((len(t), n, 3), dtype=np.uint8)
    rgb[t >= 3.0, 0] = [255, 0, 0]  # drone 0 turns red at 3 s
    rgb[:, 1, 1] = np.clip(t * 25.5, 0, 255).astype(np.uint8)  # drone 1 fades up in green
    rec = Recording(fps=fps, t=t, ref=ref, pos=ref + 0.01, rgb=rgb,
                    events=[{"index": 0, "name": "One", "t_depart": 2.0}, {"index": 1, "name": "Nope", "t_depart": None}])
    return rec


def read_varuint(code, i):
    value, shift = 0, 0
    while True:
        byte = code[i]
        i += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            return value, i


def play(code: bytes, n_frames: int) -> np.ndarray:
    """Reference interpreter for the opcodes we emit; returns colour per 50 Hz frame."""
    out = np.zeros((n_frames, 3))
    color = np.zeros(3)
    frame, i = 0, 0
    while i < len(code) and frame < n_frames:
        op = code[i]
        i += 1
        if op == 0x00:
            break
        if op == 0x02:
            d, i = read_varuint(code, i)
            out[frame:frame + d] = color
            frame += d
        elif op in (0x04, 0x08):
            target = np.array(list(code[i:i + 3]), dtype=float)
            i += 3
            d, i = read_varuint(code, i)
            for k in range(d):
                if frame + k < n_frames:
                    out[frame + k] = color + (target - color) * (k / d if op == 0x08 else 1.0)
            frame += d
            color = target
        else:
            raise AssertionError(f"unexpected opcode {op}")
    out[frame:] = color
    return out


def test_varuint_matches_documented_example():
    assert varuint(513) == bytes([0b10000001, 0b00000100])
    assert varuint(0) == b"\x00" and varuint(127) == b"\x7f" and varuint(128) == b"\x80\x01"
    for v in (0, 1, 127, 128, 300, 16383, 16384, 2**31):
        assert read_varuint(varuint(v), 0)[0] == v


def test_axes_mapping():
    # our +y (away from the audience) is Skybrush front (+x); our +x (audience right) is Skybrush -y
    assert np.allclose(to_skybrush_axes(np.array([0.0, 1.0, 0.0])), [1, 0, 0])
    assert np.allclose(to_skybrush_axes(np.array([1.0, 0.0, 2.0])), [0, -1, 2])


def test_show_structure_and_file(tmp_path):
    rec = make_recording()
    path = export_skyc(rec, tmp_path / "show.skyc", L, title="t")
    with zipfile.ZipFile(path) as z:
        assert z.namelist() == ["show.json"]
        show = json.loads(z.read("show.json"))
    assert show["version"] == 1 and show["environment"]["type"] == "outdoor"
    drones = show["swarm"]["drones"]
    assert len(drones) == 3
    for d in drones:
        s = d["settings"]
        assert d["type"] == "generic" and s["trajectory"]["version"] == 1 and s["lights"]["version"] == 1
        times = [p[0] for p in s["trajectory"]["points"]]
        assert times[0] == 0 and times == sorted(times) and len(set(times)) == len(times)
        assert all(p[2] == [] and len(p[1]) == 3 for p in s["trajectory"]["points"])
        assert times[-1] == 10.0
    assert show["settings"]["validation"]["minDistance"] == L.min_separation
    assert show["settings"]["cues"]["items"] == [{"name": "One", "time": 2.0}]


def test_trajectory_keypoints_reproduce_the_path():
    rec = make_recording()
    show = build_show(rec, L, traj_hz=4.0)
    still = show["swarm"]["drones"][0]["settings"]["trajectory"]["points"]
    assert len(still) == 2 and still[0][1] == [7.0, -5.0, 0.0] == still[1][1]
    mover = show["swarm"]["drones"][1]["settings"]["trajectory"]["points"]
    assert len(mover) == 4  # start, begins moving, stops, end
    for i in range(3):
        pts = show["swarm"]["drones"][i]["settings"]["trajectory"]["points"]
        tk = np.array([p[0] for p in pts])
        pk = np.array([p[1] for p in pts])
        for j, t in enumerate(rec.t[::5]):  # every 0.25 s, the export sampling grid
            interp = np.array([np.interp(t, tk, pk[:, a]) for a in range(3)])
            assert np.allclose(interp, to_skybrush_axes(rec.ref[j * 5, i]), atol=2e-3)


def test_light_program_plays_back_the_colours():
    rec = make_recording()
    show = build_show(rec, L, light_hz=10.0)
    n_frames = 10 * 50 + 1
    for i in range(3):
        code = base64.b64decode(show["swarm"]["drones"][i]["settings"]["lights"]["data"])
        assert code[-1] == 0x00
        played = play(code, n_frames)
        for k in range(0, 101):  # every 0.1 s
            want = rec.rgb[min(k * 2, rec.n_frames - 1), i].astype(float)
            assert np.allclose(played[min(k * 5, n_frames - 1)], want, atol=1.0), (i, k)
    dark = base64.b64decode(show["swarm"]["drones"][2]["settings"]["lights"]["data"])
    assert len(dark) < 12  # a drone that never lights up is one set-colour, one sleep, end


def test_light_program_merges_idle_time():
    rgb = np.zeros((50, 3), dtype=np.uint8)
    rgb[20:] = [10, 20, 30]
    code = light_program(rgb, 5)
    assert code == bytes([0x04, 0, 0, 0, 0, 0x02, 95, 0x08, 10, 20, 30, 5, 0x02]) + varuint(145) + b"\x00"
