"""End-to-end checks of the show loop on a small swarm."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from swarmdesk.engine import EngineConfig, ShowEngine, ShowSpec
from swarmdesk.geom import ground_grid, min_pairwise_distance
from swarmdesk.llm import ScriptedChoreographer
from swarmdesk.types import Limits, Scene, SceneResult, SimParams

DEMO = json.loads((Path(__file__).parents[1] / "shows" / "demo.json").read_text())
LIMITS = replace(Limits(), n_drones=80)


def airborne_min_separation(rec, which="ref"):
    frames = getattr(rec, which)
    worst = np.inf
    for f in frames:
        if f[:, 2].max() > 0.5:  # at least one drone off the ground
            worst = min(worst, min_pairwise_distance(f.astype(np.float64)))
    return worst


class LatentChoreographer:
    """Plays scripted scenes but pretends each one took `latency_s` to think of."""

    name = "fake-live"

    def __init__(self, scenes, latency_s):
        self.scenes = [Scene.model_validate(s) for s in scenes]
        self.latency_s = latency_s
        self.calls = []

    def next_scene(self, ctx):
        self.calls.append(ctx)
        scene = self.scenes[(len(self.calls) - 1) % len(self.scenes)]
        if ctx.new_prompts:
            scene = scene.model_copy(update={"responds_to": ctx.new_prompts[-1]})
        return SceneResult(scene, self.latency_s, "", {}, "fake")


class BrokenChoreographer:
    name = "broken"

    def __init__(self):
        self.calls = 0

    def next_scene(self, ctx):
        self.calls += 1
        return SceneResult(None, 1.0, "network error", {}, "fake")


def test_scripted_show_flies_and_lands():
    spec = ShowSpec(brief="test", duration_s=70, scenes=DEMO["scenes"][:3])
    rec = ShowEngine(spec, ScriptedChoreographer(spec.scenes), LIMITS, config=EngineConfig(live=False)).run()

    scenes = [e for e in rec.events if e["kind"] == "scene"]
    landing = [e for e in rec.events if e["kind"] == "landing"]
    assert len(scenes) == 3 and len(landing) == 1
    for e in scenes + landing:
        assert e["t_depart"] is not None and e["t_arrive"] is not None
        assert e["min_clearance"] >= LIMITS.min_separation
        assert e["max_speed"] <= LIMITS.v_max * 1.01
    assert scenes[0]["t_depart"] < scenes[1]["t_depart"] < scenes[2]["t_depart"] < landing[0]["t_depart"]

    assert rec.pos.shape == rec.ref.shape == (rec.n_frames, LIMITS.n_drones, 3)
    assert airborne_min_separation(rec, "ref") >= LIMITS.min_separation - 1e-3
    assert airborne_min_separation(rec, "pos") >= LIMITS.min_separation - 0.05

    # dark on the ground at both ends, lit in the middle, and home again
    assert rec.rgb[0].max() == 0 and rec.rgb[-1].max() == 0
    mid = np.searchsorted(rec.t, scenes[1]["t_arrive"] + 1.0)
    assert rec.rgb[mid].max() > 100
    home = np.sort(ground_grid(LIMITS), axis=0)
    assert np.allclose(np.sort(rec.ref[-1].astype(np.float64), axis=0), home, atol=1e-3)
    assert len(rec.meta["scenes"]) == 3


def test_recording_roundtrip(tmp_path):
    spec = ShowSpec(brief="test", duration_s=20, scenes=DEMO["scenes"][:1])
    rec = ShowEngine(spec, ScriptedChoreographer(spec.scenes), LIMITS, config=EngineConfig(live=False)).run()
    path = rec.save(tmp_path / "show.npz")
    back = type(rec).load(path)
    assert back.n_frames == rec.n_frames and back.events == json.loads(json.dumps(rec.events))
    assert Limits.from_dict(back.meta["limits"]) == LIMITS


def test_live_prompt_preempts_and_is_answered():
    spec = ShowSpec(brief="test", duration_s=80, prompts=[{"t": 21.0, "text": "make a heart"}], scenes=[])
    chor = LatentChoreographer(DEMO["scenes"], latency_s=4.0)
    rec = ShowEngine(spec, chor, LIMITS, config=EngineConfig(live=True)).run()

    log = rec.meta["prompt_log"]
    assert len(log) == 1 and log[0]["t_first_motion"] is not None
    delay = log[0]["t_first_motion"] - log[0]["t"]
    assert 4.0 <= delay < 40.0  # at least the model latency, and it did not wait for a whole extra scene
    answered = rec.events[log[0]["scene_index"]]
    assert answered["responds_to"] == "make a heart" and answered["t_depart"] == log[0]["t_first_motion"]
    assert any(c.new_prompts == ["make a heart"] for c in chor.calls)
    # first scene could not start before the model answered
    first = next(e for e in rec.events if e["kind"] == "scene" and e["t_depart"] is not None)
    assert first["t_depart"] >= 4.0
    assert airborne_min_separation(rec, "ref") >= LIMITS.min_separation - 1e-3


def test_slow_model_extends_the_hold():
    # scene 2 is requested when scene 1 departs and takes 45 s to arrive, far longer than
    # scene 1's flight plus its 4 s hold, so scene 1 must keep flying well past its hold
    spec = ShowSpec(brief="test", duration_s=140, scenes=[])
    quick = [dict(s, hold_s=4) for s in DEMO["scenes"]]
    rec = ShowEngine(spec, LatentChoreographer(quick, latency_s=45.0), LIMITS, config=EngineConfig(live=True)).run()
    flown = [e for e in rec.events if e["kind"] == "scene" and e["t_arrive"] is not None and e["t_leave"] is not None]
    assert flown, "at least one scene should fly and be left"
    assert max(e["late_s"] or 0.0 for e in flown) > 5.0


def test_broken_choreographer_ends_cleanly():
    spec = ShowSpec(brief="test", duration_s=60, scenes=[])
    chor = BrokenChoreographer()
    cfg = EngineConfig(live=True, max_failures=3)
    rec = ShowEngine(spec, chor, LIMITS, config=cfg).run()
    assert chor.calls == 3
    assert sum(1 for e in rec.events if e["rejected"]) == 3
    assert rec.ref[:, :, 2].max() == 0.0  # never took off


def test_unusable_scene_is_refused_then_show_continues():
    bad = dict(DEMO["scenes"][0], parts=[])
    spec = ShowSpec(brief="test", duration_s=60, scenes=[bad, DEMO["scenes"][1]])
    rec = ShowEngine(spec, ScriptedChoreographer(spec.scenes), LIMITS, config=EngineConfig(live=False)).run()
    assert rec.events[0]["rejected"] and rec.events[0]["t_depart"] is None
    flown = [e for e in rec.events if e["kind"] == "scene" and e["t_depart"] is not None]
    assert len(flown) == 1 and flown[0]["name"] == DEMO["scenes"][1]["name"]


@pytest.mark.parametrize("gust", [0.0, 1.5])
def test_wind_does_not_break_separation(gust):
    spec = ShowSpec(brief="test", duration_s=45, scenes=DEMO["scenes"][:2])
    sim = SimParams(wind_mean=(3.0, 1.0, 0.0), gust_sigma=gust, pos_noise_sigma=0.03)
    rec = ShowEngine(spec, ScriptedChoreographer(spec.scenes), LIMITS, sim, EngineConfig(live=False)).run()
    assert airborne_min_separation(rec, "pos") > 1.0
