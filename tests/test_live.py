"""The real-time, interactive side of the engine and its HTTP server."""

import json
import struct
import threading
import time
import urllib.request
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

from swarmshow.engine import EngineConfig, ShowEngine, ShowSpec
from swarmshow.geom import min_pairwise_distance
from swarmshow.live_server import LiveShow, make_handler
from swarmshow.types import Limits, Scene, SceneResult

DEMO = json.loads((Path(__file__).parents[1] / "shows" / "demo.json").read_text())
LIMITS = replace(Limits(), n_drones=60)


class SlowChoreographer:
    name = "fake"

    def __init__(self, think_s=0.05):
        self.scenes = [Scene.model_validate(s) for s in DEMO["scenes"]]
        self.think_s = think_s
        self.calls = []

    def next_scene(self, ctx):
        self.calls.append(ctx)
        time.sleep(self.think_s)
        scene = self.scenes[(len(self.calls) - 1) % len(self.scenes)]
        if ctx.new_prompts:
            scene = scene.model_copy(update={"responds_to": ctx.new_prompts[-1]})
        return SceneResult(scene, self.think_s, "", {}, "fake")


def make(chor, auto=False):
    cfg = EngineConfig(live=True, realtime=True, interactive=True, auto_continue=auto)
    return ShowEngine(ShowSpec(brief="t", duration_s=float("inf")), chor, LIMITS, config=cfg)


def run_until(engine, cond, max_ticks=40000):
    """Tick as fast as possible; give worker threads air while something is in flight."""
    worst = np.inf
    for _ in range(max_ticks):
        _t, ref, _pos, _rgb = engine.tick()
        if engine.airborne:
            worst = min(worst, min_pairwise_distance(ref))
        if cond():
            return worst
        if engine.inflight is not None or engine._hold_job is not None:
            time.sleep(0.001)
    raise AssertionError(f"condition not reached; state={engine.state}")


def test_idle_swarm_stays_on_the_ground_and_asks_nothing():
    chor = SlowChoreographer()
    engine = make(chor)
    for _ in range(300):
        engine.tick()
    assert engine.state == "ground" and not engine.airborne and chor.calls == []


def test_prompt_takes_off_then_land_then_fly_again():
    chor = SlowChoreographer()
    engine = make(chor)
    for _ in range(20):
        engine.tick()
    engine.submit_prompt("make a heart")
    worst = run_until(engine, lambda: engine.state == "hold")
    assert engine.hold_scene.responds_to == "make a heart"
    assert engine.prompt_log[0]["state"] == "answered" and engine.prompt_log[0]["t_first_motion"] is not None
    assert [c.new_prompts for c in chor.calls] == [["make a heart"]]

    for _ in range(400):  # no new request: it keeps holding, and asks the model nothing more
        engine.tick()
    assert engine.state == "hold" and len(chor.calls) == 1

    engine.request_land()
    worst = min(worst, run_until(engine, lambda: engine.state == "ground"))
    assert not engine.airborne and np.allclose(engine.ref[:, 2], 0.0, atol=1e-6)

    engine.submit_prompt("now a star")
    worst = min(worst, run_until(engine, lambda: engine.state == "hold"))
    assert engine.hold_scene.responds_to == "now a star" and len(chor.calls) == 2
    assert worst >= LIMITS.min_separation - 1e-3
    kinds = {j["kind"] for j in engine.journal}
    assert {"prompt", "request", "scene", "landing"} <= kinds


def test_a_request_claude_is_still_drawing_does_not_relaunch_the_swarm_after_landing():
    chor = SlowChoreographer(think_s=0.4)
    engine = make(chor)
    engine.tick()
    engine.submit_prompt("make a heart")
    run_until(engine, lambda: engine.state == "hold")
    engine.submit_prompt("now a star")
    run_until(engine, lambda: engine.inflight is not None)  # the model is still drawing the star...
    engine.request_land()  # ...when the swarm is told to land
    run_until(engine, lambda: engine.state == "ground")
    time.sleep(0.6)  # the star comes back after touchdown
    for _ in range(600):
        engine.tick()
    assert engine.state == "ground" and not engine.airborne
    assert engine.prompt_log[1]["state"] == "dropped" and engine.inflight is None and engine.pending is None
    assert len(chor.calls) == 2  # and it was not asked for again

    engine.submit_prompt("a moon")  # a request made on the ground still takes off
    run_until(engine, lambda: engine.state == "hold")
    assert engine.hold_scene.responds_to == "a moon"


def test_a_request_drawn_but_not_yet_flown_does_not_relaunch_the_swarm_after_landing():
    chor = SlowChoreographer(think_s=0.02)
    engine = make(chor)
    engine.tick()
    engine.submit_prompt("make a heart")
    run_until(engine, lambda: engine.state == "hold")
    engine.submit_prompt("now a star")
    run_until(engine, lambda: engine.pending is not None)  # drawn, waiting for its turn
    engine.request_land()
    run_until(engine, lambda: engine.state == "ground")
    for _ in range(600):
        engine.tick()
        time.sleep(0.0005)
    assert engine.state == "ground" and not engine.airborne
    assert engine.prompt_log[1]["state"] == "dropped" and engine.inflight is None and engine.pending is None
    assert len(chor.calls) == 2


def test_second_prompt_replaces_the_request_in_flight():
    chor = SlowChoreographer(think_s=0.3)
    engine = make(chor)
    engine.tick()
    engine.submit_prompt("first idea")
    run_until(engine, lambda: engine.inflight is not None)
    engine.submit_prompt("second idea")
    run_until(engine, lambda: engine.state == "hold")
    assert chor.calls[-1].new_prompts == ["first idea", "second idea"]
    assert engine.hold_scene.responds_to == "second idea"
    assert all(p["state"] == "answered" for p in engine.prompt_log)
    assert sum(1 for e in engine.events if e.get("t_depart") is not None) == 1


def test_auto_mode_keeps_inventing_scenes():
    chor = SlowChoreographer()
    engine = make(chor, auto=True)
    run_until(engine, lambda: sum(1 for e in engine.events if e.get("t_depart") is not None) >= 2)
    assert len(chor.calls) >= 2


def test_http_protocol():
    show = LiveShow(SlowChoreographer(), LIMITS, backend="fake", model="fake", log=lambda _m: None)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(show))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    show.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def get(path):
        with urllib.request.urlopen(base + path, timeout=5) as r:
            return r.read()

    def post(path, obj):
        req = urllib.request.Request(base + path, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read())

    def frame():
        raw = get("/api/frame")
        (n,) = struct.unpack_from("<I", raw, 0)
        assert (4 + n) % 4 == 0
        meta = json.loads(raw[4:4 + n])
        nd = LIMITS.n_drones
        pos = np.frombuffer(raw, dtype="<f4", count=nd * 3, offset=4 + n).reshape(nd, 3)
        rgb = np.frombuffer(raw, dtype=np.uint8, count=nd * 3, offset=4 + n + nd * 12).reshape(nd, 3)
        assert len(raw) == 4 + n + nd * 15
        return meta, pos, rgb

    try:
        cfg = json.loads(get("/api/config"))
        assert cfg["n_drones"] == 60 and cfg["limits"]["fence_max"] == [80.0, 40.0, 120.0] and cfg["backend"] == "fake"
        meta, pos, rgb = frame()
        assert meta["state"] == "ground" and meta["scene"] is None and meta["min_sep"] is None
        assert np.allclose(pos[:, 2], 0.0) and rgb.max() == 0

        assert post("/api/prompt", {"text": "make a heart"}) == {"ok": True}
        deadline = time.time() + 60
        while time.time() < deadline:
            meta, pos, rgb = frame()
            if meta["state"] == "hold":
                break
            time.sleep(0.05)
        assert meta["state"] == "hold" and meta["scene"]["responds_to"] == "make a heart"
        assert pos[:, 2].max() > 20 and rgb.max() > 100 and meta["min_sep"] >= LIMITS.min_separation - 0.05

        log = json.loads(get("/api/log?since=0"))
        assert [e["i"] for e in log] == list(range(len(log))) and log[0] == {**log[0], "kind": "prompt", "text": "make a heart"}
        assert json.loads(get(f"/api/log?since={len(log)}")) == []
        assert post("/api/auto", {"on": True})["auto"] is True
        assert post("/api/land", {}) == {"ok": True}
        try:
            post("/api/prompt", {"text": "   "})
            raise AssertionError("empty prompt should be refused")
        except urllib.error.HTTPError as e:
            assert e.code == 400
    finally:
        show.stop()
        server.shutdown()
        server.server_close()


# ------------------------------------------------------------------ show mode

from swarmshow.llm import Completion  # noqa: E402
from swarmshow.showmode import design_show  # noqa: E402
from swarmshow.types import OutlineItem, ShowOutline  # noqa: E402


class ShowChoreographer(SlowChoreographer):
    """Also writes storyboards: an outline of the first `n` demo scenes, then each scene on request."""

    def __init__(self, n=3, think_s=0.02, break_scene=None):
        super().__init__(think_s)
        self.n = n
        self.break_scene = break_scene
        self.scene_calls = []

    def outline(self, brief, duration_s, n_scenes=None):
        items = [OutlineItem(name=s.name, picture=s.caption, mood="test", hold_s=4, transition_style="morph")
                 for s in self.scenes[: self.n]]
        return Completion(ShowOutline(title="Test Show", items=items), self.think_s, "", {}, "fake")

    def scene_for(self, outline, index, brief):
        self.scene_calls.append(index)
        time.sleep(self.think_s)
        if index == self.break_scene:
            return SceneResult(self.scenes[index].model_copy(update={"parts": []}), self.think_s, "", {}, "fake")
        return SceneResult(self.scenes[index].model_copy(update={"hold_s": 4.0}), self.think_s, "", {}, "fake")


def test_design_show_checks_every_scene_and_drops_what_cannot_fly():
    chor = ShowChoreographer(n=4, break_scene=2)
    seen = []
    plan = design_show(chor, "a test show", 120, LIMITS, on_change=lambda p: seen.append(p.status))
    assert plan.status == "flying" and plan.title == "Test Show"
    assert sorted(chor.scene_calls) == [0, 1, 2, 3]
    assert [it.status for it in plan.items] == ["ready", "ready", "dropped", "ready"]
    assert "refused on the ground" in plan.items[2].notes[0]
    for it in (plan.items[0], plan.items[1], plan.items[3]):
        assert it.flight_s > 0 and it.clearance >= LIMITS.min_separation and it.formation is not None
    assert plan.estimate_s > sum(it.flight_s + it.hold_s for it in plan.items if it.status == "ready")
    assert seen[0] == "outlining" and "designing" in seen and "checking" in seen and seen[-1] == "flying"
    assert [i for i, _s, _f in plan.ready_scenes()] == [0, 1, 3]
    spec = plan.to_spec()
    assert len(spec["scenes"]) == 3 and spec["title"] == "Test Show"


def test_design_show_reports_failure():
    class NoOutline(ShowChoreographer):
        def outline(self, brief, duration_s, n_scenes=None):
            return Completion(None, 0.0, "network error", {}, "fake")

    plan = design_show(NoOutline(), "x", 60, LIMITS)
    assert plan.status == "failed" and "network error" in plan.error


def test_engine_flies_the_storyboard_in_order_then_lands():
    chor = ShowChoreographer(n=3)
    plan = design_show(chor, "a test show", 90, LIMITS)
    engine = make(chor)
    statuses = {}
    ended = []
    engine.load_show(plan.ready_scenes(), lambda i, st: statuses.__setitem__(i, st), lambda: ended.append(True))
    worst = run_until(engine, lambda: engine.state == "ground" and engine.k > 50 and not engine.show_active and bool(ended))
    flown = [e for e in engine.events if e.get("t_depart") is not None and e["kind"] == "scene"]
    assert [e["name"] for e in flown] == [s.name for s in chor.scenes[:3]]
    assert all(e["source"] == "storyboard" for e in flown) and chor.calls == []  # no live model calls were needed
    assert statuses == {0: "flown", 1: "flown", 2: "flown"}
    assert engine.events[-1]["kind"] == "landing" and not engine.airborne
    assert worst >= LIMITS.min_separation - 1e-3


def test_request_during_a_show_cuts_in_and_the_show_resumes():
    chor = ShowChoreographer(n=3)
    plan = design_show(chor, "a test show", 90, LIMITS)
    engine = make(chor)
    engine.load_show(plan.ready_scenes())
    run_until(engine, lambda: engine.state == "transition")  # scene 1 of the show is on its way
    engine.submit_prompt("a quick star")
    run_until(engine, lambda: engine.state == "ground" and not engine.show_active and engine.k > 50)
    flown = [e for e in engine.events if e.get("t_depart") is not None and e["kind"] == "scene"]
    sources = [e["source"] for e in flown]
    assert sources.count("storyboard") == 3 and sources.count("fake") == 1
    assert [e["name"] for e in flown if e["source"] == "storyboard"] == [s.name for s in chor.scenes[:3]]
    assert flown[1]["source"] == "fake" and flown[1]["responds_to"] == "a quick star"


def test_show_over_http():
    chor = ShowChoreographer(n=2, think_s=0.05)
    show = LiveShow(chor, LIMITS, backend="fake", model="fake", log=lambda _m: None)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(show))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    show.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def get(path):
        with urllib.request.urlopen(base + path, timeout=5) as r:
            return json.loads(r.read())

    def post(path, obj):
        req = urllib.request.Request(base + path, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read())

    try:
        idle = get("/api/show")
        assert idle["status"] == "idle" and idle["items"] == []
        assert post("/api/show", {"brief": "a test show", "duration_s": 60}) == {"ok": True}
        versions, statuses = [], set()
        deadline = time.time() + 30
        while time.time() < deadline:
            s = get("/api/show")
            versions.append(s["version"])
            statuses.add(s["status"])
            if s["status"] == "flying" and any(it["status"] == "flying" for it in s["items"]):
                break
            time.sleep(0.02)
        assert s["status"] == "flying" and s["title"] == "Test Show" and len(s["items"]) == 2
        assert versions == sorted(versions) and versions[-1] > idle["version"]
        assert s["estimate_s"] > 0 and all(it["clearance"] >= LIMITS.min_separation for it in s["items"])
        kinds = [e["kind"] for e in get("/api/log?since=0")]
        assert "show" in kinds and "scene" in kinds
        assert post("/api/show/cancel", {}) == {"ok": True}
        time.sleep(0.3)
        assert get("/api/show")["status"] == "finished"
        try:
            post("/api/show", {"brief": " "})
            raise AssertionError("empty brief should be refused")
        except urllib.error.HTTPError as e:
            assert e.code == 400
    finally:
        show.stop()
        server.shutdown()
        server.server_close()
