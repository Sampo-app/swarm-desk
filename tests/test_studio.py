"""Studio: drafts, the simulated preview, director's notes, revisions. Library: one studio per show."""

import io
import json
import threading
import time
import urllib.request
import zipfile
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from swarmshow.live_server import LiveShow, make_handler
import swarmshow.studio as studio_module
from swarmshow.llm import Completion, drones_for_brief
from swarmshow.shapes import build_formation
from swarmshow.studio import Busy, Library, Studio, refit_scene
from swarmshow.types import EditOp, EditPlan, Limits, OutlineItem, Scene, SceneResult, ShowOutline

DEMO = json.loads((Path(__file__).parents[1] / "shows" / "demo.json").read_text())
LIMITS = replace(Limits(), n_drones=60)


def op(kind, index, **kw):
    base = dict(op=kind, index=index, to_index=0, name="", instruction="", hold_s=0.0, transition_style="")
    return EditOp(**{**base, **kw})


class Writer:
    """Stands in for the model: drafts from the demo scenes and answers notes with scripted edit plans."""

    name = "fake"

    def __init__(self, n=3):
        self.scenes = [Scene.model_validate(s).model_copy(update={"hold_s": 4.0}) for s in DEMO["scenes"]]
        self.n = n
        self.next_plan: EditPlan | None = None
        self.edit_messages: list[str] = []
        self.scene_messages: list[str] = []
        self.fail_edit = False

    def outline(self, brief, duration_s, n_scenes=None):
        items = [OutlineItem(name=s.name, picture=s.caption, mood="test", hold_s=4, transition_style="morph") for s in self.scenes[: self.n]]
        return Completion(ShowOutline(title="Test Show", items=items), 0.01, "", {}, "fake")

    def scene_for(self, outline, index, brief):
        return SceneResult(self.scenes[index], 0.01, "", {}, "fake")

    def plan_edit(self, message):
        self.edit_messages.append(message)
        if self.fail_edit:
            return Completion(None, 0.01, "network error", {}, "fake")
        return Completion(self.next_plan, 0.01, "", {}, "fake")

    def write_scene(self, message):
        self.scene_messages.append(message)
        scene = self.scenes[5].model_copy(update={"name": "Rewritten", "caption": "a new picture"})
        return SceneResult(scene, 0.01, "", {}, "fake")


def wait(studio, timeout=60):
    end = time.time() + timeout
    while studio.working():
        assert time.time() < end, f"job did not finish; busy={studio.busy}"
        time.sleep(0.01)


@pytest.fixture(scope="module")
def drafted():
    writer = Writer()
    studio = Studio(writer, LIMITS)
    assert studio.state()["status"] == "empty"
    studio.draft("a test show", 90)
    with pytest.raises(Busy):
        studio.draft("another", 90)
    wait(studio)
    return studio, writer


def test_draft_gives_revision_a_with_a_timed_cue_sheet_and_preview(drafted):
    studio, _ = drafted
    s = studio.state()
    assert s["status"] == "ready" and s["title"] == "Test Show" and s["rev"] == {"index": 0, "letter": "A", "count": 1}
    cues = s["cues"]
    assert [c["n"] for c in cues] == [1, 2, 3] and all(c["status"] == "ready" and not c["changed"] for c in cues)
    for a, b in zip(cues, cues[1:]):
        assert a["t_depart"] < a["t_arrive"] <= a["t_leave"] <= b["t_depart"] + 1e-6
    assert cues[-1]["t_leave"] <= s["landing"]["t_depart"] + 1e-6 < s["landing"]["t_arrive"]
    assert s["length_s"] == pytest.approx(s["landing"]["t_arrive"], abs=0.11)
    assert s["safety"]["min_sep"] >= LIMITS.min_separation - 0.01 and s["safety"]["frames_below"] == 0
    assert all(c["clearance"] >= LIMITS.min_separation for c in cues)

    pv = s["preview"]
    assert pv["hz"] == 10 and pv["n_drones"] == 60 and pv["n_frames"] == pytest.approx(s["length_s"] * 10, abs=25)
    pos = np.frombuffer(studio.preview_bytes(pv["id"], "pos"), dtype="<f4").reshape(pv["n_frames"], 60, 3)
    rgb = np.frombuffer(studio.preview_bytes(pv["id"], "rgb"), dtype=np.uint8).reshape(pv["n_frames"], 60, 3)
    sep = np.frombuffer(studio.preview_bytes(pv["id"], "sep"), dtype="<f4")
    assert len(sep) == pv["n_frames"] and np.isnan(sep[0]) and np.nanmin(sep) == pytest.approx(s["safety"]["min_sep"], abs=0.02)
    assert pos[0][:, 2].max() == 0.0 and abs(pos[-1][:, 2]).max() < 0.1  # starts and ends on the ground
    mid = int(cues[1]["t_arrive"] * 10) + 10
    assert pos[mid][:, 2].min() > 5 and rgb[mid].max() > 100  # in the air and lit while holding cue 2
    assert studio.preview_bytes("nope", "pos") is None and studio.preview_bytes(pv["id"], "other") is None
    assert [m["who"] for m in s["chat"]] == ["system", "rev"] and s["chat"][-1]["rev"] == "A"


def test_export_gives_the_version_on_screen_as_a_skybrush_file(drafted):
    studio, _ = drafted
    s = studio.state()
    name, data = studio.export_skyc()
    assert name == f"test-show-{s['rev']['letter']}.skyc"
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        show = json.loads(z.read("show.json"))
    drones = show["swarm"]["drones"]
    assert show["version"] == 1 and len(drones) == 60 and s["rev"]["letter"] in show["meta"]["title"]
    ready = [c for c in s["cues"] if c["status"] == "ready"]
    marks = show["settings"]["cues"]["items"]
    assert [m["name"] for m in marks][:len(ready)] == [c["name"] for c in ready]
    assert [m["time"] for m in marks][:len(ready)] == pytest.approx([c["t_depart"] for c in ready], abs=0.06)

    # the file is the flight the preview shows: same length, on the ground at both ends, same picture while a scene holds
    pv = s["preview"]
    pos = np.frombuffer(studio.preview_bytes(pv["id"], "pos"), dtype="<f4").reshape(pv["n_frames"], 60, 3)
    t_hold = (ready[1]["t_arrive"] + ready[1]["t_leave"]) / 2
    for i in (0, 17, 59):
        pts = drones[i]["settings"]["trajectory"]["points"]
        tk, pk = np.array([q[0] for q in pts]), np.array([q[1] for q in pts])
        assert tk[-1] == pytest.approx(s["length_s"], abs=1.5) and pk[0][2] == 0.0 and abs(pk[-1][2]) < 0.05
        at = np.array([np.interp(t_hold, tk, pk[:, a]) for a in range(3)])  # Skybrush axes: (y, -x, z) of ours
        ours = pos[int(round(t_hold * 10)), i]
        assert np.linalg.norm(at - [ours[1], -ours[0], ours[2]]) < 0.5  # planned path against the simulated drone
    assert studio.export_skyc()[1] is data  # the second export of the same version does not fly the show again
    assert Studio(Writer(), LIMITS).export_skyc() is None  # nothing designed, nothing to export


def test_question_gets_an_answer_and_no_revision(drafted):
    studio, writer = drafted
    writer.next_plan = EditPlan(reply="The planner slowed the spin to stay inside 3 m/s^2.", title="", ops=[])
    before = len(studio.revisions)
    studio.redline("why is the spin slow?", target=1)
    wait(studio)
    s = studio.state()
    assert len(studio.revisions) == before and s["status"] == "ready"
    assert [m["who"] for m in s["chat"][-2:]] == ["director", "claude"] and s["chat"][-2]["target"] == 1
    assert 'aimed at scene 1 "Awakening"' in writer.edit_messages[-1] and "why is the spin slow?" in writer.edit_messages[-1]


def test_rewrite_makes_a_new_revision_and_marks_only_that_cue(drafted):
    studio, writer = drafted
    writer.next_plan = EditPlan(reply="Redrew the second cue.", title="", ops=[op("rewrite", 2, instruction="a big gold star")])
    studio.redline("make cue 2 a star", target=2)
    wait(studio)
    s = studio.state()
    assert s["rev"]["letter"] == "B" and s["rev"]["count"] == 2
    assert [c["changed"] for c in s["cues"]] == [False, True, False]
    assert s["cues"][1]["name"] == "Rewritten" and s["cues"][1]["caption"] == "a new picture"
    assert "a big gold star" in writer.scene_messages[-1] and '"name":"Ringed Planet"' in writer.scene_messages[-1]
    assert [m["who"] for m in s["chat"][-3:]] == ["director", "claude", "rev"]
    assert s["chat"][-2]["changes"] == ["Scene 2 · Ringed Planet: redrawn"] and s["chat"][-1]["rev"] == "B"
    assert s["preview"]["id"] != studio.revisions[0].preview.id  # a fresh simulated flight
    assert s["safety"]["frames_below"] == 0


def test_structural_edits_and_stepping_back(drafted):
    studio, writer = drafted
    names_b = [c.name for c in studio.rev.cues]
    writer.next_plan = EditPlan(reply="Reordered, retimed, restyled, added and removed.", title="New Title", ops=[
        op("move", 3, to_index=1), op("retime", 1, hold_s=9.0), op("restyle", 2, transition_style="blackout"),
        op("insert", 4, name="Finale", instruction="fireworks"), op("delete", 99),
    ])
    studio.redline("shake it up")
    wait(studio)
    s = studio.state()
    assert s["rev"]["letter"] == "C" and s["title"] == "New Title"
    assert [c["name"] for c in s["cues"]] == [names_b[2], names_b[0], names_b[1], "Rewritten"]
    assert s["cues"][1]["hold_s"] == pytest.approx(9.0, abs=0.01)
    assert s["cues"][2]["style"] == "blackout"
    assert [c["changed"] for c in s["cues"]] == [True, True, True, True]  # moved, retimed, restyled, new

    assert studio.select(0) and studio.state()["rev"]["letter"] == "A" and studio.state()["title"] == "Test Show"
    assert len(studio.state()["cues"]) == 3
    assert not studio.select(7)
    writer.next_plan = EditPlan(reply="Dropped the last cue.", title="", ops=[op("delete", 3)])
    studio.redline("lose the last one")  # a note on an old revision branches from it
    wait(studio)
    s = studio.state()
    assert s["rev"] == {"index": 3, "letter": "D", "count": 4} and len(s["cues"]) == 2


def test_failed_note_changes_nothing(drafted):
    studio, writer = drafted
    writer.fail_edit = True
    before = (len(studio.revisions), studio.current)
    studio.redline("anything")
    wait(studio)
    writer.fail_edit = False
    s = studio.state()
    assert (len(studio.revisions), studio.current) == before and s["status"] == "ready"
    assert s["chat"][-1]["who"] == "system" and "could not be applied" in s["chat"][-1]["text"]


def test_studio_over_http_and_fly():
    writer = Writer(n=2)
    show = LiveShow(writer, LIMITS, backend="fake", model="fake", log=lambda _m: None)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(show))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    show.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def get(path, raw=False):
        with urllib.request.urlopen(base + path, timeout=5) as r:
            return r.read() if raw else json.loads(r.read())

    def post(path, obj):
        req = urllib.request.Request(base + path, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        page = get("/", raw=True).lower()
        assert b"swarm show studio" in page and b'id="go"' in page and b'id="timeline"' in page
        assert get("/api/studio")["status"] == "empty"
        assert get("/api/studio/version")["live"] is False and get("/api/studio/version")["state"] == "ground"
        with pytest.raises(urllib.error.HTTPError) as nothing:
            get("/api/studio/export.skyc", raw=True)
        assert nothing.value.code == 409  # no show yet
        assert post("/api/studio/redline", {"text": "x"})[0] == 400  # nothing to revise yet
        assert post("/api/studio/draft", {"brief": ""})[0] == 400
        v0 = get("/api/studio/version")["version"]
        assert post("/api/studio/draft", {"brief": "a test show", "duration_s": 60}) == (200, {"ok": True})
        end = time.time() + 60
        while get("/api/studio")["status"] != "ready":
            assert time.time() < end
            time.sleep(0.05)
        s = get("/api/studio")
        assert s["version"] > v0 and len(s["cues"]) == 2 and s["preview"]["n_frames"] > 100
        pid, nf = s["preview"]["id"], s["preview"]["n_frames"]
        assert len(get(f"/api/studio/preview/{pid}/pos.bin", raw=True)) == nf * 60 * 12
        assert len(get(f"/api/studio/preview/{pid}/rgb.bin", raw=True)) == nf * 60 * 3
        assert len(get(f"/api/studio/preview/{pid}/sep.bin", raw=True)) == nf * 4

        writer.next_plan = EditPlan(reply="Done.", title="", ops=[op("retime", 1, hold_s=7.0)])
        assert post("/api/studio/redline", {"text": "hold the first longer", "target": 1})[0] == 200
        end = time.time() + 60
        while get("/api/studio")["rev"]["letter"] != "B" or get("/api/studio")["status"] != "ready":
            assert time.time() < end
            time.sleep(0.05)
        assert post("/api/studio/rev", {"index": 0})[0] == 200 and get("/api/studio")["rev"]["letter"] == "A"
        assert post("/api/studio/rev", {"index": 5})[0] == 400

        with urllib.request.urlopen(base + "/api/studio/export.skyc", timeout=30) as r:
            assert r.headers["Content-Disposition"] == 'attachment; filename="test-show-A.skyc"'
            with zipfile.ZipFile(io.BytesIO(r.read())) as z:
                assert len(json.loads(z.read("show.json"))["swarm"]["drones"]) == 60

        assert post("/api/studio/fly", {}) == (200, {"ok": True})
        with pytest.raises(urllib.error.HTTPError) as in_air:
            get("/api/studio/export.skyc", raw=True)
        assert in_air.value.code == 409  # the page shows the live flight now, not a version to export
        end = time.time() + 30
        assert get("/api/studio/version")["live"] is True  # true from the request on, before take-off: the page switches at once
        meta = {"cue": None}
        while meta["cue"] is None:
            assert time.time() < end
            raw = get("/api/frame", raw=True)
            n = int.from_bytes(raw[:4], "little")
            meta = json.loads(raw[4:4 + n])
            time.sleep(0.05)
        assert meta["cue"] == 1 and get("/api/studio")["flying"] is True
        # what the page needs to put the live show on its timeline
        assert meta["state"] == "transition" and 0.0 <= meta["u"] <= 1.0 and meta["held"] is None and meta["next_cue"] == 2
        assert get("/api/studio/version")["state"] == "transition"

        assert post("/api/land", {})[0] == 200
        end = time.time() + 90
        seen = set()
        while get("/api/studio/version")["live"]:
            assert time.time() < end
            raw = get("/api/frame", raw=True)
            seen.add(json.loads(raw[4:4 + int.from_bytes(raw[:4], "little")])["state"])
            time.sleep(0.05)
        assert "landing" in seen and get("/api/studio")["flying"] is False  # back on the ground: the page returns to the preview
    finally:
        show.stop()
        server.shutdown()
        server.server_close()


def test_session_survives_a_restart(tmp_path):
    path = tmp_path / "session.json"
    writer = Writer()
    first = Studio(writer, LIMITS, session_path=path)
    assert not first.restore()  # nothing saved yet
    first.draft("a test show", 90)
    wait(first)
    writer.next_plan = EditPlan(reply="Redrew the second cue.", title="", ops=[op("rewrite", 2, instruction="a star")])
    first.redline("make cue 2 a star", target=2)
    wait(first)
    assert first.select(0)
    before = first.state()

    second = Studio(Writer(), LIMITS, session_path=path)
    assert second.restore()
    wait(second)
    after = second.state()
    assert after["status"] == "ready" and after["rev"] == before["rev"] == {"index": 0, "letter": "A", "count": 2}
    assert [c["name"] for c in after["cues"]] == [c["name"] for c in before["cues"]]
    assert after["length_s"] == pytest.approx(before["length_s"], abs=0.2)
    assert [m["who"] for m in after["chat"]] == [m["who"] for m in before["chat"]]
    assert second.select(1) and [c["changed"] for c in second.state()["cues"]] == [False, True, False]
    assert second.state()["cues"][1]["hold_s"] == pytest.approx(first.revisions[0].cues[1].hold_s, abs=0.01)  # redraw kept the timing
    assert second.state()["preview"]["n_frames"] > 100


# ---------------------------------------------------------------------- fleet: the number of drones is the version's


def test_the_same_picture_is_refitted_for_another_fleet():
    scene = Scene.model_validate(DEMO["scenes"][0])
    more = replace(LIMITS, n_drones=240)
    bigger, k = refit_scene(scene, LIMITS, more)
    assert 1.0 <= k <= 2.0 + 1e-9  # four times the drones: at most twice the size
    built = build_formation(bigger, more)
    assert len(built.positions) == 240 and (built.part >= 0).sum() == (build_formation(scene, LIMITS).part >= 0).sum() * 4
    if k > 1.0:
        assert [p.size for p in bigger.parts] == pytest.approx([p.size * k for p in scene.parts])
    assert [(p.kind, p.color, p.weight) for p in bigger.parts] == [(p.kind, p.color, p.weight) for p in scene.parts]
    fewer, k = refit_scene(scene, LIMITS, replace(LIMITS, n_drones=30))
    assert k == pytest.approx(0.5 ** 0.5) and fewer.parts[0].size == pytest.approx(scene.parts[0].size * k)
    assert refit_scene(scene, LIMITS, LIMITS) == (scene, 1.0)

    # a picture that already fills the airspace cannot grow: the extra drones thicken it instead
    wide = scene.model_copy(update={"parts": [scene.parts[0].model_copy(update={"kind": "ring", "size": 150.0, "center": [0, 0, 0],
                                                                                    "tilt_deg": 0.0, "filled": False})]})
    _, k = refit_scene(wide, LIMITS, more)
    assert k < 1.2


def test_a_brief_can_name_the_fleet():
    assert drones_for_brief("a show about cats with 1,000 drones") == 1000
    assert drones_for_brief("use 750 drones and at least 8 scenes") == 750
    assert drones_for_brief("eight scenes about the sea") is None and drones_for_brief("at least 8 scenes") is None


def test_the_model_is_briefed_for_the_fleet_it_writes_for():
    from swarmshow.llm import ClaudeCodeChoreographer

    writer = ClaudeCodeChoreographer(Limits())
    bigger = writer.for_fleet(replace(Limits(), n_drones=1000))
    assert "1000 quadrotors" in bigger._system and "500 quadrotors" in writer._system and "1000 quadrotors" not in writer._system
    assert bigger.model == writer.model and writer.for_fleet(Limits()) is writer


def test_a_note_changes_the_number_of_drones(tmp_path, monkeypatch):
    monkeypatch.setattr(studio_module, "FLEET_MAX", 150)
    path = tmp_path / "session.json"
    writer = Writer()
    studio = Studio(writer, LIMITS, session_path=path)
    studio.draft("a test show", 90)
    wait(studio)
    a = studio.state()
    assert a["n_drones"] == 60 and a["preview"]["n_drones"] == 60

    writer.next_plan = EditPlan(reply="Rebuilding every scene for 120 drones.", title="", ops=[], drones=120)
    studio.redline("same show with 120 drones")
    wait(studio)
    b = studio.state()
    assert "The fleet: 60 drones." in writer.edit_messages[-1] and "from 50 to 150" in writer.edit_messages[-1]
    assert b["status"] == "ready" and b["rev"] == {"index": 1, "letter": "B", "count": 2}
    assert b["n_drones"] == 120 and b["preview"]["n_drones"] == 120
    assert [c["name"] for c in b["cues"]] == [c["name"] for c in a["cues"]] and all(c["status"] == "ready" for c in b["cues"])
    assert b["safety"]["min_sep"] >= LIMITS.min_separation - 0.01 and b["safety"]["frames_below"] == 0
    said = [m for m in b["chat"] if m["who"] == "claude"][-1]
    assert said["changes"][0].startswith("Fleet: 60 to 120 drones") and b["chat"][-1]["rev"] == "B"
    pos = np.frombuffer(studio.preview_bytes(b["preview"]["id"], "pos"), dtype="<f4")
    assert len(pos) == b["preview"]["n_frames"] * 120 * 3
    with zipfile.ZipFile(io.BytesIO(studio.export_skyc()[1])) as z:
        assert len(json.loads(z.read("show.json"))["swarm"]["drones"]) == 120
    assert len(studio.flight_items()[0][2].positions) == 120

    # the older version keeps its own fleet
    assert studio.select(0) and studio.state()["n_drones"] == 60 and studio.state()["preview"]["n_drones"] == 60
    assert studio.select(1)

    # more than the airspace takes: the most it takes, and the director is told
    writer.next_plan = EditPlan(reply="Going up to 5000.", title="", ops=[], drones=5000)
    studio.redline("now 5000 drones")
    wait(studio)
    c = studio.state()
    assert c["rev"]["letter"] == "C" and c["n_drones"] == 150 and "50 to 150 drones" in c["chat"][-1]["text"]

    # the same number again is no change
    writer.next_plan = EditPlan(reply="It already has 150.", title="", ops=[], drones=150)
    studio.redline("150 drones please")
    wait(studio)
    assert studio.state()["rev"]["count"] == 3 and studio.state()["chat"][-1]["text"] == "It already has 150."

    # a redraw in a version with another fleet keeps that fleet, and so does a restart
    writer.next_plan = EditPlan(reply="Redrew scene 2.", title="", ops=[op("rewrite", 2, instruction="a star")])
    studio.redline("make scene 2 a star", target=2)
    wait(studio)
    d = studio.state()
    assert d["rev"]["letter"] == "D" and d["n_drones"] == 150 and d["preview"]["n_drones"] == 150
    again = Studio(Writer(), LIMITS, session_path=path)
    assert again.restore()
    wait(again)
    assert [r.n_drones for r in again.revisions] == [60, 120, 150, 150]
    assert again.state()["n_drones"] == 150 and again.state()["preview"]["n_drones"] == 150


def test_a_brief_with_a_fleet_drafts_for_that_fleet():
    studio = Studio(Writer(n=2), LIMITS)
    studio.draft("a test show with 90 drones", 60)
    wait(studio)
    s = studio.state()
    assert s["status"] == "ready" and s["n_drones"] == 90 and s["preview"]["n_drones"] == 90


def test_flying_a_version_with_another_fleet_changes_the_swarm():
    writer = Writer(n=2)
    show = LiveShow(writer, LIMITS, backend="fake", model="fake", log=lambda _m: None)
    show.start()

    def frame():
        raw = show.latest
        n = int.from_bytes(raw[:4], "little")
        return json.loads(raw[4:4 + n]), (len(raw) - 4 - n) // 15

    def until(done, timeout=90):
        end = time.time() + timeout
        while not done():
            assert time.time() < end
            time.sleep(0.05)

    try:
        studio = show.studio
        studio.draft("a test show", 60)
        wait(studio)
        writer.next_plan = EditPlan(reply="Rebuilding for 120.", title="", ops=[], drones=120)
        studio.redline("120 drones")
        wait(studio)
        assert frame()[1] == 60 and show.engine.limits.n_drones == 60
        assert show.fly_studio()
        assert show.engine.limits.n_drones == 120
        until(lambda: frame()[0]["cue"] == 1)
        assert frame()[1] == 120
        show.engine.request_land()
        until(lambda: not show.live_state()["live"])

        assert studio.select(0) and show.fly_studio()  # back to the 60-drone version
        until(lambda: frame()[0]["cue"] == 1)
        assert frame()[1] == 60 and show.engine.limits.n_drones == 60
        show.engine.request_land()
        until(lambda: not show.live_state()["live"])
    finally:
        show.stop()


# ---------------------------------------------------------------------- library: one studio per show


def test_a_new_show_never_replaces_an_old_one(tmp_path):
    writer = Writer(n=2)
    lib = Library(writer, LIMITS, folder=tmp_path)
    first = lib.current
    assert lib.shows() == [] and first.state()["status"] == "empty"
    assert lib.new() is first  # an empty show is reused, as a blank chat is
    first.draft("the first show", 60)
    wait(first)
    writer.next_plan = EditPlan(reply="Done.", title="First, Revised", ops=[op("retime", 1, hold_s=7.0)])
    first.redline("hold the first longer")
    wait(first)
    v = lib.version()

    second = lib.new()
    assert second is not first and lib.current is second and lib.version() > v
    assert second.state()["status"] == "empty" and second.state()["chat"] == []
    assert [line["id"] for line in lib.shows()] == [first.id]  # the blank one is not listed until it is described
    second.draft("the second show", 60)
    wait(second)

    lines = lib.shows()
    assert [line["id"] for line in lines] == [second.id, first.id]  # newest first
    assert lines[1]["title"] == "First, Revised" and lines[1]["versions"] == 2 and lines[1]["scenes"] == 2
    assert lines[0]["versions"] == 1
    # each keeps its own versions and conversation, and previews never share an id
    assert len(first.revisions) == 2 and len(second.revisions) == 1
    assert [m["who"] for m in second.state()["chat"]] == ["system", "rev"]
    ids = [r.preview.id for st in (first, second) for r in st.revisions]
    assert len(set(ids)) == 3 and all(lib.preview_bytes(i, "sep") for i in ids)

    assert lib.open(first.id) and lib.current is first and first.state()["rev"]["letter"] == "B"
    assert not lib.open("nope")
    assert {p.stem for p in tmp_path.glob("*.json")} == {first.id, second.id}


def test_library_survives_a_restart_and_deletes(tmp_path):
    writer = Writer(n=2)
    lib = Library(writer, LIMITS, folder=tmp_path)
    a = lib.current
    a.draft("show a", 60)
    wait(a)
    b = lib.new()
    b.draft("show b", 60)
    wait(b)

    again = Library(Writer(n=2), LIMITS, folder=tmp_path)
    assert [line["id"] for line in again.shows()] == [b.id, a.id]
    assert again.current.id == b.id  # the newest one is opened, the other waits on disk
    assert set(again.studios) == {b.id} and next(line for line in again.shows() if line["id"] == a.id)["status"] == "saved"
    assert again.current.state()["title"] == "Test Show"  # known before the simulation has finished
    wait(again.current)
    assert again.current.state()["status"] == "ready" and again.current.state()["preview"]["n_frames"] > 100

    assert again.open(a.id) and again.current.id == a.id
    assert not again.delete(a.id)  # still being opened
    wait(again.current)
    assert again.current.state()["rev"] == {"index": 0, "letter": "A", "count": 1}

    v = again.version()
    assert again.delete(a.id) and again.version() > v
    assert again.current.id == b.id and [line["id"] for line in again.shows()] == [b.id]
    assert not (tmp_path / f"{a.id}.json").exists() and not again.delete(a.id)
    assert again.delete(b.id) and again.shows() == [] and again.current.state()["status"] == "empty"
    assert list(tmp_path.glob("*.json")) == []


def test_the_old_single_session_file_becomes_the_first_show(tmp_path):
    legacy = tmp_path / "studio_session.json"
    one = Studio(Writer(n=2), LIMITS, session_path=legacy)
    one.draft("made before there was a library", 60)
    wait(one)
    lib = Library(Writer(n=2), LIMITS, folder=tmp_path / "sessions", legacy=legacy)
    wait(lib.current)
    assert len(lib.shows()) == 1 and lib.current.state()["brief"] == "made before there was a library"
    assert not legacy.exists()  # imported once, not again on the next start
    assert len(Library(Writer(n=2), LIMITS, folder=tmp_path / "sessions", legacy=legacy).shows()) == 1


def test_shows_over_http(tmp_path):
    writer = Writer(n=2)
    show = LiveShow(writer, LIMITS, backend="fake", model="fake", log=lambda _m: None, sessions_dir=tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(show))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    show.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def get(path):
        with urllib.request.urlopen(base + path, timeout=5) as r:
            return json.loads(r.read())

    def post(path, obj):
        req = urllib.request.Request(base + path, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def ready():
        end = time.time() + 60
        while get("/api/studio")["status"] != "ready":
            assert time.time() < end
            time.sleep(0.05)
        return get("/api/studio")

    try:
        s0 = get("/api/studio")
        assert s0["shows"] == [] and s0["status"] == "empty"
        assert post("/api/studio/draft", {"brief": "show one", "duration_s": 60})[0] == 200
        one = ready()
        assert [line["id"] for line in one["shows"]] == [one["id"]] and one["version"] == get("/api/studio/version")["version"]

        status, made = post("/api/studio/new", {})
        assert status == 200 and made["id"] != one["id"]
        blank = get("/api/studio")
        assert blank["id"] == made["id"] and blank["status"] == "empty" and blank["cues"] == [] and blank["version"] > one["version"]
        assert [line["id"] for line in blank["shows"]] == [one["id"]]  # the first show is still there
        assert post("/api/studio/draft", {"brief": "show two", "duration_s": 60})[0] == 200
        two = ready()
        assert two["id"] == made["id"] and two["preview"]["id"] != one["preview"]["id"]
        assert [line["id"] for line in two["shows"]] == [two["id"], one["id"]]

        assert post("/api/studio/open", {"id": one["id"]}) == (200, {"ok": True})
        back = get("/api/studio")
        assert back["id"] == one["id"] and back["brief"] == "show one" and back["preview"]["id"] == one["preview"]["id"]
        assert post("/api/studio/open", {"id": "nope"})[0] == 404

        assert post("/api/studio/fly", {})[0] == 200  # in the air the open show is locked
        assert post("/api/studio/open", {"id": two["id"]})[0] == 409 and post("/api/studio/new", {})[0] == 409
        assert post("/api/studio/delete", {"id": two["id"]})[0] == 409
        assert post("/api/land", {})[0] == 200
        end = time.time() + 90
        while get("/api/studio/version")["live"]:
            assert time.time() < end
            time.sleep(0.05)

        assert post("/api/studio/delete", {"id": one["id"]}) == (200, {"ok": True})
        after = get("/api/studio")
        assert after["id"] == two["id"] and [line["id"] for line in after["shows"]] == [two["id"]]
        assert post("/api/studio/delete", {"id": one["id"]})[0] == 404
    finally:
        show.stop()
        server.shutdown()
        server.server_close()
