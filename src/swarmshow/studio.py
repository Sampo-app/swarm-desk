"""Studio: a show as a set of lettered revisions the director steers by writing notes. Library: the
shows a person has made, each its own Studio, like the conversations in a chat app.

Draft: one brief -> storyboard -> cues -> ground check -> the whole show flown in simulation,
so it can be played and scrubbed. Redline: a director's note -> the model plans operations on
the cue sheet -> changed cues are redrawn -> everything is checked and flown again -> a new
revision. Earlier revisions stay available.

Protocol and page behaviour: docs/STUDIO.md.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime

import numpy as np
from scipy.spatial import cKDTree

from .engine import EngineConfig, ShowEngine, ShowSpec
from .export_skyc import skyc_bytes
from .llm import ScriptedChoreographer, drones_for_brief
from .metrics import compute_metrics
from .planner import plan_hold
from .shapes import SceneError, build_formation
from .showmode import MAX_PARALLEL, ShowItem, ShowPlan, design_show, precheck
from .types import EditOp, EditPlan, Formation, Limits, Recording, Scene, SimParams

PREVIEW_HZ = 10.0
FLEET_MIN, FLEET_MAX = 50, 1000  # what a note or a brief may ask for; the airspace is sized for about this many


class Busy(RuntimeError):
    pass


@dataclass
class Cue:
    name: str
    picture: str
    mood: str
    style: str
    scene: Scene | None = None
    formation: Formation | None = None
    status: str = "ready"  # drafting | ready | dropped
    changed: bool = False
    caption: str = ""
    notes: list[str] = field(default_factory=list)
    flight_s: float | None = None
    hold_s: float | None = None
    clearance: float | None = None
    t_depart: float | None = None
    t_arrive: float | None = None
    t_leave: float | None = None

    def public(self, n: int) -> dict:
        return {
            "n": n, "name": self.name, "caption": self.caption, "picture": self.picture, "mood": self.mood,
            "style": self.style, "status": self.status, "changed": self.changed,
            "t_depart": _r2(self.t_depart), "t_arrive": _r2(self.t_arrive), "t_leave": _r2(self.t_leave),
            "flight_s": self.flight_s, "hold_s": self.hold_s, "clearance": self.clearance, "notes": list(self.notes),
        }


@dataclass
class Preview:
    id: str
    hz: float
    pos: np.ndarray  # (F, N, 3) float32
    rgb: np.ndarray  # (F, N, 3) uint8
    sep: np.ndarray  # (F,) float32, NaN on the ground
    scenes: list[Scene] = field(default_factory=list)  # what was flown, in order: flying these again gives the same show


@dataclass
class Revision:
    letter: str
    title: str
    brief: str
    asked_s: float
    cues: list[Cue]
    length_s: float | None = None
    safety: dict | None = None
    landing: dict | None = None
    preview: Preview | None = None
    n_drones: int = 0  # the fleet this version is built for; 0 = the studio's own


def _r2(x: float | None) -> float | None:
    return None if x is None else round(float(x), 2)


def _letter(i: int) -> str:
    return chr(ord("A") + i) if i < 26 else f"A{i - 25}"


def _mmss(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


_TROUBLE = ("fence", "parked", "dropped", "holding still", "size clamped", " got ")
_REFIT_STEPS = 8


def _trouble(scene: Scene, limits: Limits) -> set[str]:
    """What the builder and the hold check had to give up to fly this picture, without the numbers."""
    try:
        formation = build_formation(scene, limits)
    except SceneError as e:
        return {f"refused: {e}"}
    hold = plan_hold(formation.positions, formation.center, scene.motion, limits)
    return {re.sub(r"\d+(?:\.\d+)?", "#", n) for n in [*formation.notes, *hold.notes] if any(w in n for w in _TROUBLE)}


def _scaled(scene: Scene, k: float, centred: bool = False) -> Scene:
    """The same picture k times the size, grown about its own middle so it stays where it was in the sky.

    `centred` also moves that middle to the middle of the airspace (sideways and in height), where there is most room.
    """
    total = sum(max(p.weight, 0.0) for p in scene.parts) or 1.0
    mid = [sum(max(p.weight, 0.0) * (list(p.center) + [0.0] * 3)[a] for p in scene.parts) / total for a in range(3)]
    to = [0.0, mid[1], 0.0] if centred else mid
    parts = [p.model_copy(update={"size": p.size * k,
                                  "center": [to[a] + ((list(p.center) + [0.0] * 3)[a] - mid[a]) * k for a in range(3)]})
             for p in scene.parts]
    return scene.model_copy(update={"parts": parts})


def refit_scene(scene: Scene, old: Limits, new: Limits) -> tuple[Scene, float]:
    """The same picture for another fleet size. Returns (scene, how many times larger it is drawn).

    Drones keep the same spacing whatever their number, so twice the drones draw the same picture
    sqrt(2) times as large. Where that would leave the airspace or cost the scene its motion, the
    picture grows less and its strokes get thicker instead.
    """
    full = (new.n_drones / max(old.n_drones, 1)) ** 0.5
    if abs(full - 1.0) < 1e-9:
        return scene, 1.0
    before = _trouble(scene, old)
    for step in range(_REFIT_STEPS):
        k = full ** (1.0 - step / _REFIT_STEPS)
        for centred in (False, True):  # where it was first; in the middle of the airspace if that is what it takes
            fitted = _scaled(scene, k, centred)
            if _trouble(fitted, new) <= before:
                return fitted, k
    return scene, 1.0  # same size: the builder draws the extra drones as thicker strokes


def fly_scenes(scenes: list[Scene], limits: Limits, sim_params: SimParams, seed: int) -> Recording:
    """Fly a fixed list of scenes from take-off to landing in simulation. Same inputs, same flight."""
    spec = ShowSpec(brief="", duration_s=float("inf"), scenes=[])
    engine = ShowEngine(spec, ScriptedChoreographer(list(scenes)), limits, sim_params, EngineConfig(seed=seed, live=False))
    return engine.run()


def fly_on_paper(cues: list[Cue], asked_s: float, limits: Limits, sim_params: SimParams, seed: int, preview_id: str,
                 fit: bool = True) -> tuple[float, dict, dict, Preview]:
    """Check the cues, then fly the whole show in simulation. Fills each cue's timing in place.

    Returns (length_s, safety, landing, preview). Cues that cannot fly are marked dropped.
    """
    plan = ShowPlan(brief="", duration_s=asked_s if fit else 1e9)
    plan.items = [ShowItem(c.name, c.picture, c.mood, c.style, None, "ready", scene=c.scene) for c in cues]
    for it in plan.items:
        if it.scene is None:
            it.status = "dropped"
    precheck(plan, limits, None, seed)
    for cue, it in zip(cues, plan.items):
        cue.status = "ready" if it.status == "ready" else "dropped"
        cue.scene, cue.formation = it.scene, it.formation
        cue.notes = list(it.notes)
        cue.t_depart = cue.t_arrive = cue.t_leave = cue.flight_s = cue.clearance = None
        cue.hold_s = it.hold_s
        if cue.scene is not None:
            cue.caption = cue.scene.caption
    flying = [c for c in cues if c.status == "ready"]
    if not flying:
        raise ValueError("no scene passed the safety check")

    scenes = [c.scene for c in flying]
    rec = fly_scenes(scenes, limits, sim_params, seed)
    flown = [e for e in rec.events if e.get("kind") == "scene" and e.get("t_depart") is not None]
    landing_ev = next((e for e in rec.events if e.get("kind") == "landing"), None)
    refused = [e for e in rec.events if e.get("kind") == "scene" and e.get("rejected")]
    by_scene = iter(flown)
    refused_names = {e.get("name") for e in refused}
    for cue in flying:
        if cue.scene.name in refused_names and not any(e["name"] == cue.scene.name for e in flown):
            cue.status = "dropped"
            cue.notes.append("refused in flight simulation")
            continue
        e = next(by_scene, None)
        if e is None:
            cue.status = "dropped"
            continue
        cue.t_depart, cue.t_arrive = float(e["t_depart"]), float(e["t_arrive"])
        cue.flight_s = round(float(e["transition_s"]), 1)
        cue.clearance = round(float(e["min_clearance"]), 2)
        cue.style = e.get("transition_style") or cue.style
        cue.notes = list(e.get("notes") or [])
        cue.t_leave = float(e["t_leave"]) if e.get("t_leave") is not None else None
    timed = [c for c in cues if c.t_depart is not None]
    for a, b in zip(timed, timed[1:]):
        a.t_leave = a.t_leave if a.t_leave is not None else b.t_depart
    landing = None
    if landing_ev is not None:
        landing = {"t_depart": _r2(landing_ev["t_depart"]), "t_arrive": _r2(landing_ev["t_arrive"])}
        if timed and timed[-1].t_leave is None:
            timed[-1].t_leave = landing["t_depart"]

    step = max(1, int(round(rec.fps / PREVIEW_HZ)))
    pos = np.ascontiguousarray(rec.pos[::step], dtype=np.float32)
    rgb = np.ascontiguousarray(rec.rgb[::step], dtype=np.uint8)
    sep = np.full(len(pos), np.nan, dtype=np.float32)
    for i, frame in enumerate(pos):
        if frame[:, 2].max() > 0.5:
            f64 = frame.astype(np.float64)
            sep[i] = cKDTree(f64).query(f64, k=2)[0][:, 1].min()
    m = compute_metrics(rec, limits)
    safety = {
        "floor": limits.min_separation,
        "min_sep": round(float(m["min_separation_actual"]), 2) if m.get("min_separation_actual") is not None else None,
        "min_sep_t": _r2(m.get("min_separation_actual_t")),
        "frames_below": m.get("frames_below_min_actual"),
        "max_speed": round(float(m["max_speed_ref"]), 2) if m.get("max_speed_ref") is not None else None,
        "max_accel": round(float(m["max_accel_ref"]), 2) if m.get("max_accel_ref") is not None else None,
    }
    length = float(landing["t_arrive"]) if landing else float(rec.t[-1])
    return length, safety, landing, Preview(preview_id, rec.fps / step, pos, rgb, sep, scenes)


def edit_message(rev: Revision, chat: list[dict], text: str, target: int | None, fleet: int = 0) -> str:
    n = len(rev.cues)
    lines = [
        "You are revising a designed show with its director. They write a note; you decide what changes in the list of scenes.",
        "",
        f'Show "{rev.title}" (version {rev.letter}). Brief: {rev.brief}',
        f"Asked length {rev.asked_s:.0f} s" + (f"; this version runs {rev.length_s:.0f} s." if rev.length_s else "."),
        f"The fleet: {fleet} drones." if fleet else "",
        "",
        "The scenes, in order:",
    ]
    for i, c in enumerate(rev.cues, 1):
        if c.status == "dropped":
            lines.append(f'Scene {i} "{c.name}": {c.picture} DROPPED by the planner: {"; ".join(c.notes) or "could not fly"}')
            continue
        timing = f"{c.flight_s:.0f} s flight, holds {c.hold_s:.0f} s" if c.flight_s is not None else "not flown yet"
        notes = f" Planner: {'; '.join(c.notes)}" if c.notes else ""
        lines.append(f'Scene {i} "{c.name}": {c.picture} Mood: {c.mood}. Arrives by {c.style}, {timing}.{notes}')
    if rev.safety and rev.safety.get("min_sep") is not None:
        lines.append(f"Closest pair of drones over the show: {rev.safety['min_sep']} m (floor {rev.safety['floor']} m).")
    earlier = [m for m in chat if m["who"] in ("director", "claude")][-6:]
    if earlier:
        lines += ["", "Earlier in this session:"]
        lines += [f"  {'director' if m['who'] == 'director' else 'you'}: {m['text']}" for m in earlier]
    aim = f', aimed at scene {target} "{rev.cues[target - 1].name}"' if target and 1 <= target <= n else ""
    lines += [
        "",
        f'The director\'s new note{aim}: "{text}"',
        "",
        "Scene numbers in your operations always refer to the list above, whatever the order of your operations. "
        f"For insert and move, {n + 1} means the end. Use as few operations as the note needs and leave scenes the director "
        "did not mention alone. A note about the whole show (its colours, pace or mood) usually means rewriting every scene "
        "with that instruction. An instruction must stand on its own: say completely what the scene should now show. "
        "If the note is only a question, answer it in `reply` and return no operations. "
        f"If the director asks for a different number of drones, set `drones` to that number (from {FLEET_MIN} to {FLEET_MAX}; "
        "say so in `reply` if they asked for a number outside that): every scene is rebuilt for the new fleet with the same "
        "pictures scaled to suit, so it needs no operations of its own. Otherwise set `drones` to 0. "
        "The director is not a drone specialist: write `reply` in plain words, and refer to scenes by number and name "
        '(\"scene 3, the comet\").',
    ]
    return "\n".join(lines)


def scene_message(rev: Revision, instruction: str, current: Cue | None, name: str, before: Cue | None, after: Cue | None) -> str:
    lines = [f'You are drawing one scene of the show "{rev.title}" for its director. Brief: {rev.brief}', "", "The scenes, for context:"]
    lines += [f'  Scene {i} "{c.name}": {c.picture}' for i, c in enumerate(rev.cues, 1)]
    lines.append("")
    if current is not None and current.scene is not None:
        lines += [
            f'Redraw the scene "{current.name}". As it is now, as a Scene:',
            json.dumps(current.scene.model_dump(), separators=(",", ":")),
        ]
        if current.notes:
            lines.append(f"What the planner changed when it flew: {'; '.join(current.notes)}")
        lines += [
            f"The director's instruction: {instruction}",
            "Return the complete revised Scene. Change what the instruction asks for and keep the rest as it is, "
            "including the name unless the subject of the picture changed. Leave responds_to empty.",
        ]
    else:
        where = []
        if before is not None:
            where.append(f'after "{before.name}"')
        if after is not None:
            where.append(f'before "{after.name}"')
        lines += [
            f'Write a new scene named "{name}" to go {" and ".join(where) or "into the show"}.',
            f"What it should show: {instruction}",
            "Return the complete Scene. Place and size it with its neighbours in mind. Leave responds_to empty.",
        ]
    return "\n".join(lines)


class Studio:
    def __init__(self, choreographer, limits: Limits = Limits(), sim_params: SimParams = SimParams(), seed: int = 0,
                 session_path: str | Path | None = None, sid: str = ""):
        self.id = sid or uuid.uuid4().hex[:10]
        self.created = time.time()
        self.updated = self.created
        self._saved_title, self._saved_brief = "", ""  # shown while a saved show is being opened
        self.session_path = Path(session_path) if session_path else None
        self.chor = choreographer
        self.limits = limits
        self.sim_params = sim_params
        self.seed = seed
        self.revisions: list[Revision] = []
        self.current = -1
        self.chat: list[dict] = []
        self.status = "empty"  # empty | drafting | revising | restoring | ready | failed
        self.busy = ""
        self.error = ""
        self.version = 0
        self.flying = False
        self.flying_cue: int | None = None
        self._lock = threading.RLock()
        self._export_lock = threading.Lock()  # one export at a time: each one flies the show again
        self._skyc: tuple[str, bytes] | None = None  # (preview id, file) of the last export
        self._job_started = 0.0
        self._draft_plan: ShowPlan | None = None
        self._draft_n = 0  # the fleet of the show being drafted
        self._preview_n = 0

    # ----------------------------------------------------------------- state

    def _touch(self) -> None:
        with self._lock:
            self.version += 1

    def _say(self, who: str, text: str, **extra) -> None:
        with self._lock:
            self.chat.append({"who": who, "text": text, "at": datetime.now().strftime("%H:%M"), **extra})
            self.version += 1

    def _set_busy(self, text: str) -> None:
        self.busy = text
        self._touch()

    @property
    def rev(self) -> Revision | None:
        return self.revisions[self.current] if 0 <= self.current < len(self.revisions) else None

    def fleet(self, rev: Revision | None = None) -> Limits:
        """The limits a version is built for: the studio's, with that version's number of drones."""
        rev = rev if rev is not None else self.rev
        n = rev.n_drones if rev is not None and rev.n_drones else self.limits.n_drones
        return self.limits if n == self.limits.n_drones else replace(self.limits, n_drones=n)

    def _writer(self, limits: Limits):
        """The model, briefed for this fleet: its instructions quote the number of drones and what they can draw."""
        brief = getattr(self.chor, "for_fleet", None)
        return brief(limits) if brief is not None else self.chor

    def working(self) -> bool:
        return self.status in ("drafting", "revising", "restoring")

    def summary(self) -> dict:
        """One line of the list of shows."""
        with self._lock:
            rev = self.rev
            plan = self._draft_plan if self.status == "drafting" else None
            if plan is not None and not self.revisions:
                title, brief, scenes = plan.title, plan.brief, len(plan.items)
            elif rev is not None:
                title, brief, scenes = rev.title, rev.brief, sum(c.status != "dropped" for c in rev.cues)
            else:
                title, brief, scenes = self._saved_title, self._saved_brief, 0
            return {"id": self.id, "title": title, "brief": brief, "scenes": scenes, "versions": len(self.revisions),
                    "updated": round(self.updated, 1), "status": self.status}

    def state(self) -> dict:
        with self._lock:
            rev = self.rev
            drafting = self.status == "drafting" and self._draft_plan is not None
            if drafting:
                plan = self._draft_plan
                cues = [
                    Cue(it.name, it.picture, it.mood, it.transition_style,
                        status={"ready": "ready", "dropped": "dropped"}.get(it.status, "drafting"), notes=list(it.notes)).public(i)
                    for i, it in enumerate(plan.items, 1)
                ]
                title, brief, asked = plan.title, plan.brief, plan.duration_s
            elif rev is not None:
                cues = [c.public(i) for i, c in enumerate(rev.cues, 1)]
                title, brief, asked = rev.title, rev.brief, rev.asked_s
            else:
                cues, title, brief, asked = [], self._saved_title, self._saved_brief, None
            shown = None if drafting else rev
            pv = shown.preview if shown else None
            return {
                "id": self.id,
                "version": self.version,
                "status": self.status,
                "busy": self.busy,
                "busy_s": round(time.perf_counter() - self._job_started, 1) if self.working() else 0.0,
                "error": self.error,
                "title": title, "brief": brief, "asked_s": asked,
                "length_s": round(shown.length_s, 1) if shown and shown.length_s else None,
                "n_drones": self.fleet(shown).n_drones if shown else (self._draft_n if drafting and self._draft_n else self.limits.n_drones),
                "rev": {"index": self.current, "letter": rev.letter, "count": len(self.revisions)} if rev and not drafting else None,
                "safety": shown.safety if shown else None,
                "cues": cues,
                "landing": shown.landing if shown else None,
                "preview": {"id": pv.id, "hz": pv.hz, "n_frames": int(len(pv.pos)), "n_drones": int(pv.pos.shape[1])} if pv else None,
                "chat": list(self.chat),
                "flying": self.flying,
            }

    def preview_bytes(self, preview_id: str, which: str) -> bytes | None:
        with self._lock:
            pv = next((r.preview for r in self.revisions if r.preview is not None and r.preview.id == preview_id), None)
        if pv is None:
            return None
        arr = {"pos": pv.pos.astype("<f4", copy=False), "rgb": pv.rgb, "sep": pv.sep.astype("<f4", copy=False)}.get(which)
        return arr.tobytes() if arr is not None else None

    def export_skyc(self) -> tuple[str, bytes] | None:
        """The version on screen as a Skybrush show file: (file name, content). None when there is nothing to export.

        The preview keeps only what the page draws, so the show is flown again here to get every drone's planned path.
        """
        with self._lock:
            rev = self.rev
            if rev is None or rev.preview is None or not rev.preview.scenes or self.working():
                return None
            pv, title, letter = rev.preview, rev.title or "show", rev.letter
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:48] or "show"
        name = f"{slug}-{letter}.skyc"
        with self._export_lock:
            if self._skyc is None or self._skyc[0] != pv.id:
                limits = self.fleet(rev)
                rec = fly_scenes(pv.scenes, limits, self.sim_params, self.seed)
                self._skyc = (pv.id, skyc_bytes(rec, limits, title=f"{title} (version {letter})"))
            return name, self._skyc[1]

    def select(self, index: int) -> bool:
        with self._lock:
            if self.working() or not (0 <= index < len(self.revisions)):
                return False
            self.current = index
            self.version += 1
        self.save(touch=False)  # looking at an older version is not a change to the show
        return True

    # ----------------------------------------------------------- persistence

    def save(self, touch: bool = True) -> None:
        """Write the session (scenes, not trajectories) so a restart can bring it back."""
        if touch:
            self.updated = time.time()
        if self.session_path is None:
            return
        with self._lock:
            data = {
                "id": self.id, "created": self.created, "updated": self.updated,
                "current": self.current,
                "chat": self.chat,
                "revisions": [
                    {"letter": r.letter, "title": r.title, "brief": r.brief, "asked_s": r.asked_s,
                     "n_drones": r.n_drones or self.limits.n_drones,
                     "cues": [{"name": c.name, "picture": c.picture, "mood": c.mood, "style": c.style, "changed": c.changed,
                               "scene": c.scene.model_dump() if c.scene is not None else None} for c in r.cues]}
                    for r in self.revisions
                ],
            }
        try:
            self.session_path.parent.mkdir(parents=True, exist_ok=True)
            self.session_path.write_text(json.dumps(data))
        except OSError:
            pass

    def restore(self) -> bool:
        """Start re-flying a saved session in the background. Returns whether there was one."""
        if self.session_path is None or not self.session_path.is_file():
            return False
        try:
            data = json.loads(self.session_path.read_text())
            saved = [
                Revision(r["letter"], r["title"], r["brief"], float(r["asked_s"]), [
                    Cue(c["name"], c["picture"], c["mood"], c["style"], Scene.model_validate(c["scene"]) if c["scene"] else None,
                        changed=bool(c.get("changed"))) for c in r["cues"]], n_drones=int(r.get("n_drones") or 0))
                for r in data["revisions"]
            ]
        except (ValueError, KeyError, TypeError):
            return False
        if not saved:
            return False
        shown = saved[min(max(int(data.get("current", len(saved) - 1)), 0), len(saved) - 1)]
        self._saved_title, self._saved_brief = shown.title, shown.brief
        self.created = float(data.get("created") or self.created)
        self.updated = float(data.get("updated") or self.session_path.stat().st_mtime)

        def work() -> None:
            try:
                done: list[Revision] = []
                for k, rev in enumerate(saved, 1):
                    self._set_busy(f"opening the show: flying version {rev.letter} in simulation ({k} of {len(saved)})")
                    marked = [c.changed for c in rev.cues]
                    rev.length_s, rev.safety, rev.landing, rev.preview = fly_on_paper(
                        rev.cues, rev.asked_s, self.fleet(rev), self.sim_params, self.seed, self._next_preview_id(), fit=False)
                    for c, was in zip(rev.cues, marked):
                        c.changed = was
                    done.append(rev)
                with self._lock:
                    self.revisions = done
                    self.current = min(max(int(data.get("current", len(done) - 1)), 0), len(done) - 1)
                    self.chat = list(data.get("chat", []))
                    self.status, self.busy = "ready", ""
                    self.version += 1
            except Exception as e:
                with self._lock:
                    self.status, self.busy, self.error = "failed", "", f"could not open this show: {e}"
                    self.version += 1

        self._start("restoring", "opening the show", work)
        return True

    # ------------------------------------------------------------------ jobs

    def _start(self, status: str, busy: str, work) -> None:
        with self._lock:
            if self.working():
                raise Busy("a job is already running")
            self.status, self.busy, self.error = status, busy, ""
            self._job_started = time.perf_counter()
            self.version += 1
        threading.Thread(target=work, daemon=True).start()

    def _next_preview_id(self) -> str:
        self._preview_n += 1
        return f"{self.id}-p{self._preview_n}"  # unique across shows: the page caches previews by id

    def _finish_revision(self, rev: Revision, fit: bool) -> None:
        """`fit` squeezes holds toward the asked length: right for a first draft, wrong once the
        director has started setting things by hand."""
        length, safety, landing, preview = fly_on_paper(rev.cues, rev.asked_s, self.fleet(rev), self.sim_params, self.seed,
                                                         self._next_preview_id(), fit)
        rev.length_s, rev.safety, rev.landing, rev.preview = length, safety, landing, preview
        with self._lock:
            self.revisions.append(rev)
            self.current = len(self.revisions) - 1
            self.version += 1
        sep = f" · closest gap {safety['min_sep']:.2f} m" if safety.get("min_sep") is not None else ""
        self._say("rev", f"{_mmss(length)}{sep}", rev=rev.letter)
        self.save()

    def draft(self, brief: str, duration_s: float) -> None:
        def work() -> None:
            try:
                plan = ShowPlan(brief=brief, duration_s=float(duration_s))
                asked = drones_for_brief(brief)  # "with 1000 drones" in the brief sets the fleet
                n = min(max(asked, FLEET_MIN), FLEET_MAX) if asked else self.limits.n_drones
                limits = self.limits if n == self.limits.n_drones else replace(self.limits, n_drones=n)
                with self._lock:
                    self._draft_plan, self._draft_n = plan, n

                def on_change(p: ShowPlan) -> None:
                    done = sum(it.scene is not None or it.status == "dropped" for it in p.items)
                    self.busy = {"outlining": "writing the storyboard", "designing": f"designing the scenes: {done} of {len(p.items)} done",
                                 "checking": "checking every scene for safety"}.get(p.status, self.busy)
                    self._touch()

                design_show(self._writer(limits), brief, duration_s, limits, None, on_change, seed=self.seed, plan=plan)
                if plan.status == "failed":
                    raise ValueError(plan.error)
                cues = [Cue(it.name, it.picture, it.mood, it.transition_style, it.scene, status="ready" if it.scene else "dropped",
                            notes=list(it.notes)) for it in plan.items]
                self._set_busy("flying the whole show in simulation")
                with self._lock:
                    self.revisions, self.current, self.chat = [], -1, []
                    self.flying, self.flying_cue = False, None
                self._say("system", f'Drafted from the brief: "{brief}"')
                if asked and asked != n:
                    self._say("system", f"The brief asked for {asked:,} drones. This airspace takes {FLEET_MIN} to {FLEET_MAX:,}, so the show uses {n:,}.")
                self._finish_revision(Revision("A", plan.title, brief, float(duration_s), cues, n_drones=n), fit=True)
                with self._lock:
                    self._draft_plan = None
                    self.status, self.busy = "ready", ""
                    self.version += 1
            except Exception as e:
                with self._lock:
                    self._draft_plan = None
                    self.error = str(e) or type(e).__name__
                    self.status = "ready" if self.revisions else "failed"
                    self.busy = ""
                    self.version += 1
                if self.revisions:
                    self._say("system", f"The new draft failed: {self.error}. The previous show is still here.")

        self._start("drafting", "writing the storyboard", work)

    def redline(self, text: str, target: int | None = None) -> None:
        base = self.rev
        if base is None:
            raise ValueError("there is no show to revise")
        if target is not None and not (1 <= target <= len(base.cues)):
            target = None

        def work() -> None:
            try:
                self._say("director", text, target=target)
                fleet = self.fleet(base)
                done = self._writer(fleet).plan_edit(edit_message(base, self.chat[:-1], text, target, fleet.n_drones))
                plan: EditPlan | None = done.value
                if plan is None:
                    raise ValueError(f"the model did not answer: {done.error}")
                asked = int(plan.drones or 0)
                n_new = min(max(asked, FLEET_MIN), FLEET_MAX) if asked > 0 else fleet.n_drones
                out_of_range = (f"The fleet here can be {FLEET_MIN} to {FLEET_MAX:,} drones: the airspace has no room for more."
                                if asked > 0 and asked != n_new else "")
                if not plan.ops and n_new == fleet.n_drones:
                    self._say("claude", plan.reply, changes=[])
                    if out_of_range:
                        self._say("system", out_of_range)
                    self.save()
                else:
                    cues, changes = self._apply(base, plan.ops)
                    if not any(c.scene is not None for c in cues):
                        raise ValueError("the change left no scene to fly")
                    if n_new != fleet.n_drones:
                        self._set_busy(f"rebuilding every scene for {n_new:,} drones")
                        changes[:0] = self._refleet(cues, fleet, replace(self.limits, n_drones=n_new))
                    self._set_busy("checking the new version and flying it in simulation")
                    rev = Revision(_letter(len(self.revisions)), plan.title or base.title, base.brief, base.asked_s, cues, n_drones=n_new)
                    reply_at = len(self.chat)
                    self._say("claude", plan.reply, changes=changes)
                    try:
                        self._finish_revision(rev, fit=False)
                    except Exception:
                        with self._lock:
                            del self.chat[reply_at:]
                        raise
                    dropped = [f"scene {i} {c.name}" for i, c in enumerate(rev.cues, 1) if c.status == "dropped"]
                    if dropped:
                        self._say("system", "Left out because it could not be flown safely: " + ", ".join(dropped))
                    if out_of_range:
                        self._say("system", out_of_range)
                with self._lock:
                    self.status, self.busy = "ready", ""
                    self.version += 1
            except Exception as e:
                with self._lock:
                    self.status, self.busy = "ready", ""
                    self.error = str(e) or type(e).__name__
                    self.version += 1
                self._say("system", f"That note could not be applied: {self.error}. Nothing was changed.")

        self._start("revising", "reading your note", work)

    def _refleet(self, cues: list[Cue], old: Limits, new: Limits) -> list[str]:
        """Rebuild every scene for another number of drones, in place. Returns the lines for the change list."""
        full = (new.n_drones / max(old.n_drones, 1)) ** 0.5

        def size(k: float) -> str:
            pct = round(abs(k - 1.0) * 100)
            return "the same size" if pct == 0 else f"{pct}% {'larger' if k > 1 else 'smaller'}"

        lines = [f"Fleet: {old.n_drones:,} to {new.n_drones:,} drones. Same pictures, drawn {size(full)}"]
        for i, cue in enumerate(cues, 1):
            if cue.scene is None:
                continue
            cue.scene, k = refit_scene(cue.scene, old, new)
            cue.formation = None
            if round(abs(k - 1.0) * 100) != round(abs(full - 1.0) * 100):
                lines.append(f"Scene {i} · {cue.name}: drawn {size(k)}, the most that fits the airspace")
        return lines

    def _apply(self, base: Revision, ops: list[EditOp]) -> tuple[list[Cue], list[str]]:
        """Apply operations to a copy of the cue list. Cue numbers refer to the base revision."""
        writer = self._writer(self.fleet(base))
        n = len(base.cues)
        order: list[object] = list(range(1, n + 1))  # original cue numbers, plus new-cue markers
        cues: dict[object, Cue] = {
            i: Cue(c.name, c.picture, c.mood, c.style, c.scene, None, "ready", False, c.caption) for i, c in enumerate(base.cues, 1)
        }
        to_write: list[tuple[object, str, Cue | None, str]] = []  # key, instruction, current cue, name
        changes: list[str] = []
        new_n = 0

        def place(key: object, before: int) -> None:
            if key in order:
                order.remove(key)
            if before in order:
                order.insert(order.index(before), key)
            else:
                order.append(key)

        for op in ops:
            i = op.index
            if op.op == "insert":
                new_n += 1
                key = f"new{new_n}"
                cues[key] = Cue(op.name or "New scene", op.instruction, "", "morph", None, changed=True)
                place(key, i)
                to_write.append((key, op.instruction, None, op.name or "New scene"))
                changes.append(f'New scene: {op.name or "New scene"}')
                continue
            if i not in cues or i not in order:
                continue
            cue = cues[i]
            if op.op == "delete":
                order.remove(i)
                changes.append(f"Scene {i} · {cue.name}: removed")
            elif op.op == "move":
                place(i, op.to_index)
                cue.changed = True
                changes.append(f"Scene {i} · {cue.name}: moved")
            elif op.op == "retime" and cue.scene is not None and op.hold_s > 0:
                cue.scene = cue.scene.model_copy(update={"hold_s": float(op.hold_s)})
                cue.changed = True
                changes.append(f"Scene {i} · {cue.name}: now holds {op.hold_s:.0f} s")
            elif op.op == "restyle" and cue.scene is not None and op.transition_style:
                cue.scene = cue.scene.model_copy(update={"transition_style": op.transition_style})
                cue.style = op.transition_style
                cue.changed = True
                changes.append(f"Scene {i} · {cue.name}: now arrives by {op.transition_style}")
            elif op.op == "rewrite":
                to_write.append((i, op.instruction, base.cues[i - 1], cue.name))
                cue.changed = True
                changes.append(f"Scene {i} · {cue.name}: redrawn")

        if to_write:
            self._set_busy(f"redrawing {len(to_write)} scene{'s' if len(to_write) != 1 else ''}")

            def write(job) -> None:
                key, instruction, current, name = job
                pos = order.index(key) if key in order else -1
                before = cues[order[pos - 1]] if pos > 0 else None
                after = cues[order[pos + 1]] if 0 <= pos < len(order) - 1 else None
                msg = scene_message(base, instruction, current, name, before, after)
                result = writer.write_scene(msg)
                if result.scene is None:
                    result = writer.write_scene(msg)  # one retry
                cue = cues[key]
                if result.scene is None:
                    if current is None:
                        cue.status, cue.notes = "dropped", [f"the model could not write this scene: {result.error}"]
                    cue.changed = current is None  # a failed redraw keeps the old picture
                    return
                scene = result.scene
                if current is not None and current.scene is not None:
                    # a redraw changes the picture; timing and arrival have their own operations
                    scene = scene.model_copy(update={"hold_s": current.scene.hold_s, "transition_style": current.scene.transition_style})
                cue.scene = scene
                cue.name, cue.caption, cue.style = scene.name, scene.caption, scene.transition_style
                cue.picture = instruction if current is None else f"{current.picture} Revised: {instruction}"

            with ThreadPoolExecutor(max_workers=min(MAX_PARALLEL, len(to_write))) as pool:
                list(pool.map(write, to_write))
        return [cues[k] for k in order], changes

    # ------------------------------------------------------------------- fly

    def flight_items(self) -> list[tuple[int, Scene, Formation]]:
        rev = self.rev
        if rev is None:
            return []
        return [(i, c.scene, c.formation) for i, c in enumerate(rev.cues, 1)
                if c.status == "ready" and c.scene is not None and c.formation is not None]


# ---------------------------------------------------------------------- library


def _saved_summary(path: Path) -> dict | None:
    """The list line of a show on disk, without flying it."""
    try:
        data = json.loads(path.read_text())
        revs = data["revisions"]
        rev = revs[min(max(int(data.get("current", len(revs) - 1)), 0), len(revs) - 1)]
        return {"id": str(data.get("id") or path.stem), "title": rev["title"], "brief": rev["brief"],
                "scenes": sum(c.get("scene") is not None for c in rev["cues"]), "versions": len(revs),
                "updated": round(float(data.get("updated") or path.stat().st_mtime), 1), "status": "saved"}
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


class Library:
    """Every show is its own Studio with its own versions and conversation; one of them is open.

    A new show never replaces an old one. Shows are kept as one JSON file each in `folder` and are
    flown in simulation again (a few seconds per version) the first time they are opened after a
    restart; after that, switching is instant.
    """

    def __init__(self, choreographer, limits: Limits = Limits(), sim_params: SimParams = SimParams(), seed: int = 0,
                 folder: str | Path | None = None, legacy: str | Path | None = None):
        self.chor, self.limits, self.sim_params, self.seed = choreographer, limits, sim_params, seed
        self.folder = Path(folder) if folder else None
        self._lock = threading.RLock()
        self._bump = 0  # keeps version() rising when a show leaves memory
        self.studios: dict[str, Studio] = {}  # shows in memory
        self.saved: dict[str, dict] = {}  # list lines of the shows found on disk at start-up
        self._import_legacy(Path(legacy) if legacy else None)
        if self.folder is not None and self.folder.is_dir():
            for path in self.folder.glob("*.json"):
                line = _saved_summary(path)
                if line is not None:
                    self.saved[line["id"]] = {**line, "path": path}
        self.current = self._make()
        if self.saved:
            self.open(max(self.saved.values(), key=lambda line: line["updated"])["id"])

    def _import_legacy(self, legacy: Path | None) -> None:
        """Before there was a library there was one session file: bring it in as the first show."""
        if legacy is None or self.folder is None or not legacy.is_file():
            return
        try:
            data = json.loads(legacy.read_text())
            sid = str(data.get("id") or uuid.uuid4().hex[:10])
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder / f"{sid}.json").write_text(json.dumps({**data, "id": sid, "updated": legacy.stat().st_mtime}))
            legacy.rename(legacy.with_name(legacy.name + ".imported"))
        except (OSError, ValueError):
            pass

    def _make(self, sid: str = "", path: Path | None = None) -> Studio:
        sid = sid or uuid.uuid4().hex[:10]
        if path is None and self.folder is not None:
            path = self.folder / f"{sid}.json"
        studio = Studio(self.chor, self.limits, self.sim_params, self.seed, session_path=path, sid=sid)
        self.studios[sid] = studio
        return studio

    def _listed(self, studio: Studio) -> bool:
        return bool(studio.revisions) or studio.working()

    def _prune(self) -> None:
        """A new show nobody described is not a show: forget it when the person moves on."""
        for sid, studio in list(self.studios.items()):
            if studio is not self.current and not self._listed(studio):
                self._bump += studio.version + 1
                del self.studios[sid]

    def version(self) -> int:
        with self._lock:
            return self._bump + sum(st.version for st in self.studios.values())

    def shows(self) -> list[dict]:
        with self._lock:
            live = {sid: st for sid, st in self.studios.items() if self._listed(st)}
            lines = [st.summary() for st in live.values()]
            lines += [{k: v for k, v in line.items() if k != "path"} for sid, line in self.saved.items() if sid not in live]
        return sorted(lines, key=lambda line: -line["updated"])

    def new(self) -> Studio:
        """An empty show becomes the open one. If the open one is already empty, it stays."""
        with self._lock:
            if self._listed(self.current):
                self.current = self._make()
                self._bump += 1
                self._prune()
            return self.current

    def open(self, sid: str) -> bool:
        with self._lock:
            if sid in self.studios and self._listed(self.studios[sid]):
                studio = self.studios[sid]
            elif sid in self.saved:  # on disk: fly it again in the background
                studio = self._make(sid, self.saved[sid]["path"])
                if not studio.restore():
                    del self.studios[sid]
                    return False
            else:
                return False
            self.current = studio
            self._bump += 1
            self._prune()
            return True

    def delete(self, sid: str) -> bool:
        """Remove a show for good. Refused while it is being worked on or flown."""
        with self._lock:
            studio = self.studios.get(sid)
            if studio is None and sid not in self.saved:
                return False
            if studio is not None and (studio.working() or studio.flying):
                return False
            path = studio.session_path if studio is not None else self.saved[sid]["path"]
            if studio is not None:
                self._bump += studio.version
                del self.studios[sid]
            self.saved.pop(sid, None)
            self._bump += 1
            try:
                if path is not None:
                    Path(path).unlink(missing_ok=True)
            except OSError:
                pass
            if studio is self.current:
                rest = self.shows()
                self.current = self._make()
                if rest:
                    self.open(rest[0]["id"])
            return True

    def preview_bytes(self, preview_id: str, which: str) -> bytes | None:
        with self._lock:
            studios = list(self.studios.values())
        for studio in studios:
            data = studio.preview_bytes(preview_id, which)
            if data is not None:
                return data
        return None
