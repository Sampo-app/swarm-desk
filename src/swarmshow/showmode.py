"""Show mode: one brief -> storyboard -> detailed scenes -> ground safety check.

`design_show` asks the model for an outline, writes every scene in parallel, then
flies the whole show on paper: each scene is laid out, each transition planned and
each motion verified exactly as it will be in the air. Nothing here moves a drone.
The checked scenes are then handed to the engine, which re-plans every transition
from where the swarm really is.
"""

from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .geom import ground_grid
from .llm import scenes_for_brief
from .planner import plan_hold
from .shapes import build_formation
from .types import Formation, Limits, PlanError, Scene, SceneError, ShowOutline

try:  # transition styles arrive with the planner's styled entry point
    from .planner import plan_styled_transition as _plan
except ImportError:  # pragma: no cover
    from .planner import plan_transition as _plan_plain

    def _plan(start, target, limits, requested_s, style="morph", center=None):
        return _plan_plain(start, target, limits, requested_s)

RAMP_ALLOWANCE_S = 3.0  # coming to rest before each departure
MIN_HOLD_S = 4.0  # a picture held for less than this does not register with a crowd
MAX_PARALLEL = 6


class Cancelled(Exception):
    pass


@dataclass
class ShowItem:
    name: str
    picture: str
    mood: str
    transition_style: str
    hold_s: float | None = None
    status: str = "outline"  # outline | designing | ready | flying | flown | dropped
    flight_s: float | None = None
    clearance: float | None = None
    notes: list[str] = field(default_factory=list)
    scene: Scene | None = None
    formation: Formation | None = None

    def public(self) -> dict:
        return {
            "name": self.name, "picture": self.picture, "mood": self.mood,
            "transition_style": self.transition_style, "status": self.status,
            "flight_s": self.flight_s, "hold_s": self.hold_s, "clearance": self.clearance,
            "notes": list(self.notes),
        }


@dataclass
class ShowPlan:
    brief: str
    duration_s: float
    title: str = ""
    status: str = "outlining"  # outlining | designing | checking | flying | finished | failed | idle
    items: list[ShowItem] = field(default_factory=list)
    estimate_s: float | None = None
    error: str = ""
    model: str = ""
    latency: dict = field(default_factory=dict)  # seconds: outline, scenes (wall), check
    started: float = field(default_factory=time.perf_counter)
    finished: float | None = None  # perf_counter when designing ended
    version: int = 0

    def touch(self) -> None:
        self.version += 1

    def public(self) -> dict:
        end = self.finished if self.finished is not None else time.perf_counter()
        return {
            "version": self.version, "status": self.status, "brief": self.brief, "title": self.title,
            "duration_s": self.duration_s, "estimate_s": self.estimate_s,
            "elapsed_s": round(end - self.started, 1), "error": self.error,
            "items": [it.public() for it in self.items],
        }

    def ready_scenes(self) -> list[tuple[int, Scene, Formation]]:
        return [(i, it.scene, it.formation) for i, it in enumerate(self.items) if it.status == "ready"]

    def to_spec(self) -> dict:
        """A show file that `swarmshow run --mode scripted` can fly and record."""
        scenes = [it.scene.model_dump() for it in self.items if it.scene is not None and it.status != "dropped"]
        return {"title": self.title, "brief": self.brief, "duration_s": float(self.estimate_s or self.duration_s),
                "prompts": [], "scenes": scenes}

    def save(self, folder: str | Path = "shows/designed") -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^a-z0-9]+", "-", (self.title or self.brief).lower()).strip("-")[:48] or "show"
        path = folder / f"{slug}.json"
        path.write_text(json.dumps(self.to_spec(), indent=2))
        return path


def precheck(plan: ShowPlan, limits: Limits, start: np.ndarray | None = None, seed: int = 0,
             on_change: Callable[[], None] = lambda: None, cancel: threading.Event | None = None) -> None:
    """Fly the show on paper. Fills flight time, clearance and notes per item; drops what cannot fly."""
    pos = ground_grid(limits) if start is None else np.asarray(start, dtype=np.float64)
    total = 0.0
    for item in plan.items:
        if cancel is not None and cancel.is_set():
            raise Cancelled
        if item.scene is None:
            continue
        scene = item.scene
        try:
            formation = build_formation(scene, limits, seed)
            tr = _plan(pos, formation.positions, limits, float(np.clip(scene.transition_s, 2.0, 40.0)),
                       scene.transition_style, pos.mean(axis=0))
        except (SceneError, PlanError) as e:
            item.status = "dropped"
            item.notes.append(f"refused on the ground: {e}")
            on_change()
            continue
        hold = plan_hold(tr.goal, formation.center, scene.motion, limits)
        item.formation = formation
        item.flight_s = round(float(tr.duration), 1)
        item.hold_s = round(float(np.clip(scene.hold_s, 3.0, 30.0)), 1)
        item.clearance = round(float(tr.min_clearance), 2)
        item.notes = list(formation.notes) + list(tr.notes) + list(hold.notes)
        flown_style = getattr(tr, "style", scene.transition_style)
        if flown_style != scene.transition_style:
            item.transition_style = flown_style
        item.status = "ready"
        total += tr.duration + item.hold_s + RAMP_ALLOWANCE_S
        pos = tr.goal
        on_change()
    ready = [it for it in plan.items if it.status == "ready"]
    if ready:
        landing = _plan(pos, ground_grid(limits), limits, 12.0, "morph", None)
        fixed = sum(it.flight_s + RAMP_ALLOWANCE_S for it in ready) + landing.duration
        holds = sum(it.hold_s for it in ready)
        room = plan.duration_s - fixed
        if holds > room:
            # flight times are physics; only the holds can give. Shrink them toward the asked length.
            factor = max(room, MIN_HOLD_S * len(ready)) / holds
            for it in ready:
                it.hold_s = round(max(MIN_HOLD_S, it.hold_s * factor), 1)
                it.scene = it.scene.model_copy(update={"hold_s": it.hold_s})
        plan.estimate_s = round(fixed + sum(it.hold_s for it in ready), 1)


def design_show(chor, brief: str, duration_s: float, limits: Limits, start: np.ndarray | None = None,
                on_change: Callable[[ShowPlan], None] = lambda _p: None, cancel: threading.Event | None = None,
                seed: int = 0, plan: ShowPlan | None = None) -> ShowPlan:
    """Blocking. `on_change(plan)` fires after every visible change so a UI can follow along.

    The returned plan has status "flying" when at least one scene passed the check (ready to hand
    to the engine) and "failed" otherwise, with `error` saying why.
    """
    plan = plan or ShowPlan(brief=brief, duration_s=float(duration_s))
    cancel = cancel or threading.Event()

    def changed() -> None:
        plan.touch()
        on_change(plan)

    def fail(reason: str) -> ShowPlan:
        plan.status, plan.error, plan.finished = "failed", reason, time.perf_counter()
        changed()
        return plan

    try:
        changed()
        t0 = time.perf_counter()
        done = chor.outline(brief, duration_s, scenes_for_brief(brief, duration_s))
        plan.latency["outline"] = round(time.perf_counter() - t0, 1)
        if cancel.is_set():
            raise Cancelled
        outline: ShowOutline | None = done.value
        if outline is None or not outline.items:
            return fail(f"the model gave no storyboard: {done.error or 'empty outline'}")
        plan.model = done.model
        plan.title = outline.title
        plan.items = [ShowItem(it.name, it.picture, it.mood, it.transition_style, float(it.hold_s), "designing")
                      for it in outline.items[:12]]
        plan.status = "designing"
        changed()

        t0 = time.perf_counter()

        def write(i: int) -> None:
            if cancel.is_set():
                return
            result = chor.scene_for(outline, i, brief)
            if result.scene is None:
                result = chor.scene_for(outline, i, brief) if not cancel.is_set() else result  # one retry
            item = plan.items[i]
            if result.scene is None:
                item.status = "dropped"
                item.notes.append(f"the model could not write this scene: {result.error}")
            else:
                item.scene = result.scene
                item.status = "ready"
            changed()

        with ThreadPoolExecutor(max_workers=min(MAX_PARALLEL, len(plan.items))) as pool:
            list(pool.map(write, range(len(plan.items))))
        plan.latency["scenes"] = round(time.perf_counter() - t0, 1)
        if cancel.is_set():
            raise Cancelled
        if not any(it.scene is not None for it in plan.items):
            return fail("the model could not write any of the scenes")

        plan.status = "checking"
        for it in plan.items:
            if it.scene is not None:
                it.status = "designing"  # shown as not yet cleared until the ground check passes it
        changed()
        t0 = time.perf_counter()
        precheck(plan, limits, start, seed, changed, cancel)
        plan.latency["check"] = round(time.perf_counter() - t0, 1)
        if not any(it.status == "ready" for it in plan.items):
            return fail("no scene passed the safety check on the ground")
        plan.status, plan.finished = "flying", time.perf_counter()
        changed()
        return plan
    except Cancelled:
        return fail("cancelled")
    except Exception as e:  # a broken model call must not take the server down
        return fail(f"designer crashed: {type(e).__name__}: {e}")
