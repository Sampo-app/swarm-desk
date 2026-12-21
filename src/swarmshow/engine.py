"""The show loop: choreographer -> safety layer -> reference -> simulated swarm.

One state machine, two clocks.

Batch (`run()`): a virtual show clock. Each call to the choreographer blocks for its
real latency and the scene becomes available that many show-seconds after it was
requested, so a recording reflects true model latency and is repeatable.

Real time (`EngineConfig.realtime`, driven by `tick()` 20 times a second): the
choreographer and the heavier planning run in worker threads, and a scene becomes
available when its thread finishes.

While no usable scene is available, the swarm keeps flying the scene it has.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .geom import ground_grid, smoothstep
from .planner import HoldPlan, Transition, plan_hold, plan_transition

try:  # transition styles (burst, ripple, blackout) arrive with the planner's styled entry point
    from .planner import plan_styled_transition
except ImportError:  # pragma: no cover
    def plan_styled_transition(start, target, limits, requested_s, style="morph", center=None):
        return plan_transition(start, target, limits, requested_s)
from .shapes import build_formation
from .sim import SwarmSim
from .types import (
    Choreographer,
    Formation,
    LightFx,
    Limits,
    Motion,
    PlanError,
    Recording,
    Scene,
    SceneError,
    SceneResult,
    ShowContext,
    SimParams,
)


@dataclass
class ShowSpec:
    brief: str = "A night-sky show."
    duration_s: float = 120.0  # show clock at which the swarm heads home
    prompts: list[dict] = field(default_factory=list)  # [{"t": 30.0, "text": "..."}]
    scenes: list[dict] = field(default_factory=list)  # used by the scripted choreographer

    @classmethod
    def load(cls, path: str | Path) -> "ShowSpec":
        d = json.loads(Path(path).read_text())
        return cls(
            brief=d.get("brief", cls.brief),
            duration_s=float(d.get("duration_s", cls.duration_s)),
            prompts=list(d.get("prompts", [])),
            scenes=list(d.get("scenes", [])),
        )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EngineConfig:
    fps: float = 20.0
    seed: int = 0
    live: bool = True  # False = preprogrammed: prompts are shown but cannot change the show
    preempt_on_prompt: bool = True  # a new audience request replaces a scene that has not departed
    landing_s: float = 12.0
    min_hold_s: float = 3.0
    max_hold_s: float = 30.0
    max_failures: int = 3  # consecutive unusable answers before the show ends early
    tail_s: float = 1.5
    overrun_cap_s: float = 180.0  # hard stop this long after duration_s, whatever happens
    realtime: bool = False  # choreographer and hold planning run in threads; drive with tick()
    interactive: bool = False  # open-ended session: never lands by itself, a request after landing takes off again
    auto_continue: bool = True  # the model keeps writing scenes without being asked


def preflight(limits: Limits, sim_params: SimParams) -> tuple[Limits, list[str], bool]:
    """Wind check before take-off: returns (limits to plan with, notes, go).

    The vehicle can pull `a_max * accel_authority`. Wind takes `drag * wind speed` of that,
    using mean wind plus two standard deviations of gust, and 0.5 m/s^2 is kept for the
    tracking controller. What is left is the most the choreography may ask for. Below
    1 m/s^2 the swarm cannot both fly a show and hold position: no-go.
    """
    from dataclasses import replace

    wind = float(np.linalg.norm(sim_params.wind_mean)) + 2.0 * float(sim_params.gust_sigma)
    authority = limits.a_max * sim_params.accel_authority
    available = authority - sim_params.drag * wind - 0.5
    notes: list[str] = []
    if available < 1.0:
        notes.append(
            f"no-go: wind allowance {wind:.1f} m/s leaves {max(available, 0.0):.1f} m/s^2 of the vehicle's "
            f"{authority:.1f} m/s^2 for the show; at least 1.0 m/s^2 is needed"
        )
        return limits, notes, False
    if available < limits.a_max:
        notes.append(
            f"wind allowance {wind:.1f} m/s: planned acceleration reduced from {limits.a_max:.1f} to {available:.2f} m/s^2"
        )
        limits = replace(limits, a_max=round(available, 2))
    return limits, notes, True


@dataclass
class _Pending:
    event: dict
    scene: Scene
    t_ready: float
    prompts: list[dict]
    formation: Formation | None = None
    t_built: float = float("inf")
    queue_item: dict | None = None  # set when the scene came from a designed show's storyboard


def _hsv_to_rgb(h: np.ndarray, s: float, v: np.ndarray) -> np.ndarray:
    i = np.floor(h * 6.0)
    f = h * 6.0 - i
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    i = i.astype(int) % 6
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def apply_light_fx(base: np.ndarray, fx: LightFx, t: float, pos: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """LED colours during a hold. `t` is seconds into the hold; effects fade in over 1 s."""
    kind = fx.kind
    if kind == "none":
        return base
    period = fx.period_s if np.isfinite(fx.period_s) and fx.period_s > 0.2 else 2.0
    if kind == "twinkle":
        out = base * (0.6 + 0.4 * np.sin(2 * np.pi * t / period + phase))[:, None]
    elif kind == "chase":
        out = base * (0.3 + 0.7 * (0.5 + 0.5 * np.sin(2 * np.pi * (t / period - pos[:, 0] / 40.0))))[:, None]
    elif kind == "rainbow":
        lit = base.max(axis=1)
        hue = (pos[:, 0] / 160.0 + pos[:, 2] / 200.0 + t / period) % 1.0
        out = _hsv_to_rgb(hue, 0.9, lit)
    elif kind == "beat_pulse":
        out = base * (0.45 + 0.55 * np.exp(-4.0 * ((t % period) / period)))
    else:
        return base
    mix = float(smoothstep(t / 1.0))
    return (base * (1 - mix) + out * mix).astype(np.float32)


def _describe(scene: Scene) -> str:
    parts = ", ".join(f"{p.kind}{' ' + repr(p.text) if p.kind == 'text' and p.text else ''} {p.size:.0f} m" for p in scene.parts[:8])
    return f"{scene.name}: {parts}; motion {scene.motion.kind}; lights {scene.light_fx.kind}"


class ShowEngine:
    def __init__(
        self,
        spec: ShowSpec,
        choreographer: Choreographer,
        limits: Limits = Limits(),
        sim_params: SimParams = SimParams(),
        config: EngineConfig = EngineConfig(),
        log: Callable[[str], None] | None = None,
    ):
        self.spec = spec
        self.chor = choreographer
        self.limits = limits
        self.sim_params = sim_params
        self.cfg = config
        self.log = log or (lambda _msg: None)

        self.events: list[dict] = []
        self.flown: list[dict] = []
        self.history: list[str] = []
        self.journal: list[dict] = []  # structured log: {"i", "t", "kind", "text"}
        self.feedback = ""
        self.failures = 0
        self.exhausted = False
        self.retry_at: float | None = None
        self.pending: _Pending | None = None
        self.inflight: dict | None = None  # realtime: the request a worker thread is answering
        self.committed = False
        self.auto = config.auto_continue
        self.land_requested = False
        self._results: queue.Queue = queue.Queue()
        self._commands: queue.Queue = queue.Queue()
        self._rid = 0
        self._hold_job: tuple[dict, dict] | None = None
        # show mode: scenes designed and checked before take-off, flown in order
        self.queue: list[dict] = []  # {"index", "scene", "formation"}
        self.show_active = False
        self._show_flying: int | None = None
        self._on_show_item: Callable[[int, str], None] = lambda _i, _status: None
        self._on_show_end: Callable[[], None] = lambda: None
        self.prompt_log = [
            {"t": float(p["t"]), "text": str(p["text"]), "t_first_motion": None, "scene_index": None, "state": "future"}
            for p in sorted(spec.prompts, key=lambda p: float(p["t"]))
        ]

        n = limits.n_drones
        self.dt = 1.0 / config.fps
        self.k = 0
        self.t = 0.0
        self.started = False
        self.twinkle_phase = np.random.default_rng(config.seed).uniform(0, 2 * np.pi, n)
        self.ground = ground_grid(limits)
        self.ref = self.ground.copy()
        self.prev_ref = self.ref.copy()
        self.prev_vel = np.zeros_like(self.ref)
        self.pos = self.ref.copy()
        self.landed_pos: np.ndarray | None = None
        self.colors = np.zeros((n, 3), dtype=np.float32)
        self.base_colors = self.colors.copy()
        self.col_from = self.colors.copy()
        self.col_to = self.colors.copy()
        self.sim: SwarmSim | None = None
        self.airborne = False
        self.state = "ground"  # ground | transition | hold | landing | tail | done
        self.tr: Transition | None = None
        self.tr_t0 = 0.0
        self.tr_event: dict | None = None
        self.hold: HoldPlan | None = None
        self.next_hold: HoldPlan | None = None
        self.hold_t0 = 0.0
        self.hold_scene: Scene | None = None
        self.hold_event: dict | None = None
        self.leaving = False
        self.leave_for = ""
        self.tail_until = 0.0

    # ------------------------------------------------------------ small helpers

    def emit(self, kind: str, text: str) -> None:
        self.journal.append({"i": len(self.journal), "t": round(self.t, 2), "kind": kind, "text": text})
        self.log(f"[{self.t:6.1f}s] {kind}: {text}")

    def _waiting_prompts(self) -> list[dict]:
        return [p for p in self.prompt_log if p["state"] == "waiting"]

    def _still(self, positions: np.ndarray) -> HoldPlan:
        hold = plan_hold(positions.copy(), positions.mean(axis=0), Motion(kind="none", period_s=1.0, amplitude=0.0), self.limits)
        hold.reset()
        return hold

    # ------------------------------------------------- commands from other threads

    def submit_prompt(self, text: str) -> None:
        self._commands.put(("prompt", str(text)))

    def request_land(self) -> None:
        self._commands.put(("land", None))

    def set_auto(self, on: bool) -> None:
        self._commands.put(("auto", bool(on)))

    def note(self, kind: str, text: str) -> None:
        """Add a log entry from another thread."""
        self._commands.put(("note", (kind, text)))

    def load_show(self, items: list[tuple[int, Scene, Formation]], on_item: Callable[[int, str], None] | None = None,
                  on_end: Callable[[], None] | None = None) -> None:
        """Queue a designed show. `items` are (storyboard index, scene, formation) in flying order."""
        self._commands.put(("show", (list(items), on_item, on_end)))

    def cancel_show(self) -> None:
        self._commands.put(("cancel_show", None))

    def _end_show(self) -> None:
        if self._show_flying is not None:
            self._on_show_item(self._show_flying, "flown")
        was_active, self.show_active, self._show_flying, self.queue = self.show_active, False, None, []
        if was_active:
            self._on_show_end()
        self._on_show_item, self._on_show_end = (lambda _i, _status: None), (lambda: None)

    def _drain_commands(self, t: float) -> bool:
        arrived = False
        while True:
            try:
                cmd, arg = self._commands.get_nowait()
            except queue.Empty:
                return arrived
            if cmd == "prompt":
                self.prompt_log.append({"t": t, "text": arg, "t_first_motion": None, "scene_index": None, "state": "waiting"})
                self.failures = 0
                arrived = True
                self.emit("prompt", arg)
            elif cmd == "land":
                self.land_requested = True
            elif cmd == "auto":
                self.auto = arg
            elif cmd == "note":
                self.emit(*arg)
            elif cmd == "show":
                items, on_item, on_end = arg
                self._end_show()
                if self.pending is not None and self.pending.queue_item is not None and not self.committed:
                    self.pending, self.retry_at = None, None  # a scene of the show being replaced
                self.queue = [{"index": i, "scene": scene, "formation": formation} for i, scene, formation in items]
                self._on_show_item = on_item or (lambda _i, _status: None)
                self._on_show_end = on_end or (lambda: None)
                self.show_active = bool(self.queue)
                self.failures = 0
                self.emit("show", f"show loaded: {len(self.queue)} scenes cleared to fly")
            elif cmd == "cancel_show":
                if self.show_active:
                    self.emit("show", "show cancelled; the swarm keeps the picture it has")
                if self.pending is not None and self.pending.queue_item is not None and not self.committed:
                    self.pending = None
                self._end_show()

    # ---------------------------------------------------------------- requests

    def _can_request(self, t: float) -> bool:
        in_time = self.cfg.interactive or t < self.spec.duration_s
        return not self.exhausted and self.failures < self.cfg.max_failures and in_time

    def _request(self, t: float) -> None:
        self.retry_at = None
        carried = self._waiting_prompts() if self.cfg.live else []
        ctx = ShowContext(
            t=t,
            remaining_s=600.0 if self.cfg.interactive else max(0.0, self.spec.duration_s - t),
            brief=self.spec.brief,
            new_prompts=[p["text"] for p in carried],
            history=list(self.history),
            feedback=self.feedback,
            limits=self.limits,
        )
        self.feedback = ""
        for p in carried:
            p["state"] = "in_request"
        if self.cfg.realtime:
            self._rid += 1
            self.inflight = {"id": self._rid, "t_request": t, "carried": carried, "wall0": time.perf_counter()}
            threading.Thread(target=self._worker, args=(self._rid, ctx), daemon=True).start()
            asked = f' to answer "{carried[-1]["text"]}"' if carried else ""
            self.emit("request", f"asked the model for a scene{asked}")
            return
        result = self.chor.next_scene(ctx)
        self._on_result(t, t + result.latency_s, result, carried, None, None)

    def _take_queued(self, t: float) -> None:
        """Next scene of the designed show: no model call, the layout is already checked."""
        item = self.queue.pop(0)
        self._on_result(t, t, SceneResult(item["scene"], 0.0, "", {}, "storyboard"), [], item["formation"], None, quiet=True)
        if self.pending is not None:
            self.pending.queue_item = item
            self.pending.event["source"] = "storyboard"
            self.pending.event["show_index"] = item["index"]

    def _worker(self, rid: int, ctx: ShowContext) -> None:
        """Runs in a thread: ask the model, then lay the scene out (neither needs the swarm's state)."""
        try:
            result = self.chor.next_scene(ctx)
        except Exception as e:  # the show must outlive a broken choreographer
            result = SceneResult(None, 0.0, f"choreographer crashed: {e}")
        formation, error = None, None
        if result.scene is not None:
            try:
                formation = build_formation(result.scene, self.limits, self.cfg.seed)
            except SceneError as e:
                error = str(e)
        self._results.put((rid, result, formation, error))

    def _poll_results(self, t: float) -> None:
        while True:
            try:
                rid, result, formation, error = self._results.get_nowait()
            except queue.Empty:
                return
            if self.inflight is None or rid != self.inflight["id"]:
                continue  # the answer to a request that was replaced meanwhile
            job, self.inflight = self.inflight, None
            self._on_result(job["t_request"], t, result, job["carried"], formation, error)

    def _drop_requests(self, reason: str) -> None:
        """Landing ends the audience's turn: a request that has not flown by then is dropped, whether it was
        still waiting, being drawn, or drawn and waiting to fly. Otherwise its picture would arrive after
        touchdown and take the swarm back up on its own."""
        dropped = self._waiting_prompts()
        if self.inflight is not None:
            dropped += self.inflight["carried"]
            self.inflight = None  # its answer, when it comes, is no longer anybody's
        if self.pending is not None and self.pending.queue_item is None and not self.committed:
            dropped += self.pending.prompts
            self.pending.event["preempted"], self.pending.event["error"] = True, reason
            self.pending = None
        self.retry_at = None
        for p in dropped:
            p["state"] = "dropped"
        if dropped:
            asked = ", ".join(f"'{p['text']}'" for p in dropped)
            self.emit("dropped", f"{asked} not flown: {reason}")

    def _abandon_inflight(self, reason: str) -> None:
        for p in self.inflight["carried"]:
            p["state"] = "waiting"
        self.inflight = None
        self.emit("dropped", f"request in flight {reason}")

    def _on_result(self, t_request: float, t_ready: float, result: SceneResult, carried: list[dict],
                   formation: Formation | None, build_error: str | None, quiet: bool = False) -> None:
        scene = result.scene
        event = {
            "index": len(self.events),
            "kind": "scene",
            "name": scene.name if scene else "",
            "caption": scene.caption if scene else "",
            "responds_to": scene.responds_to if scene else "",
            "source": self.chor.name,
            "model": result.model,
            "t_request": t_request,
            "t_ready": t_ready,
            "latency_s": result.latency_s,
            "plan_s": None,
            "t_depart": None,
            "t_arrive": None,
            "transition_requested_s": scene.transition_s if scene else None,
            "transition_s": None,
            "hold_requested_s": scene.hold_s if scene else None,
            "t_leave": None,
            "late_s": None,
            "min_clearance": None,
            "max_speed": None,
            "max_accel": None,
            "n_parked": None,
            "ideal_error": None,
            "notes": [],
            "layout_notes": [],
            "safety_notes": [],
            "rejected": False,
            "preempted": False,
            "error": "",
            "usage": result.usage,
            "prompts": [p["text"] for p in carried],
        }
        if scene is None:
            for p in carried:
                p["state"] = "waiting"
            if result.error == "script finished":
                self.exhausted = True
                return
            self.events.append(event)
            event["rejected"] = True
            event["error"] = result.error
            self.failures += 1
            self.feedback = f"Your last answer could not be used: {result.error}"
            self.retry_at = t_ready + 0.5 if self.cfg.realtime else t_request + max(0.5, result.latency_s)
            self.emit("error", f"model answer unusable: {result.error}")
            return
        self.events.append(event)
        self.pending = _Pending(event, scene, t_ready, carried)
        if not quiet:
            self.emit("request", f"model answered in {result.latency_s:.1f} s: '{scene.name}'")
        if build_error is not None:
            self._discard(t_ready, build_error, rejected=True)
        elif formation is not None:
            self._attach_formation(formation, t_ready, None)

    def _discard(self, t: float, reason: str, rejected: bool) -> None:
        """Drop the pending scene. `rejected` = the safety layer refused it; else it was replaced."""
        pending = self.pending
        if pending is None:
            return
        pending.event["rejected" if rejected else "preempted"] = True
        pending.event["error"] = reason
        for p in pending.prompts:
            p["state"] = "waiting"
        self.pending = None
        self.committed = False
        item = pending.queue_item
        if item is not None and not rejected:
            self.queue.insert(0, item)  # pushed aside, not lost: the show resumes with it
            self.emit("show", f"'{pending.scene.name}' waits its turn: {reason}")
            return
        if item is not None:
            self._on_show_item(item["index"], "dropped")
            self.emit("refused", f"'{pending.scene.name}': {reason}")
            return  # a storyboard scene: nothing to ask the model again, the show moves on
        if rejected:
            self.failures += 1
            self.feedback = f"Your scene '{pending.scene.name}' was refused by the planner: {reason}"
            self.retry_at = t
        self.emit("refused" if rejected else "dropped", f"'{pending.scene.name}': {reason}")

    def _attach_formation(self, formation: Formation, t_built: float, wall: float | None) -> None:
        pending = self.pending
        pending.formation = formation
        pending.t_built = t_built
        pending.event.update(
            plan_s=wall,
            n_parked=int((formation.part < 0).sum()),
            ideal_error=float(formation.ideal_error),
        )
        pending.event["notes"] += list(formation.notes)
        pending.event["layout_notes"] = list(formation.notes)

    def _build_pending(self, t: float) -> None:
        w0 = time.perf_counter()
        try:
            formation = build_formation(self.pending.scene, self.limits, self.cfg.seed)
        except SceneError as e:
            self._discard(t, str(e), rejected=True)
            return
        wall = time.perf_counter() - w0
        self._attach_formation(formation, t + wall, wall)

    # ------------------------------------------------------- departures, landing

    def _note_hold(self, event: dict, hold: HoldPlan) -> None:
        event["notes"] += list(hold.notes)
        event["safety_notes"] += list(hold.notes)

    def _depart(self, t: float) -> bool:
        pending = self.pending
        scene, formation, event = pending.scene, pending.formation, pending.event
        try:
            plan = plan_styled_transition(self.ref, formation.positions, self.limits,
                                          float(np.clip(scene.transition_s, 2.0, 40.0)), scene.transition_style,
                                          self.ref.mean(axis=0))
        except PlanError as e:
            self._discard(t, f"transition unsafe: {e}", rejected=True)
            return False
        if self._show_flying is not None:
            self._on_show_item(self._show_flying, "flown")
        self._show_flying = pending.queue_item["index"] if pending.queue_item is not None else None
        if self._show_flying is not None:
            self._on_show_item(self._show_flying, "flying")
        event.update(
            transition_style=getattr(plan, "style", "morph"),
            t_depart=t,
            transition_s=float(plan.duration),
            min_clearance=float(plan.min_clearance),
            max_speed=float(plan.max_speed),
            max_accel=float(plan.max_accel),
        )
        event["notes"] += list(plan.notes)
        event["safety_notes"] = list(plan.notes)
        if self.cfg.realtime:
            # verifying the hold motion takes a while: do it during the flight there
            self.next_hold = None
            job: dict = {"plan": None}

            def work(goal=plan.goal, center=formation.center, motion=scene.motion):
                job["plan"] = plan_hold(goal, center, motion, self.limits)

            threading.Thread(target=work, daemon=True).start()
            self._hold_job = (job, event)
        else:
            self.next_hold = plan_hold(plan.goal, formation.center, scene.motion, self.limits)
            self._note_hold(event, self.next_hold)
        for p in pending.prompts:
            p.update(state="answered", t_first_motion=t, scene_index=event["index"])
        self.tr, self.tr_t0, self.tr_event, self.hold_scene = plan, t, event, scene
        self.col_from, self.col_to = self.colors.copy(), formation.colors[plan.slot].astype(np.float32)
        if not self.airborne:
            self.sim = SwarmSim(self.ref.copy(), self.limits, self.sim_params, self.cfg.seed)
            self.airborne = True
        self.pending = None
        self.committed = False
        self.failures = 0
        self.flown.append(scene.model_dump())
        changed = f" | planner changed: {'; '.join(event['safety_notes'])}" if event["safety_notes"] else ""
        self.history.append(f"{len(self.flown)}. {_describe(scene)}{changed}")
        if event["notes"]:
            self.feedback = "; ".join(event["notes"])
        self.state = "transition"
        self.emit("scene", f"'{scene.name}' departs: {plan.duration:.1f} s flight (asked {scene.transition_s:.1f} s), clearance {plan.min_clearance:.2f} m")
        for note in event["notes"]:
            self.emit("planner", note)
        if self.auto and not self.show_active and self._can_request(t):
            self._request(t)
        return True

    def _poll_hold_job(self) -> None:
        if self._hold_job is None or self._hold_job[0]["plan"] is None:
            return
        (job, event), self._hold_job = self._hold_job, None
        hold: HoldPlan = job["plan"]
        self._note_hold(event, hold)
        for note in hold.notes:
            self.emit("planner", note)
        if hold.notes:
            self.feedback = "; ".join(filter(None, [self.feedback, *hold.notes]))
        if self.state == "transition" and self.tr_event is event:
            self.next_hold = hold
        elif self.state == "hold" and self.hold_event is event and not self.leaving:
            hold.reset()  # we were keeping station at the same positions: swap the motion in
            self.hold = hold

    def _start_landing(self, t: float) -> None:
        if self.pending is not None:
            self._discard(t, "show ended before this scene could fly", rejected=False)
        plan = plan_transition(self.ref, self.ground, self.limits, self.cfg.landing_s)
        self.tr_event = {
            "index": len(self.events), "kind": "landing", "name": "Landing", "caption": "", "source": "engine",
            "t_depart": t, "t_arrive": None, "transition_requested_s": self.cfg.landing_s,
            "transition_s": float(plan.duration), "min_clearance": float(plan.min_clearance),
            "max_speed": float(plan.max_speed), "max_accel": float(plan.max_accel),
            "notes": list(plan.notes), "rejected": False, "preempted": False, "error": "",
        }
        self.events.append(self.tr_event)
        self.tr, self.tr_t0 = plan, t
        self.col_from, self.col_to = self.colors.copy(), np.zeros_like(self.colors)
        self.state = "landing"
        self.emit("landing", f"{plan.duration:.1f} s flight home, clearance {plan.min_clearance:.2f} m")
        self._end_show()

    # -------------------------------------------------------------------- tick

    def tick(self) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Advance one frame. Returns (t, reference (N,3), simulated (N,3), rgb uint8 (N,3))."""
        cfg, dt = self.cfg, self.dt
        t = self.k * dt
        self.t = t
        if not self.started:
            self.started = True
            if not cfg.interactive and self._can_request(t):
                self._request(t)

        arrived = self._drain_commands(t)
        if cfg.realtime:
            self._poll_results(t)
            self._poll_hold_job()
        for p in self.prompt_log:
            if p["state"] == "future" and p["t"] <= t:
                p["state"] = "waiting" if cfg.live else "shown"
                arrived = True
                self.emit("prompt", p["text"])

        flying_home = self.state in ("landing", "tail") or (self.leaving and self.leave_for == "land")
        if cfg.interactive and (flying_home or self.land_requested):
            self._drop_requests("the swarm was told to land")
        if arrived and cfg.live and not flying_home and self._can_request(t):
            if cfg.preempt_on_prompt and not self.committed:
                if self.pending is not None:
                    self._discard(t, "replaced by a newer audience request", rejected=False)
                if self.inflight is not None:
                    self._abandon_inflight("replaced by a newer audience request")
            if self.pending is None and self.inflight is None:
                self._request(t)
        idle = self.pending is None and self.inflight is None
        wanted = not cfg.interactive or self.auto or bool(self._waiting_prompts())
        if idle and self.retry_at is not None and t >= self.retry_at and not flying_home:
            if self._can_request(t) and wanted:
                self._request(t)
            else:
                self.retry_at = None
        elif cfg.interactive and idle and self.retry_at is None and not flying_home and not self.land_requested:
            if self._waiting_prompts() and self._can_request(t):
                self._request(t)  # an audience request goes before the storyboard
            elif self.queue:
                self._take_queued(t)
            elif self.auto and not self.show_active and self._can_request(t):
                self._request(t)
        if self.pending is not None and self.pending.formation is None and t >= self.pending.t_ready:
            self._build_pending(t)

        next_ready = self.pending is not None and self.pending.formation is not None and t >= self.pending.t_built
        nothing_coming = self.pending is None and self.inflight is None and not (self.retry_at is not None and self._can_request(t))
        idle = self.pending is None and self.inflight is None
        show_over = cfg.interactive and self.show_active and not self.queue and idle and not self._waiting_prompts()
        if cfg.interactive:
            want_land = self.land_requested or (show_over and self.state == "hold")
        else:
            want_land = t >= self.spec.duration_s or nothing_coming

        if self.state == "ground":
            if cfg.interactive:
                self.land_requested = False
            if next_ready and (cfg.interactive or t < self.spec.duration_s):
                self._depart(t)
            elif want_land and not cfg.interactive:
                self.state = "done"
        elif self.state in ("transition", "landing"):
            tau = t - self.tr_t0
            self.ref = self.tr.state(tau)[0]
            u = float(np.clip(tau / max(self.tr.duration, 1e-6), 0.0, 1.0))
            if self.state == "transition" and getattr(self.tr, "style", "morph") == "blackout":
                out_, in_ = float(smoothstep(u / 0.2)), float(smoothstep((u - 0.8) / 0.2))
                self.colors = (self.col_from * (1 - out_) + self.col_to * in_).astype(np.float32)
            else:
                mix = float(smoothstep(u)) if self.state == "transition" else float(smoothstep((u - 0.6) / 0.4))
                self.colors = (self.col_from * (1 - mix) + self.col_to * mix).astype(np.float32)
            if tau >= self.tr.duration:
                self.tr_event["t_arrive"] = t
                if self.state == "landing":
                    self.airborne = False
                    self.state, self.tail_until = "tail", t + cfg.tail_s
                else:
                    self.hold = self.next_hold if self.next_hold is not None else self._still(self.tr.goal)
                    self.hold.reset()
                    self.hold_event, self.hold_t0 = self.tr_event, t
                    self.base_colors = self.col_to.copy()
                    self.leaving, self.leave_for = False, ""
                    self.state = "hold"
        elif self.state == "hold":
            held = t - self.hold_t0
            asked = float(np.clip(self.hold_scene.hold_s, cfg.min_hold_s, cfg.max_hold_s))
            need = min(asked, 6.0) if want_land else asked
            if self.land_requested:
                need = 0.0
            elif show_over or (nothing_coming and t < self.spec.duration_s):
                need = asked  # the show ran out of scenes, not out of time: the finale gets its full hold
            elif next_ready and self.pending.prompts:
                need = min(need, cfg.min_hold_s)  # the audience is waiting for this one
            if not self.leaving and held >= need and (want_land or next_ready):
                self.leaving = True
                self.leave_for = "land" if want_land else "next"
                self.committed = self.leave_for == "next"
                self.hold_event["t_leave"] = t
                late = held - asked
                self.hold_event["late_s"] = float(late) if (self.leave_for == "next" and late > 2 * dt) else 0.0
            self.ref, rested = self.hold.step(dt, self.leaving)
            self.colors = apply_light_fx(self.base_colors, self.hold_scene.light_fx, held, self.ref, self.twinkle_phase)
            if self.leaving and rested:
                if self.leave_for == "land":
                    self._start_landing(t)
                elif not (next_ready and self._depart(t)):
                    # the next scene fell through while we were coming to rest: keep station
                    self.hold = self._still(self.ref)
                    self.hold_t0 = t
                    self.leaving, self.leave_for = False, ""
                    self.committed = False
                    self.hold_event["t_leave"] = None
        elif self.state == "tail":
            if t >= self.tail_until:
                if cfg.interactive:
                    self.state = "ground"
                    self.land_requested = False
                    self.leaving, self.leave_for = False, ""
                    self.hold_scene = None
                else:
                    self.state = "done"

        vel = (self.ref - self.prev_ref) / dt
        acc = (vel - self.prev_vel) / dt
        if self.airborne and self.sim is not None:
            self.pos = self.sim.step(self.ref, vel, acc, dt)
            self.landed_pos = None
        elif self.sim is not None:
            # on the ground after landing: stay where the simulated drone touched down
            if self.landed_pos is None:
                self.landed_pos = np.array(self.pos, dtype=np.float64)
            self.pos = self.landed_pos
        else:
            self.pos = self.ref.copy()
        self.prev_ref, self.prev_vel = self.ref.copy(), vel
        self.k += 1
        rgb = (np.clip(self.colors, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        return t, self.ref, self.pos, rgb

    # --------------------------------------------------------------------- run

    def run(self) -> Recording:
        """Batch mode: fly the whole show on the virtual clock and return the recording."""
        ts: list[float] = []
        refs: list[np.ndarray] = []
        poss: list[np.ndarray] = []
        rgbs: list[np.ndarray] = []
        t_stop = self.spec.duration_s + self.cfg.overrun_cap_s
        while self.state != "done" and self.k * self.dt <= t_stop:
            t, ref, pos, rgb = self.tick()
            ts.append(t)
            refs.append(ref.astype(np.float32))
            poss.append(np.asarray(pos, dtype=np.float32).copy())
            rgbs.append(rgb)

        prompt_log = [{k_: p[k_] for k_ in ("t", "text", "t_first_motion", "scene_index")} for p in self.prompt_log]
        meta = {
            "limits": self.limits.to_dict(),
            "sim": asdict(self.sim_params),
            "spec": {"brief": self.spec.brief, "duration_s": self.spec.duration_s, "prompts": self.spec.prompts},
            "choreographer": self.chor.name,
            "live": self.cfg.live,
            "config": asdict(self.cfg),
            "prompt_log": prompt_log,
            "scenes": self.flown,
        }
        return Recording(
            fps=self.cfg.fps,
            t=np.asarray(ts),
            ref=np.stack(refs),
            pos=np.stack(poss),
            rgb=np.stack(rgbs),
            events=self.events,
            meta=meta,
        )
