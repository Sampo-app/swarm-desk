"""Choreographers: Claude (live) and scripted (preprogrammed baseline).

Both return a Scene, which is pure data. Nothing here can move a drone: the
engine passes every scene through shapes and planner before anything flies.
"""

from __future__ import annotations

import copy
import json
import re
import time
from dataclasses import dataclass, field

import anthropic
from pydantic import BaseModel

from .types import EditPlan, Limits, Scene, SceneResult, ShowContext, ShowOutline

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def system_prompt(limits: Limits) -> str:
    """Stable instructions for the live choreographer. Depends only on Limits."""
    n = limits.n_drones
    s = limits.formation_spacing
    lo, hi = limits.fence_min, limits.fence_max
    cx, cy, cz = limits.show_center
    width, depth, height = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
    disc_d = 2.0 * (n * s * s / 3.14159) ** 0.5
    return f"""You are the live choreographer of a drone light show. {n} quadrotors with RGB LEDs are in the air in front of a crowd at night. Every few seconds you are asked for the next scene and you answer with one Scene object. The show is happening while you think: the current scene keeps flying until yours arrives, so a quick, decisive answer is part of the performance.

What happens to your scene
A deterministic planner turns each Scene into exact positions for all {n} drones, assigns drones to positions, and flies straight, synchronised transitions. It enforces the flight rules and will change your scene where it has to: it lengthens transitions that would be too fast, weakens or drops motions that would bring drones too close or leave the airspace, draws a thin shape as several parallel lanes when it has more drones than fit, and parks drones dark at the back when a shape cannot hold them. Whatever it changed comes back to you as "feedback" in the next request. Treat feedback as information about what this swarm can physically do, and adjust.

The physical numbers
- Drones keep {s:.1f} m apart in a formation. A single line of drones needs {s:.1f} m per drone; a filled area needs about {s * s:.1f} m2 per drone.
- So all {n} drones fill a disc about {disc_d:.0f} m across, or one outline about {n * s:.0f} m long. A ring 60 m across holds about {3.14159 * 60 / s:.0f} drones in one lane.
- Airspace: {width:.0f} m wide, {height:.0f} m tall (from {lo[2]:.0f} m to {hi[2]:.0f} m above ground), {depth:.0f} m deep. Part centres are offsets from the show centre, which is {cz:.0f} m up. Keep pictures within about +/-{width / 2 - 8:.0f} m sideways and +/-{height / 2 - 6:.0f} m vertically of the centre.
- Top speed is {limits.v_max:.0f} m/s. A complete change of picture takes roughly 10 to 20 s; a change that reuses the same region takes less.
- Motion budget: every drone is limited to {limits.v_max:.0f} m/s and {limits.a_max:.0f} m/s2, and drones far from the centre of a big picture travel furthest. A drone 30 m from the centre needs at least {2 * 3.14159 * 30 / limits.v_max:.0f} s for one spin turn. An oscillation that carries a drone 3 m each way needs a period of about {1.4 * 2 * 3.14159 * (3 / limits.a_max) ** 0.5:.0f} s or more; 6 m each way needs about {1.4 * 2 * 3.14159 * (6 / limits.a_max) ** 0.5:.0f} s. Large and slow reads well from the ground; fast and small does not.

What the audience sees
They stand {abs(limits.audience[1] - cy):.0f} m in front and look at the x-z plane: x is their left-right, z is up. Depth (y) is almost invisible to them, so use it to layer parts, never for detail. Pictures read best as large simple silhouettes built from 2 to 5 parts with strong colour contrast. Text should be at most 6 characters. Give every drone a job: weights decide how the {n} drones are shared between parts, and a part with too few drones looks dotted while one with too many gets thickened.

What to draw
Draw the subject you were asked for as the thing itself: a concrete object, figure or word the audience could name aloud. The night sky is where the show happens, not what it is about. Unless the brief or request asks for them, do not draw stars, suns, moons, planets, comets, galaxies, sparkles or horizons, and do not turn a subject into a metaphor of light, sky or space (a farewell is a waving hand, not lights drifting upward). This holds for every scene, including ones you add or redraw later. Titles, scene names and captions name the picture, not the medium.

Running the show
- You receive the theme, the clock, how much time is left, a line for each scene already flown, new audience requests, and feedback.
- When there is a new audience request, the very next scene answers it. Put the request text in `responds_to`. If a request is unsafe, hateful or cannot be drawn, answer with something on-theme instead and leave `responds_to` empty.
- Vary shape, colour and motion from scene to scene so the show has an arc: an opening that establishes scale, development, and a finale. When the time left is under about 30 s, make the finale.
- `hold_s` is how long the picture stays before the next change: 6 to 14 s is typical. `transition_s` is a request; ask for 8 to 14 s unless you want a slow, deliberate move.
- `transition_style` is how the swarm arrives at your picture. morph (every drone flies straight to its new place) is the quickest and should be most changes. burst (the old picture explodes outward, then falls into the new one) suits a dramatic change or a finale; it needs free air around the current picture and cannot be used for take-off. ripple (the change sweeps across the sky) suits wide pictures and text. blackout (lights out, re-form unseen, light up) suits a surprise or a complete change of subject.
- Motions: spin suits symmetric shapes, sway and bob suit pictures that must stay readable, pulse suits compact pictures such as a heart or a face, wave suits wide flat shapes. Text should not spin.
- A spinning picture sweeps a full circle through the depth of the airspace, so nothing in it may be more than {depth / 2 - 2:.0f} m from its centre (a picture up to {depth - 4:.0f} m wide). Wider pictures can sway, pulse, wave or bob, but not spin.

Field rules
Fill every field. Use [] for `points` unless the part is a polyline or polygon, and '' for `text` unless the part is text. Colours are #rrggbb; '' in `color2` means a solid colour. Captions are one short line for the big screen."""


def user_message(ctx: ShowContext) -> str:
    lines = [f"Theme: {ctx.brief}", f"Clock: {ctx.t:.0f} s. Time left before landing: {ctx.remaining_s:.0f} s."]
    if ctx.history:
        lines.append("Scenes flown so far:")
        lines.extend(f"  {h}" for h in ctx.history[-8:])
    else:
        lines.append("No scene has flown yet. The drones are on the ground, lights off: this is the opening.")
    if ctx.new_prompts:
        lines.append("New audience requests (newest last):")
        lines.extend(f'  "{p}"' for p in ctx.new_prompts)
    else:
        lines.append("No new audience requests.")
    if ctx.feedback:
        lines.append(f"Feedback from the planner on your last scene: {ctx.feedback}")
    lines.append("Give the next scene.")
    return "\n".join(lines)


def scenes_for_duration(duration_s: float) -> int:
    """How many scenes fit. Measured on designed shows: a scene costs about 24 s (14 s of flight,
    3 s coming to rest, 7 s held) and landing about 24 s."""
    return int(min(12, max(3, (duration_s - 20.0) // 24.0)))


_COUNT_IN_BRIEF = re.compile(r"(\d{1,2})\s*\+?\s*(?:scenes?|pictures?|images?|formations?|stages?)\b", re.IGNORECASE)


def scenes_for_brief(brief: str, duration_s: float) -> int:
    """A number of scenes the brief asks for ("use at least 8 scenes") wins over what fits the length."""
    m = _COUNT_IN_BRIEF.search(brief)
    return int(min(12, max(3, int(m.group(1))))) if m else scenes_for_duration(duration_s)


_FLEET_IN_BRIEF = re.compile(r"(\d{1,3}(?:,\d{3})+|\d{2,5})\s*(?:drones?|quadcopters?|quadrotors?)\b", re.IGNORECASE)


def drones_for_brief(brief: str) -> int | None:
    """A fleet size the brief asks for ("with 1000 drones"), or None when it names none."""
    m = _FLEET_IN_BRIEF.search(brief)
    return int(m.group(1).replace(",", "")) if m else None


def outline_message(brief: str, duration_s: float, n_scenes: int) -> str:
    fits = scenes_for_duration(duration_s)
    if n_scenes > fits:
        count = (f"so about {fits} scenes fit. The client asked for {n_scenes}, and what they asked to see matters more than the "
                 f"length: plan {n_scenes} scenes, hold each for 4 to 6 s, and let the show run longer.")
    else:
        most = min(12, n_scenes + max(2, n_scenes // 2))
        count = (f"so about {n_scenes} scenes fit, each held for 5 to 8 s (the finale a little longer). If the brief names more "
                 f"subjects or stages than that, or asks you to fill in what lies between them, plan up to {most} scenes with "
                 f"shorter holds rather than leaving any out.")
    return f"""This time you are designing a complete show before take-off, not improvising.

The client's brief: {brief}
Target length: about {duration_s:.0f} s from take-off to touchdown. With this swarm, take-off and landing take about 20 s each and every change of picture about 14 s, {count}

Give the storyboard: a title, then the scenes in order. For each scene say what the audience sees in one sentence (which shapes, where, how big), the mood (colours and motion in a few words), how long to hold it, and how the swarm arrives.

The brief is the script. Show what it names, in the order it gives: when it tells a story or lists stages, the first scene is its first stage and the last scene is its last. Each subject must be recognisable as the thing itself to someone who has not read the brief: a concrete object or figure the audience could name aloud, not a symbol, mood or metaphor standing in for it. Stars, sparkles and lights rising into the sky are the stock image of drone shows: use them only when the brief is about stars or space, and for a hard subject such as death choose a plain, gentle, concrete picture instead.

Vary shape, colour and motion from scene to scene, and make the last scene one the crowd will remember. Neighbouring scenes that share a region of the sky change faster and look intended. The first scene is the take-off, so it arrives by morph."""


def scene_message(outline: ShowOutline, index: int, brief: str) -> str:
    item = outline.items[index]
    lines = [
        f'You are writing scene {index + 1} of {len(outline.items)} of the show "{outline.title}".',
        f"The client's brief: {brief}",
        "The storyboard:",
    ]
    for i, it in enumerate(outline.items):
        mark = "  <- this one" if i == index else ""
        lines.append(f"  {i + 1}. {it.name}: {it.picture} Mood: {it.mood}. Arrives by {it.transition_style}, holds {it.hold_s:.0f} s.{mark}")
    lines.append(
        f'Write the full Scene for "{item.name}". Draw exactly what the storyboard promises, use '
        f"transition_style {item.transition_style} and hold_s {item.hold_s:.0f}, and leave responds_to empty. "
        "Place and size it with its neighbours in mind, so the swarm does not have to cross the whole sky between scenes."
    )
    return "\n".join(lines)


@dataclass
class Completion:
    value: BaseModel | None
    latency_s: float
    error: str = ""
    usage: dict = field(default_factory=dict)
    model: str = ""


class _ClaudeWriter:
    """Shared front: scenes for the live loop, and storyboards for show mode. Thread-safe."""

    name = "claude"
    model = DEFAULT_MODEL

    def _complete(self, user: str, schema: type[BaseModel]) -> Completion:
        raise NotImplementedError

    def next_scene(self, ctx: ShowContext) -> SceneResult:
        c = self._complete(user_message(ctx), Scene)
        return SceneResult(c.value, c.latency_s, c.error, c.usage, c.model)

    def outline(self, brief: str, duration_s: float, n_scenes: int | None = None) -> Completion:
        n = n_scenes or scenes_for_brief(brief, duration_s)
        return self._complete(outline_message(brief, duration_s, n), ShowOutline)

    def scene_for(self, outline: ShowOutline, index: int, brief: str) -> SceneResult:
        c = self._complete(scene_message(outline, index, brief), Scene)
        return SceneResult(c.value, c.latency_s, c.error, c.usage, c.model)

    def for_fleet(self, limits: Limits):
        """The same writer, briefed for another fleet: the instructions quote the drone count and what it can draw."""
        if limits == getattr(self, "_limits", None):
            return self
        other = copy.copy(self)
        other._limits, other._system = limits, system_prompt(limits)
        return other

    def plan_edit(self, message: str) -> Completion:
        """Studio: turn a director's note into operations on the cue sheet. `message` is the full context."""
        return self._complete(message, EditPlan)

    def write_scene(self, message: str) -> SceneResult:
        """Studio: write or redraw one cue from a prepared message."""
        c = self._complete(message, Scene)
        return SceneResult(c.value, c.latency_s, c.error, c.usage, c.model)


class ClaudeChoreographer(_ClaudeWriter):
    """Asks Claude through the API with schema-constrained output."""

    def __init__(
        self,
        limits: Limits,
        model: str = DEFAULT_MODEL,
        effort: str = "low",
        fast: bool = False,
        client: anthropic.Anthropic | None = None,
    ):
        self.name = "claude"
        self.model = model
        self.effort = effort
        self.fast = fast
        self.client = client or anthropic.Anthropic()
        self._limits = limits
        self._system = system_prompt(limits)

    def _complete(self, user: str, schema: type[BaseModel]) -> Completion:
        t0 = time.perf_counter()
        extra = {"speed": "fast"} if self.fast else {}
        try:
            # Server-side refusal fallback is on: if a safety classifier declines the
            # request, the API re-runs it on a fallback model inside the same call.
            response = self.client.beta.messages.parse(
                model=self.model,
                max_tokens=8000,
                system=self._system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": self.effort},
                output_format=schema,
                betas=[FALLBACK_BETA],
                fallbacks="default",
                **extra,
            )
        except anthropic.AuthenticationError as e:
            return self._fail(t0, f"authentication failed: {e.message}")
        except anthropic.RateLimitError as e:
            return self._fail(t0, f"rate limited: {e.message}")
        except anthropic.APIStatusError as e:
            return self._fail(t0, f"API error {e.status_code}: {e.message}")
        except anthropic.APIConnectionError as e:
            return self._fail(t0, f"network error: {e}")
        latency = time.perf_counter() - t0
        usage = {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        }
        if response.stop_reason == "refusal":
            return Completion(None, latency, "model declined the request", usage, response.model)
        if response.stop_reason == "max_tokens":
            return Completion(None, latency, "answer was cut off at max_tokens", usage, response.model)
        value = response.parsed_output
        if value is None:
            return Completion(None, latency, "no structured answer in the response", usage, response.model)
        return Completion(value, latency, "", usage, response.model)

    def _fail(self, t0: float, error: str) -> Completion:
        return Completion(None, time.perf_counter() - t0, error, {}, self.model)


class ClaudeCodeChoreographer(_ClaudeWriter):
    """Asks Claude through the Claude Code CLI in headless mode (`claude -p`).

    For machines signed in to Claude Code but without API credentials. Each request is one
    process, so the measured latency includes CLI start-up on top of the model's own time;
    the model's share is recorded in usage["api_s"]. Tools are off and no user or project
    settings are loaded: the call is a single schema-constrained completion.
    """

    def __init__(self, limits: Limits, model: str = "opus", effort: str = "low", timeout_s: float = 180.0):
        import tempfile

        self.name = "claude-code"
        self.model = model
        self.effort = effort
        self.timeout_s = timeout_s
        self._limits = limits
        self._system = system_prompt(limits)
        self._schemas: dict[type, str] = {}
        self._cwd = tempfile.mkdtemp(prefix="swarmdesk-")  # empty folder: no project instructions leak in

    def _complete(self, user: str, schema: type[BaseModel]) -> Completion:
        import subprocess

        if schema not in self._schemas:
            self._schemas[schema] = json.dumps(anthropic.transform_schema(schema))
        cmd = [
            "claude", "-p", user,
            "--system-prompt", self._system,
            "--json-schema", self._schemas[schema],
            "--output-format", "json",
            "--model", self.model,
            "--effort", self.effort,
            "--tools", "",
            "--no-session-persistence",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--setting-sources", "project",
        ]
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_s, cwd=self._cwd)
        except FileNotFoundError:
            return Completion(None, time.perf_counter() - t0, "claude CLI not found", {}, self.model)
        except subprocess.TimeoutExpired:
            return Completion(None, time.perf_counter() - t0, f"no answer within {self.timeout_s:.0f} s", {}, self.model)
        latency = time.perf_counter() - t0
        out = proc.stdout
        try:
            reply = json.loads(out[out.index("{"): out.rindex("}") + 1])
        except ValueError:
            return Completion(None, latency, f"unreadable CLI output: {(proc.stderr or out)[:200]}", {}, self.model)
        used = reply.get("usage") or {}
        usage = {
            "input_tokens": used.get("input_tokens"),
            "output_tokens": used.get("output_tokens"),
            "api_s": (reply.get("duration_api_ms") or 0) / 1000.0,
        }
        model = next(iter(reply.get("modelUsage") or {}), self.model)
        if reply.get("is_error") or reply.get("structured_output") is None:
            return Completion(None, latency, f"CLI returned no structured answer: {str(reply.get('result'))[:200]}", usage, model)
        try:
            value = schema.model_validate(reply["structured_output"])
        except ValueError as e:
            return Completion(None, latency, f"answer failed validation: {str(e)[:200]}", usage, model)
        return Completion(value, latency, "", usage, model)


class ScriptedChoreographer:
    """Plays a fixed list of scenes: the preprogrammed baseline.

    `latency_s` is the time each scene is said to have taken to produce. Zero
    models a show compiled before take-off.
    """

    def __init__(self, scenes: list[dict | Scene], latency_s: float = 0.0, name: str = "scripted"):
        self.name = name
        self._scenes = [s if isinstance(s, Scene) else Scene.model_validate(s) for s in scenes]
        self._i = 0
        self._latency = latency_s

    @property
    def exhausted(self) -> bool:
        return self._i >= len(self._scenes)

    def next_scene(self, ctx: ShowContext) -> SceneResult:
        if self.exhausted:
            return SceneResult(None, 0.0, "script finished", {}, self.name)
        scene = self._scenes[self._i]
        self._i += 1
        return SceneResult(scene, self._latency, "", {}, self.name)
