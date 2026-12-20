"""Frozen contracts shared by every module.

Owned by the lead. Other modules import from here and must not redefine these
types. If a signature has to change, change it here and in docs/PLAN.md together.

World frame (metres): x = audience's right, y = depth away from the audience,
z = up. The audience stands at Limits.audience and looks toward +y.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel, Field, model_validator


class SceneError(ValueError):
    """The scene cannot be turned into a formation (bad geometry, nothing fits)."""


class PlanError(RuntimeError):
    """A transition or hold cannot be made safe within the limits."""


# --------------------------------------------------------------------------
# Limits: one place for every number that depends on the drone model and site.
# Defaults are placeholders for a generic light-show quadrotor; the event
# hardware will replace them.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Limits:
    n_drones: int = 500
    min_separation: float = 1.5  # floor for every *planned* distance, centre to centre, at any time
    hard_separation: float = 1.0  # floor for *flown* distance; the gap to min_separation is the tracking-error budget
    formation_spacing: float = 2.2  # floor inside a static formation, >= sqrt(2) * min_separation
    v_max: float = 5.0  # m/s, norm of planned velocity
    a_max: float = 3.0  # m/s^2, norm of planned acceleration
    fence_min: tuple[float, float, float] = (-80.0, -40.0, 8.0)
    fence_max: tuple[float, float, float] = (80.0, 40.0, 120.0)
    show_center: tuple[float, float, float] = (0.0, 0.0, 60.0)
    ground_spacing: float = 2.2  # take-off grid pitch on z = 0
    audience: tuple[float, float, float] = (0.0, -170.0, 1.7)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Limits":
        known = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


# --------------------------------------------------------------------------
# Scene DSL: what the choreographer (LLM or script) emits. Pure data, no code.
# Field descriptions are part of the JSON schema the model sees.
# --------------------------------------------------------------------------

PartKind = Literal[
    "ring", "disc", "sphere", "line", "polyline", "polygon", "helix",
    "box", "torus", "text", "heart", "star", "spiral",
]

GradientKind = Literal["none", "vertical", "horizontal", "radial"]
MotionKind = Literal["none", "spin", "sway", "pulse", "wave", "bob"]
LightFxKind = Literal["none", "twinkle", "chase", "rainbow", "beat_pulse"]
TransitionStyle = Literal["morph", "burst", "ripple", "blackout"]
TRANSITION_STYLE_HELP = (
    "How the swarm arrives at this picture. morph = every drone flies straight to its new place; "
    "burst = the old picture explodes outward, then falls into the new one; "
    "ripple = the change sweeps across the sky from one side; "
    "blackout = lights go out, the swarm re-forms unseen, the new picture lights up."
)


class Part(BaseModel):
    kind: PartKind = Field(description="Primitive shape. polyline = open stroke through `points`; polygon = closed outline through `points`.")
    weight: float = Field(description="Relative share of the drones this part gets. Positive.")
    center: list[float] = Field(description="[x, y, z] offset in metres from the show centre. x = audience's right, y = away from audience, z = up.")
    size: float = Field(description="Largest dimension in metres (diameter, length, or height).")
    yaw_deg: float = Field(description="Rotation about the vertical axis. 0 = facing the audience.")
    tilt_deg: float = Field(description="0 = upright, facing the audience. 90 = lying flat, top pointing away.")
    roll_deg: float = Field(description="Rotation within the facing plane, counter-clockwise as the audience sees it.")
    filled: bool = Field(description="Fill the interior (disc-like) instead of drawing only the outline or shell.")
    points: list[list[float]] = Field(description="Only for polyline/polygon: 2D vertices [u, v], each in -1..1 (u right, v up), scaled by size/2. Otherwise [].")
    text: str = Field(description="Only for kind=text: the string to display (short, upper case reads best). Otherwise ''.")
    color: str = Field(description="LED colour as #rrggbb.")
    color2: str = Field(description="Second colour for a gradient as #rrggbb, or '' for a solid colour.")
    gradient: GradientKind = Field(description="How color blends to color2 across the part.")


class Motion(BaseModel):
    kind: MotionKind = Field(description="Whole-formation motion during the hold. spin = continuous rotation about the vertical axis; sway = rock left-right; pulse = breathe outward; wave = travelling vertical ripple; bob = gentle rise and fall.")
    period_s: float = Field(description="Seconds per cycle (per full turn for spin).")
    amplitude: float = Field(description="sway: degrees. pulse: fraction, 0.15 = 15% larger. wave/bob: metres. Ignored for spin/none.")


class LightFx(BaseModel):
    kind: LightFxKind
    period_s: float = Field(description="Seconds per light cycle.")


class Scene(BaseModel):
    name: str = Field(description="Short title, 2-4 words.")
    caption: str = Field(description="One line the audience screen shows with this scene.")
    responds_to: str = Field(description="The audience request this scene answers, quoted, or '' if none.")
    parts: list[Part] = Field(description="1 to 8 parts composing the picture.")
    motion: Motion
    light_fx: LightFx
    transition_s: float = Field(description="Requested seconds to fly into this scene. The safety layer may lengthen it.")
    transition_style: TransitionStyle = Field(description=TRANSITION_STYLE_HELP)
    hold_s: float = Field(description="Seconds to hold the scene before the next one may start.")

    @model_validator(mode="before")
    @classmethod
    def _older_files(cls, data):
        # scene files written before transition styles existed
        if isinstance(data, dict) and "transition_style" not in data:
            data = {**data, "transition_style": "morph"}
        return data


class OutlineItem(BaseModel):
    name: str = Field(description="Short title of the scene, 2-4 words.")
    picture: str = Field(description="What the audience sees, in one sentence: the shapes, where they are, how big.")
    mood: str = Field(description="Colours and motion in a few words.")
    hold_s: float = Field(description="Seconds to hold the picture.")
    transition_style: TransitionStyle = Field(description=TRANSITION_STYLE_HELP)


class ShowOutline(BaseModel):
    title: str = Field(description="Title of the show.")
    items: list[OutlineItem] = Field(description="The scenes in order, opening first, finale last.")


class EditOp(BaseModel):
    op: Literal["rewrite", "insert", "delete", "move", "retime", "restyle"] = Field(
        description="rewrite = redraw one cue; insert = add a cue before cue `index`; delete = remove cue `index`; "
        "move = put cue `index` before cue `to_index`; retime = change cue `index`'s hold; restyle = change how cue `index` arrives.")
    index: int = Field(description="Cue number on the cue sheet you were shown (1 = first). For insert, the cue the new one goes before; one past the last cue means the end.")
    to_index: int = Field(description="Only for move: the cue it should come before; one past the last cue means the end. Otherwise 0.")
    name: str = Field(description="Only for insert: short title of the new cue. Otherwise ''.")
    instruction: str = Field(description="Only for rewrite and insert: everything the cue should now show, complete enough to draw from without seeing the director's note. Otherwise ''.")
    hold_s: float = Field(description="Only for retime: the new hold in seconds. Otherwise 0.")
    transition_style: Literal["", "morph", "burst", "ripple", "blackout"] = Field(description="Only for restyle: the new arrival. Otherwise ''.")


class EditPlan(BaseModel):
    reply: str = Field(description="One or two plain sentences to the director: what you are changing, or the answer if the note was only a question.")
    title: str = Field(description="A new show title only if the show's subject changed, otherwise ''.")
    ops: list[EditOp] = Field(description="The operations in order. Empty when the note needs no change.")
    drones: int = Field(description="0 keeps the fleet as it is. Only when the director asks for a different number of drones: that number. "
                                    "Every scene is then rebuilt for the new fleet, the same pictures scaled to suit; no operation is needed for that.")

    @model_validator(mode="before")
    @classmethod
    def _older_plans(cls, data):
        # plans written before the fleet could change
        if isinstance(data, dict) and "drones" not in data:
            data = {**data, "drones": 0}
        return data


# --------------------------------------------------------------------------
# Numeric contracts between modules.
# --------------------------------------------------------------------------


@dataclass
class Formation:
    """Output of shapes.build_formation. Arrays are in *slot* order, not drone order."""

    positions: np.ndarray  # (N, 3) float64, world metres
    colors: np.ndarray  # (N, 3) float32 in 0..1; parked drones are 0
    part: np.ndarray  # (N,) int16: index into scene.parts, -1 = parked (dark)
    center: np.ndarray  # (3,) pivot for whole-formation motion
    notes: list[str] = field(default_factory=list)  # what the builder had to change
    ideal_error: float = 0.0  # mean distance (m) of lit drones from the ideal geometry


@dataclass(frozen=True)
class SimParams:
    """Tier-1 point-mass tracking model. Zero wind and noise by default."""

    kp: float = 6.0  # 1/s^2 position gain
    kd: float = 4.5  # 1/s velocity gain
    ki: float = 1.5  # 1/s^3 integral gain, rejects steady wind
    accel_authority: float = 1.9  # vehicle can pull this multiple of Limits.a_max (5.7 m/s^2, about a 30 degree tilt limit)
    speed_authority: float = 1.3  # and this multiple of Limits.v_max
    wind_mean: tuple[float, float, float] = (0.0, 0.0, 0.0)  # m/s
    gust_sigma: float = 0.0  # m/s, std of gust speed per axis
    gust_tau: float = 3.0  # s, gust correlation time
    gust_shared: float = 0.7  # 0..1 share of gust variance common to the whole swarm
    drag: float = 0.35  # 1/s: wind acceleration = drag * (wind - velocity)
    pos_noise_sigma: float = 0.0  # m, std of slowly varying position-estimate error per axis
    pos_noise_tau: float = 5.0  # s


@dataclass
class Recording:
    """A flown show at fixed frame rate. Arrays are in drone order."""

    fps: float
    t: np.ndarray  # (F,) seconds
    ref: np.ndarray  # (F, N, 3) float32 planned positions
    pos: np.ndarray  # (F, N, 3) float32 simulated positions
    rgb: np.ndarray  # (F, N, 3) uint8 LED colour
    events: list[dict] = field(default_factory=list)  # one SceneEvent dict per scene, see docs/PLAN.md
    meta: dict = field(default_factory=dict)  # limits, sim params, model, prompts, show spec

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            fps=np.float64(self.fps),
            t=self.t.astype(np.float64),
            ref=self.ref.astype(np.float32),
            pos=self.pos.astype(np.float32),
            rgb=self.rgb.astype(np.uint8),
            events=np.array(json.dumps(self.events)),
            meta=np.array(json.dumps(self.meta)),
        )
        return path if path.suffix == ".npz" else path.with_suffix(path.suffix + ".npz")

    @classmethod
    def load(cls, path: str | Path) -> "Recording":
        with np.load(Path(path), allow_pickle=False) as z:
            return cls(
                fps=float(z["fps"]),
                t=z["t"],
                ref=z["ref"],
                pos=z["pos"],
                rgb=z["rgb"],
                events=json.loads(str(z["events"])),
                meta=json.loads(str(z["meta"])),
            )

    @property
    def n_frames(self) -> int:
        return int(self.t.shape[0])

    @property
    def n_drones(self) -> int:
        return int(self.pos.shape[1])


# --------------------------------------------------------------------------
# Choreographer contract (LLM or scripted).
# --------------------------------------------------------------------------


@dataclass
class ShowContext:
    t: float  # show clock when the request is made, seconds
    remaining_s: float  # time left before the landing must start
    brief: str  # the show's theme
    new_prompts: list[str]  # audience requests received since the previous request
    history: list[str]  # one line per scene already flown
    feedback: str  # what the safety layer changed or rejected last time, '' if nothing
    limits: Limits


@dataclass
class SceneResult:
    scene: Scene | None
    latency_s: float  # wall-clock seconds the choreographer took
    error: str = ""
    usage: dict = field(default_factory=dict)
    model: str = ""


class Choreographer(Protocol):
    name: str

    def next_scene(self, ctx: ShowContext) -> SceneResult: ...
