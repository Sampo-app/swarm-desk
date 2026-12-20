# swarm-show build spec

Live LLM-choreographed drone light show, 500 drones, with a deterministic safety
layer. Target: Robotics' First Exam, drone swarms track (apply by 2026-12-22).

## Pipeline

    choreographer (LLM or script) -> Scene (pure data)
      -> shapes.build_formation   -> Formation: 500 target slots, spaced >= formation_spacing
      -> planner.plan_transition  -> Transition: assignment + synchronised straight lines, verified
      -> planner.plan_hold        -> HoldPlan: whole-formation motion, verified, degraded if unsafe
      -> engine                   -> reference positions at 20 Hz
      -> sim.SwarmSim             -> simulated positions (tracking lag, wind, estimate noise)
      -> Recording                -> metrics / render (mp4) / web viewer

The LLM never outputs coordinates per drone and never bypasses the planner.

## Shared contracts (read these first, do not edit them)

- `src/swarmshow/types.py`: Limits, Scene DSL (Part, Motion, LightFx, Scene), Formation,
  SimParams, Recording (save/load), ShowContext, SceneResult, Choreographer, SceneError, PlanError.
- `src/swarmshow/geom.py`: minjerk, smoothstep, min_pairwise_distance, rot_z, local_to_world,
  in_fence, ground_grid, hex_to_rgb.

World frame, metres: x = audience's right, y = away from audience, z = up.
Arrays are numpy. "Slot order" = order of a Formation's arrays. "Drone order" = fixed drone ids.

Why 2.2 m and 1.5 m: with a sum-of-squared-distance optimal assignment and synchronised
straight-line motion, two formations spaced >= s give in-flight clearance >= s / sqrt(2)
(Turpin et al., CAPT). 2.2 / sqrt(2) = 1.556 > 1.5. We still verify every plan numerically.

## Rules for every module

- Python 3.12, numpy/scipy/pillow only (no new dependencies without asking the lead).
- Run tests with `uv run pytest tests/test_<module>.py` from the repo root.
- Touch only the files you own. If a contract in types.py or geom.py is wrong or missing
  something, do not edit it: say so in your final report.
- Deterministic: same inputs, same outputs. Any randomness takes a seed.
- Rough but correct first version. The numbered guarantees below must hold and be tested.

## Module A: shapes (owner: agent A)

Files: `src/swarmshow/shapes.py`, `tests/test_shapes.py`

    def build_formation(scene: Scene, limits: Limits, seed: int = 0) -> Formation

Guarantees:
1. Exactly `limits.n_drones` slots.
2. Every pair of slots is >= `limits.formation_spacing` apart (check with geom.min_pairwise_distance).
3. Every slot is inside the geofence.
4. Raises SceneError for an unusable scene (no parts, more than 8 parts, no positive weight).
   Otherwise never fails: out-of-range numbers are clamped and reported in `notes`.
5. Typical scene builds in under 1.5 s on an M3.

Method (candidates + greedy acceptance):
- Quotas: split n_drones across parts by weight (largest remainder), in part order.
- Each part is a candidate generator in local (u, v, w) coordinates (u right, v up, w away),
  organised in shells. Shell 0 is the ideal geometry sampled densely (step about spacing / 8
  along curves, in order). Higher shells are offset copies ("lanes") at multiples of the
  spacing: for curves alternate in-plane and depth offsets; for filled 2D regions use depth
  layers; for 3D shells use concentric shells; for solids use a 3D lattice.
- World position = geom.local_to_world(uvw, yaw, tilt, roll) + show_center + part.center.
- Accept a candidate only if it is inside the fence and no already accepted slot (from any
  part) is closer than formation_spacing. Use one global spatial hash with cell size = spacing.
- A part stops at its quota. If its shells run out (cap around 40), the remainder is parked.
- Parked drones: dark (colour 0, part = -1), placed through the same acceptor on a grid in the
  back plane (y near fence_max y), filling from low altitude upward.
- Colours: `color`, optional `color2` with gradient vertical (by z), horizontal (by x) or
  radial (from the part centre), over the part's own extent.
- `center` = centroid of lit slots. `ideal_error` = mean distance from each lit slot to the
  nearest shell-0 candidate of its part. `notes` = plain sentences such as
  "ring drawn as 3 lanes", "12 drones parked", "size clamped to 150 m".

Primitives (size = largest dimension, all centred at the local origin, drawn in the u-v plane):
ring (circle; filled = disc), disc, sphere (shell; filled = ball), line (along u),
polyline / polygon (`points` scaled by size/2; polygon closed; filled polygon = interior),
helix (axis along v, height = size, radius = size/4, 3 turns), box (cube wireframe; filled = solid),
torus (axis along w, major radius 0.35*size, minor 0.15*size, surface),
text (PIL-rendered string, filled glyphs, width = size), heart (parametric outline; filled option),
star (5-point outline; filled option), spiral (Archimedean, 3 turns, outer radius size/2).

Tests: each primitive alone, a mixed 5-part scene, overlapping parts, 500 drones on a 10 m ring
(must thicken or park, never violate spacing), text "HELLO", degenerate inputs, determinism, timing.

## Module B: planner (owner: agent B)

Files: `src/swarmshow/planner.py`, `tests/test_planner.py`

    def assign(start: np.ndarray, goal: np.ndarray) -> np.ndarray
        # perm with drone i -> goal[perm[i]], minimising the sum of squared distances
        # (scipy.optimize.linear_sum_assignment)

    def exact_min_clearance(start: np.ndarray, goal: np.ndarray) -> float
        # exact minimum pairwise distance over synchronised straight-line motion
        # p_i(s) = (1 - s) start_i + s goal_i, s in [0, 1] (closed form per pair, vectorised)

    @dataclass
    class Transition:
        start: np.ndarray      # (N, 3) drone order
        goal: np.ndarray       # (N, 3) drone order
        slot: np.ndarray       # (N,) int: drone i takes formation slot slot[i]
        duration: float        # seconds actually used
        requested: float
        min_clearance: float
        max_speed: float
        max_accel: float
        notes: list[str]
        def state(self, tau: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]
            # (pos, vel, acc) at tau seconds after departure, clamped to [0, duration]

    def plan_transition(start: np.ndarray, target_positions: np.ndarray, limits: Limits,
                        requested_s: float) -> Transition

    class HoldPlan:
        kind: str; period_s: float; amplitude: float; notes: list[str]
        def reset(self) -> None
        def step(self, dt: float, leaving: bool) -> tuple[np.ndarray, bool]
            # advance dt; returns (positions (N, 3) drone order, done)
            # done is True only once `leaving` was requested and the formation is at rest

    def plan_hold(base: np.ndarray, center: np.ndarray, motion: Motion, limits: Limits) -> HoldPlan

    def verify_frames(frames: np.ndarray, dt: float, limits: Limits, *, check_fence: bool = True,
                      fence_z_min: bool = True) -> dict
        # frames (F, N, 3). keys: min_separation, max_speed, max_accel, fence_violations, ok

Transition: min-jerk time scaling (geom.minjerk) shared by all drones.
duration = max(requested_s, 1.875 * Dmax / v_max, sqrt(5.7735 * Dmax / a_max)) where Dmax is the
longest drone path. Add a note when the duration was stretched. Raise PlanError when
exact_min_clearance < limits.min_separation.

Hold: a phase advances at 2*pi / period_s. An envelope e ramps 0 -> 1 with geom.smoothstep over
RAMP_S = 2.0 s at the start and back to 0 once `leaving` is True; `done` when it reaches 0.
- none: static. done as soon as leaving.
- spin: rotate about the vertical axis through `center`; angle rate = 2*pi/period * e. The rest
  pose after leaving stays rotated.
- sway: rotate about the vertical axis by amplitude_deg * e * sin(phase).
- pulse: scale about `center` by 1 + amplitude * e * (1 - cos(phase)) / 2 (never below 1).
- wave: z += amplitude * e * sin(phase - 2*pi * x / 40).
- bob: z += amplitude * e * sin(phase).
plan_hold verifies by simulating at dt = 0.05: ramp up, 1.25 periods, then leaving, for at least
3 different leave phases, through verify_frames. If not ok: weaken (amplitude * 0.6, or
period * 1.4 for spin) and retry up to 6 times, then fall back to kind "none". Every change goes
in `notes`.

Guarantees to test: assignment is a permutation; random 500-drone formation pairs spaced >= 2.2 m
give min_clearance >= 1.5; exact_min_clearance agrees with dense sampling; speed and acceleration
stay within limits; duration stretch works; every hold kind passes verify_frames including the
ramp-down; a spin that would leave the fence is weakened or dropped; HoldPlan returns to rest.

## Module C: sim and metrics (owner: agent C)

Files: `src/swarmshow/sim.py`, `src/swarmshow/metrics.py`, `tests/test_sim.py`, `tests/test_metrics.py`

    class SwarmSim:
        def __init__(self, positions0: np.ndarray, limits: Limits,
                     params: SimParams = SimParams(), seed: int = 0)
        positions: np.ndarray   # (N, 3) true positions
        velocities: np.ndarray
        def step(self, ref_pos, ref_vel, ref_acc, dt: float) -> np.ndarray   # returns positions

Point-mass model per drone, vectorised:
- estimate error b: Ornstein-Uhlenbeck per axis (pos_noise_sigma, pos_noise_tau). Controller sees p + b.
- command = ref_acc + kp (ref_pos - p - b) + kd (ref_vel - v) + ki * integral + drag * ref_vel,
  norm clipped to a_max * accel_authority; integral clamped.
- wind = wind_mean + shared gust + per-drone gust (OU with gust_sigma, gust_tau; variance split
  by gust_shared). acceleration = command + drag * (wind - v).
- semi-implicit Euler with substeps <= 0.02 s; speed clipped to v_max * speed_authority.
With zero wind and noise, tracking error on a min-jerk move within limits must stay under 0.15 m.

    def compute_metrics(rec: Recording, limits: Limits) -> dict
    def format_report(metrics: dict, title: str = "") -> str          # markdown
    def compare(a: dict, b: dict, name_a: str, name_b: str) -> str    # markdown, side by side

Metric keys: duration_s, n_drones, n_scenes, n_rejected,
min_separation_ref, min_separation_actual (and *_t, the time it happened),
frames_below_min_ref, frames_below_min_actual, max_speed_ref, max_speed_actual,
max_accel_ref, max_accel_actual, tracking_error_mean, tracking_error_p95, tracking_error_max,
fence_violations_ref, fence_violations_actual (the z floor is not checked before the first
event's t_arrive nor after the landing event's t_depart), path_length_mean,
latency_mean, latency_p95, latency_max, late_total_s, override_rate (share of scene events with
notes or rejected), prompt_delay_mean, prompt_delay_max (from rec.meta["prompt_log"], entries
{"t": .., "text": .., "t_first_motion": ..} where t_first_motion may be null), scenes (list of
per-event dicts with the fields that matter).

Scene event dicts (written by the engine into rec.events):
index, kind ("scene" | "landing"), name, caption, responds_to, source, model, t_request, t_ready,
latency_s, plan_s, t_depart, t_arrive, transition_requested_s, transition_s, hold_requested_s,
t_leave, late_s, min_clearance, max_speed, max_accel, n_parked, ideal_error, notes, rejected,
error, usage. Rejected events have null t_depart / t_arrive. Treat any missing key as null.

## Module D: render (owner: agent D)

Files: `src/swarmshow/render.py`, `tests/test_render.py`

    def render_frame(rec, t: float, limits: Limits, *, width=1280, height=720, camera="audience",
                     use_actual=True, hud=True) -> PIL.Image.Image
    def render_video(rec, out_path, limits: Limits, *, fps=30, width=1280, height=720,
                     camera="audience", use_actual=True, hud=True, t0=None, t1=None) -> Path

Software renderer, numpy + PIL, frames piped to the `ffmpeg` binary (rawvideo rgb24 -> libx264,
yuv420p). Night sky gradient, a few fixed stars, a ground line. Each lit drone is an additive
Gaussian glow whose size and brightness fall with distance. Dark drones are not drawn.
Cameras: "audience" (pinhole at limits.audience looking at limits.show_center, field of view that
fits the geofence), "orbit" (circles the show centre at 200 m, one turn per 60 s), "top".
Positions are interpolated linearly between recording frames.
HUD (PIL text): scene name and caption (from the event whose t_depart <= t), the most recent
audience prompt from rec.meta["prompt_log"] for 6 s after its time, a "model thinking" marker
between an event's t_request and t_ready, clock, current minimum separation.
Tests build a synthetic Recording (no other module needed), render a frame and a 2 s clip,
check size, non-black pixels, and that the mp4 exists and is non-empty.

## Module E: web viewer (owner: agent E)

Files: `src/swarmshow/export_web.py`, `viewer/index.html`, `viewer/viewer.js`, `tests/test_export_web.py`

    def export_web(rec, out_dir, hz: float = 10.0) -> Path
        # writes show.json (fps, n_drones, n_frames, limits, events, prompt_log, meta),
        # pos.bin (float32, F*N*3), rgb.bin (uint8, F*N*3); copies the viewer files next to them
    def serve(directory, port: int = 8765) -> None    # blocking static server

Viewer: three.js from a CDN import map, additive point sprites, orbit controls, "audience view"
button, play/pause, scrubber, speed, HUD with scene name, caption, prompt and clock, geofence
wireframe, ground grid. Linear interpolation between frames.

## Lead (wiring)

Files: `src/swarmshow/llm.py` (Claude choreographer), `src/swarmshow/engine.py` (virtual-time live
loop, light effects, recording), `src/swarmshow/cli.py`, `shows/*.json`, `tests/test_engine.py`,
later `src/swarmshow/export_skyc.py` and `docs/PROPOSAL.md`.

Verification by the lead: full test suite, scripted show end to end, live LLM show end to end,
metrics report, rendered clip inspected frame by frame, baseline comparison.
