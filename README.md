# swarm-show

A live drone light show where a language model writes the choreography while the
swarm is in the air, and a deterministic layer keeps every drone safe.

The model never outputs drone coordinates. It writes a small scene description
(shapes, colours, motion, timing). Code turns that into positions for 500 drones,
assigns drones to positions, plans the flight, checks separation, speed,
acceleration and the geofence, and weakens or refuses anything that fails. If the
model is slow or wrong, the swarm keeps flying the scene it already has.

Built for the drone swarms track of Robotics' First Exam (January 2027).

## Run it

    uv sync
    uv run pytest

    # the studio: brief -> show, scrub it on a timeline, steer it by writing notes, fly it live
    uv run swarmshow live

The studio opens at `/`. Give a brief and a length: the model drafts the show (revision A), and
the whole show is flown in simulation so you can play and scrub it on a cue sheet with one block
per picture. Write a note in the Redlines column ("make the whale bigger and pink", "add an octopus
before the finale") and the model redraws what you asked for as a new lettered revision; step back
to any earlier one. "Fly it live" hands the revision to the real-time engine. Design and protocol:
`docs/STUDIO.md`. The earlier request-only page is at `/live.html` (`docs/LIVE_APP.md`).

It uses the Claude API when credentials are set, otherwise the signed-in Claude Code CLI.

Show mode, in the app or from the command line: one brief becomes a whole show. The model writes
a storyboard, every scene is written in parallel, each scene and transition is checked on the
ground, and the show is fitted to the length you asked for.

    uv run swarmshow design "a show about the ocean" --duration 120
    uv run swarmshow run shows/designed/<title>.json --mode scripted --out out/ocean
    uv run swarmshow render out/ocean.npz

Scenes arrive by one of four transitions: morph, burst, ripple, blackout.

Recorded shows, for measurement and video:

    # preprogrammed show (no API key needed)
    uv run swarmshow run shows/demo.json --mode scripted --out out/scripted

    # live show: Claude writes each scene as the show runs
    export ANTHROPIC_API_KEY=...          # or put it in .env
    uv run swarmshow run shows/demo.json --mode live --out out/live
    # no API key? use the signed-in Claude Code CLI instead (adds about 1 s per request)
    uv run swarmshow run shows/demo.json --mode live --backend claude-code --out out/live

    # the same scenes the live run produced, replayed as a preprogrammed show
    uv run swarmshow run out/live.scenes.json --mode scripted --out out/live_replay

    uv run swarmshow metrics out/live.npz --compare out/live_replay.npz
    uv run swarmshow render out/live.npz            # mp4, audience camera
    uv run swarmshow view out/live.npz              # interactive 3D viewer in the browser

    uv run swarmshow skyc out/live.npz              # Skybrush compiled show file
    # a show made in the studio: press Export beside the version (saves <title>-<letter>.skyc)

Add wind and sensor error to any run: `--wind 4 1 0 --gust 1.5 --noise 0.05`. A preflight check
reduces planned acceleration for the wind, or refuses to take off.

Quadrotor physics check (Crazyflow, separate environment because of its dependencies):

    uv venv .venv-cf --python 3.12 && uv pip install --python .venv-cf/bin/python crazyflow
    .venv-cf/bin/python scripts/tier2_crazyflow.py out/live.npz --drones 500

`scripts/evidence.sh` regenerates everything quoted in `docs/PROPOSAL.md`.

## How it fits together

    choreographer (Claude or a script)  ->  Scene
    shapes.py     Scene -> 500 slots, every pair at least 2.2 m apart, inside the geofence
    planner.py    optimal assignment, synchronised straight-line transitions, verified motions
    engine.py     the show clock: requests, latency, holds, audience prompts, landing (batch or real time)
    showmode.py   one brief -> storyboard -> scenes -> ground safety check
    studio.py     revisions, the simulated preview, director's notes -> edits
    live_server.py  the live app's server; page in viewer/live.html
    sim.py        point-mass swarm with tracking lag, wind, gusts, position error
    metrics.py    separation, speed, tracking error, latency, how often the safety layer stepped in
    render.py     night-sky video
    export_skyc.py  Skybrush .skyc export
    viewer/       three.js viewer

`docs/PLAN.md` has the full spec and the reasoning behind the numbers.

## What this is not

The simulator is a point-mass model. It says nothing certain about real aircraft:
no rotor dynamics, no battery, no radio loss, no downwash. The limits in
`types.Limits` are placeholders for a generic show drone until the real hardware
is known.
