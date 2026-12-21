#!/bin/sh
# Regenerate the evidence behind docs/PROPOSAL.md: recordings, metrics, videos, Skybrush files.
# Usage: scripts/evidence.sh                 scripted baseline, wind cases
#        scripts/evidence.sh live            also the live Claude run through the API (needs credentials)
#        scripts/evidence.sh live claude-code   live run through the signed-in Claude Code CLI
set -e
cd "$(dirname "$0")/.."
mkdir -p out

uv run swarmdesk run shows/demo.json --mode scripted --out out/scripted
uv run swarmdesk run shows/demo.json --mode scripted --out out/scripted_wind --wind 4 1 0 --gust 1.5 --noise 0.05
# the storm case is expected to be refused by the preflight check (exit code 3)
uv run swarmdesk run shows/demo.json --mode scripted --out out/scripted_storm --wind 7 2 0 --gust 3 --noise 0.10 || true
uv run swarmdesk render out/scripted.npz --out out/scripted.mp4
uv run swarmdesk skyc out/scripted.npz

if [ "$1" = "live" ]; then
  uv run swarmdesk run shows/demo.json --mode live --backend "${2:-api}" --out out/live
  uv run swarmdesk run out/live.scenes.json --mode scripted --out out/live_replay
  uv run swarmdesk metrics out/live_replay.npz --compare out/live.npz --out out/replay_vs_live.md
  uv run swarmdesk render out/live.npz --out out/live.mp4
  uv run swarmdesk skyc out/live.npz
  if [ -x .venv-cf/bin/python ]; then
    .venv-cf/bin/python scripts/tier2_crazyflow.py out/live.npz --drones 500 --out out/live.tier2.json
  fi
fi
