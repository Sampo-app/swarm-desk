"""Command line: run a show, measure it, render it, view it."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from .types import Limits, Recording, SimParams


def _limits(args, rec: Recording | None = None) -> Limits:
    if rec is not None and rec.meta.get("limits"):
        return Limits.from_dict(rec.meta["limits"])
    limits = Limits()
    if getattr(args, "drones", None):
        limits = replace(limits, n_drones=args.drones)
    return limits


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Read KEY=VALUE lines from .env into the environment (existing variables win)."""
    import os

    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip().removeprefix("export ").strip(), value.strip().strip("'\""))


def cmd_run(args) -> int:
    from .engine import EngineConfig, ShowEngine, ShowSpec
    from .llm import ClaudeChoreographer, ClaudeCodeChoreographer, ScriptedChoreographer
    from .metrics import compute_metrics, format_report

    spec = ShowSpec.load(args.spec)
    if args.duration:
        spec.duration_s = args.duration
    limits = _limits(args)
    sim = SimParams(
        wind_mean=tuple(args.wind),
        gust_sigma=args.gust,
        pos_noise_sigma=args.noise,
    )
    from .engine import preflight

    limits, pre_notes, go = preflight(limits, sim)
    for note in pre_notes:
        print(f"preflight: {note}")
    if not go and not args.force:
        print("preflight: staying on the ground (use --force to fly anyway)")
        return 3
    live = args.mode == "live"
    if live:
        _load_dotenv()
        if args.backend == "claude-code":
            chor = ClaudeCodeChoreographer(limits, model="opus" if args.model == "claude-opus-5-5" else args.model, effort=args.effort)
        else:
            chor = ClaudeChoreographer(limits, model=args.model, effort=args.effort, fast=args.fast)
    else:
        if not spec.scenes:
            print(f"{args.spec} has no scenes to play in scripted mode", file=sys.stderr)
            return 2
        chor = ScriptedChoreographer(spec.scenes)
    engine = ShowEngine(spec, chor, limits, sim, EngineConfig(seed=args.seed, live=live), log=print)
    rec = engine.run()
    rec.meta["model"] = args.model if live else "scripted"
    rec.meta["preflight"] = {"go": go, "notes": pre_notes}
    rec.meta["backend"] = args.backend if live else "scripted"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    npz = rec.save(out.with_suffix(".npz"))
    replay = {"brief": spec.brief, "duration_s": spec.duration_s, "prompts": spec.prompts, "scenes": rec.meta["scenes"]}
    out.with_suffix(".scenes.json").write_text(json.dumps(replay, indent=2))
    metrics = compute_metrics(rec, limits)
    out.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    report = format_report(metrics, title=f"{out.name} ({'live' if live else 'scripted'})")
    out.with_suffix(".metrics.md").write_text(report)
    print()
    print(report)
    print(f"\nsaved {npz}")
    return 0


def cmd_metrics(args) -> int:
    from .metrics import compare, compute_metrics, format_report

    rec = Recording.load(args.recording)
    metrics = compute_metrics(rec, _limits(args, rec))
    if args.compare:
        other = Recording.load(args.compare)
        text = compare(metrics, compute_metrics(other, _limits(args, other)), Path(args.recording).stem, Path(args.compare).stem)
    else:
        text = format_report(metrics, title=Path(args.recording).stem)
    if args.out:
        Path(args.out).write_text(text)
    print(text)
    return 0


def cmd_render(args) -> int:
    from .render import render_video

    rec = Recording.load(args.recording)
    out = Path(args.out) if args.out else Path(args.recording).with_suffix(".mp4")
    w, h = (int(v) for v in args.size.lower().split("x"))
    path = render_video(
        rec, out, _limits(args, rec), fps=args.fps, width=w, height=h, camera=args.camera,
        use_actual=not args.ref, hud=not args.no_hud, t0=args.t0, t1=args.t1,
    )
    print(f"saved {path}")
    return 0


def cmd_frame(args) -> int:
    from .render import render_frame

    rec = Recording.load(args.recording)
    w, h = (int(v) for v in args.size.lower().split("x"))
    img = render_frame(rec, args.t, _limits(args, rec), width=w, height=h, camera=args.camera, use_actual=not args.ref, hud=not args.no_hud)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    img.save(args.out)
    print(f"saved {args.out}")
    return 0


def cmd_view(args) -> int:
    from .export_web import export_web, serve

    rec = Recording.load(args.recording)
    out_dir = export_web(rec, Path(args.recording).with_suffix("").as_posix() + "_web", hz=args.hz)
    print(f"exported {out_dir}")
    if not args.no_serve:
        serve(out_dir, port=args.port)
    return 0


def cmd_live(args) -> int:
    import os

    from .engine import preflight
    from .live_server import LiveShow, serve_live
    from .llm import ClaudeChoreographer, ClaudeCodeChoreographer

    _load_dotenv()
    limits = _limits(args)
    sim = SimParams(wind_mean=tuple(args.wind), gust_sigma=args.gust, pos_noise_sigma=args.noise)
    limits, notes, go = preflight(limits, sim)
    for note in notes:
        print(f"preflight: {note}")
    if not go:
        print("preflight: staying on the ground")
        return 3
    backend = args.backend
    if backend == "auto":
        has_key = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
        backend = "api" if has_key else "claude-code"
    if backend == "claude-code":
        model = "opus" if args.model == "claude-opus-5-5" else args.model
        chor = ClaudeCodeChoreographer(limits, model=model, effort=args.effort)
    else:
        model = args.model
        chor = ClaudeChoreographer(limits, model=model, effort=args.effort, fast=args.fast)
    print(f"choreographer: {backend} ({model}, effort {args.effort})")
    show = LiveShow(chor, limits, sim, auto=args.auto, seed=args.seed, backend=backend, model=model,
                    save_dir="shows/designed", sessions_dir="out/sessions", legacy_session="out/studio_session.json")
    serve_live(show, port=args.port, open_browser=not args.no_open)
    return 0


def cmd_design(args) -> int:
    import os

    from .llm import ClaudeChoreographer, ClaudeCodeChoreographer
    from .showmode import design_show

    _load_dotenv()
    limits = _limits(args)
    backend = args.backend
    if backend == "auto":
        backend = "api" if (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")) else "claude-code"
    if backend == "claude-code":
        chor = ClaudeCodeChoreographer(limits, model="opus" if args.model == "claude-opus-5-5" else args.model, effort=args.effort)
    else:
        chor = ClaudeChoreographer(limits, model=args.model, effort=args.effort)
    seen = {"status": "", "ready": -1}

    def progress(plan) -> None:
        done = sum(it.scene is not None for it in plan.items)
        if plan.status != seen["status"] or done != seen["ready"]:
            seen.update(status=plan.status, ready=done)
            print(f"  {plan.status}: {plan.title or '...'} ({done}/{len(plan.items)} scenes written)")

    print(f'designing a {args.duration:.0f} s show with {backend}: "{args.brief}"')
    plan = design_show(chor, args.brief, args.duration, limits, on_change=progress)
    if plan.status == "failed":
        print(f"failed: {plan.error}", file=sys.stderr)
        return 1
    print(f'\n"{plan.title}": estimated {plan.estimate_s:.0f} s (asked {plan.duration_s:.0f} s); timings {plan.latency}')
    for i, it in enumerate(plan.items, 1):
        line = f"{i}. {it.name} [{it.transition_style}, {it.status}]"
        if it.flight_s is not None:
            line += f": {it.flight_s:.1f} s flight, hold {it.hold_s:.0f} s, clearance {it.clearance:.2f} m"
        print(line)
        print(f"     {it.picture}")
        for note in it.notes:
            print(f"     planner: {note}")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(plan.to_spec(), indent=2))
    else:
        out = plan.save()
    print(f"\nsaved {out}\nfly and record it:  uv run swarmdesk run {out} --mode scripted --out out/{out.stem}")
    return 0


def cmd_skyc(args) -> int:
    from .export_skyc import export_skyc

    rec = Recording.load(args.recording)
    out = Path(args.out) if args.out else Path(args.recording).with_suffix(".skyc")
    path = export_skyc(rec, out, _limits(args, rec), title=out.stem)
    print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="swarmdesk", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="fly a show in simulation and save the recording")
    r.add_argument("spec", help="show spec JSON (brief, duration_s, prompts, scenes)")
    r.add_argument("--mode", choices=["live", "scripted"], default="scripted")
    r.add_argument("--out", default="out/show", help="output path stem")
    r.add_argument("--backend", choices=["api", "claude-code"], default="api",
                   help="live mode: Claude API (needs credentials) or the signed-in Claude Code CLI")
    r.add_argument("--model", default="claude-opus-5-5")
    r.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"])
    r.add_argument("--fast", action="store_true", help="fast output mode (premium pricing)")
    r.add_argument("--duration", type=float, help="override the spec's duration_s")
    r.add_argument("--drones", type=int, help="override the number of drones")
    r.add_argument("--wind", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("X", "Y", "Z"), help="mean wind, m/s")
    r.add_argument("--gust", type=float, default=0.0, help="gust std, m/s")
    r.add_argument("--noise", type=float, default=0.0, help="position-estimate error std, m")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--force", action="store_true", help="fly even if the preflight wind check says no-go")
    r.set_defaults(fn=cmd_run)

    m = sub.add_parser("metrics", help="print the metrics report of a recording")
    m.add_argument("recording")
    m.add_argument("--compare", help="second recording to compare against")
    m.add_argument("--out")
    m.set_defaults(fn=cmd_metrics)

    for name, fn, helptext in (("render", cmd_render, "render a recording to mp4"), ("frame", cmd_frame, "render one frame to png")):
        c = sub.add_parser(name, help=helptext)
        c.add_argument("recording")
        c.add_argument("--out", required=(name == "frame"))
        c.add_argument("--camera", default="audience", choices=["audience", "orbit", "top"])
        c.add_argument("--size", default="1280x720")
        c.add_argument("--ref", action="store_true", help="draw planned positions instead of simulated ones")
        c.add_argument("--no-hud", action="store_true")
        if name == "render":
            c.add_argument("--fps", type=int, default=30)
            c.add_argument("--t0", type=float)
            c.add_argument("--t1", type=float)
        else:
            c.add_argument("--t", type=float, required=True)
        c.set_defaults(fn=fn)

    v = sub.add_parser("view", help="export a recording for the browser viewer and serve it")
    v.add_argument("recording")
    v.add_argument("--hz", type=float, default=10.0)
    v.add_argument("--port", type=int, default=8765)
    v.add_argument("--no-serve", action="store_true")
    v.set_defaults(fn=cmd_view)

    lv = sub.add_parser("live", help="interactive app: type requests in the browser, watch the swarm fly them")
    lv.add_argument("--backend", choices=["auto", "api", "claude-code"], default="auto",
                    help="auto = Claude API when credentials are set, otherwise the signed-in Claude Code CLI")
    lv.add_argument("--model", default="claude-opus-5-5")
    lv.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"])
    lv.add_argument("--fast", action="store_true", help="fast output mode (API backend, premium pricing)")
    lv.add_argument("--auto", action="store_true", help="the model keeps writing scenes without being asked")
    lv.add_argument("--port", type=int, default=8770)
    lv.add_argument("--no-open", action="store_true", help="do not open the browser")
    lv.add_argument("--drones", type=int, help="override the number of drones")
    lv.add_argument("--wind", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("X", "Y", "Z"))
    lv.add_argument("--gust", type=float, default=0.0)
    lv.add_argument("--noise", type=float, default=0.0)
    lv.add_argument("--seed", type=int, default=0)
    lv.set_defaults(fn=cmd_live)

    d = sub.add_parser("design", help="one brief -> a whole show: storyboard, scenes, ground safety check, show file")
    d.add_argument("brief", help='what the show is about, e.g. "a show about the ocean"')
    d.add_argument("--duration", type=float, default=120.0, help="target length in seconds")
    d.add_argument("--out", help="where to write the show file (default shows/designed/<title>.json)")
    d.add_argument("--backend", choices=["auto", "api", "claude-code"], default="auto")
    d.add_argument("--model", default="claude-opus-5-5")
    d.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"])
    d.add_argument("--drones", type=int, help="override the number of drones")
    d.set_defaults(fn=cmd_design)

    k = sub.add_parser("skyc", help="export a recording as a Skybrush compiled show (.skyc)")
    k.add_argument("recording")
    k.add_argument("--out")
    k.set_defaults(fn=cmd_skyc)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
