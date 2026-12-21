"""Live app server: the show runs in real time and a browser page drives it.

Protocol: docs/LIVE_APP.md. Standard library only. Binds to localhost.
"""

from __future__ import annotations

import json
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from .engine import EngineConfig, ShowEngine, ShowSpec
from .geom import min_pairwise_distance
from .showmode import ShowPlan, design_show
from .studio import Busy, Library, Studio
from .types import Choreographer, Limits, SimParams

VIEWER_DIR = Path(__file__).resolve().parents[2] / "viewer"
STATIC = {"/": ("studio.html", "text/html; charset=utf-8"), "/studio.html": ("studio.html", "text/html; charset=utf-8"),
          "/studio.js": ("studio.js", "text/javascript; charset=utf-8"),
          "/live.html": ("live.html", "text/html; charset=utf-8"), "/live.js": ("live.js", "text/javascript; charset=utf-8")}
BRIEF = (
    "An open, improvised night-sky show for a live audience. Draw what they ask for; "
    "when nobody is asking, keep the sky interesting and varied."
)


class LiveShow:
    """Owns the engine and the thread that ticks it against the wall clock."""

    def __init__(self, choreographer: Choreographer, limits: Limits = Limits(), sim_params: SimParams = SimParams(),
                 *, auto: bool = False, seed: int = 0, backend: str = "", model: str = "", log=print,
                 save_dir: str | Path | None = None, sessions_dir: str | Path | None = None,
                 legacy_session: str | Path | None = None):
        cfg = EngineConfig(seed=seed, live=True, realtime=True, interactive=True, auto_continue=auto)
        self.engine = ShowEngine(ShowSpec(brief=BRIEF, duration_s=float("inf")), choreographer, limits, sim_params, cfg, log=log)
        self.limits = limits
        self.backend = backend
        self.model = model
        self.latest = b""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self.chor = choreographer
        self.seed = seed
        self.save_dir = save_dir  # designed shows are written here as show files; None = do not save
        # every show a person designs is its own studio; `self.studio` is the one that is open
        self.library = Library(choreographer, limits, sim_params, seed, folder=sessions_dir, legacy=legacy_session)
        self.plan: ShowPlan | None = None
        self._plan_lock = threading.Lock()
        self._plan_cancel = threading.Event()
        self._version_base = 0  # keeps show_version increasing across successive shows

    @property
    def studio(self) -> Studio:
        return self.library.current

    def in_flight(self) -> bool:
        """The open show cannot change while the swarm is up: the timeline on screen is the one being flown."""
        return bool(self.studio.flying or self.engine.state in ("transition", "hold", "landing"))

    def studio_state(self) -> dict:
        return {**self.studio.state(), "version": self.library.version(), "shows": self.library.shows()}

    def start(self) -> None:
        t, _ref, pos, rgb = self.engine.tick()
        self.latest = self._pack(t, pos, rgb)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        dt = self.engine.dt
        due = time.perf_counter()
        while not self._stop.is_set():
            engine = self.engine  # fly_studio may swap it for one with another number of drones
            t, _ref, pos, rgb = engine.tick()
            self.latest = self._pack(t, pos, rgb, engine)
            due += dt
            wait = due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            elif wait < -0.5:
                due = time.perf_counter()  # fell behind (a heavy planning step): do not sprint to catch up

    # ---------------------------------------------------------------- studio

    def fly_studio(self) -> bool:
        """Hand the studio's current revision to the real-time engine."""
        studio = self.studio
        items = studio.flight_items()
        if not items:
            return False
        fleet = studio.fleet()
        if fleet.n_drones != self.engine.limits.n_drones:
            if self.in_flight():
                return False
            self._swap_engine(fleet)

        def on_item(n: int, status: str) -> None:
            if status == "flying":
                studio.flying_cue = n
            elif studio.flying_cue == n:
                studio.flying_cue = None

        def on_end() -> None:
            studio.flying, studio.flying_cue = False, None
            studio._touch()

        self._plan_cancel.set()
        studio.flying, studio.flying_cue = True, None
        studio._touch()
        self.engine.note("show", f'flying "{studio.rev.title}" revision {studio.rev.letter}: {len(items)} cues')
        self.engine.load_show(items, on_item, on_end)
        return True

    def _swap_engine(self, limits: Limits) -> None:
        """A version built for another number of drones needs another swarm. Only ever on the ground."""
        old = self.engine
        brief = getattr(self.chor, "for_fleet", None)  # audience requests are answered for this fleet too
        engine = ShowEngine(old.spec, brief(limits) if brief is not None else self.chor, limits, old.sim_params, old.cfg, log=old.log)
        engine.journal = old.journal  # one log across swarms: pages read it by position
        engine.auto = old.auto
        self.engine = engine

    # ------------------------------------------------------------- show mode

    def show_version(self) -> int:
        plan = self.plan
        return self._version_base + (plan.version if plan is not None else 0)

    def show_public(self) -> dict:
        plan = self.plan
        if plan is None:
            return {"version": self._version_base, "status": "idle", "brief": "", "title": "", "duration_s": None,
                    "estimate_s": None, "elapsed_s": 0.0, "error": "", "items": []}
        return {**plan.public(), "version": self.show_version()}

    def start_show(self, brief: str, duration_s: float) -> None:
        """Design a whole show in the background, then hand the cleared scenes to the engine."""
        with self._plan_lock:
            self._plan_cancel.set()  # stop a design in progress
            self.engine.cancel_show()
            self._version_base = self.show_version() + 1
            cancel = self._plan_cancel = threading.Event()
            plan = self.plan = ShowPlan(brief=brief, duration_s=float(duration_s))
        engine = self.engine
        start = engine.ref.copy() if engine.airborne else None
        engine.note("show", f'designing a {duration_s:.0f} s show: "{brief}"')

        def on_item(index: int, status: str) -> None:
            if self.plan is plan and 0 <= index < len(plan.items):
                plan.items[index].status = status
                plan.touch()

        def on_end() -> None:
            if self.plan is plan and plan.status == "flying":
                plan.status = "finished"
                plan.touch()

        def work() -> None:
            design_show(self.chor, brief, duration_s, self.limits, start, cancel=cancel, seed=self.seed, plan=plan)
            if cancel.is_set() or self.plan is not plan:
                return
            if plan.status != "flying":
                engine.note("error", f"show design failed: {plan.error}")
                return
            for it in plan.items:
                for note in it.notes:
                    engine.note("planner", f"{it.name}: {note}")
            try:
                saved = plan.save(self.save_dir) if self.save_dir is not None else None
            except OSError:
                saved = None
            lat = plan.latency
            engine.note("show", f'"{plan.title}": {sum(it.status == "ready" for it in plan.items)} of {len(plan.items)} scenes '
                                f'cleared, about {plan.estimate_s:.0f} s (asked {plan.duration_s:.0f} s). Designed in '
                                f'{lat.get("outline", 0) + lat.get("scenes", 0):.0f} s, checked in {lat.get("check", 0):.1f} s'
                                + (f"; saved to {saved}" if saved else ""))
            engine.load_show(plan.ready_scenes(), on_item, on_end)

        threading.Thread(target=work, daemon=True).start()

    def cancel_show(self) -> None:
        with self._plan_lock:
            self._plan_cancel.set()
            self.engine.cancel_show()
            plan = self.plan
            if plan is not None and plan.status in ("outlining", "designing", "checking", "flying"):
                plan.status, plan.error = ("finished", "") if plan.status == "flying" else ("failed", "cancelled")
                plan.finished = plan.finished or time.perf_counter()
                plan.touch()

    def _pack(self, t: float, pos: np.ndarray, rgb: np.ndarray, engine: ShowEngine | None = None) -> bytes:
        e = engine or self.engine
        flying = e.state in ("transition", "hold", "landing")
        scene = e.hold_scene if e.state in ("transition", "hold") else None
        inflight = e.inflight
        meta = {
            "seq": e.k,
            "t": round(t, 2),
            "state": e.state if e.state in ("ground", "transition", "hold", "landing") else "ground",
            "scene": {"name": scene.name, "caption": scene.caption, "responds_to": scene.responds_to} if scene else None,
            "thinking": inflight is not None,
            "thinking_s": round(time.perf_counter() - inflight["wall0"], 1) if inflight else 0.0,
            "waiting": [p["text"] for p in e.prompt_log if p["state"] in ("waiting", "in_request")],
            "min_sep": round(min_pairwise_distance(pos), 2) if flying else None,
            "auto": bool(e.auto),
            "log_len": len(e.journal),
            "cue": self.studio.flying_cue if self.studio.flying else None,
            # the show's next scene: where the timeline waits while an audience request is in the air
            "next_cue": self._next_cue(e) if self.studio.flying else None,
            # progress through the current move (0..1) or seconds into the current hold: the page turns
            # these into a position on the studio timeline
            "u": round(float(np.clip((t - e.tr_t0) / max(e.tr.duration, 1e-6), 0.0, 1.0)), 4)
                 if e.state in ("transition", "landing") and e.tr is not None else None,
            "held": round(t - e.hold_t0, 2) if e.state == "hold" else None,
            "show_version": self.show_version(),
            "show_status": self.plan.status if self.plan is not None else "idle",
        }
        blob = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        blob += b" " * (-(4 + len(blob)) % 4)  # positions must start on a 4-byte boundary
        return (struct.pack("<I", len(blob)) + blob
                + np.ascontiguousarray(pos, dtype="<f4").tobytes()
                + np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())

    def _next_cue(self, engine: ShowEngine | None = None) -> int | None:
        e = engine or self.engine
        item = e.pending.queue_item if e.pending is not None and e.pending.queue_item is not None else (e.queue[0] if e.queue else None)
        return int(item["index"]) if item is not None else None

    def live_state(self) -> dict:
        """Is the swarm up (or about to be)? The studio page switches between preview and live on this."""
        state = self.engine.state if self.engine.state in ("transition", "hold", "landing") else "ground"
        return {"live": bool(self.studio.flying or state != "ground"), "state": state}

    def config(self) -> dict:
        lim = self.limits
        return {
            "n_drones": lim.n_drones,
            "fps": self.engine.cfg.fps,
            "backend": self.backend,
            "model": self.model,
            "limits": {
                "fence_min": list(lim.fence_min), "fence_max": list(lim.fence_max),
                "show_center": list(lim.show_center), "audience": list(lim.audience),
                "min_separation": lim.min_separation, "formation_spacing": lim.formation_spacing,
                "v_max": lim.v_max, "a_max": lim.a_max,
            },
        }


def make_handler(show: LiveShow):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args) -> None:  # 20 requests a second: stay quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

        def _body(self) -> dict:
            try:
                raw = self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 65536))
                data = json.loads(raw or b"{}")
                return data if isinstance(data, dict) else {}
            except (ValueError, UnicodeDecodeError):
                return {}

        def do_GET(self) -> None:
            url = urlparse(self.path)
            if url.path in STATIC:
                name, ctype = STATIC[url.path]
                path = VIEWER_DIR / name
                if not path.is_file():
                    self._send(404, f"{name} is missing".encode(), "text/plain; charset=utf-8")
                else:
                    self._send(200, path.read_bytes(), ctype)
            elif url.path == "/api/frame":
                self._send(200, show.latest, "application/octet-stream")
            elif url.path == "/api/config":
                self._json(show.config())
            elif url.path == "/api/show":
                self._json(show.show_public())
            elif url.path == "/api/studio/version":
                self._json({"version": show.library.version(), **show.live_state()})
            elif url.path == "/api/studio":
                self._json(show.studio_state())
            elif url.path == "/api/studio/export.skyc":
                made = None if show.in_flight() else show.studio.export_skyc()
                if made is None:
                    self._json({"error": "nothing to export right now: land first, or wait until the show is ready"}, 409)
                else:
                    name, data = made
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Disposition", f'attachment; filename="{name}"')
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(data)
            elif url.path.startswith("/api/studio/preview/"):
                parts = url.path.split("/")
                data = show.library.preview_bytes(parts[4], parts[5].removesuffix(".bin")) if len(parts) == 6 else None
                if data is None:
                    self._send(404, b"no such preview", "text/plain; charset=utf-8")
                else:
                    self._send(200, data, "application/octet-stream")
            elif url.path == "/api/log":
                try:
                    since = max(0, int(parse_qs(url.query).get("since", ["0"])[0]))
                except ValueError:
                    since = 0
                self._json(show.engine.journal[since:])
            elif url.path == "/favicon.ico":
                self._send(204, b"", "image/x-icon")
            else:
                self._send(404, b"not found", "text/plain; charset=utf-8")

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            data = self._body()
            if path == "/api/prompt":
                text = str(data.get("text", "")).strip()[:500]
                if not text:
                    self._json({"ok": False, "error": "empty request"}, 400)
                    return
                show.engine.submit_prompt(text)
                self._json({"ok": True})
            elif path == "/api/land":
                show.engine.request_land()
                self._json({"ok": True})
            elif path == "/api/show":
                brief = str(data.get("brief", "")).strip()[:1000]
                if not brief:
                    self._json({"ok": False, "error": "empty brief"}, 400)
                    return
                try:
                    duration = float(data.get("duration_s") or 120.0)
                except (TypeError, ValueError):
                    duration = 120.0
                show.start_show(brief, min(max(duration, 45.0), 600.0))
                self._json({"ok": True})
            elif path == "/api/show/cancel":
                show.cancel_show()
                self._json({"ok": True})
            elif path == "/api/studio/draft":
                brief = str(data.get("brief", "")).strip()[:1000]
                if not brief:
                    self._json({"ok": False, "error": "empty brief"}, 400)
                    return
                try:
                    duration = min(max(float(data.get("duration_s") or 120.0), 45.0), 600.0)
                except (TypeError, ValueError):
                    duration = 120.0
                try:
                    show.studio.draft(brief, duration)
                except Busy:
                    self._json({"ok": False, "error": "a job is already running"}, 409)
                    return
                self._json({"ok": True})
            elif path == "/api/studio/redline":
                text = str(data.get("text", "")).strip()[:2000]
                target = data.get("target")
                if not text or show.studio.rev is None:
                    self._json({"ok": False, "error": "nothing to revise" if text else "empty note"}, 400)
                    return
                try:
                    show.studio.redline(text, int(target) if isinstance(target, (int, float)) else None)
                except Busy:
                    self._json({"ok": False, "error": "a job is already running"}, 409)
                    return
                self._json({"ok": True})
            elif path in ("/api/studio/new", "/api/studio/open", "/api/studio/delete"):
                sid = str(data.get("id", ""))
                if show.in_flight():
                    self._json({"ok": False, "error": "land the swarm first"}, 409)
                elif path == "/api/studio/new":
                    self._json({"ok": True, "id": show.library.new().id})
                elif path == "/api/studio/open":
                    ok = show.library.open(sid)
                    self._json({"ok": ok}, 200 if ok else 404)
                else:
                    ok = show.library.delete(sid)
                    self._json({"ok": ok}, 200 if ok else 409 if sid in show.library.studios else 404)
            elif path == "/api/studio/rev":
                try:
                    ok = show.studio.select(int(data.get("index")))
                except (TypeError, ValueError):
                    ok = False
                self._json({"ok": ok}, 200 if ok else 400)
            elif path == "/api/studio/fly":
                ok = show.fly_studio()
                self._json({"ok": ok}, 200 if ok else 400)
            elif path == "/api/auto":
                on = bool(data.get("on"))
                show.engine.set_auto(on)
                self._json({"ok": True, "auto": on})
            else:
                self._json({"ok": False, "error": "not found"}, 404)

    return Handler


def serve_live(show: LiveShow, port: int = 8770, open_browser: bool = True) -> None:
    """Blocking. Ctrl-C stops the show loop and the server."""
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(show))
    server.daemon_threads = True
    show.start()
    url = f"http://127.0.0.1:{port}/"
    print(f"live show at {url}  (Ctrl-C to stop)", flush=True)
    if open_browser:
        import webbrowser

        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        show.stop()
        server.server_close()
