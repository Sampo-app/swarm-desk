// swarm-desk live page. Plain ES module, no build step; three.js comes from the import map.
// Protocol: docs/LIVE_APP.md. The server serves this file at /live.js and the page at /.
//
// World frame: x = audience's right, y = away from audience, z = up. three.js is y-up, so every
// point maps (x, y, z) -> (x, z, -y), same as viewer.js: the audience (negative y) ends up at
// positive three.js z, looking toward -z.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// ---- tunables ----
const FRAME_POLL_MS = 50; // ~20 polls a second
const LOG_POLL_MS = 1000;
const FETCH_TIMEOUT_MS = 2500;
const DISCONNECTED_AFTER_MS = 2000; // no good frame for this long -> "disconnected"
const RENDER_DELAY_FRAMES = 1.2; // draw this many frame periods behind the newest frame, to interpolate
const MAX_GAP_S = 1.0; // bigger jumps in seq (or seq going back) snap instead of interpolating
const DRONE_SIZE_M = 2.5;
const DARK_LEVEL = 0.12; // colour of unlit drones when "Dark drones" is ticked
const TOAST_MS = 7000;
const MAX_TOASTS = 3;
const MAX_LOG_NODES = 1500;

const EXAMPLES = ["make a giant heart", "write HELLO", "a spinning galaxy", "a smiley face", "fireworks over the crowd"];
const SHOW_EXAMPLES = ["a show about the ocean", "the four seasons", "a journey into space", "a night at the circus"];

const LOG_LABELS = {
  prompt: "PROMPT",
  request: "MODEL",
  scene: "SCENE",
  planner: "SAFETY",
  refused: "REFUSED",
  dropped: "DROPPED",
  landing: "LANDING",
  error: "ERROR",
  show: "SHOW",
};

// Show mode (docs/LIVE_APP.md, "Show mode"): statuses of the whole show and of each storyboard item.
const SHOW_ACTIVE = new Set(["outlining", "designing", "checking", "flying"]);
const SHOW_DESIGNING = new Set(["outlining", "designing", "checking"]);
const SHOW_STATUS_LABEL = {
  outlining: "WRITING STORYBOARD",
  designing: "DESIGNING SCENES",
  checking: "SAFETY CHECK",
  flying: "FLYING",
  finished: "FINISHED",
  failed: "FAILED",
};
const ITEM_STATUS_LABEL = {
  outline: "outline",
  designing: "designing\u2026",
  ready: "ready \u2713",
  flying: "in the air",
  flown: "flown \u2713",
  dropped: "dropped",
  stopped: "stopped",
};
const ARRIVAL_ICON = { morph: "\u21c4", burst: "\u2739", ripple: "\u2248", blackout: "\u25fc" };
const GHOST_CARDS = 4; // placeholder cards while the outline is being written

// Defaults from docs/LIVE_APP.md, used only if /api/config leaves something out.
const DEFAULT_LIMITS = {
  fence_min: [-80, -40, 8],
  fence_max: [80, 40, 120],
  show_center: [0, 0, 60],
  audience: [0, -170, 1.7],
  min_separation: 1.5,
};

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function toThree(x, y, z) {
  return new THREE.Vector3(x, z, -y);
}

function num(v) {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

function vec3(v, fallback) {
  if (Array.isArray(v) && v.length >= 3 && v.slice(0, 3).every((a) => num(a) !== null)) return v.slice(0, 3);
  return fallback;
}

function fmtClock(t) {
  if (num(t) === null) return "\u2013";
  const sign = t < 0 ? "-" : "";
  t = Math.abs(t);
  const m = Math.floor(t / 60);
  const s = t - m * 60;
  return `${sign}${m}:${s.toFixed(1).padStart(4, "0")}`;
}

async function fetchWithTimeout(url, opts = {}) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), FETCH_TIMEOUT_MS);
  try {
    const r = await fetch(url, { cache: "no-store", ...opts, signal: ctl.signal });
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    return r;
  } finally {
    clearTimeout(timer);
  }
}

async function postJson(url, body) {
  const r = await fetchWithTimeout(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body ?? {}),
  });
  return r.json().catch(() => ({}));
}

// ---- binary frame ----
// uint32 json_len | json (space padded so 4 + json_len is a multiple of 4) | float32 pos[N*3] | uint8 rgb[N*3]
const textDecoder = new TextDecoder("utf-8");

export function parseFrame(buf) {
  if (buf.byteLength < 4) throw new Error("frame too short");
  const dv = new DataView(buf);
  const jsonLen = dv.getUint32(0, true);
  const off = 4 + jsonLen;
  if (off > buf.byteLength) throw new Error(`frame json_len ${jsonLen} exceeds frame size ${buf.byteLength}`);
  const meta = JSON.parse(textDecoder.decode(new Uint8Array(buf, 4, jsonLen)));
  const rest = buf.byteLength - off;
  if (rest % 15 !== 0) throw new Error(`frame payload of ${rest} bytes is not N * (12 + 3)`);
  const n = rest / 15;
  // Float32Array needs a 4-byte aligned offset; the server pads for that, but copy if it ever doesn't.
  // Typed arrays use the platform byte order, which is little-endian on every browser we target.
  const pos = off % 4 === 0 ? new Float32Array(buf, off, n * 3) : new Float32Array(buf.slice(off, off + n * 12));
  const rgb = new Uint8Array(buf, off + n * 12, n * 3);
  return { meta, n, pos, rgb, seq: num(meta.seq) ?? 0 };
}

async function main() {
  // ---- config (retry until the server answers) ----
  let config = null;
  while (!config) {
    try {
      config = await (await fetchWithTimeout("/api/config")).json();
    } catch (err) {
      $("disconnected").style.display = "block";
      $("stage").classList.add("disconnected");
      $("scene-name").textContent = "Waiting for the show server\u2026";
      await sleep(1000);
    }
  }
  $("disconnected").style.display = "none";
  $("stage").classList.remove("disconnected");

  const fps = num(config.fps) || 20;
  const lim = { ...DEFAULT_LIMITS, ...(config.limits && typeof config.limits === "object" ? config.limits : {}) };
  const fenceMin = vec3(lim.fence_min, DEFAULT_LIMITS.fence_min);
  const fenceMax = vec3(lim.fence_max, DEFAULT_LIMITS.fence_max);
  const center = vec3(lim.show_center, DEFAULT_LIMITS.show_center);
  const audience = vec3(lim.audience, DEFAULT_LIMITS.audience);
  const minSepLimit = num(lim.min_separation) ?? DEFAULT_LIMITS.min_separation;
  const extent = Math.max(fenceMax[0] - fenceMin[0], fenceMax[1] - fenceMin[1], fenceMax[2] - fenceMin[2], 10);
  $("meta-line").textContent = [
    `${config.n_drones ?? "?"} drones`,
    `${fps} Hz`,
    [config.backend, config.model].filter(Boolean).join(" \u00b7 "),
    `min sep limit ${minSepLimit} m`,
  ].filter(Boolean).join("  |  ");

  // ---- three.js setup ----
  const wrap = $("canvas-wrap");
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(0x030308);
  wrap.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(50, 1, 0.5, 20000);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;

  function resize() {
    const w = Math.max(wrap.clientWidth, 1);
    const h = Math.max(wrap.clientHeight, 1);
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(wrap);
  resize();

  function audienceView() {
    camera.position.copy(toThree(...audience));
    controls.target.copy(toThree(...center));
    controls.update();
  }
  audienceView();

  // Geofence wireframe.
  const fMin = toThree(...fenceMin);
  const fMax = toThree(...fenceMax);
  const fenceBox = new THREE.Box3().setFromPoints([fMin, fMax]);
  const fenceSize = fenceBox.getSize(new THREE.Vector3());
  const fence = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(fenceSize.x, fenceSize.y, fenceSize.z)),
    new THREE.LineBasicMaterial({ color: 0x3355aa, transparent: true, opacity: 0.5 }),
  );
  fenceBox.getCenter(fence.position);
  scene.add(fence);

  // Ground grid on z = 0 (three.js y = 0), 10 m cells.
  const gridSize = Math.ceil((extent * 2) / 10) * 10;
  const grid = new THREE.GridHelper(gridSize, gridSize / 10, 0x2a2a44, 0x16162a);
  grid.position.copy(toThree(center[0], center[1], 0));
  scene.add(grid);

  // Drones: additive round point sprites with per-vertex colour.
  const spriteCanvas = document.createElement("canvas");
  spriteCanvas.width = spriteCanvas.height = 64;
  const g = spriteCanvas.getContext("2d");
  const grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grad.addColorStop(0, "rgba(255,255,255,1)");
  grad.addColorStop(0.2, "rgba(255,255,255,0.85)");
  grad.addColorStop(0.5, "rgba(255,255,255,0.2)");
  grad.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grad;
  g.fillRect(0, 0, 64, 64);
  const sprite = new THREE.CanvasTexture(spriteCanvas);
  sprite.colorSpace = THREE.SRGBColorSpace;

  const material = new THREE.PointsMaterial({
    size: DRONE_SIZE_M,
    sizeAttenuation: true,
    map: sprite,
    vertexColors: true,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  let N = 0;
  let posAttr = null;
  let colAttr = null;
  let points = null;

  // (Re)build the point cloud for n drones; called on the first frame and if the count ever changes.
  function ensureDrones(n) {
    if (n === N && points) return;
    if (points) {
      scene.remove(points);
      points.geometry.dispose();
    }
    N = n;
    const geom = new THREE.BufferGeometry();
    posAttr = new THREE.BufferAttribute(new Float32Array(N * 3), 3);
    colAttr = new THREE.BufferAttribute(new Float32Array(N * 3), 3);
    posAttr.setUsage(THREE.DynamicDrawUsage);
    colAttr.setUsage(THREE.DynamicDrawUsage);
    geom.setAttribute("position", posAttr);
    geom.setAttribute("color", colAttr);
    points = new THREE.Points(geom, material);
    points.frustumCulled = false;
    scene.add(points);
  }

  // ---- view controls ----
  let showDark = $("show-dark").checked;
  $("audience-view").addEventListener("click", audienceView);
  $("show-fence").addEventListener("change", (e) => (fence.visible = e.target.checked));
  $("show-grid").addEventListener("change", (e) => (grid.visible = e.target.checked));
  $("show-dark").addEventListener("change", (e) => (showDark = e.target.checked));

  // ---- frames: poll, keep the two most recent, interpolate between them ----
  // Each frame's time is seq / fps. clockOffset maps local time (s) to server frame time, smoothed;
  // we draw RENDER_DELAY_FRAMES behind the newest frame so there is usually a frame on each side.
  let prev = null;
  let cur = null;
  let clockOffset = null;
  let lastGoodFrameAt = 0;
  let framesReceived = 0;
  let connected = false;

  function acceptFrame(f) {
    const nowS = performance.now() / 1000;
    const tFrame = f.seq / fps;
    if (cur && f.seq === cur.seq) return false; // nothing new
    ensureDrones(f.n);
    const gap = cur ? (f.seq - cur.seq) / fps : Infinity;
    if (!cur || gap < 0 || gap > MAX_GAP_S || f.n !== cur.n) {
      prev = f; // snap: first frame, server restart, or a long stall
      clockOffset = nowS - tFrame;
    } else {
      prev = cur;
      const o = nowS - tFrame;
      clockOffset = Math.abs(o - clockOffset) > MAX_GAP_S ? o : clockOffset + (o - clockOffset) * 0.1;
    }
    cur = f;
    framesReceived++;
    updateHud(f.meta);
    return true;
  }

  function setConnected(ok) {
    if (ok === connected) return;
    connected = ok;
    $("disconnected").style.display = ok ? "none" : "block";
    $("stage").classList.toggle("disconnected", !ok);
  }

  async function framePollLoop() {
    for (;;) {
      const started = performance.now();
      let buf = null;
      try {
        buf = await (await fetchWithTimeout("/api/frame")).arrayBuffer();
        acceptFrame(parseFrame(buf));
        lastGoodFrameAt = performance.now();
        setConnected(true);
      } catch (err) {
        // Network errors, timeouts and HTTP errors just mean "disconnected"; a frame we could not parse is a bug.
        if (buf) console.warn("bad frame:", err);
        if (performance.now() - lastGoodFrameAt > DISCONNECTED_AFTER_MS) setConnected(false);
        await sleep(400); // back off a little while the server is away
      }
      await sleep(Math.max(0, FRAME_POLL_MS - (performance.now() - started)));
    }
  }

  function updateDrones(nowS) {
    if (!cur || !posAttr) return;
    const tPrev = prev.seq / fps;
    const tCur = cur.seq / fps;
    const tRender = nowS - clockOffset - RENDER_DELAY_FRAMES / fps;
    const w = tCur > tPrev ? Math.min(Math.max((tRender - tPrev) / (tCur - tPrev), 0), 1) : 1;
    const a = prev.pos;
    const b = cur.pos;
    const ca = prev.rgb;
    const cb = cur.rgb;
    const P = posAttr.array;
    const C = colAttr.array;
    const dark = showDark ? DARK_LEVEL : 0;
    for (let k = 0; k < N * 3; k += 3) {
      const x = a[k] + (b[k] - a[k]) * w;
      const y = a[k + 1] + (b[k + 1] - a[k + 1]) * w;
      const z = a[k + 2] + (b[k + 2] - a[k + 2]) * w;
      // (x, y, z) show frame -> (x, z, -y) three.js
      P[k] = x;
      P[k + 1] = z;
      P[k + 2] = -y;
      const r = ca[k] + (cb[k] - ca[k]) * w;
      const gg = ca[k + 1] + (cb[k + 1] - ca[k + 1]) * w;
      const bb = ca[k + 2] + (cb[k + 2] - ca[k + 2]) * w;
      if (r + gg + bb < 1) {
        // additive blending: black contributes nothing, so unlit drones vanish unless shown faintly
        C[k] = C[k + 1] = C[k + 2] = dark;
      } else {
        C[k] = r / 255;
        C[k + 1] = gg / 255;
        C[k + 2] = bb / 255;
      }
    }
    posAttr.needsUpdate = true;
    colAttr.needsUpdate = true;
  }

  // ---- status / HUD (driven by each new frame's JSON) ----
  let lastRequestText = "";
  let lastHudKey = "";

  function updateHud(m) {
    noteShowVersion(m);
    $("clock").textContent = fmtClock(num(m.t));
    const state = typeof m.state === "string" ? m.state : "";
    const stateEl = $("state");
    if (stateEl.textContent !== (state || "\u2013")) {
      stateEl.textContent = state || "\u2013";
      stateEl.className = `v ${state}`;
    }

    const sep = num(m.min_sep);
    const sepEl = $("minsep");
    sepEl.textContent = sep === null ? "\u2013" : `${sep.toFixed(2)} m`;
    sepEl.classList.toggle("bad", sep !== null && sep < minSepLimit);

    let lit = 0;
    const rgb = cur.rgb;
    for (let k = 0; k < rgb.length; k += 3) if (rgb[k] | rgb[k + 1] | rgb[k + 2]) lit++;
    $("lit").textContent = `${lit} / ${cur.n}`;

    const thinking = !!m.thinking;
    $("thinking").style.display = thinking ? "block" : "none";
    $("stage").classList.toggle("thinking", thinking);
    if (thinking) $("thinking-s").textContent = (num(m.thinking_s) ?? 0).toFixed(1);

    if (autoPending === null) setAutoButton(!!m.auto);

    // The rest changes rarely; only touch the DOM when it does.
    const sc = m.scene && typeof m.scene === "object" ? m.scene : null;
    const waiting = Array.isArray(m.waiting) ? m.waiting.map(String) : [];
    const key = JSON.stringify([sc, waiting, thinking, lastRequestText, state]);
    if (key === lastHudKey) return;
    lastHudKey = key;

    if (state === "landing") {
      $("scene-name").textContent = "Landing";
      $("scene-caption").textContent = "Bringing the swarm home.";
      $("scene-for").textContent = sc && sc.name ? `was: ${sc.name}` : "";
    } else if (sc) {
      $("scene-name").textContent = String(sc.name ?? "");
      $("scene-caption").textContent = String(sc.caption ?? "");
      $("scene-for").textContent = sc.responds_to ? `in response to \u201c${sc.responds_to}\u201d` : "";
    } else {
      $("scene-name").textContent = state === "ground" ? "On the ground" : "";
      $("scene-caption").textContent = state === "ground" ? "Lights off. Type a request below to take off." : "";
      $("scene-for").textContent = "";
    }
    $("thinking-req").textContent = lastRequestText;
    $("thinking-req").style.display = lastRequestText ? "block" : "none";

    const list = $("waiting-list");
    list.replaceChildren(
      ...waiting.map((w) => {
        const s = document.createElement("span");
        s.className = "q";
        s.textContent = w;
        return s;
      }),
    );
    $("waiting").style.display = waiting.length ? "block" : "none";
  }

  // ---- log: poll once a second with since = known length (sooner if a frame says there is more) ----
  const logEl = $("log");
  let logKnown = 0;
  let logBusy = false;
  let logNodes = 0;

  function addLogEntries(entries) {
    const stick = logEl.scrollTop + logEl.clientHeight >= logEl.scrollHeight - 40;
    const empty = $("log-empty");
    if (empty && entries.length) empty.remove();
    for (const e of entries) {
      if (!e || typeof e !== "object") continue;
      const i = num(e.i);
      if (i !== null && i < logKnown) continue; // already shown
      const kind = String(e.kind ?? "info");
      const text = String(e.text ?? "");
      const row = document.createElement("div");
      row.className = `entry fresh k-${kind.replace(/[^a-z0-9_-]/gi, "")}`;
      const tEl = document.createElement("span");
      tEl.className = "t";
      tEl.textContent = fmtClock(num(e.t));
      const kEl = document.createElement("span");
      kEl.className = "kind";
      kEl.textContent = LOG_LABELS[kind] ?? kind.toUpperCase();
      const xEl = document.createElement("span");
      xEl.className = "text";
      xEl.textContent = text;
      row.append(tEl, kEl, xEl);
      logEl.appendChild(row);
      logNodes++;
      logKnown = i !== null ? i + 1 : logKnown + 1;
      if (kind === "request") lastRequestText = text;
      if (kind === "planner" || kind === "refused" || kind === "error") toast(kind, text);
    }
    while (logNodes > MAX_LOG_NODES && logEl.firstChild) {
      logEl.firstChild.remove();
      logNodes--;
    }
    $("log-count").textContent = logKnown ? `${logKnown} entries` : "";
    if (stick) logEl.scrollTop = logEl.scrollHeight;
  }

  function resetLog() {
    logEl.replaceChildren();
    logKnown = 0;
    logNodes = 0;
    lastRequestText = "";
  }

  async function pollLog() {
    if (logBusy) return;
    logBusy = true;
    try {
      // A server restart shrinks the log; start over.
      const serverLen = cur ? num(cur.meta.log_len) : null;
      if (serverLen !== null && serverLen < logKnown) resetLog();
      const entries = await (await fetchWithTimeout(`/api/log?since=${logKnown}`)).json();
      if (Array.isArray(entries) && entries.length) addLogEntries(entries);
    } catch (err) {
      // the frame loop reports disconnection; just try again next time
    } finally {
      logBusy = false;
    }
  }

  // Safety-layer toasts over the sky, so planner / refused entries are seen even with eyes on the swarm.
  function toast(kind, text) {
    const box = $("toasts");
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    const b = document.createElement("b");
    b.textContent = kind === "planner" ? "Safety layer:" : kind === "refused" ? "Refused by safety layer:" : "Error:";
    el.append(b, document.createTextNode(text));
    box.appendChild(el);
    while (box.children.length > MAX_TOASTS) box.firstChild.remove();
    setTimeout(() => el.remove(), TOAST_MS);
  }

  // ---- controls: mode switch, prompt / brief box, examples, land, auto ----
  // The text box has two modes: "single" sends one request (/api/prompt), "show" sends a brief
  // that the model turns into a whole show (/api/show). The mode switch, the button label, the
  // placeholder and the box colour always say which one Enter will do.
  const app = $("app");
  const input = $("prompt-input");
  const sendBtn = $("send");
  let inputMode = "single";

  function setMode(mode) {
    inputMode = mode;
    app.classList.toggle("mode-show", mode === "show");
    $("mode-single").classList.toggle("on", mode === "single");
    $("mode-show").classList.toggle("on", mode === "show");
    sendBtn.textContent = mode === "show" ? "Design show" : "Send";
    input.placeholder =
      mode === "show"
        ? "Describe a whole show, e.g. \u201ca show about the ocean\u201d  (Enter designs it)"
        : "Ask the swarm for something, e.g. \u201cmake a giant heart\u201d  (Enter sends, / focuses)";
    renderExamples();
    updateModeHint();
  }
  $("mode-single").addEventListener("click", () => {
    setMode("single");
    input.focus();
  });
  $("mode-show").addEventListener("click", () => {
    setMode("show");
    input.focus();
  });

  // One line under the box saying what a typed text does right now.
  function updateModeHint() {
    const status = show ? show.status : "idle";
    let hint = "";
    if (inputMode === "single" && status === "flying") hint = "During the show: flown next, then the show resumes.";
    else if (inputMode === "show" && SHOW_ACTIVE.has(status)) hint = "Replaces the current show.";
    $("mode-hint").textContent = hint;
    $("mode-hint").style.display = hint ? "inline" : "none";
  }

  async function sendPrompt(text) {
    text = String(text ?? "").trim();
    if (!text) {
      input.focus();
      return;
    }
    sendBtn.disabled = true;
    try {
      await postJson("/api/prompt", { text });
      if (input.value.trim() === text) input.value = "";
      pollLog();
    } catch (err) {
      toast("error", `could not send the request (${err.message || err})`);
    } finally {
      sendBtn.disabled = false;
      input.focus();
    }
  }

  async function designShow(brief, durationS) {
    brief = String(brief ?? "").trim();
    if (!brief) {
      input.focus();
      return;
    }
    const duration_s = durationS || parseInt($("show-length").value, 10) || 120;
    sendBtn.disabled = true;
    try {
      await postJson("/api/show", { brief, duration_s });
      if (input.value.trim() === brief) input.value = "";
      showHiddenKey = "";
      // What gets typed next goes in as a single request (flown during the show).
      setMode("single");
      fetchShow();
      pollLog();
    } catch (err) {
      toast("error", `could not start the show (${err.message || err})`);
    } finally {
      sendBtn.disabled = false;
      input.focus();
    }
  }

  $("prompt-row").addEventListener("submit", (e) => {
    e.preventDefault();
    if (inputMode === "show") designShow(input.value);
    else sendPrompt(input.value);
  });

  function renderExamples() {
    const box = $("examples");
    for (const c of [...box.querySelectorAll(".chip")]) c.remove();
    for (const ex of inputMode === "show" ? SHOW_EXAMPLES : EXAMPLES) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip";
      chip.textContent = ex;
      chip.title = inputMode === "show" ? "Design a show from this brief" : "Send this request";
      chip.addEventListener("click", () => (inputMode === "show" ? designShow(ex) : sendPrompt(ex)));
      box.appendChild(chip);
    }
  }

  // ---- show mode: the storyboard strip under the sky ----
  // /api/show is fetched once at start and then only when a frame's show_version changes.
  // elapsed_s is extrapolated locally between fetches so the designing clock keeps running.
  const sb = $("storyboard");
  const cardsEl = $("sb-cards");
  let show = null; // last /api/show answer
  let showFetchedAt = 0; // performance.now() when it arrived
  let showKnownVersion = null;
  let showWantedVersion = null; // newest show_version seen in a frame
  let showBusy = false;
  let showFetchCount = 0;
  let showHiddenKey = ""; // the user closed the strip for this finished / failed show
  let lastActiveIdx = -1;
  let userScrolledAt = -1e9;

  function noteShowVersion(m) {
    const v = num(m.show_version);
    if (v === null) return; // server without show mode
    showWantedVersion = v;
    if (v !== showKnownVersion) fetchShow();
  }

  async function fetchShow() {
    if (showBusy) return;
    showBusy = true;
    let ok = false;
    try {
      const s = await (await fetchWithTimeout("/api/show")).json();
      showFetchCount++;
      show = s && typeof s === "object" ? s : null;
      showFetchedAt = performance.now();
      showKnownVersion = num(show && show.version);
      ok = true;
      renderShow();
    } catch (err) {
      await sleep(1000); // the next frame asks again
    } finally {
      showBusy = false;
    }
    if (ok && showWantedVersion !== null && showKnownVersion !== null && showWantedVersion > showKnownVersion) fetchShow();
  }

  function showItems() {
    return show && Array.isArray(show.items) ? show.items.filter((it) => it && typeof it === "object") : [];
  }

  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }

  function fmtS(v) {
    return num(v) === null ? "\u2013" : `${num(v).toFixed(1)}s`;
  }

  function showElapsed() {
    const e = num(show && show.elapsed_s) ?? 0;
    return SHOW_DESIGNING.has(show && show.status) ? e + (performance.now() - showFetchedAt) / 1000 : e;
  }

  function renderShow() {
    const status = show && typeof show.status === "string" ? show.status : "idle";
    const items = showItems();
    const n = items.length;
    const key = `${show && show.brief}|${status}`;
    const visible = status !== "idle" && showHiddenKey !== key;
    sb.className = `${visible ? "visible" : ""} ${status}`;
    updateModeHint();
    updateBrandShow(status, items);
    if (!visible) return;

    // Header: title, status pill, detail line, buttons.
    const title = $("sb-title");
    title.textContent = show.title ? String(show.title) : `\u201c${String(show.brief ?? "")}\u201d`;
    title.classList.toggle("brief", !show.title);
    const done = items.filter((it) => !["outline", "designing"].includes(it.status)).length;
    const live = items.filter((it) => it.status !== "dropped");
    const flyingIdx = live.findIndex((it) => it.status === "flying");
    const flown = live.filter((it) => it.status === "flown").length;
    let label = SHOW_STATUS_LABEL[status] ?? status.toUpperCase();
    if (status === "designing") label += ` ${done}/${n}`;
    if (status === "flying") label += ` ${flyingIdx >= 0 ? flyingIdx + 1 : flown}/${live.length}`;
    const pill = $("sb-status");
    pill.textContent = label;
    pill.className = `pill ${status}${SHOW_ACTIVE.has(status) ? " busy" : ""}`;

    const detail = $("sb-detail");
    detail.className = status === "failed" ? "failed" : "";
    detail.replaceChildren();
    if (status === "failed") {
      detail.textContent = String(show.error || "the show could not be designed");
    } else if (SHOW_DESIGNING.has(status)) {
      const working = items.find((it) => it.status === "designing");
      const what =
        status === "outlining"
          ? "the model is writing the storyboard"
          : status === "checking"
            ? "the safety layer is checking every scene and transition on the ground"
            : working
              ? `designing \u201c${working.name}\u201d`
              : "designing scenes";
      detail.append("working for ", el("b", "", ""), ` \u00b7 ${what}`);
      detail.querySelector("b").id = "sb-elapsed";
      tickShowClock();
    } else {
      const est = num(show.estimate_s);
      const asked = num(show.duration_s);
      if (est !== null) {
        detail.append("show length ", el("b", asked !== null && est > asked * 1.1 ? "over" : "", fmtClock(est)));
        if (asked !== null) detail.append(` (asked ${fmtClock(asked)})`);
      }
      const dropped = items.length - live.length;
      if (dropped) detail.append(` \u00b7 ${dropped} dropped`);
      const el2 = num(show.elapsed_s);
      if (el2 !== null) detail.append(` \u00b7 designed in ${el2.toFixed(0)} s`);
    }
    $("sb-cancel").style.display = SHOW_ACTIVE.has(status) ? "" : "none";
    $("sb-retry").style.display = status === "failed" ? "" : "none";
    $("sb-close").style.display = SHOW_ACTIVE.has(status) ? "none" : "";

    // Progress bar.
    const prog = $("sb-progress");
    prog.className = `${status}${status === "outlining" || status === "checking" ? " indeterminate" : ""}`;
    let frac = 1;
    if (status === "designing") frac = n ? done / n : 0;
    else if (status === "flying") frac = live.length ? (flown + (flyingIdx >= 0 ? 0.5 : 0)) / live.length : 0;
    $("sb-fill").style.width = `${Math.round(frac * 100)}%`;

    // Cards.
    if (!n) {
      if (status === "outlining" && !cardsEl.querySelector(".ghost")) {
        cardsEl.replaceChildren(
          ...Array.from({ length: GHOST_CARDS }, (_, i) => {
            const c = el("div", "card ghost");
            c.append(el("div", "top"), el("div", "bar"), el("div", "bar"), el("div", "bar"));
            c.firstChild.append(el("span", "no", String(i + 1)), el("span", "name", "\u2026"));
            c.style.opacity = String(1 - i * 0.2);
            return c;
          }),
        );
      } else if (status !== "outlining") cardsEl.replaceChildren();
    } else {
      if (cardsEl.querySelector(".ghost") || cardsEl.children.length > n) cardsEl.replaceChildren();
      items.forEach((it, i) => {
        let card = cardsEl.children[i];
        if (!card) {
          card = el("div", "card");
          cardsEl.appendChild(card);
        }
        fillCard(card, it, i, status);
      });
    }

    // Keep the scene being worked on (or flown) in view, unless the user just scrolled the strip.
    const activeIdx = items.findIndex((it) => it.status === "designing" || it.status === "flying");
    if (activeIdx >= 0 && activeIdx !== lastActiveIdx && performance.now() - userScrolledAt > 5000) {
      // Scroll just enough to show the active card and the one after it.
      const c = cardsEl.children[activeIdx];
      if (c) {
        const left = c.offsetLeft - cardsEl.offsetLeft;
        const right = left + c.offsetWidth * (activeIdx + 1 < n ? 2 : 1) + 8;
        if (left < cardsEl.scrollLeft) cardsEl.scrollLeft = Math.max(0, left - 8);
        else if (right > cardsEl.scrollLeft + cardsEl.clientWidth) cardsEl.scrollLeft = right - cardsEl.clientWidth;
      }
    }
    lastActiveIdx = activeIdx;
  }

  function fillCard(card, it, i, showStatus) {
    let st = String(it.status ?? "outline");
    // An item left "designing" by a failed or cancelled show is not being worked on any more.
    if (st === "designing" && !SHOW_DESIGNING.has(showStatus)) st = "stopped";
    const changed = card.dataset.status && card.dataset.status !== st;
    card.dataset.status = st;
    card.className = `card s-${st.replace(/[^a-z]/gi, "")}`;
    if (changed) {
      void card.offsetWidth; // restart the "changed" animation
      card.classList.add("changed");
    }
    const notes = Array.isArray(it.notes) ? it.notes.map(String) : [];
    const style = String(it.transition_style ?? "");
    const mood = String(it.mood ?? "");
    card.title = [it.name, it.picture, mood && `Mood: ${mood}`, style && `Arrives by: ${style}`, ...notes.map((x) => `Safety: ${x}`)]
      .filter(Boolean)
      .join("\n");

    const top = el("div", "top");
    top.append(el("span", "no", String(i + 1)), el("span", "name", String(it.name ?? "")), el("span", "st", ITEM_STATUS_LABEL[st] ?? st));
    const parts = [top, el("div", "pic", String(it.picture ?? ""))];
    const arrival = style ? `${ARRIVAL_ICON[style] ?? "\u2192"} ${style}` : "";
    const checked = num(it.flight_s) !== null;
    if (!checked) {
      if (arrival) parts.push(el("div", "arr", `arrives by ${arrival}`));
      if (mood) parts.push(el("div", "mood", mood));
    } else {
      parts.push(el("div", "arr", [arrival, mood].filter(Boolean).join(" \u00b7 ")));
      const stats = el("div", "stats");
      const clr = num(it.clearance);
      stats.title = "flight time into the scene \u00b7 hold time \u00b7 smallest planned clearance on the way in";
      stats.append(`fly ${fmtS(it.flight_s)} \u00b7 hold ${fmtS(it.hold_s)} \u00b7 `);
      stats.append(el("span", clr !== null && clr < minSepLimit ? "bad" : "", clr === null ? "\u2013" : `${clr.toFixed(2)} m`));
      parts.push(stats);
    }
    if (notes.length) parts.push(el("div", "notes", notes[0] + (notes.length > 1 ? ` (+${notes.length - 1} more)` : "")));
    card.replaceChildren(...parts);
  }

  function tickShowClock() {
    const b = $("sb-elapsed");
    if (b && show && SHOW_DESIGNING.has(show.status)) b.textContent = `${showElapsed().toFixed(1)} s`;
  }

  // "Show: Tides, scene 2 of 4" next to the brand while a show flies.
  const brandShow = el("span", "", "");
  $("brand").appendChild(brandShow);
  function updateBrandShow(status, items) {
    let text = "";
    if (status === "flying" && show) {
      const live = items.filter((it) => it.status !== "dropped");
      const i = live.findIndex((it) => it.status === "flying");
      text = ` \u00b7 show: ${show.title || show.brief}${i >= 0 ? `, scene ${i + 1} of ${live.length}` : ""}`;
    }
    brandShow.textContent = text;
  }

  for (const ev of ["wheel", "pointerdown", "touchstart"]) {
    cardsEl.addEventListener(ev, () => (userScrolledAt = performance.now()), { passive: true });
  }
  $("sb-cancel").addEventListener("click", async () => {
    try {
      await postJson("/api/show/cancel", {});
      fetchShow();
      pollLog();
    } catch (err) {
      toast("error", `could not cancel the show (${err.message || err})`);
    }
  });
  $("sb-retry").addEventListener("click", () => {
    if (show && show.brief) designShow(show.brief, num(show.duration_s) || undefined);
  });
  $("sb-close").addEventListener("click", () => {
    showHiddenKey = `${show && show.brief}|${show && show.status}`;
    renderShow();
  });

  setMode("single");

  $("land").addEventListener("click", async () => {
    try {
      await postJson("/api/land", {});
      pollLog();
    } catch (err) {
      toast("error", `could not land (${err.message || err})`);
    }
  });

  let autoOn = false;
  let autoPending = null; // value we asked for, until the server confirms or the request fails
  function setAutoButton(on) {
    autoOn = on;
    $("auto").classList.toggle("on", on);
    $("auto").lastChild.textContent = on ? "Auto on" : "Auto off";
  }
  setAutoButton(false);
  $("auto").addEventListener("click", async () => {
    const want = !autoOn;
    autoPending = want;
    setAutoButton(want);
    try {
      const r = await postJson("/api/auto", { on: want });
      if (typeof r.auto === "boolean") setAutoButton(r.auto);
    } catch (err) {
      setAutoButton(!want);
      toast("error", `could not switch auto mode (${err.message || err})`);
    } finally {
      // let the next frame (which reflects the change) drive the button again
      setTimeout(() => (autoPending = null), 300);
    }
  });

  // "/" focuses the prompt box from anywhere.
  window.addEventListener("keydown", (e) => {
    if (e.key === "/" && document.activeElement !== input) {
      e.preventDefault();
      input.focus();
    }
  });

  // ---- go ----
  framePollLoop();
  pollLog();
  fetchShow();
  setInterval(tickShowClock, 100);
  setInterval(() => {
    pollLog();
  }, LOG_POLL_MS);
  // Fetch the log early when a frame says there is more than we have.
  setInterval(() => {
    const n = cur ? num(cur.meta.log_len) : null;
    if (n !== null && n > logKnown) pollLog();
  }, 200);

  function tick() {
    updateDrones(performance.now() / 1000);
    controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);

  // Hooks for tests and debugging.
  window.__live = {
    ready: true,
    parseFrame,
    get framesReceived() {
      return framesReceived;
    },
    get seq() {
      return cur ? cur.seq : null;
    },
    get meta() {
      return cur ? cur.meta : null;
    },
    get logKnown() {
      return logKnown;
    },
    get show() {
      return show;
    },
    get showFetches() {
      return showFetchCount;
    },
    get inputMode() {
      return inputMode;
    },
    // rendered position of drone i, converted back to the show frame (x, y, z)
    renderedPosition(i) {
      if (!posAttr || i >= N) return null;
      const P = posAttr.array;
      return [P[i * 3], -P[i * 3 + 2], P[i * 3 + 1]];
    },
    audienceView,
  };
}

main().catch((err) => {
  console.error(err);
  if (window.showViewerError) window.showViewerError(`Error: ${err && err.message ? err.message : err}`);
});
