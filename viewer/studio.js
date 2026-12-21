// swarm-show studio. Plain ES module, no build step; three.js comes from the import map.
// Spec: docs/STUDIO.md. Markup and styling: studio.html (ids, classes and <template>s are the contract).
//
// World frame: x = audience's right, y = away from audience, z = up. three.js is y-up, so every
// point maps (x, y, z) -> (x, z, -y), as in viewer.js and live.js.
//
// One time axis drives the timeline: xOf(t) = t / axisLength * trackWidth. Scene blocks, ruler ticks,
// the playhead and the safety trace all use it, so they line up to the pixel.
//
// Every show is its own session, as a chat is in a chat app: the list on the left opens one, "New show"
// starts a blank one, and nothing a person does in one show touches another. The server keeps them;
// /api/studio describes the open one and lists the rest.
//
// There is no mode switch. The page follows the swarm: on the ground it shows the simulated preview
// (S.mode "design"), in the air the real-time flight (S.mode "fly"). The server says which, on the
// version poll. The words on screen are "scene" and "version"; the server's JSON still says cue and rev.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// ---- tunables ----
const VERSION_POLL_MS = 250; // /api/studio/version, ~4 times a second
const FRAME_POLL_MS = 50; // /api/frame in Fly mode, ~20 times a second
const FETCH_TIMEOUT_MS = 4000;
const PREVIEW_TIMEOUT_MS = 30000;
const RENDER_DELAY_FRAMES = 1.2; // live frames: draw this far behind the newest, to interpolate
const MAX_GAP_S = 1.0;
const DRONE_SIZE_M = 3.4; // halo diameter; the bright core is about 0.9 m of it
const DRONE_MIN_PX = 3;
const DARK_LEVEL = 0.04; // unlit drones drawn very faintly so the grounded swarm is visible
const SEP_MIN_M = 0.5; // safety trace vertical range (room under the limit line for its label)
const SEP_MAX_M = 3.0;
const ALT_STEP_M = 20;
const SEEK_STEP_S = 1;

const DEFAULT_LIMITS = {
  fence_min: [-80, -40, 8],
  fence_max: [80, 40, 120],
  show_center: [0, 0, 60],
  audience: [0, -170, 1.7],
  min_separation: 1.5,
};

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function num(v) {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

function vec3(v, fallback) {
  if (Array.isArray(v) && v.length >= 3 && v.slice(0, 3).every((a) => num(a) !== null)) return v.slice(0, 3);
  return fallback;
}

function toThree(x, y, z) {
  return new THREE.Vector3(x, z, -y);
}

// 123.4 -> "2:03.4"
function fmtClock(t) {
  if (num(t) === null) return "\u2013";
  const m = Math.floor(Math.max(t, 0) / 60);
  const s = Math.max(t, 0) - m * 60;
  return `${m}:${s.toFixed(1).padStart(4, "0")}`;
}

// 120 -> "2:00"
function fmtMSS(t) {
  const r = Math.round(Math.max(t, 0));
  return `${Math.floor(r / 60)}:${String(r % 60).padStart(2, "0")}`;
}

async function fetchWithTimeout(url, opts = {}, ms = FETCH_TIMEOUT_MS) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), ms);
  try {
    const r = await fetch(url, { cache: "no-store", ...opts, signal: ctl.signal });
    if (!r.ok) {
      const err = new Error(`${url}: HTTP ${r.status}`);
      err.status = r.status;
      throw err;
    }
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

// /api/frame: uint32 json_len | json (space padded to 4) | float32 pos[N*3] | uint8 rgb[N*3]
const textDecoder = new TextDecoder("utf-8");
function parseFrame(buf) {
  const dv = new DataView(buf);
  const jsonLen = dv.getUint32(0, true);
  const off = 4 + jsonLen;
  if (off > buf.byteLength) throw new Error("frame json_len exceeds frame size");
  const meta = JSON.parse(textDecoder.decode(new Uint8Array(buf, 4, jsonLen)));
  const rest = buf.byteLength - off;
  if (rest % 15 !== 0) throw new Error(`frame payload of ${rest} bytes is not N * 15`);
  const n = rest / 15;
  const pos = off % 4 === 0 ? new Float32Array(buf, off, n * 3) : new Float32Array(buf.slice(off, off + n * 12));
  const rgb = new Uint8Array(buf, off + n * 12, n * 3);
  return { meta, n, pos, rgb, seq: num(meta.seq) ?? 0 };
}

const cap = (t) => (t ? t.charAt(0).toUpperCase() + t.slice(1) : "");

// Version letters as the server makes them: A..Z, then A1, A2...
const letterOf = (i) => (i < 26 ? String.fromCharCode(65 + i) : `A${i - 25}`);
function letterIndex(letter) {
  const L = String(letter || "");
  if (/^[A-Z]$/.test(L)) return L.charCodeAt(0) - 65;
  const m = /^A(\d+)$/.exec(L);
  return m ? 25 + parseInt(m[1], 10) : null;
}

// Notes saved before the wording changed, and the model's own habits: say it the way the page does.
function plain(text) {
  return String(text || "")
    .replace(/\bQ(\d+)\b/g, "scene $1")
    .replace(/\bmin sep\b/g, "closest gap")
    .replace(/\b[Rr]ev(?:ision)? ([A-Z]\d*)\b/g, "version $1");
}

// When a show was last changed: "today 02:10", or "20 Dec 02:10".
function fmtWhen(epochS) {
  if (num(epochS) === null) return "";
  const d = new Date(epochS * 1000);
  const hm = `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
  if (d.toDateString() === new Date().toDateString()) return `today ${hm}`;
  return `${d.getDate()} ${d.toLocaleString("en", { month: "short" })} ${hm}`;
}

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

async function main() {
  // ---------------------------------------------------------------- config
  let config = null;
  while (!config) {
    try {
      config = await (await fetchWithTimeout("/api/config")).json();
    } catch {
      $("boot").textContent = "Cannot reach the studio server, retrying";
      await sleep(1000);
    }
  }
  const lim = { ...DEFAULT_LIMITS, ...(config.limits && typeof config.limits === "object" ? config.limits : {}) };
  const fenceMin = vec3(lim.fence_min, DEFAULT_LIMITS.fence_min);
  const fenceMax = vec3(lim.fence_max, DEFAULT_LIMITS.fence_max);
  const center = vec3(lim.show_center, DEFAULT_LIMITS.show_center);
  const audience = vec3(lim.audience, DEFAULT_LIMITS.audience);
  const liveFps = num(config.fps) || 20;
  const extent = Math.max(fenceMax[0] - fenceMin[0], fenceMax[1] - fenceMin[1], fenceMax[2] - fenceMin[2], 10);

  // ---------------------------------------------------------------- page state
  const S = {
    studio: null, // last /api/studio answer
    version: null,
    fetchedAt: 0, // performance.now() when S.studio arrived (busy_s ticks locally from here)
    offline: false,
    preview: null, // { id, hz, nFrames, n, pos, rgb, sep, duration }
    previewLoading: null, // id being fetched
    mode: "design", // "design": on the ground, simulated preview | "fly": in the air, live frames. Set by syncLive.
    engine: "ground", // engine state from the version poll: ground | transition | hold | landing
    liveSince: 0, // performance.now() when this page itself asked for take-off
    landAsked: false, // Land pressed: the swarm finishes its move first
    liveT: null, // where the live show is on the timeline, in seconds
    rest: false, // parked on a picture so the sky is not empty: Play starts from 0:00
    autoplay: null, // id of a show this page just asked for: its first preview plays from the start
    showId: null, // the show on screen (S.studio.id)
    scrubbed: false, // the last pointer gesture on the timeline was a drag, not a click
    view: "audience", // "audience" | "free"
    t: 0,
    playing: false,
    selected: null, // selected scene number (on the ground only)
    flash: null, // { text, until } short message in the status line
  };

  // ---------------------------------------------------------------- the sky (three.js)
  const sky = $("sky");
  const renderer = new THREE.WebGLRenderer({ canvas: $("gl"), antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(new THREE.Color(cssVar("--sky") || "#05070d"));
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(50, 1, 0.5, 20000);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;

  // Geofence wireframe and ground grid, as in viewer.js.
  const fMin = toThree(...fenceMin);
  const fMax = toThree(...fenceMax);
  const fenceBox = new THREE.Box3().setFromPoints([fMin, fMax]);
  const fenceSize = fenceBox.getSize(new THREE.Vector3());
  const fence = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(fenceSize.x, fenceSize.y, fenceSize.z)),
    new THREE.LineBasicMaterial({ color: 0x3355aa, transparent: true, opacity: 0.5 }),
  );
  fenceBox.getCenter(fence.position);
  fence.visible = false; // the audience sees no box: "Airspace" shows it, with the height scale
  scene.add(fence);
  const gridSize = Math.ceil((extent * 2) / 10) * 10;
  const grid = new THREE.GridHelper(gridSize, gridSize / 10, 0x2a2a44, 0x16162a);
  grid.position.copy(toThree(center[0], center[1], 0));
  scene.add(grid);

  // Drones: additive points of light with per-vertex colour. Each is a bright core with a soft
  // halo (a small shader rather than a sprite texture, so the core stays crisp and the colour stays
  // saturated). Sized in metres: at 2.2 m spacing neighbours stay distinct while the halos of a
  // filled shape run together into a lit surface. Never smaller than DRONE_MIN_PX on screen.
  const material = new THREE.ShaderMaterial({
    uniforms: {
      uSize: { value: DRONE_SIZE_M }, // halo diameter in metres
      uScale: { value: 1 }, // drawing-buffer pixels per metre at distance 1 (set on resize)
      uMinPx: { value: DRONE_MIN_PX },
    },
    vertexShader: `
      attribute vec3 color;
      uniform float uSize, uScale, uMinPx;
      varying vec3 vColor;
      void main() {
        vColor = color;
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * mv;
        gl_PointSize = max(uSize * uScale / max(-mv.z, 0.1), uMinPx);
      }`,
    fragmentShader: `
      varying vec3 vColor;
      void main() {
        float r = length(gl_PointCoord - 0.5) * 2.0;      // 0 at the centre, 1 at the edge
        if (r > 1.0) discard;
        float core = 1.0 - smoothstep(0.13, 0.27, r);      // the LED itself
        float halo = exp(-r * r * 4.0) * 0.45;             // its glow
        float peak = max(max(vColor.r, vColor.g), vColor.b);
        // colour stays saturated; only the very centre runs a little towards white
        vec3 c = vColor * (core + halo) + vec3(0.12 * peak * core * core);
        gl_FragColor = vec4(c, 1.0);
      }`,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  let N = 0;
  let posAttr = null;
  let colAttr = null;
  let points = null;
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

  // Swarm on the ground grid (dark) whenever there is no show to draw, so the sky is never empty
  // and never still showing the last show.
  const nConfig = num(config.n_drones) || 500;
  function groundSwarm() {
    ensureDrones(nConfig);
    const P = posAttr.array;
    const cols = Math.ceil(Math.sqrt(nConfig * 1.25));
    for (let i = 0; i < nConfig; i++) {
      const x = ((i % cols) - (cols - 1) / 2) * 3;
      const y = (Math.floor(i / cols) - (Math.ceil(nConfig / cols) - 1) / 2) * 3;
      P[i * 3] = x;
      P[i * 3 + 1] = 0;
      P[i * 3 + 2] = -y;
    }
    colAttr.array.fill(DARK_LEVEL);
    posAttr.needsUpdate = colAttr.needsUpdate = true;
  }
  groundSwarm();

  // Write one drone's colour: black is invisible under additive blending, so draw it faintly.
  function setColour(C, k, r, g, b) {
    if (r + g + b < 1) {
      C[k] = C[k + 1] = C[k + 2] = DARK_LEVEL;
    } else {
      C[k] = r / 255;
      C[k + 1] = g / 255;
      C[k + 2] = b / 255;
    }
  }

  function resizeSky() {
    const w = Math.max(sky.clientWidth, 1);
    const h = Math.max(sky.clientHeight, 1);
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    const bufH = renderer.getDrawingBufferSize(new THREE.Vector2()).y;
    material.uniforms.uScale.value = bufH / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
    material.uniforms.uMinPx.value = DRONE_MIN_PX * renderer.getPixelRatio();
    placeAltitudeTicks();
  }

  function audienceView() {
    camera.position.copy(toThree(...audience));
    controls.target.copy(toThree(...center));
    controls.update();
  }

  function setView(v) {
    S.view = v;
    $("view-audience").setAttribute("aria-pressed", String(v === "audience"));
    $("view-free").setAttribute("aria-pressed", String(v === "free"));
    controls.enabled = v === "free";
    if (v === "audience") audienceView();
    placeAltitudeTicks();
  }

  // Altitude scale: ticks every 20 m from 0 to the fence top, projected at the fence's left edge
  // (x = fence_min.x) in the plane of the show (y = show_center.y). Audience view only.
  function placeAltitudeTicks() {
    const alt = $("alt");
    alt.hidden = S.view !== "audience" || !fence.visible;
    if (alt.hidden) return;
    camera.updateMatrixWorld();
    const h = sky.clientHeight;
    const kids = [];
    for (let z = 0; z <= fenceMax[2] + 1e-6; z += ALT_STEP_M) {
      const v = toThree(fenceMin[0], center[1], z).project(camera);
      const y = ((1 - v.y) / 2) * h;
      if (y < 6 || y > h - 6) continue;
      const i = document.createElement("i");
      i.style.top = `${y.toFixed(1)}px`;
      const s = document.createElement("span");
      s.style.top = `${y.toFixed(1)}px`;
      s.textContent = z === 0 ? "0 m" : String(z);
      kids.push(i, s);
    }
    alt.replaceChildren(...kids);
  }

  new ResizeObserver(resizeSky).observe(sky);
  setView("audience");
  resizeSky();

  $("view-audience").addEventListener("click", () => setView("audience"));
  $("view-free").addEventListener("click", () => setView("free"));
  $("view-fence").addEventListener("click", () => {
    fence.visible = !fence.visible;
    $("view-fence").setAttribute("aria-pressed", String(fence.visible));
    placeAltitudeTicks();
  });

  // ---------------------------------------------------------------- studio state from the server
  const hasShow = () => !!(S.studio && S.studio.rev);
  const busy = () => !!S.studio && ["drafting", "revising", "restoring"].includes(S.studio.status);
  const cuesOf = () => (S.studio && Array.isArray(S.studio.cues) ? S.studio.cues.filter((c) => c && typeof c === "object") : []);
  const timed = (c) => num(c.t_depart) !== null && num(c.t_arrive) !== null && c.status !== "dropped";
  const timedCues = () => cuesOf().filter(timed).sort((a, b) => a.t_depart - b.t_depart);
  const landingOf = () => {
    const l = S.studio && S.studio.landing;
    return l && num(l.t_depart) !== null ? l : null;
  };

  // Length of the time axis: the revision's take-off to touchdown, else the preview's duration.
  function axisLength() {
    const L = num(S.studio && S.studio.length_s);
    if (L && L > 0) return L;
    return S.preview ? S.preview.duration : 0;
  }
  // Playback length: the preview's frames.
  function playLength() {
    return S.preview ? S.preview.duration : axisLength();
  }

  async function pollVersionLoop() {
    for (;;) {
      try {
        const j = await (await fetchWithTimeout("/api/studio/version")).json();
        const v = num(j.version);
        if (S.offline) {
          S.offline = false;
          renderStatus();
        }
        if (v !== null && v !== S.version) await fetchStudio();
        syncLive(j);
      } catch {
        if (!S.offline) {
          S.offline = true;
          renderStatus();
        }
        await sleep(750);
      }
      await sleep(VERSION_POLL_MS);
    }
  }

  // Preview while the swarm is on the ground, the live flight while it is up. `live` is also true
  // between pressing the button and take-off.
  function syncLive(j) {
    const state = typeof j.state === "string" ? j.state : "ground";
    const live = !!j.live;
    const changed = state !== S.engine;
    S.engine = state;
    // A poll that left before our own take-off request landed still says "not live": ignore it briefly.
    if (!live && S.mode === "fly" && performance.now() - S.liveSince < 1500) return;
    if (live !== (S.mode === "fly")) setMode(live ? "fly" : "design");
    else if (changed) renderGo();
  }

  async function fetchStudio() {
    const s = await (await fetchWithTimeout("/api/studio")).json();
    if (!s || typeof s !== "object") return;
    S.studio = s;
    S.version = num(s.version);
    S.fetchedAt = performance.now();
    applyStudio();
  }

  function applyStudio() {
    const s = S.studio;
    const sid = typeof s.id === "string" ? s.id : null;
    if (sid !== S.showId) {
      // Another show: nothing of the last one may linger (its drones, its selection, its place in time, a half-written note).
      S.showId = sid;
      S.preview = null;
      S.previewLoading = null;
      S.selected = null;
      S.t = 0;
      S.rest = false;
      S.flash = null;
      setPlaying(false);
      groundSwarm();
      noteText.value = "";
      grow(noteText);
    }
    // Preview: within one show, keep showing the old one until the new arrays are in.
    const pv = s.preview && typeof s.preview === "object" ? s.preview : null;
    if (!pv) {
      S.preview = null;
      S.previewLoading = null;
    } else if ((!S.preview || S.preview.id !== pv.id) && S.previewLoading !== pv.id) {
      loadPreview(pv);
    }
    // A selection survives a revision if that cue still exists and has times.
    if (S.selected !== null && !timedCues().some((c) => c.n === S.selected)) S.selected = null;
    if (s.status === "failed") S.autoplay = null;
    renderAll();
  }

  async function loadPreview(pv) {
    const id = String(pv.id);
    S.previewLoading = id;
    try {
      const base = `/api/studio/preview/${encodeURIComponent(id)}/`;
      const [posBuf, rgbBuf, sepBuf] = await Promise.all(
        ["pos.bin", "rgb.bin", "sep.bin"].map((f) =>
          fetchWithTimeout(base + f, {}, PREVIEW_TIMEOUT_MS).then((r) => r.arrayBuffer()),
        ),
      );
      if (S.previewLoading !== id) return; // a newer preview superseded this one
      const n = num(pv.n_drones) || num(S.studio.n_drones) || nConfig;
      const pos = new Float32Array(posBuf);
      const rgb = new Uint8Array(rgbBuf);
      const sep = new Float32Array(sepBuf);
      const nFrames = Math.floor(pos.length / (n * 3));
      if (nFrames < 1 || rgb.length < nFrames * n * 3) throw new Error(`preview ${id}: arrays do not match ${n} drones`);
      const hz = num(pv.hz) || 10;
      const first = !S.preview;
      S.preview = { id, hz, n, nFrames, pos, rgb, sep, duration: (nFrames - 1) / hz };
      S.previewLoading = null;
      ensureDrones(n);
      if (S.t > S.preview.duration) S.t = 0;
      renderPanels();
      renderStatus();
      layoutTimeline();
      renderMarkup();
      openOn(first);
    } catch (err) {
      if (S.previewLoading === id) S.previewLoading = null;
      console.warn("preview:", err);
      flash(`could not load the preview (${err.message || err})`);
      S.version = null; // fetch /api/studio again, which retries the preview
    }
  }

  // What the sky shows when a preview arrives. A show this page just asked for plays from the start.
  // A changed version opens on its first changed scene. Otherwise park on the first picture, so the
  // sky is never just the dark, grounded swarm of 0:00.
  function openOn(first) {
    if (S.mode !== "design") return;
    if (S.autoplay && S.autoplay === S.showId) {
      S.autoplay = null;
      seek(0);
      setPlaying(true);
      return;
    }
    if (S.playing) return;
    const changed = timedCues().find((c) => c.changed);
    if (changed) seek(pictureTime(changed));
    else if (first || S.rest || S.t === 0) park();
  }

  function park() {
    const cs = timedCues();
    if (!cs.length || !S.preview) return;
    seek(pictureTime(cs[0]));
    S.rest = true;
  }

  // ---------------------------------------------------------------- rendering of page state
  function renderAll() {
    renderTitle();
    renderStatus();
    renderPanels();
    layoutTimeline();
    renderThread();
    renderMarkup();
    lastCardKey = "";
  }

  function renderTitle() {
    const s = S.studio;
    const title = (s && s.title) || (s && s.status === "drafting" ? "New show" : "Untitled show");
    $("show-title").textContent = title;
    $("show-title").title = (s && s.brief) || "";
    document.title = s && (hasShow() || busy()) ? `${title} \u00b7 Swarm show studio` : "Swarm show studio";
    const sf = s && s.safety && typeof s.safety === "object" ? s.safety : null;
    const ms = sf ? num(sf.min_sep) : null;
    $("t-sep").textContent = ms === null ? "\u2013" : `${ms.toFixed(2)} m`;
    let state = "none";
    const floor = (sf && num(sf.floor)) ?? lim.min_separation;
    if (ms !== null) state = (num(sf.frames_below) ?? 0) > 0 || ms < floor ? "broken" : "clear";
    $("sep-cell").dataset.state = state;
    $("sep-row").dataset.state = state;
    const what =
      state === "broken"
        ? `Safety check failed: two drones come within ${ms.toFixed(2)} m of each other. The limit is ${floor.toFixed(2)} m.`
        : state === "clear"
          ? `Safety check passed: no two drones ever come closer than ${ms.toFixed(2)} m. The limit is ${floor.toFixed(2)} m.`
          : "";
    $("sep-cell").title = what;
    $("sep-row").title = what ? `${what}\nThe line is the gap between the two closest drones through the show. The dashed line is the limit.` : "";
  }

  function flash(text, ms = 6000) {
    S.flash = { text, until: performance.now() + ms };
    renderStatus();
  }

  function setStatusLine(word, text, isBusy) {
    const st = $("status");
    st.querySelector("b").textContent = word;
    $("status-text").textContent = cap(text);
    st.dataset.busy = String(!!isBusy);
  }

  // How long the running job has been going, in seconds.
  const busySecs = () => (num(S.studio && S.studio.busy_s) ?? 0) + (performance.now() - S.fetchedAt) / 1000;

  // The newest version is not the one on screen.
  function staleRev() {
    const r = S.studio && S.studio.rev;
    return !!r && num(r.index) !== null && num(r.count) !== null && r.index < r.count - 1;
  }

  // The hint for a first visit goes away for good once the person has played, scrubbed or picked a scene.
  const KNOWS_KEY = "swarmshow.knows";
  let knows = false;
  try {
    knows = localStorage.getItem(KNOWS_KEY) === "1";
  } catch {
    /* no storage: the hint stays for this visit */
  }
  function learned() {
    if (knows) return;
    knows = true;
    try {
      localStorage.setItem(KNOWS_KEY, "1");
    } catch {
      /* private window */
    }
    renderStatus();
  }

  // The status line says what is happening or what to do next, and nothing when there is nothing to say.
  function renderStatus() {
    const [text, isBusy, trouble] = statusNow();
    setStatusLine("", text, isBusy);
    // A blank show has no status line on screen: what went wrong is said under the box instead.
    $("welcome-status").textContent = trouble ? cap(text) : "";
    $("boot").textContent = S.studio ? "" : S.offline ? "Cannot reach the studio server, retrying" : "";
  }

  // [sentence, Claude or the page is working, something went wrong or needs saying even on a blank show]
  function statusNow() {
    const s = S.studio;
    if (S.offline) return ["cannot reach the studio server, retrying", false, true];
    if (S.flash && performance.now() < S.flash.until) return [S.flash.text, busy(), true];
    if (!s) return ["", false, false];
    if (busy()) return ["", false, false]; // the conversation says what Claude is doing and for how long
    if (S.mode === "fly") return [liveStatusText(), false, false];
    if (s.status === "failed") return [`that did not work: ${String(s.error || "the last job failed")}`, false, true];
    if (!hasShow()) return ["", false, false];
    if (S.previewLoading || !S.preview) return ["loading the preview", true, false];
    const dropped = cuesOf().filter((c) => c.status === "dropped").length;
    const left = dropped ? `${dropped} scene${dropped === 1 ? " was" : "s were"} left out (no safe way to fly ${dropped === 1 ? "it" : "them"}).` : "";
    const hint = knows || staleRev() ? "" : "Play to watch \u00b7 drag the timeline to scrub \u00b7 click a scene to change it";
    return [[left, hint].filter(Boolean).join(" "), false, false];
  }

  function liveStateNow() {
    return curF && typeof curF.meta.state === "string" ? curF.meta.state : S.engine;
  }

  function liveStatusText() {
    const st = liveStateNow();
    if (st === "landing") return "the swarm is coming home";
    if (S.landAsked) return "landing as soon as the drones finish this move";
    if (st === "ground") return "taking off";
    return "the show is flying in real time. Ask for a picture in the chat, or land.";
  }

  function renderRev() {
    const r = S.studio && S.studio.rev;
    const idx = r ? num(r.index) : null;
    const count = r ? num(r.count) : null;
    const lock = busy() || S.mode === "fly";
    const many = count !== null && count > 1;
    $("rev").hidden = !r;
    $("rev").dataset.stale = String(staleRev());
    $("rev-letter").textContent = (r && r.letter) || "\u2013";
    $("rev-prev").hidden = $("rev-next").hidden = !many;
    $("rev-prev").disabled = idx === null || idx <= 0 || lock;
    $("rev-next").disabled = idx === null || count === null || idx >= count - 1 || lock;
    $("rev-of").textContent = many ? `${idx + 1} of ${count}` : ""; // the status line says when this is an older one
    renderExport();
    markVersions();
  }

  // Export saves the version on screen as a Skybrush show file. Only on the ground: in the air the page shows the live flight.
  function renderExport() {
    const b = $("export");
    b.hidden = !(S.studio && S.studio.rev) || !S.preview || S.mode === "fly";
    b.disabled = busy() || !!S.exporting;
    b.textContent = S.exporting ? "Exporting" : "Export";
  }

  async function exportShow() {
    if (S.exporting) return;
    S.exporting = true;
    renderExport();
    flash("Making the Skybrush file from this version. It takes a few seconds.", 60000);
    renderStatus();
    try {
      const r = await fetch("/api/studio/export.skyc", { cache: "no-store" });
      if (!r.ok) {
        const j = await r.json().catch(() => ({}));
        throw new Error(j.error || `the server answered ${r.status}`);
      }
      const named = /filename="([^"]+)"/.exec(r.headers.get("Content-Disposition") || "");
      const name = named ? named[1] : "show.skyc";
      const url = URL.createObjectURL(await r.blob());
      const a = document.createElement("a");
      a.href = url;
      a.download = name;
      document.body.append(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 30000);
      flash(`Saved ${name} to your downloads. Open it in Skybrush Viewer.`, 12000);
    } catch (e) {
      flash(`Could not export: ${e && e.message ? e.message : "no answer from the studio server"}`, 9000);
    } finally {
      S.exporting = false;
      renderExport();
      renderStatus();
    }
  }

  function renderPanels() {
    const live = S.mode === "fly";
    const blank = !hasShow() && !busy(); // nothing designed in this show and nothing on its way: ask what it should be
    document.body.dataset.blank = S.studio ? String(blank && !live) : "wait";
    $("timeline").hidden = blank;
    $("timeline").dataset.live = String(live);
    renderShows();
    const nothingYet = !hasShow() && !S.preview; // before the first show is ready there is nothing to play or measure
    $("play").hidden = live || nothingYet;
    $("play").disabled = !S.preview;
    $("clock").hidden = nothingYet && !live;
    $("transport").hidden = nothingYet && !live;
    $("sep-row").hidden = !S.preview;
    $("live-flag").hidden = !live;
    renderGo();
    renderRev();
    renderSkyNote();
  }

  // The one button: take off when on the ground, land when in the air.
  function renderGo() {
    const go = $("go");
    const head = go.querySelector("b");
    const sub = go.querySelector("span");
    const n = (S.studio && num(S.studio.n_drones)) || nConfig;
    if (S.mode === "fly") {
      go.dataset.state = "live";
      const st = liveStateNow();
      if (st === "landing") {
        head.textContent = "Landing";
        sub.textContent = `All ${n} drones are flying home`;
        go.disabled = true;
      } else if (S.landAsked) {
        head.textContent = "Landing";
        sub.textContent = "As soon as the drones finish this move";
        go.disabled = true;
      } else {
        head.textContent = "Land now";
        sub.textContent = `Stop the show and bring all ${n} drones home`;
        go.disabled = false;
      }
      $("live-flag").textContent = st === "landing" ? "Live \u00b7 landing" : st === "ground" ? "Live \u00b7 taking off" : "Live";
      go.title = sub.textContent;
      return;
    }
    go.dataset.state = "ground";
    head.textContent = "Fly it live";
    const opening = !!S.studio && S.studio.status === "restoring";
    const why = opening ? "Opening the show" : !hasShow() ? "Design a show first" : busy() ? "Wait for Claude to finish" : !S.preview ? "Loading the preview" : "";
    go.disabled = !!why;
    sub.textContent = why || `Runs version ${S.studio.rev.letter} in real time. The audience can ask for pictures.`;
    go.title = sub.textContent;
  }

  function renderSkyNote() {
    const count = (n) => `${Number(n).toLocaleString("en-US")} drones`;
    $("sky-note").textContent = S.mode === "fly" ? count(N) : S.preview ? `Preview \u00b7 ${count(S.preview.n)}` : "";
  }

  // ---------------------------------------------------------------- the list of shows
  // One line per show, newest first. The open one carries the ink bar; while a blank show is open
  // the "New show" button is the one that is current. Rebuilt only when something in it changed.
  let showsKey = "";
  let showCount = 0;
  function renderShows() {
    const s = S.studio;
    const lines = s && Array.isArray(s.shows) ? s.shows.filter((x) => x && typeof x === "object" && typeof x.id === "string") : [];
    const live = S.mode === "fly";
    const ns = $("new-show");
    ns.setAttribute("aria-current", String(!!s && !lines.some((x) => x.id === s.id)));
    ns.disabled = live;
    $("shows-empty").hidden = lines.length > 0;
    showCount = lines.length;
    renderRail();
    const key = JSON.stringify([lines, s && s.id, live, new Date().toDateString()]);
    if (key === showsKey) return;
    showsKey = key;
    $("show-list").replaceChildren(...lines.map((line) => showElement(line, s.id, live)));
  }

  function showElement(line, currentId, live) {
    const el = fromTemplate("tpl-show");
    const cur = line.id === currentId;
    const working = ["drafting", "revising", "restoring"].includes(line.status);
    const scenes = num(line.scenes) ?? 0;
    const versions = num(line.versions) ?? 0;
    const title = String(line.title || "") || (line.status === "drafting" ? "New show" : "Untitled show");
    el.setAttribute("aria-current", String(cur));
    el.dataset.busy = String(working);
    const open = el.querySelector(".open");
    open.querySelector("b").textContent = title;
    open.querySelector(".sub").textContent =
      { drafting: "Claude is designing it", revising: "Claude is changing it", restoring: "opening" }[line.status] ||
      `${scenes} scene${scenes === 1 ? "" : "s"} \u00b7 ${versions} version${versions === 1 ? "" : "s"}`;
    open.querySelector(".when").textContent = fmtWhen(line.updated);
    open.title = [title, open.querySelector(".sub").textContent, fmtWhen(line.updated), String(line.brief || "")].filter(Boolean).join("\n");
    open.disabled = cur || live;
    open.addEventListener("click", () => showAction("/api/studio/open", { id: line.id }, "could not open that show"));
    const del = el.querySelector(".del");
    del.hidden = working || live;
    del.title = `Delete \u201c${title}\u201d for good`;
    del.addEventListener("click", () => {
      if (!window.confirm(`Delete \u201c${title}\u201d with all its versions and its conversation? This cannot be undone.`)) return;
      showAction("/api/studio/delete", { id: line.id }, "could not delete that show");
    });
    return el;
  }

  // New, open and delete all end the same way: ask the server what is on screen now.
  async function showAction(path, body, failed) {
    try {
      await postJson(path, body);
      await fetchStudio();
      return true;
    } catch (err) {
      flash(err.status === 409 ? "Not right now: the swarm is flying, or Claude is still working on that show." : `${failed} (${err.message || err})`);
      return false;
    }
  }
  $("new-show").addEventListener("click", async () => {
    if ($("new-show").getAttribute("aria-current") !== "true") await showAction("/api/studio/new", {}, "could not start a new show");
    $("brief").focus();
  });

  // The list can be put away to give the sky the width. The choice is remembered.
  const RAIL_KEY = "swarmshow.rail";
  function renderRail() {
    const open = document.body.dataset.rail !== "closed";
    $("rail-toggle").setAttribute("aria-expanded", String(open));
    $("rail-open").setAttribute("aria-expanded", String(open));
  }
  function setRail(open, remember) {
    document.body.dataset.rail = open ? "open" : "closed";
    renderRail();
    if (!remember) return;
    try {
      localStorage.setItem(RAIL_KEY, open ? "open" : "closed");
    } catch {
      /* private window: the choice lasts for this visit only */
    }
  }
  {
    let pref = null;
    try {
      pref = localStorage.getItem(RAIL_KEY);
    } catch {
      /* no storage */
    }
    setRail(pref ? pref === "open" : window.innerWidth >= 1100, false);
  }
  $("rail-toggle").addEventListener("click", () => setRail(false, true));
  $("rail-open").addEventListener("click", () => setRail(true, true));

  // ---------------------------------------------------------------- timeline
  const track = $("track");
  const ruler = $("ruler");
  const trackWrap = $("track-wrap");
  const sepCanvas = $("sep");
  let blocks = []; // { el, cue | null (landing), canvas }
  let thumbDraws = 0; // for tests: how often the pictures were drawn

  const trackWidth = () => track.clientWidth;
  const xOf = (t) => {
    const L = axisLength();
    return L > 0 ? (t / L) * trackWidth() : 0;
  };
  const tOfX = (x) => {
    const W = trackWidth();
    return W > 0 ? (x / W) * axisLength() : 0;
  };

  // Rebuild the blocks from the cues, then place them.
  function layoutTimeline() {
    const cues = cuesOf();
    const withTimes = timedCues();
    const land = landingOf();
    const rev = (S.studio && S.studio.rev && S.studio.rev.letter) || "";
    const W = trackWidth();
    const els = [];
    blocks = [];

    if (withTimes.length && axisLength() > 0) {
      // Timed: each cue from its t_depart to the next cue's (the landing's for the last).
      withTimes.forEach((c, i) => {
        const tEnd = i + 1 < withTimes.length ? withTimes[i + 1].t_depart : land ? land.t_depart : axisLength();
        els.push(makeCueBlock(c, rev, c.t_depart, tEnd));
      });
      if (land) {
        const el = document.getElementById("tpl-land").content.firstElementChild.cloneNode(true);
        const tEnd = num(land.t_arrive) ?? axisLength();
        el.title = `Landing: all drones fly home in ${(tEnd - land.t_depart).toFixed(1)} s`;
        blocks.push({ el, cue: null, canvas: null, t0: land.t_depart, t1: tEnd });
        els.push(el);
      }
      // Place: block i's right border sits on pixel round(x(t1)), the same pixel as a ruler tick at
      // that time. Every block after the first has no left border (".cue + .cue"), so it starts one
      // pixel to the right of its neighbour's border.
      blocks.forEach((b, i) => {
        const x0 = Math.round(xOf(b.t0));
        const x1 = Math.round(xOf(b.t1));
        const left = i === 0 ? x0 : x0 + 1;
        b.el.style.left = `${left}px`;
        b.el.style.width = `${Math.max(x1 + 1 - left, 3)}px`;
        if (b.cue) {
          // Flight's share of the timing strip, in whole pixels so its border sits on the axis
          // pixel of t_arrive (a percentage would land between pixels).
          const fly = b.el.querySelector(".time .fly");
          const contentStart = left + (i === 0 ? 1 : 0);
          const xa = Math.round(xOf(b.cue.t_arrive));
          const flyPx = Math.max(Math.min(xa + 1 - contentStart, x1 - contentStart), 0);
          fly.style.width = `${flyPx}px`;
          // Say what the two parts of the strip are, wherever there is room for the words.
          fly.querySelector("span").textContent = fitLabel(flyPx, b.flight, "moving");
          b.el.querySelector(".time .hold").textContent = fitLabel(Math.max(x1 - contentStart - flyPx, 0), b.hold, "held");
        } else {
          const secs = b.t1 - b.t0;
          b.el.querySelector("span").textContent = x1 - left >= 74 ? `Land ${secs.toFixed(0)} s` : x1 - left >= 36 ? "Land" : "";
        }
      });
    } else if (cues.length) {
      // First draft: no times yet. Equal shares, in order, dashed while drafting.
      const share = W / cues.length;
      cues.forEach((c, i) => {
        const el = makeCueBlock(c, rev, null, null);
        const x0 = Math.round(i * share);
        const x1 = Math.round((i + 1) * share) - 1;
        const left = i === 0 ? x0 : x0 + 1;
        el.style.left = `${left}px`;
        el.style.width = `${Math.max(x1 + 1 - left, 3)}px`;
        el.querySelector(".time").hidden = true; // no times yet
        els.push(el);
      });
    }
    track.replaceChildren(...els);
    markSelection();
    layoutRuler();
    drawSep();
    drawThumbs();
    updatePlayhead();
  }

  // "moving 23.9 s" if it fits in `px`, else "23.9 s", else nothing. The strip is 9.5 px mono.
  function fitLabel(px, secs, word) {
    if (secs === null) return "";
    const CH = 5.75;
    const long = `${word} ${secs.toFixed(1)} s`;
    const short = `${secs.toFixed(1)} s`;
    return px >= long.length * CH + 12 ? long : px >= short.length * CH + 8 ? short : "";
  }

  function makeCueBlock(c, rev, t0, t1) {
    const el = document.getElementById("tpl-cue").content.firstElementChild.cloneNode(true);
    const status = String(c.status || "ready");
    el.dataset.status = status;
    el.dataset.changed = String(!!c.changed && status !== "drafting");
    el.dataset.rev = rev;
    el.dataset.n = String(c.n);
    el.dataset.picture = status === "ready" ? "pending" : "none"; // drawThumbs marks it drawn
    const flight = num(c.flight_s) ?? (num(c.t_arrive) !== null && num(c.t_depart) !== null ? c.t_arrive - c.t_depart : null);
    const hold = num(c.hold_s) ?? (num(c.t_leave) !== null && num(c.t_arrive) !== null ? c.t_leave - c.t_arrive : null);
    el.querySelector(".cap .q").textContent = String(c.n);
    el.querySelector(".cap .n").textContent = String(c.name || "");
    const notes = Array.isArray(c.notes) ? c.notes : [];
    el.title = [
      `Scene ${c.n}: ${c.name || ""}`,
      status === "dropped" && "Left out: no safe way to fly it",
      c.changed && status !== "drafting" && "Changed in this version (orange dot)",
      c.picture,
      c.mood && `Mood: ${c.mood}`,
      flight !== null && `The drones take ${flight.toFixed(1)} s to move into place${c.style && c.style !== "morph" ? ` (${c.style})` : ""}`,
      hold !== null && `The picture is held for ${hold.toFixed(1)} s`,
      num(c.clearance) !== null && `Closest gap on the way in: ${c.clearance.toFixed(2)} m`,
      ...notes.map((x) => `Adjusted for safety: ${x}`),
    ]
      .filter(Boolean)
      .join("\n");
    const canvas = el.querySelector("canvas");
    if (t0 !== null) {
      el.addEventListener("click", () => onCueClick(c.n));
      blocks.push({ el, cue: c, canvas, t0, t1, flight, hold });
    }
    return el;
  }

  function onCueClick(n) {
    if (S.mode === "fly" || S.scrubbed) return;
    if (S.selected === n) {
      S.selected = null;
    } else {
      S.selected = n;
      const c = timedCues().find((x) => x.n === n);
      if (c) seek(pictureTime(c));
    }
    markSelection();
    renderMarkup();
  }

  // The moment a cue's picture is shown: settled, a little into its hold.
  function pictureTime(c) {
    const hold = num(c.hold_s) ?? (num(c.t_leave) !== null ? c.t_leave - c.t_arrive : 4);
    return c.t_arrive + Math.min(2, hold / 2);
  }

  // Blue: the scene you picked to change (on the ground). Red: the scene in the air right now.
  let liveCue = null;
  function markSelection() {
    const live = S.mode === "fly";
    for (const b of blocks) {
      if (!b.cue) continue;
      b.el.setAttribute("aria-selected", String(!live && b.cue.n === S.selected));
      b.el.dataset.now = String(live && b.cue.n === liveCue);
    }
  }

  // Ruler: minor tick every 5 s, major every 15 s (30 s for shows over 3 minutes), m:ss on majors.
  function layoutRuler() {
    const L = axisLength();
    const kids = [];
    if (L > 0 && trackWidth() > 0) {
      const major = L > 180 ? 30 : 15;
      for (let t = 0; t <= L + 1e-6; t += 5) {
        const x = Math.round(xOf(t));
        const i = document.createElement("i");
        i.style.left = `${x}px`;
        const isMajor = Math.round(t) % major === 0;
        if (isMajor) i.className = "major";
        kids.push(i);
        if (isMajor) {
          const s = document.createElement("span");
          s.style.left = `${x}px`;
          s.textContent = fmtMSS(t);
          kids.push(s);
        }
      }
    }
    ruler.replaceChildren(...kids);
  }

  // Separation trace from sep.bin on the same time axis.
  function drawSep() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = sepCanvas.clientWidth;
    const H = sepCanvas.clientHeight;
    if (sepCanvas.width !== Math.round(W * dpr) || sepCanvas.height !== Math.round(H * dpr)) {
      sepCanvas.width = Math.round(W * dpr);
      sepCanvas.height = Math.round(H * dpr);
    }
    const g = sepCanvas.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    const pv = S.preview;
    if (!pv || !pv.sep.length || W <= 0 || axisLength() <= 0) return;
    const ink = cssVar("--text-2");
    const ink2 = cssVar("--text-3");
    const hazard = cssVar("--warn");
    const sf = (S.studio && S.studio.safety) || {};
    const floor = num(sf.floor) ?? lim.min_separation;
    const y = (v) => 1 + (1 - (Math.min(Math.max(v, SEP_MIN_M), SEP_MAX_M) - SEP_MIN_M) / (SEP_MAX_M - SEP_MIN_M)) * (H - 2);
    const xs = (i) => xOf(i / pv.hz);
    const sep = pv.sep;
    const n = Math.min(sep.length, pv.nFrames);

    // Spans below the floor: hazard colour under ink hatching, from the floor line down.
    const yf = y(floor);
    for (let i = 0; i < n; i++) {
      if (!(sep[i] < floor)) continue;
      let j = i;
      while (j + 1 < n && sep[j + 1] < floor) j++;
      const x0 = xs(i) - 0.5;
      const x1 = Math.max(xs(j + 1), x0 + 2);
      g.fillStyle = hazard;
      g.fillRect(x0, yf, x1 - x0, H - yf);
      g.save();
      g.beginPath();
      g.rect(x0, yf, x1 - x0, H - yf);
      g.clip();
      g.strokeStyle = ink;
      g.globalAlpha = 0.5;
      g.lineWidth = 1;
      g.beginPath();
      for (let hx = x0 - H; hx < x1 + H; hx += 5) {
        g.moveTo(hx, H);
        g.lineTo(hx + H, 0);
      }
      g.stroke();
      g.restore();
      i = j;
    }

    // Floor: dashed line.
    g.strokeStyle = ink2;
    g.lineWidth = 1;
    g.setLineDash([4, 3]);
    g.beginPath();
    g.moveTo(0, Math.round(yf) + 0.5);
    g.lineTo(W, Math.round(yf) + 0.5);
    g.stroke();
    g.setLineDash([]);

    // The trace: ink, 1 px, broken where everything is on the ground (NaN).
    g.strokeStyle = ink;
    g.lineWidth = 1;
    g.beginPath();
    let pen = false;
    let iMin = -1;
    for (let i = 0; i < n; i++) {
      const v = sep[i];
      if (!Number.isFinite(v)) {
        pen = false;
        continue;
      }
      if (iMin < 0 || v < sep[iMin]) iMin = i;
      if (pen) g.lineTo(xs(i), y(v));
      else g.moveTo(xs(i), y(v));
      pen = true;
    }
    g.stroke();

    // The minimum: a dot where the gap is smallest (the server's figure when it has one).
    const minV = num(sf.min_sep) ?? (iMin >= 0 ? sep[iMin] : null);
    const minT = num(sf.min_sep_t) ?? (iMin >= 0 ? iMin / pv.hz : null);
    if (minV !== null && minT !== null) {
      const mx = xOf(minT);
      const my = y(minV);
      g.fillStyle = minV < floor ? hazard : cssVar("--text");
      g.beginPath();
      g.arc(mx, my, 2.5, 0, Math.PI * 2);
      g.fill();
    }
  }

  // Pictures are drawn when the blocks are (re)built or resized and when a preview arrives, never
  // per animation frame. Each cue's picture is the preview frame at its picture time, seen from the
  // audience (x across, z up) and framed on the picture itself: the bounding box of the lit drones
  // plus a margin, scaled to fit the canvas with its aspect kept, centred. One round dot per lit
  // drone in its colour, sized to the scale. A cue with no lit drones stays empty.
  const THUMB_MARGIN = 0.12;
  const THUMB_MIN_EXTENT_M = 12; // a single dot or a thin line is not blown up without limit
  const THUMB_DOT_M = 1.1; // dot diameter in metres, clamped below
  const THUMB_DOT_MIN_PX = 1.6;
  const THUMB_DOT_MAX_PX = 3.2;
  function drawThumbs() {
    const pv = S.preview;
    const studioPv = S.studio && S.studio.preview;
    if (!pv || !studioPv || String(studioPv.id) !== pv.id) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    thumbDraws++;
    for (const b of blocks) {
      if (!b.cue) continue;
      const cv = b.canvas;
      const W = cv.clientWidth;
      const H = cv.clientHeight;
      if (W < 2 || H < 2) continue;
      b.el.dataset.picture = "drawn";
      cv.width = Math.round(W * dpr);
      cv.height = Math.round(H * dpr);
      const g = cv.getContext("2d");
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, W, H);
      const f = Math.min(Math.max(Math.round(pictureTime(b.cue) * pv.hz), 0), pv.nFrames - 1);
      const base = f * pv.n * 3;
      const P = pv.pos;
      const RGB = pv.rgb;
      // bounding box of the lit drones (x across, z up)
      let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity;
      for (let i = 0; i < pv.n; i++) {
        const k = base + i * 3;
        if (RGB[k] + RGB[k + 1] + RGB[k + 2] === 0) continue;
        const x = P[k];
        const z = P[k + 2];
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (z < z0) z0 = z;
        if (z > z1) z1 = z;
      }
      if (x0 > x1) continue; // nothing lit
      const bw = Math.max(x1 - x0, THUMB_MIN_EXTENT_M) * (1 + 2 * THUMB_MARGIN);
      const bh = Math.max(z1 - z0, THUMB_MIN_EXTENT_M) * (1 + 2 * THUMB_MARGIN);
      const sc = Math.min(W / bw, H / bh);
      const cx = (x0 + x1) / 2;
      const cz = (z0 + z1) / 2;
      const r = Math.min(Math.max(THUMB_DOT_M * sc, THUMB_DOT_MIN_PX), THUMB_DOT_MAX_PX) / 2;
      g.globalCompositeOperation = "lighter";
      for (let i = 0; i < pv.n; i++) {
        const k = base + i * 3;
        const cr = RGB[k];
        const cg = RGB[k + 1];
        const cb = RGB[k + 2];
        if (cr + cg + cb === 0) continue;
        g.fillStyle = `rgb(${cr},${cg},${cb})`;
        g.beginPath();
        g.arc(W / 2 + (P[k] - cx) * sc, H / 2 - (P[k + 2] - cz) * sc, r, 0, Math.PI * 2);
        g.fill();
      }
      g.globalCompositeOperation = "source-over";
    }
  }

  // Blue on the ground (where the preview is), red in the air (where the real show is).
  function updatePlayhead() {
    const ph = $("playhead");
    const live = S.mode === "fly";
    const t = live ? S.liveT : S.t;
    ph.hidden = t === null || axisLength() <= 0 || !timedCues().length;
    if (ph.hidden) return;
    ph.dataset.live = String(live);
    const pad = parseFloat(getComputedStyle(trackWrap).paddingLeft) || 0;
    ph.style.left = `${(pad + xOf(Math.min(t, axisLength())) - 0.75).toFixed(2)}px`;
  }

  // Redraw everything that depends on width when the sheet resizes.
  let resizeQueued = false;
  new ResizeObserver(() => {
    if (resizeQueued) return;
    resizeQueued = true;
    requestAnimationFrame(() => {
      resizeQueued = false;
      layoutTimeline();
    });
  }).observe(track);

  // ---------------------------------------------------------------- seeking and playback
  function seek(t) {
    const L = playLength();
    S.t = Math.min(Math.max(t, 0), Math.max(L, 0));
    S.rest = false;
    updatePlayhead();
  }

  function setPlaying(p) {
    const on = p && !!S.preview && S.mode === "design";
    if (on && !S.playing && S.rest) seek(0); // parked on a picture: the show starts with the take-off
    S.playing = on;
    $("play").querySelector("i").textContent = S.playing ? "\u275A\u275A" : "\u25B6";
    $("play").querySelector("span").textContent = S.playing ? "Pause" : "Play";
  }
  $("play").addEventListener("click", () => {
    learned();
    setPlaying(!S.playing);
  });

  // Drag anywhere on the timeline to move through the show: pictures, ruler or safety trace. A press
  // on a scene that does not move is a click (it picks the scene); once it moves it is a drag.
  {
    const tl = $("timeline");
    let drag = null;
    const at = (e) => seek(tOfX(e.clientX - track.getBoundingClientRect().left));
    const capture = (e) => {
      try {
        tl.setPointerCapture(e.pointerId); // keeps the drag alive outside the timeline
      } catch {
        /* a pointer that is already gone: the drag simply ends at the edge */
      }
    };
    tl.addEventListener("pointerdown", (e) => {
      S.scrubbed = false;
      if (S.mode === "fly" || !S.preview || e.button !== 0) return;
      learned();
      drag = { x0: e.clientX, moving: !e.target.closest(".cue:not(.land)") };
      if (drag.moving) {
        capture(e);
        at(e);
      }
    });
    tl.addEventListener("pointermove", (e) => {
      if (!drag) return;
      if (!drag.moving && Math.abs(e.clientX - drag.x0) > 4) {
        drag.moving = true;
        S.scrubbed = true;
        capture(e);
      }
      if (drag.moving) at(e);
    });
    const stop = () => (drag = null);
    tl.addEventListener("pointerup", stop);
    tl.addEventListener("pointercancel", stop);
  }

  function jumpCue(dir) {
    const cs = timedCues();
    if (!cs.length) return;
    let i = -1;
    for (let k = 0; k < cs.length; k++) if (cs[k].t_depart <= S.t + 1e-6) i = k;
    if (dir < 0) {
      // like chapters: back to the start of this cue, or to the previous one if already near it
      if (i >= 0 && S.t - cs[i].t_depart > 1) seek(cs[i].t_depart);
      else seek(cs[Math.max(i - 1, 0)].t_depart);
    } else if (i + 1 < cs.length) {
      seek(cs[i + 1].t_depart);
    } else {
      const land = landingOf();
      if (land) seek(land.t_depart);
    }
  }

  window.addEventListener("keydown", (e) => {
    const tag = e.target && e.target.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || e.metaKey || e.ctrlKey || e.altKey) return;
    if (S.mode !== "design") return;
    if (e.code === "Space" && tag !== "BUTTON") {
      e.preventDefault();
      setPlaying(!S.playing);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      seek(S.t - SEEK_STEP_S);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      seek(S.t + SEEK_STEP_S);
    } else if (e.key === "[") {
      jumpCue(-1);
    } else if (e.key === "]") {
      jumpCue(1);
    }
  });

  // Preview positions at S.t, interpolated between frames; colours from the nearest frame.
  function drawPreviewAt(t) {
    const pv = S.preview;
    if (!pv) return;
    ensureDrones(pv.n);
    const f = Math.min(Math.max(t * pv.hz, 0), pv.nFrames - 1);
    const i = Math.floor(f);
    const j = Math.min(i + 1, pv.nFrames - 1);
    const w = f - i;
    const oi = i * pv.n * 3;
    const oj = j * pv.n * 3;
    const oc = (w < 0.5 ? i : j) * pv.n * 3;
    const A = pv.pos;
    const P = posAttr.array;
    const C = colAttr.array;
    for (let k = 0; k < pv.n * 3; k += 3) {
      const x = A[oi + k] + (A[oj + k] - A[oi + k]) * w;
      const y = A[oi + k + 1] + (A[oj + k + 1] - A[oi + k + 1]) * w;
      const z = A[oi + k + 2] + (A[oj + k + 2] - A[oi + k + 2]) * w;
      P[k] = x;
      P[k + 1] = z;
      P[k + 2] = -y;
      setColour(C, k, pv.rgb[oc + k], pv.rgb[oc + k + 1], pv.rgb[oc + k + 2]);
    }
    posAttr.needsUpdate = colAttr.needsUpdate = true;
  }

  // ---------------------------------------------------------------- the card over the sky
  const defaultCard = { q: $("card-q").textContent, name: $("card-name").textContent, text: $("card-text").textContent };
  let lastCardKey = "";
  function setCard(q, name, text) {
    const key = `${q}\u0000${name}\u0000${text}`;
    if (key === lastCardKey) return;
    lastCardKey = key;
    $("card-q").textContent = q;
    $("card-name").textContent = name;
    $("card-text").textContent = text;
  }

  function updateDesignCard() {
    const cs = timedCues();
    if (!S.preview || !cs.length) {
      if (S.studio && S.studio.status === "restoring") {
        return setCard("Opening", S.studio.title || "Your show", "A saved show is flown in simulation again the first time it is opened.");
      }
      if (S.studio && busy() && S.studio.status === "drafting") {
        return setCard("Claude is designing your show", S.studio.title || "A new show", "It plays here as soon as it is ready.");
      }
      if (hasShow()) return setCard("", S.studio.title || "Your show", "Loading the preview.");
      return setCard(defaultCard.q, defaultCard.name, defaultCard.text);
    }
    const land = landingOf();
    if (land && S.t >= land.t_depart) {
      return setCard("The end", "Coming home", `All drones are back on the ground at ${fmtClock(num(land.t_arrive) ?? axisLength())}.`);
    }
    let c = cs[0];
    for (const x of cs) if (x.t_depart <= S.t) c = x;
    const caption = String(c.caption || "");
    const where = `Scene ${c.n} of ${cuesOf().length}`;
    if (S.t < c.t_arrive) {
      const how = c.style && c.style !== "morph" ? ` (${c.style})` : "";
      return setCard(`${where} \u00b7 drones moving into place${how}`, String(c.name || ""), caption);
    }
    setCard(where, String(c.name || ""), caption);
  }

  // ---------------------------------------------------------------- the brief form
  const briefInput = $("brief");
  let lengthS = 120;
  for (const b of $("length").querySelectorAll("button")) {
    if (b.getAttribute("aria-pressed") === "true") lengthS = parseInt(b.dataset.s, 10) || 120;
    b.type = "button";
    b.addEventListener("click", () => {
      lengthS = parseInt(b.dataset.s, 10) || 120;
      for (const o of $("length").querySelectorAll("button")) o.setAttribute("aria-pressed", String(o === b));
    });
  }
  for (const b of $("ideas").querySelectorAll("button")) {
    b.type = "button";
    b.addEventListener("click", () => {
      briefInput.value = b.dataset.brief || b.textContent.trim();
      grow(briefInput);
      briefInput.focus();
    });
  }
  async function draftShow() {
    const brief = briefInput.value.trim();
    if (!brief) {
      briefInput.focus();
      return;
    }
    $("draft").disabled = true;
    try {
      await postJson("/api/studio/draft", { brief, duration_s: lengthS });
      briefInput.value = "";
      grow(briefInput);
      S.selected = null;
      S.autoplay = S.showId; // the finished show starts playing by itself
      setPlaying(false);
      seek(0);
      S.version = null; // fetch now rather than wait for the poll
      renderPanels();
    } catch (err) {
      flash(err.status === 409 ? "Claude is still working; wait for it to finish" : `could not start (${err.message || err})`);
    } finally {
      $("draft").disabled = false;
    }
  }
  $("new").addEventListener("submit", (e) => {
    e.preventDefault();
    draftShow();
  });
  briefInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault(); // Enter sends, Shift+Enter starts a new line
      draftShow();
    }
  });
  briefInput.addEventListener("input", () => grow(briefInput));

  // Both boxes are as tall as what is typed in them, up to a limit; then they scroll.
  function grow(el) {
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 168)}px`;
  }

  // ---------------------------------------------------------------- versions, take-off and landing
  async function gotoRev(idx) {
    const r = S.studio && S.studio.rev;
    if (!r || idx < 0 || idx >= num(r.count) || idx === num(r.index) || busy() || S.mode === "fly") return;
    try {
      await postJson("/api/studio/rev", { index: idx });
      S.version = null;
    } catch (err) {
      flash(`could not open that version (${err.message || err})`);
    }
  }
  const stepRev = (d) => S.studio && S.studio.rev && gotoRev(num(S.studio.rev.index) + d);
  $("rev-prev").addEventListener("click", () => stepRev(-1));
  $("export").addEventListener("click", exportShow);
  $("rev-next").addEventListener("click", () => stepRev(1));

  $("go").addEventListener("click", async () => {
    const go = $("go");
    if (go.disabled) return;
    go.disabled = true;
    const landing = S.mode === "fly";
    try {
      if (landing) {
        await postJson("/api/land", {});
        S.landAsked = true;
      } else {
        await postJson("/api/studio/fly", {});
        S.liveSince = performance.now();
        setMode("fly");
      }
    } catch (err) {
      flash(`could not ${landing ? "land" : "take off"} (${err.message || err})`);
    }
    renderGo();
    renderStatus();
  });

  // Called by syncLive (the swarm took off or came down) and by the button, never by a tab.
  function setMode(m) {
    if (m === S.mode) return;
    S.mode = m;
    setPlaying(false);
    liveCue = null;
    S.liveT = null;
    S.landAsked = false;
    lastCardKey = "";
    renderAsked(null);
    if (m === "fly") {
      S.selected = null;
      startLive();
    } else {
      park();
      flash("Landed. This is the preview again.", 5000);
    }
    renderPanels();
    markSelection();
    renderMarkup();
    renderStatus();
    updatePlayhead();
  }

  // ---------------------------------------------------------------- in the air: live frames
  let prevF = null;
  let curF = null;
  let lastLiveState = "";
  let clockOffset = 0;
  let liveRunning = false;
  let liveOk = true;

  function startLive() {
    prevF = curF = null;
    if (!liveRunning) liveLoop();
  }

  async function liveLoop() {
    liveRunning = true;
    while (S.mode === "fly") {
      const started = performance.now();
      try {
        const f = parseFrame(await (await fetchWithTimeout("/api/frame")).arrayBuffer());
        acceptFrame(f);
        liveOk = true;
      } catch {
        liveOk = false;
        await sleep(400);
      }
      await sleep(Math.max(0, FRAME_POLL_MS - (performance.now() - started)));
    }
    liveRunning = false;
  }

  function acceptFrame(f) {
    if (curF && f.seq === curF.seq) return;
    const nowS = performance.now() / 1000;
    const tf = f.seq / liveFps;
    if (f.n !== N) {
      ensureDrones(f.n); // a version with another number of drones took off
      renderSkyNote();
    }
    const gap = curF ? (f.seq - curF.seq) / liveFps : Infinity;
    if (!curF || gap < 0 || gap > MAX_GAP_S || f.n !== curF.n) {
      prevF = f;
      clockOffset = nowS - tf;
    } else {
      prevF = curF;
      const o = nowS - tf;
      clockOffset = Math.abs(o - clockOffset) > MAX_GAP_S ? o : clockOffset + (o - clockOffset) * 0.1;
    }
    curF = f;
    const m = f.meta;
    const cue = num(m.cue);
    if (cue !== liveCue) {
      liveCue = cue;
      markSelection();
    }
    const t = liveShowTime(m);
    if (t !== null) S.liveT = t; // an audience request is off the timeline: the playhead waits where it was
    updatePlayhead();
    const st = typeof m.state === "string" ? m.state : "ground";
    if (st !== lastLiveState) {
      lastLiveState = st;
      renderGo();
      renderStatus();
    }
    renderAsked(m);
  }

  // Where the live show is on the timeline. The frame says which scene is up and how far through
  // its move (u, 0..1) or its hold (held, seconds) the swarm is; the scene's own times do the rest.
  function liveShowTime(m) {
    const u = num(m.u);
    const land = landingOf();
    if (m.state === "landing") {
      if (!land || u === null) return null;
      return land.t_depart + u * ((num(land.t_arrive) ?? axisLength()) - land.t_depart);
    }
    const cs = timedCues();
    const i = cs.findIndex((c) => c.n === num(m.cue));
    if (i < 0) {
      // An audience request is in the air: it is not on the timeline, so wait at the scene that follows it.
      if (m.state !== "transition" && m.state !== "hold") return null;
      const next = cs.find((c) => c.n === num(m.next_cue));
      return next ? next.t_depart : land && cs.length ? land.t_depart : null;
    }
    const c = cs[i];
    if (m.state === "transition" && u !== null) return c.t_depart + u * (c.t_arrive - c.t_depart);
    if (m.state === "hold") {
      const end = i + 1 < cs.length ? cs[i + 1].t_depart : land ? land.t_depart : axisLength();
      return Math.min(c.t_arrive + (num(m.held) ?? 0), end);
    }
    return null;
  }

  // An audience request that has not flown yet, said over the sky: who asked for what, and where it is.
  let lastAsked = "";
  function renderAsked(m) {
    const waiting = m && Array.isArray(m.waiting) ? m.waiting.filter((x) => typeof x === "string" && x) : [];
    let text = "";
    if (waiting.length) {
      const q = `\u201c${waiting[waiting.length - 1]}\u201d`;
      text = m.thinking ? `Audience asked for ${q} \u00b7 Claude is drawing it \u00b7 ${(num(m.thinking_s) ?? 0).toFixed(0)} s` : `Audience asked for ${q} \u00b7 it flies next`;
    }
    if (text === lastAsked) return;
    lastAsked = text;
    $("asked").hidden = !text;
    $("asked").textContent = text;
  }

  function drawLive(nowS) {
    if (!curF) return;
    const tPrev = prevF.seq / liveFps;
    const tCur = curF.seq / liveFps;
    const tr = nowS - clockOffset - RENDER_DELAY_FRAMES / liveFps;
    const w = tCur > tPrev ? Math.min(Math.max((tr - tPrev) / (tCur - tPrev), 0), 1) : 1;
    const a = prevF.pos;
    const b = curF.pos;
    const ca = prevF.rgb;
    const cb = curF.rgb;
    const P = posAttr.array;
    const C = colAttr.array;
    for (let k = 0; k < N * 3; k += 3) {
      P[k] = a[k] + (b[k] - a[k]) * w;
      P[k + 1] = a[k + 2] + (b[k + 2] - a[k + 2]) * w;
      P[k + 2] = -(a[k + 1] + (b[k + 1] - a[k + 1]) * w);
      setColour(C, k, ca[k] + (cb[k] - ca[k]) * w, ca[k + 1] + (cb[k + 1] - ca[k + 1]) * w, ca[k + 2] + (cb[k + 2] - ca[k + 2]) * w);
    }
    posAttr.needsUpdate = colAttr.needsUpdate = true;
  }

  function updateLiveCard() {
    if (!liveOk && !curF) return setCard("Connecting", "Waiting for the swarm", "Retrying the live feed.");
    if (!curF) return setCard("", "Taking off", "The first scene is on its way.");
    const m = curF.meta;
    const sc = m.scene && typeof m.scene === "object" ? m.scene : null;
    const cue = num(m.cue);
    const state = typeof m.state === "string" ? m.state : "";
    const lost = liveOk ? "" : " \u00b7 feed lost, retrying";
    if (state === "landing") return setCard(`Landing${lost}`, "Coming home", `All ${N} drones are flying back to the ground.`);
    if (sc) {
      const asked = typeof sc.responds_to === "string" ? sc.responds_to.trim() : "";
      const where = cue !== null ? `Scene ${cue} of ${cuesOf().length}` : asked ? `Audience request \u00b7 \u201c${asked}\u201d` : "Live";
      const doing = state === "transition" ? " \u00b7 drones moving into place" : "";
      return setCard(`${where}${doing}${lost}`, String(sc.name || ""), String(sc.caption || ""));
    }
    setCard(lost ? lost.slice(3) : "", "Taking off", "The first scene is on its way.");
  }

  // ---------------------------------------------------------------- the conversation with Claude
  const thread = $("thread");
  let threadRendered = []; // keys of rendered entries, to append only what is new

  function entryKey(e) {
    return JSON.stringify([e.who, e.text, e.rev, e.target, e.at, e.changes]);
  }

  function renderThread() {
    const said = S.studio && Array.isArray(S.studio.chat) ? S.studio.chat.filter((e) => e && typeof e === "object") : [];
    // The brief is the person's first message. The server's own line about it would say it twice.
    const brief = S.studio && typeof S.studio.brief === "string" ? S.studio.brief.trim() : "";
    const chat = [
      ...(brief ? [{ who: "director", text: brief }] : []),
      ...said.filter((e) => !(e.who === "system" && String(e.text || "").startsWith("Drafted from the brief"))),
    ];
    const keys = chat.map(entryKey);
    const prefixOk = threadRendered.length <= keys.length && threadRendered.every((k, i) => k === keys[i]);
    const stick = thread.scrollTop + thread.clientHeight >= thread.scrollHeight - 30;
    if (!prefixOk) {
      for (const el of [...thread.querySelectorAll(".note, .revmark")]) el.remove();
      threadRendered = [];
    }
    for (let i = threadRendered.length; i < chat.length; i++) {
      thread.appendChild(noteElement(chat[i]));
      threadRendered.push(keys[i]);
    }
    renderWorking();
    markVersions();
    if (stick || !prefixOk) thread.scrollTop = thread.scrollHeight;
  }

  // While Claude works, the last line of the conversation says on what and for how long.
  const workingEl = Object.assign(document.createElement("div"), { className: "note working" });
  let workingText = "";
  function renderWorking() {
    const s = S.studio;
    if (!s || !busy()) {
      workingEl.remove();
      workingText = "";
      return;
    }
    const text = `${cap(s.busy || "working")} \u00b7 ${busySecs().toFixed(0)} s`;
    if (text !== workingText) {
      workingText = text;
      workingEl.textContent = text;
    }
    if (workingEl.parentNode !== thread || workingEl.nextSibling) {
      const stick = thread.scrollTop + thread.clientHeight >= thread.scrollHeight - 30;
      thread.appendChild(workingEl);
      if (stick) thread.scrollTop = thread.scrollHeight;
    }
  }

  // Each version in the conversation opens that version; the one on screen says so.
  function markVersions() {
    const r = S.studio && S.studio.rev;
    const lock = busy() || S.mode === "fly";
    for (const el of thread.querySelectorAll(".revmark")) {
      const cur = !!r && el.dataset.letter === r.letter;
      el.setAttribute("aria-current", String(cur));
      el.disabled = lock && !cur;
      el.querySelector("i").textContent = cur ? "on screen" : "view";
      el.title = cur ? "This version is on screen" : lock ? "" : `Open version ${el.dataset.letter}`;
    }
  }

  function fromTemplate(id) {
    return document.getElementById(id).content.firstElementChild.cloneNode(true);
  }

  function noteElement(e) {
    const who = String(e.who || "system");
    if (who === "rev") {
      const el = fromTemplate("tpl-revmark");
      el.dataset.letter = String(e.rev || "");
      el.querySelector("b").textContent = `Version ${e.rev || "?"}`;
      el.querySelector("span").textContent = plain(e.text);
      el.addEventListener("click", () => {
        const i = letterIndex(el.dataset.letter);
        if (i !== null) gotoRev(i);
      });
      return el;
    }
    if (who === "director") {
      const el = fromTemplate("tpl-note-director");
      const target = num(e.target);
      const re = el.querySelector(".re");
      re.textContent = target !== null ? `Scene ${target}` : ""; // a message about the whole show needs no label
      el.querySelector(".t").textContent = String(e.at || "");
      if (e.at) el.title = `Sent at ${e.at}`;
      el.querySelector("p").textContent = String(e.text || "");
      return el;
    }
    if (who === "claude") {
      const el = fromTemplate("tpl-note-claude");
      el.querySelector(".t").textContent = String(e.at || "");
      el.querySelector("p").textContent = plain(e.text);
      const ul = el.querySelector("ul");
      const changes = Array.isArray(e.changes) ? e.changes : [];
      if (changes.length) ul.replaceChildren(...changes.map((c) => Object.assign(document.createElement("li"), { textContent: cap(plain(c)) })));
      else ul.remove();
      return el;
    }
    const el = fromTemplate("tpl-note-system");
    el.querySelector("p").textContent = plain(e.text);
    return el;
  }

  // ---------------------------------------------------------------- the note box
  const noteText = $("note-text");
  const sendBtn = $("send");

  // A small label in the box always says what a message will act on: the whole show, one scene, or
  // (in the air) the next picture the audience wants.
  function renderMarkup() {
    const fly = S.mode === "fly";
    const show = hasShow();
    const c = !fly && S.selected !== null ? timedCues().find((x) => x.n === S.selected) : null;
    let scope, about, placeholder;
    if (fly) {
      scope = "Audience request";
      about = "Someone in the crowd calls out a picture. Claude draws it, the swarm flies it next, then the show carries on.";
      placeholder = "e.g. draw a smiling face";
    } else if (!show) {
      scope = "";
      about = "";
      placeholder = busy() ? "Ask for changes once it is ready" : "";
    } else if (c) {
      scope = `Scene ${c.n} \u00b7 ${String(c.name || "")}`;
      about = "Only this scene is redrawn. The rest of the show stays as it is.";
      placeholder = "What should change in this scene?";
    } else {
      scope = "Whole show";
      about = "Click a scene on the timeline to change only that one.";
      placeholder = "Ask for a change, e.g. a bigger finale";
    }
    const send = fly ? "Send the request" : "Send to Claude";
    $("markup").dataset.live = String(fly);
    $("note-label").textContent = scope;
    $("scope").title = about;
    $("note-help-text").textContent = !fly && show && staleRev() ? `You are changing version ${S.studio.rev.letter}, not the newest one.` : "";
    noteText.placeholder = placeholder;
    noteText.disabled = !fly && !show;
    sendBtn.title = send;
    sendBtn.setAttribute("aria-label", send);
    sendBtn.disabled = fly ? false : busy() || !show;
    $("target").hidden = !c;
  }

  $("target").addEventListener("click", () => {
    S.selected = null;
    markSelection();
    renderMarkup();
  });
  noteText.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault(); // Enter sends, Shift+Enter starts a new line
      $("markup").requestSubmit();
    }
  });
  noteText.addEventListener("input", () => grow(noteText));
  $("markup").addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = noteText.value.trim();
    if (!text || sendBtn.disabled) {
      noteText.focus();
      return;
    }
    sendBtn.disabled = true;
    try {
      if (S.mode === "fly") {
        await postJson("/api/prompt", { text });
        flash(`request sent: \u201c${text}\u201d. Claude is drawing it.`);
      } else {
        await postJson("/api/studio/redline", { text, target: S.selected });
        S.version = null;
      }
      if (noteText.value.trim() === text) noteText.value = "";
      grow(noteText);
    } catch (err) {
      flash(err.status === 409 ? "Claude is still working on the last note; send this one when it is done" : `could not send (${err.message || err})`);
    } finally {
      renderMarkup();
    }
  });

  // ---------------------------------------------------------------- the loop
  let last = performance.now();
  let lastClockText = "";
  function tick(now) {
    const dt = Math.min((now - last) / 1000, 0.25);
    last = now;
    if (S.mode === "design") {
      if (S.playing) {
        S.t += dt;
        if (S.t >= playLength()) {
          setPlaying(false); // the end: back to the first picture, and Play starts over
          park();
        }
        updatePlayhead();
      }
      drawPreviewAt(S.t);
      updateDesignCard();
      const L = axisLength();
      const txt = `${fmtClock(S.t)}|${fmtClock(L)}`;
      if (txt !== lastClockText) {
        lastClockText = txt;
        $("clock").replaceChildren(`${fmtClock(S.t)} `, Object.assign(document.createElement("small"), { textContent: `/ ${fmtClock(L)}` }));
      }
    } else {
      drawLive(now / 1000);
      updateLiveCard();
      // Show time, not engine time: where the playhead is, out of the show's length.
      const L = axisLength();
      const txt = `${fmtClock(S.liveT ?? 0)}|${L > 0 ? fmtClock(L) : "live"}|live`;
      if (txt !== lastClockText) {
        lastClockText = txt;
        $("clock").replaceChildren(`${fmtClock(S.liveT ?? 0)} `, Object.assign(document.createElement("small"), { textContent: L > 0 ? `/ ${fmtClock(L)}` : "/ live" }));
      }
    }
    if (busy() || (S.flash && now < S.flash.until + 100)) renderStatus();
    if (busy()) renderWorking();
    controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(tick);
  }

  renderAll();
  setPlaying(false);
  pollVersionLoop();
  requestAnimationFrame(tick);

  // Hooks for tests and debugging.
  window.__studio = {
    ready: true,
    get state() {
      return { mode: S.mode, t: S.t, playing: S.playing, selected: S.selected, version: S.version, previewId: S.preview && S.preview.id, liveCue, liveT: S.liveT, rest: S.rest, engine: S.engine, showId: S.showId };
    },
    get preview() {
      return S.preview;
    },
    get thumbDraws() {
      return thumbDraws;
    },
    xOf,
    seek,
    setPlaying,
    renderedPosition(i) {
      const P = posAttr.array;
      return [P[i * 3], -P[i * 3 + 2], P[i * 3 + 1]];
    },
  };
}

main().catch((err) => {
  console.error(err);
  const st = document.getElementById("status-text");
  if (st) st.textContent = `Error: ${err && err.message ? err.message : err}`;
});
