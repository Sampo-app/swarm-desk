// swarm-show web viewer. Plain ES module, no build step; three.js comes from the import map.
//
// Data (written by swarmshow.export_web): show.json, pos.bin (float32 LE, F*N*3, metres),
// rgb.bin (uint8, F*N*3). Show frame: x = audience's right, y = away from audience, z = up.
// three.js is y-up, so every point maps (x, y, z) -> (x, z, -y). That keeps it right-handed:
// the audience (negative y) ends up at positive three.js z, looking toward -z.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const PROMPT_SHOW_S = 6.0;
const DRONE_SIZE_M = 2.5;
const DARK_LEVEL = 0.1; // colour used for dark drones when "Dark drones" is ticked

const $ = (id) => document.getElementById(id);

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
  const sign = t < 0 ? "-" : "";
  t = Math.abs(t);
  const m = Math.floor(t / 60);
  const s = t - m * 60;
  return `${sign}${m}:${s.toFixed(1).padStart(4, "0")}`;
}

async function fetchOk(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r;
}

async function main() {
  const [show, posBuf, rgbBuf] = await Promise.all([
    fetchOk("show.json").then((r) => r.json()),
    fetchOk("pos.bin").then((r) => r.arrayBuffer()),
    fetchOk("rgb.bin").then((r) => r.arrayBuffer()),
  ]);

  const N = show.n_drones | 0;
  const F = show.n_frames | 0;
  const pos = new Float32Array(posBuf); // little-endian on every browser platform we care about
  const rgb = new Uint8Array(rgbBuf);
  if (pos.length !== F * N * 3 || rgb.length !== F * N * 3) {
    throw new Error(`data size mismatch: expected ${F * N * 3} values, pos.bin has ${pos.length}, rgb.bin has ${rgb.length}`);
  }
  if (F < 1 || N < 1) throw new Error("recording is empty");

  // Frame times: explicit list if present, else uniform at fps.
  const fps = num(show.fps) || 10;
  const t0 = num(show.t0) ?? 0;
  let times = Array.isArray(show.t) && show.t.length === F ? Float64Array.from(show.t, (v) => num(v) ?? 0) : null;
  if (!times) times = Float64Array.from({ length: F }, (_, i) => t0 + i / fps);
  const tStart = times[0];
  const tEnd = times[F - 1];

  // ---- limits (fall back to the data's bounding box) ----
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < pos.length; i += 3) {
    for (let k = 0; k < 3; k++) {
      const v = pos[i + k];
      if (v < lo[k]) lo[k] = v;
      if (v > hi[k]) hi[k] = v;
    }
  }
  const lim = show.limits && typeof show.limits === "object" ? show.limits : {};
  const fenceMin = vec3(lim.fence_min, lo);
  const fenceMax = vec3(lim.fence_max, hi);
  const center = vec3(lim.show_center, [(fenceMin[0] + fenceMax[0]) / 2, (fenceMin[1] + fenceMax[1]) / 2, (fenceMin[2] + fenceMax[2]) / 2]);
  const extent = Math.max(fenceMax[0] - fenceMin[0], fenceMax[1] - fenceMin[1], fenceMax[2] - fenceMin[2], 10);
  const audience = vec3(lim.audience, [center[0], fenceMin[1] - 1.2 * extent, 1.7]);

  // ---- three.js setup ----
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.setClearColor(0x030308);
  $("canvas-wrap").appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.5, 20000);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;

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

  const geom = new THREE.BufferGeometry();
  const posAttr = new THREE.BufferAttribute(new Float32Array(N * 3), 3);
  const colAttr = new THREE.BufferAttribute(new Float32Array(N * 3), 3);
  posAttr.setUsage(THREE.DynamicDrawUsage);
  colAttr.setUsage(THREE.DynamicDrawUsage);
  geom.setAttribute("position", posAttr);
  geom.setAttribute("color", colAttr);
  const points = new THREE.Points(
    geom,
    new THREE.PointsMaterial({
      size: DRONE_SIZE_M,
      sizeAttenuation: true,
      map: sprite,
      vertexColors: true,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    }),
  );
  points.frustumCulled = false;
  scene.add(points);

  // ---- events, prompts ----
  const events = Array.isArray(show.events) ? show.events.filter((e) => e && typeof e === "object") : [];
  const prompts = (Array.isArray(show.prompt_log) ? show.prompt_log : [])
    .filter((p) => p && typeof p === "object" && num(p.t) !== null)
    .sort((a, b) => a.t - b.t);

  function currentEvent(t) {
    let best = null;
    for (const e of events) {
      const td = num(e.t_depart);
      if (e.rejected || td === null || td > t) continue;
      if (!best || td >= num(best.t_depart)) best = e;
    }
    return best;
  }

  function currentPrompt(t) {
    let best = null;
    for (const p of prompts) if (p.t <= t) best = p;
    return best && t - best.t < PROMPT_SHOW_S ? best : null;
  }

  function thinking(t) {
    return events.some((e) => {
      const a = num(e.t_request);
      const b = num(e.t_ready);
      return a !== null && b !== null && a <= t && t < b;
    });
  }

  // Scrubber + scene markers.
  const scrub = $("scrub");
  scrub.min = String(tStart);
  scrub.max = String(tEnd);
  const span = Math.max(tEnd - tStart, 1e-9);
  for (const e of events) {
    const td = num(e.t_depart);
    if (e.rejected || td === null || td < tStart || td > tEnd) continue;
    const m = document.createElement("div");
    m.className = "marker";
    m.style.left = `${((td - tStart) / span) * 100}%`;
    m.title = `${e.name ?? "scene"} @ ${fmtClock(td)}`;
    $("markers").appendChild(m);
  }

  // ---- state + controls ----
  let t = tStart;
  let playing = false;
  let speed = 1;
  let showDark = false;
  let scrubbing = false;

  function setPlaying(p) {
    playing = p;
    if (playing && t >= tEnd) t = tStart;
    $("play").textContent = playing ? "Pause" : "Play";
  }
  $("play").addEventListener("click", () => setPlaying(!playing));
  window.addEventListener("keydown", (e) => {
    if (e.code === "Space" && e.target.tagName !== "SELECT") {
      e.preventDefault();
      setPlaying(!playing);
    }
  });
  scrub.addEventListener("input", () => {
    scrubbing = true;
    t = parseFloat(scrub.value);
  });
  scrub.addEventListener("change", () => {
    scrubbing = false;
  });
  $("speed").addEventListener("change", (e) => {
    speed = parseFloat(e.target.value) || 1;
  });
  $("audience-view").addEventListener("click", audienceView);
  $("show-fence").addEventListener("change", (e) => (fence.visible = e.target.checked));
  $("show-grid").addEventListener("change", (e) => (grid.visible = e.target.checked));
  $("show-dark").addEventListener("change", (e) => (showDark = e.target.checked));
  // Drop focus after clicking buttons/checkboxes so space keeps meaning play/pause.
  for (const el of document.querySelectorAll("#bar button, #bar input[type=checkbox]")) {
    el.addEventListener("click", () => el.blur());
  }
  window.addEventListener("resize", () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  // ---- per-frame update ----
  function frameIndex(tt) {
    // last i with times[i] <= tt, clamped so i + 1 is valid when F > 1
    let a = 0;
    let b = F - 1;
    if (tt <= times[0]) return 0;
    if (tt >= times[b]) return Math.max(b - 1, 0);
    while (b - a > 1) {
      const mid = (a + b) >> 1;
      if (times[mid] <= tt) a = mid;
      else b = mid;
    }
    return a;
  }

  function updateDrones(tt) {
    const i = frameIndex(tt);
    const j = Math.min(i + 1, F - 1);
    const dt = times[j] - times[i];
    const w = dt > 0 ? Math.min(Math.max((tt - times[i]) / dt, 0), 1) : 0;
    const oi = i * N * 3;
    const oj = j * N * 3;
    const oc = (w < 0.5 ? i : j) * N * 3;
    const P = posAttr.array;
    const C = colAttr.array;
    for (let n = 0; n < N; n++) {
      const k = n * 3;
      const x = pos[oi + k] * (1 - w) + pos[oj + k] * w;
      const y = pos[oi + k + 1] * (1 - w) + pos[oj + k + 1] * w;
      const z = pos[oi + k + 2] * (1 - w) + pos[oj + k + 2] * w;
      // (x, y, z) show frame -> (x, z, -y) three.js
      P[k] = x;
      P[k + 1] = z;
      P[k + 2] = -y;
      const r = rgb[oc + k];
      const gg = rgb[oc + k + 1];
      const bb = rgb[oc + k + 2];
      if (r === 0 && gg === 0 && bb === 0) {
        // additive blending: black contributes nothing, so dark drones vanish unless shown
        const d = showDark ? DARK_LEVEL : 0;
        C[k] = d;
        C[k + 1] = d;
        C[k + 2] = d;
      } else {
        C[k] = r / 255;
        C[k + 1] = gg / 255;
        C[k + 2] = bb / 255;
      }
    }
    posAttr.needsUpdate = true;
    colAttr.needsUpdate = true;
  }

  let lastHud = "";
  function updateHud(tt) {
    const ev = currentEvent(tt);
    const pr = currentPrompt(tt);
    const name = ev ? String(ev.name ?? "") : "";
    const caption = ev ? String(ev.caption ?? "") : "";
    const promptText = pr ? String(pr.text ?? "") : "";
    const think = thinking(tt);
    const key = `${name}\u0000${caption}\u0000${promptText}\u0000${think}`;
    $("clock").textContent = fmtClock(tt);
    if (key === lastHud) return;
    lastHud = key;
    $("scene-name").textContent = name;
    $("scene-caption").textContent = caption;
    $("prompt").textContent = promptText ? `Audience: \u201c${promptText}\u201d` : "";
    $("prompt").style.display = promptText ? "block" : "none";
    $("thinking").style.display = think ? "block" : "none";
  }

  let last = performance.now();
  function tick(now) {
    const dtWall = Math.min((now - last) / 1000, 0.25);
    last = now;
    if (playing && !scrubbing) {
      t += dtWall * speed;
      if (t >= tEnd) {
        t = tEnd;
        setPlaying(false);
      }
    }
    if (!scrubbing) scrub.value = String(t);
    updateDrones(t);
    updateHud(t);
    controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);

  window.__viewer = { ready: true, n_drones: N, n_frames: F, tStart, tEnd, setTime: (v) => (t = v), setPlaying };
}

main().catch((err) => {
  console.error(err);
  if (window.showViewerError) window.showViewerError(`Error: ${err && err.message ? err.message : err}`);
});
