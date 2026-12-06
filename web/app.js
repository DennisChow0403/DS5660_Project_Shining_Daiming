// FingerCoach front end: MediaPipe HandLandmarker in the browser, scoring by one of two backends.
// - Server (python -m server.app): only hand landmarks are sent (POST /api/score); the video never leaves the page.
// - Browser (the static site from scripts/build_pages.py, e.g. on GitHub Pages): its page carries
//   <meta name="fingercoach-backend" content="browser">, model/config.json sits next to static/, and the
//   recognizer and scorer run in this page (engine.js, infer-worker.js). Nothing is sent anywhere.
// MediaPipe comes from static/vendor/ when `python scripts/fetch_web_assets.py` has put local copies there
// (the demo then needs no internet), otherwise from the CDNs.
import { Coach, replay } from "./engine.js";

const CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";  // version: see scripts/fetch_web_assets.py
const VENDOR = new URL("vendor", import.meta.url).href;
const MODEL_DIR = new URL("../model/", import.meta.url);
// scripts/build_pages.py marks the static site's page; under the server there is no marker.
const BROWSER = document.querySelector('meta[name="fingercoach-backend"]')?.content === "browser";
const pageConfig = BROWSER ? await fetch(new URL("config.json", MODEL_DIR)).then((r) => r.json(), () => null) : null;
const OFFLINE = !BROWSER && await fetch(`${VENDOR}/hand_landmarker.task`, { method: "HEAD" }).then((r) => r.ok, () => false);
const { FilesetResolver, HandLandmarker } = await import(`${OFFLINE ? VENDOR : CDN}/vision_bundle.mjs`);

const VISION_WASM = `${OFFLINE ? VENDOR : CDN}/wasm`;
const HAND_MODEL = OFFLINE ? `${VENDOR}/hand_landmarker.task`
  : "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];
const WORDS = ["hello", "cat", "dog", "book", "water", "family", "school", "pizza", "quiz", "maria", "james", "kevin"];
const MAX_SECONDS = 20;
const PREVIEW_MS = 500;  // live preview: send the frames so far this often while recording
const COLORS = { live: "#8fb3ff", rec: "#ff8a80", ok: "#5fcf8e", unclear: "#f0b955", bad: "#f07b72", all: "#8fb3ff" };
const REASONS = {
  no_hand: "No hand was detected. Keep your signing hand inside the frame and try again.",
  hand_not_visible: "Your hand was out of view for much of the recording. Keep it inside the frame and try again.",
  too_short: "The recording was too short for this word. Record a little longer and spell at a steady pace.",
};

const $ = (id) => document.getElementById(id);
const video = $("video");
const state = { mode: "webcam", landmarker: null, recording: false, counting: false, frames: [], recStart: 0,
  target: "", lastVideoTime: -1, samples: null, sampleId: null, result: null, handSeen: null,
  preview: false, previewBusy: false, lastPreview: 0 };

// ---------- backends ----------

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : `Server error ${res.status}`);
  return data;
}

function serverBackend() {
  return {
    local: false,
    ready: Promise.resolve(),
    info: () => api("/api/info"),
    score: (target, frames) => api("/api/score", { target, frames }),
    preview: (frames) => api("/api/preview", { frames }),
    samples: () => api("/api/samples"),
    sample: (id) => api(`/api/samples/${id}`),
    scoreSample: (id, target) => api(`/api/samples/${id}/score`, { target }),
  };
}

// The static site: the recognizers run in a worker (ONNX Runtime Web), everything else in engine.js.
function browserBackend(config) {
  const worker = new Worker(new URL("infer-worker.js", import.meta.url), { type: "module" });
  const pending = new Map();
  let nextId = 0;
  worker.onmessage = ({ data }) => {
    const p = pending.get(data.id);
    pending.delete(data.id);
    if (data.error) p.reject(new Error(data.error)); else p.resolve(data);
  };
  worker.onerror = (e) => {
    for (const p of pending.values()) p.reject(new Error(e.message || "The model worker failed to start."));
    pending.clear();
  };
  const call = (msg, transfer = []) => new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    worker.postMessage({ ...msg, id }, transfer);
  });
  const load = async (name, spec) => {
    await call({ op: "load", name, url: new URL(spec.file, MODEL_DIR).href });
    return { tokens: spec.tokens, stride: spec.stride,
      infer: (features, frames) => call({ op: "run", name, features, frames }, [features.buffer]) };
  };
  const ready = load("model", config.model).then((model) => new Coach({ model, calibration: config.calibration }));
  if (config.preview) {  // after the scoring model; the page works without it
    ready.then(async (coach) => { coach.preview = await load("preview", config.preview); }).catch(() => {});
  }
  const samples = config.samples
    ? fetch(new URL(config.samples, MODEL_DIR)).then((r) => r.json()).catch(() => []) : Promise.resolve([]);
  const sample = async (id) => {
    const s = (await samples)[id];
    if (!s) throw new Error("No such sample.");
    return s;
  };
  return {
    local: true,
    ready,
    info: async () => ({ ...config.info, preview: Boolean(config.preview), samples: (await samples).length }),
    score: async (target, frames) => (await ready).scoreFrames(target, frames),
    preview: async (frames) => (await ready).previewText(frames),
    samples: async () => (await samples).map((s, id) => ({ id, label: s.label })),
    sample: async (id) => { const s = await sample(id); return { id, label: s.label, replay: replay(s.landmarks, s.times) }; },
    scoreSample: async (id, target) => (await ready).scoreSample(await sample(id), target, id),
  };
}

const backend = pageConfig ? browserBackend(pageConfig) : serverBackend();
globalThis.fingercoach = { backend };  // for the browser console and automated checks

// ---------- helpers ----------

function cleanTarget(text) {
  const t = text.toLowerCase().trim().split(/\s+/).join(" ");
  return /^[a-z]+( [a-z]+)*$/.test(t) && t.length <= 30 ? t : null;
}

function showError(text) { $("error").textContent = text; $("error").hidden = !text; }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function fitCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  return dpr;
}

function drawSkeleton(ctx, pts, color, scale) {
  ctx.lineWidth = 3 * scale; ctx.lineCap = "round"; ctx.strokeStyle = color;
  ctx.beginPath();
  for (const [a, b] of BONES) { ctx.moveTo(pts[a][0], pts[a][1]); ctx.lineTo(pts[b][0], pts[b][1]); }
  ctx.stroke();
  ctx.fillStyle = "#ffffff";
  for (const [x, y] of pts) { ctx.beginPath(); ctx.arc(x, y, 3.5 * scale, 0, 2 * Math.PI); ctx.fill(); }
}

// Plays stage-1 landmarks (palm units) in a loop, mirrored like the selfie preview.
class Player {
  constructor(canvas) { this.canvas = canvas; this.raf = 0; }
  stop() { cancelAnimationFrame(this.raf); }
  play(replay, start = -Infinity, end = Infinity, color = COLORS.all) {
    this.stop();
    const idx = replay.times.flatMap((t, i) => (t >= start && t <= end ? [i] : []));
    if (!idx.length) return;
    const frames = idx.map((i) => replay.landmarks[i]);
    const times = idx.map((i) => replay.times[i] - replay.times[idx[0]]);
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const f of frames) for (const [x, y] of f) { x0 = Math.min(x0, -x); x1 = Math.max(x1, -x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    const duration = times[times.length - 1] + 1 / 30, pause = 0.6, begin = performance.now();
    const ctx = this.canvas.getContext("2d");
    const draw = (now) => {
      const dpr = fitCanvas(this.canvas), W = this.canvas.width, H = this.canvas.height, m = 14 * dpr;
      const s = Math.min((W - 2 * m) / Math.max(x1 - x0, 1e-3), (H - 2 * m) / Math.max(y1 - y0, 1e-3));
      const ox = (W - s * (x1 - x0)) / 2 - s * x0, oy = (H - s * (y1 - y0)) / 2 - s * y0;
      const t = ((now - begin) / 1000) % (duration + pause);
      let k = 0;
      while (k + 1 < times.length && times[k + 1] <= t) k++;
      ctx.clearRect(0, 0, W, H);
      drawSkeleton(ctx, frames[k].map(([x, y]) => [ox - s * x, oy + s * y]), color, dpr);
      this.raf = requestAnimationFrame(draw);
    };
    this.raf = requestAnimationFrame(draw);
  }
}
const replayPlayer = new Player($("replayCanvas"));
const samplePlayer = new Player($("sampleCanvas"));

// ---------- camera and hand tracking ----------

async function startCamera() {
  const note = $("cameraNote");
  if (!navigator.mediaDevices?.getUserMedia) {
    note.textContent = backend.local
      ? "This browser cannot open the camera here. Use a recent Chrome, Edge or Safari."
      : "This browser cannot open the camera here. Use Chrome or Safari on http://localhost, or try the recorded samples.";
    return;
  }
  try {
    video.srcObject = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } }, audio: false });
    await video.play();
  } catch (e) {
    note.textContent = `Camera not available (${e.name}). You can still try the recorded samples.`;
    return;
  }
  try {
    const fileset = await FilesetResolver.forVisionTasks(VISION_WASM);
    const options = (delegate) => ({ baseOptions: { modelAssetPath: HAND_MODEL, delegate }, runningMode: "VIDEO", numHands: 1 });
    try {
      state.landmarker = await HandLandmarker.createFromOptions(fileset, options("GPU"));
    } catch {
      state.landmarker = await HandLandmarker.createFromOptions(fileset, options("CPU"));
    }
  } catch (e) {
    note.textContent = `Could not load the hand tracker (${e.message}). It is downloaded from the internet on first use.`;
    return;
  }
  if (backend.local) {
    note.textContent = "Loading the recognizer…";
    try {
      await backend.ready;
    } catch (e) {
      note.textContent = `Could not load the recognizer (${e.message}). Reload the page to try again.`;
      return;
    }
  }
  note.textContent = "Show your signing hand to the camera.";
  $("recordBtn").disabled = false;
  requestAnimationFrame(onFrame);
}

function onFrame() {
  if (video.readyState >= 2 && video.currentTime !== state.lastVideoTime) {
    state.lastVideoTime = video.currentTime;
    const now = performance.now();
    const res = state.landmarker.detectForVideo(video, now);
    const hand = res.landmarks?.[0];
    const w = video.videoWidth, h = video.videoHeight;
    const pixels = hand ? hand.map((p) => [p.x * w, p.y * h]) : null;
    drawLive(pixels, w, h);
    if (state.recording) {
      const t = (now - state.recStart) / 1000;
      const handedness = (res.handedness || res.handednesses)?.[0]?.[0]?.categoryName ?? null;
      state.frames.push({ t, landmarks: pixels, handedness });
      $("recTime").textContent = t.toFixed(1);
      maybePreview(now);
      if (t > MAX_SECONDS) stopRecording();
    }
    if (!state.recording && Boolean(hand) !== state.handSeen) {
      state.handSeen = Boolean(hand);
      $("cameraNote").textContent = hand ? "" : "No hand detected";
    }
  }
  requestAnimationFrame(onFrame);
}

function drawLive(pixels, w, h) {
  const canvas = $("overlay"), ctx = canvas.getContext("2d");
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  ctx.clearRect(0, 0, w, h);
  if (pixels) drawSkeleton(ctx, pixels, state.recording ? COLORS.rec : COLORS.live, Math.max(1, w / 640));
}

// ---------- recording ----------

// Live preview (server started with --preview-checkpoint): what the streaming model reads so far.
function maybePreview(now) {
  if (!state.preview || state.previewBusy || now - state.lastPreview < PREVIEW_MS) return;
  state.previewBusy = true;
  state.lastPreview = now;
  backend.preview(state.frames.slice())
    .then((r) => { if (state.recording) $("preview").textContent = r.text ? r.text.toUpperCase().slice(-18) : "…"; })
    .catch(() => {})
    .finally(() => { state.previewBusy = false; });
}

async function startRecording() {
  const target = cleanTarget($("target").value);
  if (!target) return showError("Type a word or name using letters a–z (up to 30 characters).");
  showError("");
  state.target = target;
  state.counting = true;
  $("recordBtn").disabled = true;
  const countdown = $("countdown");
  countdown.hidden = false;
  for (let n = 3; n > 0; n--) { countdown.textContent = n; await sleep(700); }
  countdown.hidden = true;
  state.counting = false;
  state.frames = [];
  state.recStart = performance.now();
  state.recording = true;
  $("cameraNote").textContent = `Spell “${target.toUpperCase()}”`;
  $("recBadge").hidden = false;
  if (state.preview) Object.assign($("preview"), { hidden: false, textContent: "…" });
  Object.assign($("recordBtn"), { disabled: false, textContent: "Stop and score" });
  $("recordBtn").classList.add("recording");
}

async function stopRecording() {
  if (!state.recording) return;
  state.recording = false;
  state.handSeen = null;
  $("recBadge").hidden = true;
  $("preview").hidden = true;
  $("recordBtn").classList.remove("recording");
  Object.assign($("recordBtn"), { disabled: true, textContent: "Scoring…" });
  try {
    render(await backend.score(state.target, state.frames));
  } catch (e) {
    showError(e.message);
  } finally {
    Object.assign($("recordBtn"), { disabled: false, textContent: "Record again" });
  }
}

function toggleRecording() {
  if (state.counting) return;
  if (state.recording) stopRecording(); else startRecording();
}

// ---------- results ----------

function summary(letters) {
  const name = (x) => x.char.toUpperCase();
  const wrong = letters.filter((x) => x.status === "wrong").map((x) => `${name(x)} looked like ${x.looks_like.toUpperCase()}`);
  const missing = letters.filter((x) => x.status === "missing").map((x) => `${name(x)} seems to be missing`);
  const unclear = letters.filter((x) => x.status === "unclear").map(name);
  const parts = [...wrong, ...missing];
  let text = parts.length ? parts.join("; ") + "." : "";
  if (unclear.length) text += `${text ? " " : ""}${unclear.join(", ")} ${unclear.length > 1 ? "were" : "was"} a bit unclear.`;
  return text || "Every letter was clear. Nice!";
}

function render(result, signed = null) {
  state.result = result;
  showError("");
  $("result").hidden = false;
  const score = $("scoreValue");
  score.textContent = result.score == null ? "–" : Math.round(result.score);
  score.parentElement.className = "score " + (result.score == null ? "" : result.score >= 80 ? "good" : result.score >= 50 ? "mid" : "low");
  $("message").textContent = result.ok ? summary(result.letters) : REASONS[result.reason] || "Could not score this attempt.";

  const box = $("letters");
  box.innerHTML = "";
  let notes = false;
  result.letters.forEach((x, i) => {
    const el = document.createElement("button");
    el.className = `letter ${x.char === " " ? "space" : x.status}`;
    el.textContent = x.char === " " ? "" : x.char;
    const note = x.status === "wrong" ? `→ ${x.looks_like.toUpperCase()}` : x.status === "missing" ? "missing" : "";
    if (note) { notes = true; el.insertAdjacentHTML("beforeend", `<span class="note">${note}</span>`); }
    el.title = x.conf == null ? "" : `confidence ${(100 * x.conf).toFixed(1)}%`;
    if (x.char !== " ") el.addEventListener("click", () => replayLetter(i));
    box.appendChild(el);
  });
  box.classList.toggle("has-notes", notes);

  const facts = [["Model read", result.decoded != null ? `“${result.decoded}”` : "–"]];
  if (signed) facts.push(["Signer spelled", `“${signed}”`]);
  if (result.frames) facts.push(["Hand visible", `${result.hand_frames} of ${result.frames} frames (${result.fps} fps)`]);
  if (result.mirrored) facts.push(["Left hand", "mirrored to right-hand geometry"]);
  if (result.latency_ms != null) facts.push([backend.local ? "Scoring time" : "Server time", `${result.latency_ms} ms`]);
  $("facts").innerHTML = facts.map(([k, v]) => `<dt>${k}</dt><dd></dd>`).join("");
  [...$("facts").querySelectorAll("dd")].forEach((dd, i) => { dd.textContent = facts[i][1]; });

  $("replayCanvas").parentElement.hidden = !result.replay;
  if (result.replay) replayAll();
}

function replayAll() {
  document.querySelectorAll(".letter.active").forEach((el) => el.classList.remove("active"));
  replayPlayer.play(state.result.replay);
  $("replayCaption").textContent = "Replay of the whole attempt. Click a letter to replay just that letter.";
}

function replayLetter(i) {
  const x = state.result.letters[i];
  if (!state.result.replay || x.t_start == null) return;
  const el = $("letters").children[i];
  if (el.classList.contains("active")) return replayAll();
  document.querySelectorAll(".letter.active").forEach((e) => e.classList.remove("active"));
  el.classList.add("active");
  const color = x.status === "ok" ? COLORS.ok : x.status === "unclear" ? COLORS.unclear : COLORS.bad;
  replayPlayer.play(state.result.replay, x.t_start - 0.1, x.t_end + 0.1, color);
  const what = x.status === "wrong" ? ` — it looked like ${x.looks_like.toUpperCase()}` : x.status === "missing" ? " — not found here" : "";
  $("replayCaption").textContent = `Your ${x.char.toUpperCase()} (${x.t_start.toFixed(2)}–${x.t_end.toFixed(2)} s)${what}. Click again for the whole attempt.`;
}

// ---------- recorded samples ----------

async function loadSamples() {
  if (state.samples) return;
  state.samples = await backend.samples();
  const select = $("sampleSelect");
  select.innerHTML = state.samples.map((s) => `<option value="${s.id}"></option>`).join("");
  [...select.options].forEach((o, i) => { o.textContent = state.samples[i].label; });
  if (!state.samples.length) {
    showError("No recorded samples: start the server with data/processed/validation.npz available.");
    return;
  }
  await showSample(state.samples[0].id);
}

async function showSample(id) {
  const s = await backend.sample(id);
  state.sampleId = id;
  $("sampleTarget").value = s.label;
  $("sampleScoreBtn").disabled = false;
  samplePlayer.play(s.replay);
}

async function scoreSample() {
  const target = cleanTarget($("sampleTarget").value);
  if (!target) return showError("Type a target using letters a–z (up to 30 characters).");
  const btn = $("sampleScoreBtn");
  Object.assign(btn, { disabled: true, textContent: "Scoring…" });
  try {
    const result = await backend.scoreSample(state.sampleId, target);
    render(result, result.signed);
  } catch (e) {
    showError(e.message);
  } finally {
    Object.assign(btn, { disabled: false, textContent: "Score this clip" });
  }
}

// ---------- wiring ----------

function setMode(mode) {
  state.mode = mode;
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.mode === mode)));
  $("webcamPanel").hidden = $("webcamStage").hidden = mode !== "webcam";
  $("samplePanel").hidden = $("sampleStage").hidden = mode !== "sample";
  $("result").hidden = true;
  replayPlayer.stop();
  showError("");
  if (mode === "sample") loadSamples().catch((e) => showError(e.message));
  else samplePlayer.stop();
}

document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
$("chips").innerHTML = WORDS.map((w) => `<button type="button">${w}</button>`).join("");
$("chips").addEventListener("click", (e) => { if (e.target.tagName === "BUTTON") $("target").value = e.target.textContent; });
$("recordBtn").addEventListener("click", toggleRecording);
$("sampleSelect").addEventListener("change", (e) => showSample(Number(e.target.value)).catch((err) => showError(err.message)));
$("sampleScoreBtn").addEventListener("click", scoreSample);
$("sampleTarget").addEventListener("keydown", (e) => { if (e.key === "Enter") scoreSample(); });
document.addEventListener("keydown", (e) => {
  const typing = ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName);
  if (e.code === "Space" && !typing && state.mode === "webcam" && !$("recordBtn").disabled) { e.preventDefault(); toggleRecording(); }
});

if (backend.local) {
  $("privacy").textContent = "Everything runs in this browser: the video, the hand points and your scores never leave your computer.";
}
backend.info().then((info) => {
  state.preview = Boolean(info.preview);
  const params = info.params ? `${(info.params / 1e6).toFixed(2)}M parameters` : "";
  $("modelInfo").textContent = `Model: ${info.model}${params ? ", " + params : ""}${info.epochs ? `, ${info.epochs} epochs` : ""}`
    + (backend.local ? ", running in your browser." : ".");
  if (backend.local && !info.samples) document.querySelector(".tabs").hidden = true;  // webcam only
}).catch(() => {});
startCamera();
