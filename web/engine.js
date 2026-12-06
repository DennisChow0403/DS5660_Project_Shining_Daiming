// FingerCoach without a server: the server's pipeline, ported to JavaScript for the static site.
//
//   browser frames -> framesToHands -> normalizeClip -> featurize -> recognizer (ONNX) -> score
//
// Each function follows its Python original line by line, so that the static site gives the
// same results as `python -m server.app`:
//   server/app.py                   cleanTarget, framesToHands, replay, Coach.scoreFrames / scoreSample / preview
//   fingercoach/data/preprocess.py  resample, normalizeClip, featurize, ctcLength
//   fingercoach/ctc.py              greedyDecode
//   fingercoach/scoring/core.py     temper, logLikelihoods, letterTests, letterStatuses, wordFeatures,
//                                   checkQuality, score, Coach.scoreClip (Scorer.__call__)
//   fingercoach/scoring/align.py    forcedAlign, letterWindows
//   fingercoach/scoring/calibration.py  Calibrator (LogisticCalibrator.prob and .score)
// scripts/web_parity.py checks the port against the server on validation clips.
//
// No DOM here: the recognizer comes in as `infer(features, frames)`, so the same module runs
// in the page (ONNX Runtime Web in a worker) and in Node (onnxruntime-node, for the parity check).

export const TARGET_FPS = 30;
export const MAX_TARGET = 30;
export const MAX_FRAMES = 60 * 60;
const NUM_LANDMARKS = 21;
const WRIST = 0, INDEX_MCP = 5, PINKY_MCP = 17;
const PALM_PAIRS = [[0, 5], [0, 9], [0, 17], [5, 17]];
const CHIRALITY_MARGIN = 0.3;
export const NUM_FEATURES = 84;
const BLANK = 0;
const FLAG_BELOW = 0.5, UNCLEAR_BELOW = 0.8, FEATURE_FLOOR = -30, MIN_HAND_SHARE = 0.5;
const FLAGGED = new Set(["wrong", "missing"]);
const LETTERS = new Set("abcdefghijklmnopqrstuvwxyz");
const DIGITS = new Set("0123456789");

// ---------- numpy equivalents ----------

function median(values) {
  const s = Float64Array.from(values).sort();
  const n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

function roundHalfEven(x) {  // np.round
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

function roundTo(x, digits) {
  const f = 10 ** digits;
  return roundHalfEven(x * f) / f;
}

function searchLeft(sorted, x) {  // np.searchsorted(sorted, x, side="left")
  let lo = 0, hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid] < x) lo = mid + 1; else hi = mid;
  }
  return lo;
}

function arange(start, stop, step) {  // np.arange for floats, including how numpy fills the values
  const n = Math.max(0, Math.ceil((stop - start) / step));
  const out = new Float64Array(n);
  if (n > 0) out[0] = start;
  if (n > 1) out[1] = start + step;
  const delta = n > 1 ? out[1] - out[0] : 0;
  for (let i = 2; i < n; i++) out[i] = start + i * delta;
  return out;
}

function logAddExp(a, b) {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  return a > b ? a + Math.log1p(Math.exp(b - a)) : b + Math.log1p(Math.exp(a - b));
}

function logSumExp(values) {
  let m = -Infinity;
  for (const v of values) if (v > m) m = v;
  if (m === -Infinity) return -Infinity;
  let s = 0;
  for (const v of values) s += Math.exp(v - m);
  return m + Math.log(s);
}

function argmax(values) {  // first maximum, like np.argmax
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
  return best;
}

// ---------- server/app.py: input checks and browser frames ----------

export class InputError extends Error {}

export function cleanTarget(text) {
  const target = String(text).toLowerCase().split(/\s+/).filter(Boolean).join(" ");
  if (!/^[a-z]+( [a-z]+)*$/.test(target) || target.length > MAX_TARGET) {
    throw new InputError(`Use letters a-z and single spaces, at most ${MAX_TARGET} characters.`);
  }
  return target;
}

/** Browser frames [{t, landmarks: 21 [x, y] in video pixels or null, handedness}] -> the signing hand's track.
 *  Timestamps become frame indices at the recording's average frame rate, so frames without a hand become gaps. */
export function framesToHands(frames) {
  const n = frames.length;
  const t = frames.map((f) => Number(f.t));
  const span = n ? t[n - 1] - t[0] : 0;
  const fps = n > 1 && span > 0 ? (n - 1) / span : TARGET_FPS;
  const seen = [];
  frames.forEach((f, i) => { if (f.landmarks != null) seen.push(i); });
  if (!seen.length) return { poses: null, frameIndex: null, label: null, fps, numHand: 0 };
  for (const i of seen) {
    const lm = frames[i].landmarks;
    if (!Array.isArray(lm) || lm.length !== NUM_LANDMARKS || lm.some((p) => !Array.isArray(p) || p.length < 2)) {
      throw new InputError("Each frame needs 21 landmarks with at least x and y.");
    }
  }
  const index = seen.map((i) => roundHalfEven((t[i] - t[0]) * fps));
  const keep = index.map((v, k) => k === 0 || v - index[k - 1] > 0);  // one detection per frame index
  const left = seen.filter((i) => frames[i].handedness === "Left").length;
  const label = left > seen.length / 2 ? "left" : "right";
  const poses = [], frameIndex = [];
  seen.forEach((i, k) => {
    if (!keep[k]) return;
    poses.push(frames[i].landmarks.map((p) => [Number(p[0]), Number(p[1])]));
    frameIndex.push(index[k]);
  });
  return { poses, frameIndex, label, fps, numHand: seen.length };
}

/** Stage-1 landmarks and times, rounded, for drawing the skeleton. */
export function replay(landmarks, times) {
  return {
    landmarks: landmarks.map((f) => f.map(([x, y]) => [roundTo(x, 3), roundTo(y, 3)])),
    times: Array.from(times, (x) => roundTo(x, 4)),
  };
}

// ---------- preprocess.py ----------

function palmSizes(landmarks) {
  return landmarks.map((f) => {
    let sum = 0;
    for (const [a, b] of PALM_PAIRS) {
      const dx = f[a][0] - f[b][0], dy = f[a][1] - f[b][1];
      sum += Math.sqrt(dx * dx + dy * dy);
    }
    return sum / PALM_PAIRS.length;
  });
}

function leftLookingShare(landmarks, minArea = 0.05, minFrames = 5) {
  let count = 0, left = 0;
  for (const f of landmarks) {
    const ax = f[INDEX_MCP][0] - f[WRIST][0], ay = f[INDEX_MCP][1] - f[WRIST][1];
    const bx = f[PINKY_MCP][0] - f[WRIST][0], by = f[PINKY_MCP][1] - f[WRIST][1];
    const cross = ax * by - ay * bx;
    if (Math.abs(cross) > minArea) { count++; if (cross > 0) left++; }
  }
  return count >= minFrames ? left / count : NaN;
}

/** Positions into the detected frames for a regular grid at targetFps, and the grid times. */
export function resample(frameIndex, fps, targetFps = TARGET_FPS) {
  const tSrc = frameIndex.map((f) => f / fps);
  const n = tSrc.length;
  const grid = arange(tSrc[0], tSrc[n - 1] + 0.5 / targetFps, 1.0 / targetFps);
  const tolerance = 0.5 / fps + 0.5 / targetFps - 1e-6;
  const src = [], times = [];
  for (const g of grid) {
    const after = Math.min(Math.max(searchLeft(tSrc, g), 0), n - 1);
    const before = Math.min(Math.max(after - 1, 0), n - 1);
    const nearest = Math.abs(tSrc[before] - g) <= Math.abs(tSrc[after] - g) ? before : after;
    if (Math.abs(tSrc[nearest] - g) < tolerance) { src.push(nearest); times.push(g); }
  }
  return { src, times };
}

/** Stage 1: palm units around the median wrist, at 30 fps, mirrored to right-hand geometry if the shape looks left. */
export function normalizeClip(poses, frameIndex, fps = TARGET_FPS, hand = null) {
  if (!poses || !poses.length) return null;
  const { src, times } = resample(frameIndex, fps);
  let landmarks = src.map((i) => poses[i].map((p) => [p[0], p[1]]));
  const scale = median(palmSizes(landmarks));
  if (!(scale > 1e-6)) return null;
  const cx = median(landmarks.map((f) => f[WRIST][0])), cy = median(landmarks.map((f) => f[WRIST][1]));
  landmarks = landmarks.map((f) => f.map(([x, y]) => [(x - cx) / scale, (y - cy) / scale]));
  const leftShare = leftLookingShare(landmarks);
  let mirrored;
  if (leftShare >= 1 - CHIRALITY_MARGIN) mirrored = true;
  else if (leftShare <= CHIRALITY_MARGIN) mirrored = false;
  else mirrored = hand === "left";  // ambiguous or NaN
  return {
    landmarks: landmarks.map((f) => f.map(([x, y]) => [Math.fround(mirrored ? -x : x), Math.fround(y)])),
    times: Float32Array.from(times),
    hand,
    mirrored,
    scale,
  };
}

/** Stage 2: [T][21][2] -> Float32Array [T * 84]: points 1-20 minus the wrist, the wrist, and frame-to-frame deltas. */
export function featurize(landmarks) {
  const T = landmarks.length, half = NUM_FEATURES / 2;
  const out = new Float32Array(T * NUM_FEATURES);
  for (let t = 0; t < T; t++) {
    const f = landmarks[t].map(([x, y]) => [Math.fround(x), Math.fround(y)]), row = t * NUM_FEATURES;
    // float32 operands: the difference rounded to float32 is exactly numpy's float32 subtraction
    for (let k = 1; k < NUM_LANDMARKS; k++) {
      out[row + 2 * (k - 1)] = f[k][0] - f[0][0];
      out[row + 2 * (k - 1) + 1] = f[k][1] - f[0][1];
    }
    out[row + half - 2] = f[0][0];
    out[row + half - 1] = f[0][1];
    for (let j = 0; j < half; j++) {
      out[row + half + j] = t ? out[row + j] - out[row - NUM_FEATURES + j] : 0;
    }
  }
  return out;
}

export function ctcLength(label) {
  let n = label.length;
  for (let i = 1; i < label.length; i++) if (label[i] === label[i - 1]) n++;
  return n;
}

// ---------- ctc.py ----------

/** Best path of one clip's log_probs (flat [steps * V]): argmax per step, merge repeats, drop blanks. */
export function greedyDecode(lp, steps, V, tokens) {
  let out = "", prev = -1;
  for (let t = 0; t < steps; t++) {
    let best = 0;
    for (let v = 1; v < V; v++) if (lp[t * V + v] > lp[t * V + best]) best = v;
    if (best !== BLANK && best !== prev) out += tokens[best];
    prev = best;
  }
  return out;
}

// ---------- scoring/core.py ----------

/** log_softmax(lp / T) per output step, as float64. */
export function temper(lp, steps, V, temperature = 1) {
  const out = Float64Array.from(lp);
  if (temperature === 1) return out;
  for (let t = 0; t < steps; t++) {
    const row = out.subarray(t * V, (t + 1) * V);
    for (let v = 0; v < V; v++) row[v] /= temperature;
    const z = logSumExp(row);
    for (let v = 0; v < V; v++) row[v] -= z;
  }
  return out;
}

/** log P(ids | x) by the CTC forward algorithm; -Infinity if the clip is too short for ids. */
function ctcLogLikelihood(lp, steps, V, ids) {
  const S = 2 * ids.length + 1;
  const ext = new Int32Array(S);
  ids.forEach((id, k) => { ext[2 * k + 1] = id; });
  let alpha = new Float64Array(S).fill(-Infinity), next = new Float64Array(S);
  alpha[0] = lp[BLANK];
  if (S > 1) alpha[1] = lp[ext[1]];
  for (let t = 1; t < steps; t++) {
    const row = t * V;
    for (let s = 0; s < S; s++) {
      let a = alpha[s];
      if (s >= 1) a = logAddExp(a, alpha[s - 1]);
      if (s >= 3 && s % 2 === 1 && ext[s] !== ext[s - 2]) a = logAddExp(a, alpha[s - 2]);
      next[s] = a + lp[row + ext[s]];
    }
    [alpha, next] = [next, alpha];
  }
  return S > 1 ? logAddExp(alpha[S - 1], alpha[S - 2]) : alpha[0];
}

export function logLikelihoods(lp, steps, V, targets) {
  return targets.map((ids) => ctcLogLikelihood(lp, steps, V, ids));
}

function substitutes(char, tokens) {
  for (const kind of [LETTERS, DIGITS]) {
    if (kind.has(char)) return tokens.filter((c) => kind.has(c) && c !== char);
  }
  return [];
}

/** Likelihood tests for every target position: [log P(target), letters {char, conf, sub_margin, looks_like, del_margin}]. */
export function letterTests(lp, steps, V, target, tokens) {
  const index = new Map(tokens.map((t, i) => [t, i]));
  const ids = [...target].map((c) => index.get(c));
  const hyps = [ids], where = [];
  [...target].forEach((char, i) => {
    const subs = substitutes(char, tokens);
    where.push([hyps.length, subs]);
    if (subs.length) {
      for (const c of subs) hyps.push([...ids.slice(0, i), index.get(c), ...ids.slice(i + 1)]);
      hyps.push([...ids.slice(0, i), ...ids.slice(i + 1)]);
    }
  });
  const ll = logLikelihoods(lp, steps, V, hyps);
  const targetLL = ll[0];
  const letters = [...target].map((char, i) => {
    const [start, subs] = where[i];
    if (!subs.length) return { char, conf: null, sub_margin: null, looks_like: null, del_margin: null };
    const subLL = ll.slice(start, start + subs.length), delLL = ll[start + subs.length];
    const total = logSumExp([targetLL, delLL, ...subLL]);
    const best = argmax(subLL);
    return { char, conf: Math.exp(targetLL - total), sub_margin: targetLL - subLL[best], looks_like: subs[best],
      del_margin: targetLL - delLL };
  });
  return [targetLL, letters];
}

/** "ok", "unclear", "wrong" or "missing" per letter; in a run of flagged neighbors only the least confident stays flagged. */
export function letterStatuses(letters, flagBelow = FLAG_BELOW, unclearBelow = UNCLEAR_BELOW, suppressSpillover = true) {
  const status = letters.map((x) => {
    if (x.conf === null || x.conf >= unclearBelow) return "ok";
    if (x.conf >= flagBelow) return "unclear";
    return x.del_margin < x.sub_margin ? "missing" : "wrong";
  });
  if (suppressSpillover) {
    let i = 0;
    while (i < status.length) {
      let j = i;
      while (j < status.length && FLAGGED.has(status[j])) j++;
      if (j - i > 1) {
        let keep = i;
        for (let k = i + 1; k < j; k++) if (letters[k].conf < letters[keep].conf) keep = k;
        for (let k = i; k < j; k++) if (k !== keep) status[k] = "unclear";
      }
      i = j + 1;
    }
  }
  return status;
}

function wordFeatures(targetLL, letters, target) {
  const confs = letters.filter((x) => x.conf !== null).map((x) => x.conf);
  const worst = confs.length ? Math.min(...confs) : 1.0;
  return {
    ll_per_char: Math.max(FEATURE_FLOOR, targetLL / target.length),
    min_log_conf: Math.max(FEATURE_FLOOR, worst > 0 ? Math.log(worst) : -Infinity),
  };
}

/** Reason to ask the learner to record again, or null. */
export function checkQuality(numFrames, numHandFrames, target, stride = 1, minHandShare = MIN_HAND_SHARE) {
  if (numHandFrames === 0) return "no_hand";
  if (numHandFrames < minHandShare * numFrames) return "hand_not_visible";
  if (Math.ceil(numHandFrames / stride) < ctcLength(target)) return "too_short";
  return null;
}

// ---------- scoring/align.py ----------

/** Viterbi CTC path of ids: {best, spans [[first, last] output step per letter]}, or spans null if impossible. */
export function forcedAlign(lp, steps, V, ids) {
  const L = ids.length, S = 2 * L + 1;
  const ext = new Int32Array(S);
  ids.forEach((id, k) => { ext[2 * k + 1] = id; });
  const canSkip = new Uint8Array(S);
  for (let s = 3; s < S; s += 2) canSkip[s] = ext[s] !== ext[s - 2] ? 1 : 0;
  let delta = new Float64Array(S).fill(-Infinity), next = new Float64Array(S);
  delta[0] = lp[ext[0]];
  if (S > 1) delta[1] = lp[ext[1]];
  const back = new Uint8Array(steps * S);  // 0: stay, 1: from s-1, 2: from s-2
  for (let t = 1; t < steps; t++) {
    for (let s = 0; s < S; s++) {
      let b = 0, best = delta[s];
      const c1 = s >= 1 ? delta[s - 1] : -Infinity;
      const c2 = s >= 2 && canSkip[s] ? delta[s - 2] : -Infinity;
      if (c1 > best) { b = 1; best = c1; }
      if (c2 > best) { b = 2; best = c2; }
      back[t * S + s] = b;
      next[s] = best + lp[t * V + ext[s]];
    }
    [delta, next] = [next, delta];
  }
  let state = S - 1;
  if (S > 1 && delta[S - 2] > delta[S - 1]) state = S - 2;
  const best = delta[state];
  if (!Number.isFinite(best)) return { best: -Infinity, spans: null };
  const states = new Int32Array(steps);
  for (let t = steps - 1; t >= 0; t--) {
    states[t] = state;
    state -= back[t * S + state];
  }
  const spans = [];
  for (let k = 0; k < L; k++) {
    let first = -1, last = -1;
    for (let t = 0; t < steps; t++) if (states[t] === 2 * k + 1) { if (first < 0) first = t; last = t; }
    spans.push([first, last]);
  }
  return { best, spans };
}

/** Replay window [start, end) in output steps per letter; blank steps between letters are split halfway. */
export function letterWindows(spans) {
  const n = spans.length;
  const windows = spans.map(() => [0, 0]);
  windows[0][0] = spans[0][0];
  windows[n - 1][1] = spans[n - 1][1] + 1;
  for (let k = 0; k + 1 < n; k++) {
    const boundary = Math.floor((spans[k][1] + spans[k + 1][0] + 2) / 2);
    windows[k + 1][0] = boundary;
    windows[k][1] = boundary;
  }
  return windows;
}

// ---------- scoring/calibration.py ----------

export class Calibrator {
  /** From calibration.json: {features, weights, bias, mean, std, info}. */
  constructor({ features, weights, bias, mean, std, info }) {
    Object.assign(this, { features, weights, bias, mean, std, info: info || {} });
  }

  prob(row) {
    let z = 0;
    this.features.forEach((f, i) => { z += ((row[f] - this.mean[i]) / this.std[i]) * this.weights[i]; });
    z = Math.min(500, Math.max(-500, z + this.bias));
    return 1 / (1 + Math.exp(-z));
  }

  score(row) {
    return roundTo(100 * this.prob(row), 1);
  }
}

/** Score one attempt at target from the recognizer's log_probs (flat [steps * V]); see core.score. */
export function score(logProbs, steps, V, target, tokens, stepTimes = null, calibrator = null, flagBelow = null,
  unclearBelow = UNCLEAR_BELOW, temperature = null) {
  const info = calibrator ? calibrator.info : {};
  flagBelow = flagBelow ?? info.flag_below ?? FLAG_BELOW;
  temperature = temperature ?? info.temperature ?? 1.0;
  const lp = temper(logProbs, steps, V, temperature);
  const known = new Set(tokens.slice(1));
  if (!target || [...target].some((c) => !known.has(c))) {
    throw new InputError(`target must be non-empty and use vocabulary characters, got ${JSON.stringify(target)}`);
  }
  const out = { target, decoded: greedyDecode(lp, steps, V, tokens), num_steps: steps };
  if (steps < ctcLength(target)) return { ...out, ok: false, reason: "too_short", score: null, features: null, letters: [] };
  const [targetLL, letters] = letterTests(lp, steps, V, target, tokens);
  const index = new Map(tokens.map((t, i) => [t, i]));
  const { spans } = forcedAlign(lp, steps, V, [...target].map((c) => index.get(c)));
  const windows = letterWindows(spans);
  const times = stepTimes ? Array.from(stepTimes) : Array.from({ length: steps }, (_, i) => i);
  const diffs = times.slice(1).map((x, i) => x - times[i]);
  const step = steps > 1 ? median(diffs) : 0.0;
  const edgeTimes = [...times, times[times.length - 1] + step];
  const statuses = letterStatuses(letters, flagBelow, unclearBelow);
  letters.forEach((letter, i) => {
    Object.assign(letter, { status: statuses[i], steps: [spans[i][0], spans[i][1]],
      t_start: edgeTimes[windows[i][0]], t_end: edgeTimes[windows[i][1]] });
  });
  const features = wordFeatures(targetLL, letters, target);
  return { ...out, ok: true, reason: null, log_likelihood: targetLL, features,
    score: calibrator ? calibrator.score(features) : null, letters };
}

// ---------- the server's endpoints, in the page ----------

/**
 * infer(features Float32Array [frames * 84], frames) -> Promise<{data: Float32Array [steps * V], steps, vocab}>.
 * model: {infer, tokens, stride}; calibration: calibration.json contents or null; preview: a model like `model` or null.
 */
export class Coach {
  constructor({ model, calibration = null, preview = null, unclearBelow = UNCLEAR_BELOW }) {
    this.model = model;
    this.calibrator = calibration ? new Calibrator(calibration) : null;
    this.preview = preview;
    this.unclearBelow = unclearBelow;
  }

  get stride() { return this.model.stride; }

  /** Scorer.__call__: stage-1 landmarks [T][21][2] and times -> score result. */
  async scoreClip(landmarks, times, target) {
    const { data, steps, vocab } = await this.model.infer(featurize(landmarks), landmarks.length);
    const stepTimes = Array.from(times).filter((_, i) => i % this.stride === 0).slice(0, steps);
    return score(data, steps, vocab, target, this.model.tokens, stepTimes, this.calibrator, null, this.unclearBelow);
  }

  async run(landmarks, times, target, extra) {
    const start = performance.now();
    const result = await this.scoreClip(landmarks, times, target);
    return { ...result, replay: replay(landmarks, times), latency_ms: roundTo(performance.now() - start, 1), ...extra };
  }

  /** POST /api/score */
  async scoreFrames(target, frames) {
    target = cleanTarget(target);
    if (frames.length > MAX_FRAMES) throw new InputError(`At most ${MAX_FRAMES} frames.`);
    const { poses, frameIndex, label, fps, numHand } = framesToHands(frames);
    const extra = { frames: frames.length, hand_frames: numHand, fps: roundTo(fps, 1) };
    const reason = checkQuality(frames.length, numHand, target, this.stride);
    const clip = reason ? null : normalizeClip(poses, frameIndex, fps, label);
    if (!clip) return { ok: false, reason: reason || "no_hand", target, score: null, letters: [], ...extra };
    return this.run(clip.landmarks, clip.times, target, { ...extra, mirrored: clip.mirrored });
  }

  /** POST /api/samples/{i}/score; sample: {label, landmarks, times}. */
  async scoreSample(sample, target, id = null) {
    return this.run(sample.landmarks, sample.times, cleanTarget(target), { sample: id, signed: sample.label });
  }

  /** POST /api/preview: greedy transcript of the frames so far, from the preview model. */
  async previewText(frames) {
    if (!this.preview) throw new Error("No preview model.");
    const { poses, frameIndex, label, fps, numHand } = framesToHands(frames);
    const clip = numHand ? normalizeClip(poses, frameIndex, fps, label) : null;
    if (!clip) return { text: "", hand_frames: numHand };
    const { data, steps, vocab } = await this.preview.infer(featurize(clip.landmarks), clip.landmarks.length);
    return { text: greedyDecode(data, steps, vocab, this.preview.tokens), hand_frames: numHand };
  }
}
