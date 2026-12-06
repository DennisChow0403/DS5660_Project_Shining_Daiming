# FingerCoach: Real-Time Feedback for ASL Fingerspelling Practice

DS 5660 final project · Shining & Daiming

Pick a word, fingerspell it to your webcam, and get an overall score plus the letters that were unclear.
FingerCoach is a **practice aid** for ASL learners (students, hearing parents of deaf children, beginners).
It is not a sign-language translator, and fingerspelling is only one small part of ASL.

## Status (2026-12-05)

- [x] Inspected the FSboard dataset (v13): layout, metadata, two landmark shards
- [x] Found that the **FSboard v13 landmark files are corrupted** (confirmed by a Kaggle discussion and by the OpenFS authors), see [Known issue](#known-issue-fsboard-v13-landmarks)
- [x] Downloaded the OpenFS re-extracted FSboard hand landmarks and sanity-checked them: all checks pass (see [Data plan](#data-plan))
- [x] Preprocessing implemented and run on all splits: `data/processed/` holds 125,061 / 12,015 / 12,521 clips (train / val / test), 2.5 GB in total
- [x] Training harness. Overfit check: 100 clips reach CER 0 on CPU.
- [x] Conv baseline on a free Kaggle T4, full train, 8 epochs: **val CER 6.5%**, exact match 46.4% (3,000-clip val subset). About 50 s per epoch; the whole run used 0.25 GPU-hours (see [Results so far](#results-so-far)).
- [x] Augmentation module with four modes (Shining). Ablation (conv, 20k clips, seed 0): temporal augmentation lowers CER by 1.0 point [0.7, 1.3] on the full validation split, spatial by nothing; see [Augmentation ablation](#augmentation-ablation).
- [x] Scoring module: word score, per-letter feedback, forced alignment, calibration. On held-out validation signers with synthetic mistakes it reaches word-level AUROC 0.95 (decode-and-compare baseline 0.78) and letter localization F1 0.95 (baseline 0.78); see [Scoring results](#scoring-results).
- [x] Local demo prototype ([server/](server/), [web/](web/)): webcam practice with MediaPipe in the browser, plus recorded validation samples. Run `python -m server.app` and open http://localhost:8000.
- [x] Model A (Conformer-lite, 3.2M parameters), 30 epochs on a Kaggle T4 (42 min). On the full validation split: **CER 4.25%** [3.19, 5.35], against 6.10% for the conv baseline trained the same way. The paired difference, −1.86 points [−2.20, −1.55], favours model A in every signer bootstrap sample. See [Results so far](#results-so-far). The demo now uses model A.
- [x] Model B (BiGRU, 3.05M parameters) and its causal streaming variant (2.98M), with tests (Shining). Trained on Kaggle T4s (30 epochs, about 30 minutes each); lr 1e-3 chosen on validation. The final B adds temporal augmentation: full validation **CER 4.73%** [3.61, 5.90] (5.21% without), 0.48 points [0.35, 0.63] behind model A in a paired comparison (conv baseline: 6.10%). The streaming variant (CER 7.38%) drives a live preview in the demo (`--preview-checkpoint`). Error analysis per letter, double letters and signers. See [Results so far](#results-so-far).
- [x] Experiment tooling, all run except the webcam check (results below): robustness to signing speed and camera fps (`fingercoach.robustness`), HandLandmarker re-extraction (`scripts/handlandmarker_check.py`), ONNX export and latency (`scripts/benchmark.py`), webcam attempt recording and rescoring (`scripts/webcam_check.py`), test-split scoring with a frozen calibration. See the [runbook](#remaining-experiments-runbook).
- [x] **Online app: https://dennischow0403.github.io/fingercoach/** (GitHub Pages). Hand tracking, model A, the scorer and the live preview from streaming B all run in the browser; nothing is sent to a server. `web/engine.js` ports the server's pipeline to JavaScript and reproduces its results on 1,360 attempts from 200 validation clips. See [Deployment](#deployment). The Hugging Face Space packaging (`scripts/deploy_space.py`) stays as an alternative.
- [x] Paired comparison of conv, A, B and B streaming on the full validation split; error analysis for all four; robustness to signing speed and camera fps; HandLandmarker vs training landmarks with both models. See [Results so far](#results-so-far).
- [x] Final test-split evaluation, run once: CER 4.20% for model A, 4.57% for model B (final), 5.91% for the conv baseline; see [Test split](#test-split-final-models-run-once).
- [x] The demo runs offline: `scripts/fetch_web_assets.py` puts MediaPipe in `web/vendor/`.
- [ ] Webcam rehearsal before the presentation (5-minute talk and live local demo). Not planned: the Hugging Face Space (the static site replaces it), ablation seeds 1–2, model A with temporal augmentation.

## How it works

```
Browser   webcam ─► MediaPipe HandLandmarker (JS) ─► hand landmarks only (video never leaves the device)
             └─► POST /score {target word, landmarks, fps, frame size}
Server    preprocess ─► CTC model (A or B) ─► log-probs [T', V+1]
             ├─► word score (calibrated CTC likelihood, 0-100)
             ├─► per-letter scores + "looked like S" (CTC likelihood tests)
             └─► letter time spans (CTC forced alignment)
Browser   total score, green/yellow/red letters, skeleton replay of weak letters
```

## Data

### FSboard

[FSboard](https://www.kaggle.com/datasets/googleai/fsboard) ([paper](https://arxiv.org/abs/2407.15806)) contains 151K clips (3.2M characters) of ASL fingerspelling by 147 Deaf signers.
It was recorded with Pixel 4A selfie cameras.
The official splits are signer- and phrase-disjoint: train/val/test have 117/15/15 signers.
The dataset is licensed CC BY 4.0, with additional [responsible-use](#responsible-use) terms.

Layout of version 13 (1.45 TB in total, most of it video):

```
fsboard/
├── LICENSE, convert_arrow_to_parquet.py
├── daun_v3/                    # addresses, URLs, phone numbers, names
│   ├── landmarks/daun_v3-{train,validation,test}.arrow-NNNNN-of-MMMMM    # 100/20/20 shards, 61.5/8.9/11.3 GB
│   ├── metadata/daun_v3-{train,validation,test}.json                     # one record per clip, 52/9/9 MB
│   └── video_clips/daun_v3-{split}/<signer>_<session>_<date>_<time>_<start_ms>_<end_ms>.mp4
└── dmk_v3/                     # MacKenzie phrases (not inspected yet; presumably the same layout)
```

- **Landmark shard.** A Feather table with one column, `serialized`. Each row is a `tf.train.SequenceExample`.
  - Context: `prompt`, `signer_id`, `video_name`, `num_frames`, `image/width`, `image/height`, `image/frame_rate`.
  - Per-frame lists: `{x,y,z,presence,visibility}_{left_hand,right_hand,pose,face}` with 21/21/25/478 values. A list is empty when that part is not detected. There is also `timestamp` (µs).
- **Metadata JSON.** `clipFilename`, `phrase`, `signerId`, `sensitiveContent`, `collectionId`, `fullVideoFilename`, plus annotation and clip start/end times.

What we measured. Sources: the daun_v3 test metadata (12,529 clips) and validation shard 00006 (556 clips, 15 signers). Values in brackets come from a 200-clip sample of train shard 00015.

| | |
|---|---|
| Labels | lowercase only; 54 distinct characters: a–z, 0–9, space, `%&'()*+,-./:=?@_~` |
| Phrase length | mean 17.7 characters, max 30 |
| Phrase types (test split, heuristic) | addresses 29%, URLs 27%, phone numbers 21%, names 20%, other 3%; 21% of phrases contain only letters and spaces |
| `sensitiveContent` | 75 of 12,529 test clips (0.6%); exclude these |
| Frame rate | mostly about 30 fps, but about 8% of the validation shard is about 24 fps; resample using `timestamp` |
| Resolution | always portrait 9:16 (1836×3264, 1512×2688, 1080×1920) |
| Frames per clip | median 147 [167] |
| Signing speed | about 9–10 frames per character, i.e. about 3 characters/s (metadata annotations: median 2.8, p5 1.8, p95 4.5) |
| Signing hand | mostly right; some signers are left-handed or mixed, so choose the hand per sequence |
| Hand visibility | the signing hand is visible in a median of 87% [88%] of frames; the worst 5% of clips are below 16% [29%] |

### Known issue: FSboard v13 landmarks

We checked every hand frame in two shards: `daun_v3-validation.arrow-00006-of-00020` (556 clips) and `daun_v3-train.arrow-00015-of-00100` (649 clips).
In every one of these frames, `y_*` equals `x_*` shifted by one value and `z_*` equals `x_*` shifted by two.
Pose and face show the same pattern.

```
x_right_hand[:6] = [0.409, 0.798, -0.0, 0.498, 0.767, -0.028]   # = x0, y0, z0, x1, y1, z1
y_right_hand[:6] = [0.798, -0.0, 0.498, 0.767, -0.028, 0.576]
```

Each list is a 21-value window into one flattened `[x0, y0, z0, x1, ...]` buffer.
That leaves only 23 of the 63 values per hand: the wrist, the thumb, and the base of the index finger.
The middle, ring and little fingers are lost, so **these landmarks cannot be used for fingerspelling**.

The following are unaffected and still useful: context fields (prompt, signer, fps, size, frame count, which frames contain a hand), the metadata JSON, and the videos.
We have not yet checked `dmk_v3`.

To reproduce, run `python scripts/inspect_fsboard.py <shard>`.

Two independent sources confirm the problem:

- **[Kaggle discussion #610126](https://www.kaggle.com/datasets/googleai/fsboard/discussion/610126).** Plotted keypoints split into "3 disjoint clusters", pose has 25 instead of 33 landmarks, and visibility/presence values fall outside [0, 1].
  The three clusters are exactly what this layout produces: consecutive (x, y) pairs alternate between (x_j, y_j), (y_j, z_j) and (z_j, x_{j+1}).
- **[OpenFS](https://github.com/AIRC-KETI/OpenFS)** (CVPR 2026). The authors also read the data as an "interleaved layout" and re-extracted the landmarks from the videos (see below).

The missing values are not stored anywhere in the files, so the data cannot be repaired. It has to be re-extracted from the videos.

### Data plan

1. **Main source: OpenFS's re-extracted FSboard hand landmarks.**
   - **How they were made:** OpenFS ran MediaPipe Holistic (legacy `mp.solutions`, `model_complexity=2`) on every FSboard clip at full resolution and full frame rate (see `preprocessing_fsboard.py`).
   - **Coverage:** `fsboard_{train,validation,test}.npz` follow the official FSboard splits. Train = daun_v3 train + dmk_v3 train; validation and test come from daun_v3.
   - **Contents:** object arrays `vidnames` (= clip filename stem), `words`, `right_hand_poses` / `left_hand_poses` (`{0: [n, 21, 3]}`) and `right_frame_indices` / `left_frame_indices`.
     - x and y are in **pixels**; z is MediaPipe's raw depth value.
     - Only frames where that hand was detected are stored.
     - fps is not stored. Recover it from the FSboard metadata (clip duration) or from the landmark-shard context.
   - **Download:** `fingerspelling_fsboard_raw.zip` from Google Drive, 5.9 GB (see [Getting started](#getting-started)). The `_proc` and `_proc_clean` zips add OpenFS's frame labels, which we do not need.
   - **License:** OpenFS is released for non-commercial research only. Cite both OpenFS and FSboard.
   - **Our check** (`scripts/check_openfs.py`, run on 2026-10-01): every check passes.

     | Check | Result |
     |---|---|
     | Clips (train / val / test) | 126,134 / 12,015 / 12,521, i.e. 99.9% of the official FSboard clips in each split |
     | Structure | every pose array is `[n, 21, 3]`, finite, with strictly increasing frame indices; every clip has at least one hand |
     | Labels | `words` equal the FSboard metadata phrase for 100% of clips; no clip is in the wrong split |
     | Splits | no shared signers or clips between train, val and test |
     | Values | x, y in pixels of a portrait frame (x p99 ≈ 1.5k, y p99 ≈ 3.2k); z between −0.33 and 0.02; no interleaving signature |
     | Anatomy | 99% of sampled frames span 1–4 palm lengths, and the longest bone is about 1.05 palm lengths; skeleton plots look like real hands |
     | **Agreement with Google's landmarks 0–6** | on 1,188 clips from two FSboard v13 shards, median error 0.10% of image height (≈ 3 px); orientation matches (identity) for 99.8%; the frame offset found agrees with the metadata (median difference 1 frame) |

     The comparison with Google covers only landmarks 0–6, because only those survive in FSboard v13. Landmarks 7–20 are checked only through anatomy and plots.
   - **Things to handle in preprocessing:**
     - The other hand is often also detected: a left hand appears in 31% of train clips. Pick the signing hand per clip.
     - About 5% of clip-hands differ more from Google's landmarks (p95 error 2.7% of image height), probably from tracking differences.
2. **Fallback: the 2023 Kaggle competition [asl-fingerspelling](https://www.kaggle.com/competitions/asl-fingerspelling).**
   - It contains Google's own Holistic landmarks for the FSboard train portion, which work fine according to the discussion above.
   - It needs a Kaggle login and acceptance of the competition rules.
   - Its split is not official, so we would split by `participant_id` ourselves.
3. **FSboard metadata and videos.**
   - **Word lists for the app:** names and letters-only phrases, excluding `sensitiveContent`.
   - **Mismatch measurement:** run MediaPipe HandLandmarker (the model the web app uses) on a few hundred official clips and compare with the Holistic landmarks. Also evaluate the model on these clips. We use validation clips, so that the test split stays untouched until the final report.

## Approach

### Preprocessing (shared by training and the server)

Implemented in [fingercoach/data/preprocess.py](fingercoach/data/preprocess.py) and tested in [tests/test_preprocess.py](tests/test_preprocess.py).
It runs in two stages so that augmentation can sit between them.

**Stage 1, `normalize_clip`.** Run once per clip; the output is stored in `data/processed/`.

1. **Pick the signing hand.** Choose the hand detected in more frames.
   - In FSboard the other hand usually shows up only briefly, while pressing the phone's button: 22% of clips contain both hands, but in 95% of those the other hand has fewer than half as many frames.
   - If the two counts are within 80% of each other, the hand whose fingers move more wins.
   - The web app can choose the track itself instead.
   - **Only one track is kept.** About 25% of clips have both a left and a right track. They break down as follows (share of all clips):
     - 4–7%: the same hand detected twice in the same frames (the two copies are 0.06 palm lengths apart);
     - 1–4%: the other hand;
     - about 1.5%: the label switching mid-clip;
     - the rest: the second track lasts only 2–3 frames.

     Frames that exist only in the dropped track amount to 0.16–0.22% of kept frames in every split, so we do not merge tracks.
2. **Resample to 30 fps.**
   - A regular 1/30 s grid is mapped onto the detected frames. Grid points that fall inside a detection gap are dropped, so missing frames are skipped rather than invented.
   - Each output frame keeps its source frame index and time, for replay and alignment.
   - OpenFS does not store fps. Training clips are therefore treated as nominal 30 fps: in our sample 93% are within 5% of that, and the remaining ~24 fps clips are covered by time-stretch augmentation.
   - Estimating fps from clip durations was less accurate: 13.8% of clips were off by more than 5%.
   - The web app passes its real fps.
3. **Normalize to palm units with 2D coordinates.** `p' = (p − median wrist) / median palm size`, where palm size is the mean of four palm distances.
   - **Hands that look like left hands are mirrored** (`x' = −x'`), so every clip has right-hand geometry.
     - The decision uses the hand's 2D shape, not MediaPipe's left/right label: the sign of cross(index MCP − wrist, pinky MCP − wrist), taken over the clip's frames. Fingerspelling is signed palm-out, and 95% of a clip's frames agree on the sign.
     - The shape decides when at least 70% of frames agree. Otherwise the label decides.
     - Why not the label: Holistic assigns left/right from the body pose. It agrees with the shape on 99.7% of clips, but the remaining clips are mislabelled (327 train, 18 val, 8 test).
       Some of these are concentrated in particular signers: all 19 "left" clips of signer 5d33 and 89% of signer bd21's are really right hands.
       Other signers really do switch hands during the 8–12-hour sessions; for them the label and the shape agree at least 95% of the time.
     - Because the rule looks only at shape, it gives the same result whether or not the camera image is mirrored (selfie view). The web app may therefore feed MediaPipe either the raw or the flipped frame.
   - Inputs must be isotropic pixels: OpenFS already stores pixels, and the web app multiplies MediaPipe's normalized x, y by the frame width and height.
   - z is dropped. In OpenFS's ChicagoFSWild ablation, 3D input scored below 2D (73.4 vs 75.4 letter accuracy). Adding z back would require the frame width, which OpenFS did not store.
   - Rotation is **not** normalized: H/U, K/P and G/Q differ mainly by orientation.

**Stage 2, `featurize`.** Runs after augmentation; this is the model input, 84 values per frame.
- Landmarks 1–20 relative to the wrist (hand shape, 40 values).
- The wrist position (keeps the motion of J and Z, 2 values).
- Frame-to-frame deltas of both (42 values).

**Filters** ([fingercoach/data/build.py](fingercoach/data/build.py)) apply to **train only**, so that validation and test stay comparable with published results:
- `sensitiveContent` clips;
- clips with fewer than 2 frames per CTC step, which allows a stride-2 model;
- clips with more than 40 frames per character, which usually means bad clip boundaries.

Clips with no usable hand are dropped from every split. Validation and test keep a `sensitive` flag.

**Augmentation** is available on stage-1 landmarks with `--augmentation none|spatial|temporal|combined` (default: `none`). Spatial augmentation uses small rotations, scaling and coordinate jitter; temporal augmentation uses 0.8–1.2× speed and up to 5% random frame drop, with CTC length and batch-budget protection. See [four-mode ablation instructions](docs/augmentation.md).

### Models

Both models use the same features and vocabulary, have about 3M parameters, are trained with CTC loss, and output `log_probs [T', V+1]` (blank = 0).
After any downsampling, keep at least about 2 frames per character.

| | Architecture |
|---|---|
| **A** | Conv1D + Transformer encoder (Conformer-lite, 4 blocks, d = 192) |
| **B** | Conv1D front end + 3-layer BiGRU, plus a unidirectional streaming variant for live preview |

**Model A** (`--model conformer`, [fingercoach/models/conformer.py](fingercoach/models/conformer.py), 3.16M parameters):

```
84 features ─► linear 192 ─► conv block ─► keep every 2nd frame ─► conv block
           ─► 4 × Conformer block ─► linear 60 ─► log-softmax
```

- **Conv blocks.** The baseline's depthwise-conv blocks (kernel 11) model short handshape transitions at full frame rate before subsampling.
- **Conformer block** (Gulati et al., 2020):
  - half-step feed-forward (×3 expansion);
  - 4-head self-attention;
  - convolution module: pointwise + GLU, depthwise kernel 15, pointwise;
  - half-step feed-forward, then LayerNorm.
- **Differences from the paper:**
  - **Rotary position embeddings** (RoFormer) on queries and keys instead of Transformer-XL relative positions. Attention then depends only on the distance between frames.
  - **LayerNorm instead of BatchNorm** in the convolution module. A clip's output then never depends on padding or on the other clips in the batch: CTC batches mix lengths, and the server scores one clip at a time.
- **Training.** Same recipe as the baseline: AdamW, lr 2e-3, 5% warmup, cosine decay, mixed precision, no augmentation yet.
- **Checks** ([tests/test_conformer.py](tests/test_conformer.py)):
  - padding invariance;
  - `ceil(T/2)` output lengths;
  - rotary scores that depend only on the distance between frames;
  - learning a tiny CTC task;
  - 100 training clips overfit to CER 0.

**Model B** (`--model bigru`, [fingercoach/models/bigru.py](fingercoach/models/bigru.py), 3.05M parameters):

```
84 features ─► linear 192 ─► conv block ─► keep every 2nd frame ─► conv block
           ─► 3-layer BiGRU (240 per direction) ─► LayerNorm ─► linear 60 ─► log-softmax
```

- **Same front end as model A.** A and B differ only in the sequence encoder: attention and convolution in A, recurrence in B. Features, vocabulary, stride, size (about 3M parameters) and training recipe are the same, so the paired comparison isolates the encoder.
- **Packed sequences.** Clips are packed before the GRU, so the backward direction never runs over padding. As in model A, a padded batch gives exactly the outputs of each clip alone.
- **Streaming variant** (`--model bigru --model-args '{"bidirectional": false}'`, 2.98M parameters, GRU size 400):
  - the front-end convolutions are causal (left context only) and the GRU runs forward only, so output step s depends only on frames up to 2s;
  - `GRUCTC.stream(features, state)` consumes a clip in chunks and returns the new output steps. Concatenated, they equal the offline pass, for chunks of any size.
  - Caveat: stage-1 normalization uses clip-level medians, so a live caller normalizes the frames seen so far.
- **Checks** ([tests/test_bigru.py](tests/test_bigru.py)):
  - padding invariance and `ceil(T/2)` output lengths, for both variants;
  - the bidirectional model uses later frames, the streaming variant does not;
  - streaming in chunks equals the offline pass;
  - learning a tiny CTC task, and checkpoint reload;
  - overfit check on 100 real clips (CPU, `--overfit 100 --epochs 60`): the bidirectional model reaches CER 0 (100% exact) by epoch 40; the streaming variant reaches CER 0.7% (89% exact) at epoch 60, slower without future context. These clips came from the validation split, since only validation and test were built on that laptop; the check tests the pipeline, not generalization.

### Scoring (practice mode)

Implemented in [fingercoach/scoring/](fingercoach/scoring/) and tested in [tests/test_scoring.py](tests/test_scoring.py).
Every score is a likelihood test on the recognizer's output for one attempt.

- **Letter tests.** These are GOP-style tests, the same idea as pronunciation scoring in speech. For target `y` and letter i:
  - Substitution: `s_i = log P(y|x) − max_{c≠y_i} log P(y[i→c]|x)`. Letters compete with letters and digits with digits. A negative value means the letter "looked like c".
  - Deletion: `d_i = log P(y|x) − log P(y without i|x)`. A negative value means the letter was skipped (often one of a double letter).
  - Confidence: `conf_i = P(y) / (P(y) + Σ_c P(y[i→c]) + P(y without i))`, the target's share of the competing hypotheses.
- **Letter status.**
  - `conf_i < flag_below`: red. The status is `missing` if the deletion is the strongest competitor, otherwise `wrong` with `looks_like = c`.
  - `conf_i < 0.8`: yellow (`unclear`). Otherwise `ok`.
  - `flag_below` is tuned on validation signers and stored in `calibration.json` (model A: 0.002).
  - **Spillover suppression.** One real mistake also lowers its neighbors' tests, because any hypothesis that shifts the alignment can beat a wrong target. In a run of adjacent red letters, only the least confident stays red and the others become yellow.
  - Spaces and punctuation are not handshapes, so they are not tested.
- **Temperature.** Before any test, log-probabilities are temperature-scaled: `log_softmax(log_probs / T)`.
  - Why: CTC models end training overconfident. Validation loss rises after about epoch 15 while CER keeps falling.
  - How: T minimizes the likelihood loss of the true labels on the calibration signers. It comes out at 1.6 for conv and 2.0 for model A.
  - It never changes the greedy transcript.
- **Word score.** Logistic regression on two features gives P(correct): log P(y|x) per character and the worst letter's log confidence. The score shown is 100 × P(correct).
  - The calibrator is fitted on half of the validation signers.
  - Correct and wrong attempts get equal total weight, so the score assumes a 50% prior.
- **Time spans.** CTC forced alignment (Viterbi) gives each letter's output steps. Blank steps between two letters are split halfway, giving each letter a replay window in seconds.
- **Quality gate.** `check_quality` asks the user to record again in three cases: no hand, the hand visible in under 50% of frames, or too few frames for the word.

```python
from fingercoach.scoring import Scorer
scorer = Scorer.from_checkpoint("runs/.../best.pt", calibration="runs/.../scoring/calibration.json")
result = scorer(clip.landmarks, clip.times, "marion")   # clip = preprocess.normalize_clip(hands, fps)
# {score, ok, reason, decoded, features, letters: [{char, conf, status, looks_like, t_start, t_end, ...}]}
```

## Evaluation

| Level | Metrics |
|---|---|
| Recognition | CER (normalized Levenshtein, as in the FSboard paper), exact-match accuracy, CER per phrase type, CER on letters only |
| Letters | per-letter precision/recall/F1, macro-F1, confusion matrix |
| Scoring, word level | AUROC, AUPRC, EER on synthetic negatives (substitution, deletion, insertion, swap; separate subset for confusable letters) |
| Scoring, letter level | detection P/R/F1, localization accuracy, diagnosis accuracy |
| Calibration | ECE, Brier score |
| Robustness | CER and AUROC versus signing speed (0.5–1.5×), frame rate (15, 24 vs 30), a few hundred validation clips re-extracted with HandLandmarker, a small self-recorded webcam sanity check |
| Efficiency | parameter count, CPU latency, ONNX size, browser FPS |

Reference points on the FSboard test set. Letter accuracy ≈ 1 − CER.

| Model | Params | Input | Letter acc. | Exact match |
|---|---|---|---|---|
| OpenFS recognizer, trained from scratch | 8.8M | 2D hands (their re-extraction) | 93.7 | 59.4 |
| ByT5-Small, pretrained (FSboard paper) | 300M | Holistic hands + face + pose | 88.9 (11.1% CER) | 52.9 |
| ByT5-Small, from scratch (FSboard paper) | 300M | Holistic hands + face + pose | 66.2 | 17.9 |

The best Kaggle competition result was 16.4% CER, under limits on model size and runtime.
The OpenFS row is the most relevant comparison for us: a small model from scratch on the same input.

We will report signer-level bootstrap 95% confidence intervals and a paired A-vs-B comparison.

### Results so far

Validation results use a random subset of 3,000 validation clips (seed 0). Validation and test signers are disjoint from train, and no val/test phrase occurs in train. All choices were made on validation; the test split was used once, for the final models ([Test split](#test-split-final-models-run-once)).

| Model | Params | Training | Val CER | Val exact | Letters-only CER | Time / epoch |
|---|---|---|---|---|---|---|
| Conv baseline (`conv`, defaults) | 0.93M | full train, 8 epochs, Kaggle T4 | 6.5% | 46.4% | 6.8% | ~50 s (first epoch 400 s) |
| same, rerun | 0.93M | full train, 8 epochs, BlueHive A100 40GB | 6.5% | 46.7% | 7.1% | 13 s (first epoch 18 s) |
| Conv baseline | 0.93M | full train, 30 epochs, Kaggle T4 | 5.95% | 49.7% | 6.4% | 40 s |
| **Model A** (`conformer`, defaults) | 3.16M | full train, 30 epochs, Kaggle T4 | **4.18%** | **63.3%** | **5.4%** | 83 s (1.4 GB GPU memory) |
| Model B (`bigru`, defaults), lr 2e-3 | 3.05M | full train, 30 epochs, Kaggle T4 | 5.58% | 52.8% | 7.0% | 58 s (0.72 GB) |
| Model B, lr 1e-3 | 3.05M | full train, 30 epochs, Kaggle T4 | 5.16% | 55.6% | 6.1% | 58 s (0.72 GB) |
| **Model B**, lr 1e-3, temporal augmentation (final B) | 3.05M | full train, 30 epochs, Kaggle T4 | **4.70%** | **58.9%** | **5.7%** | 75 s |
| Model B streaming (`bidirectional: false`), lr 2e-3 | 2.98M | full train, 30 epochs, Kaggle T4 | 8.43% | 35.9% | 9.6% | 44 s (0.67 GB) |
| **Model B streaming**, lr 1e-3 (chosen) | 2.98M | full train, 30 epochs, Kaggle T4 | **7.34%** | **41.9%** | **8.8%** | 51 s |

The T4 and A100 runs agree to within GPU nondeterminism. Each used about 0.56 GB of GPU memory.
All runs use the same recipe (AdamW, lr 2e-3, cosine, no augmentation), except the model B runs with lr 1e-3, and the final B, which adds temporal augmentation.

**Learning rate for model B.** With A's recipe (lr 2e-3), both GRU models stall between epochs 4 and 12: the training loss stays flat or rises (0.237 → 0.245 for B, 0.326 → 0.359 for the streaming variant), and validation CER gets worse before cosine decay brings the rate down.
At lr 1e-3 the training loss falls steadily (0.248 at epoch 3, 0.108 at epoch 12; streaming 0.333 and 0.168) and the final CER is lower, by 0.35 points for B and 1.04 points for the streaming variant on the full validation split.
The learning rate was chosen on validation; all four runs are reported.
Both 30-epoch runs overfit in loss: validation loss bottoms out around epoch 14–20 and then rises while CER keeps improving slowly.
Temporal augmentation, the winner of the [ablation](#augmentation-ablation), reduces this. For B at lr 1e-3 it moves the validation-loss minimum from epoch 6 to epoch 14, and the final validation loss falls from 0.334 to 0.244.

**Full validation split.** Command: `python -m fingercoach.evaluate`.
- 12,015 clips from 15 signers.
- 95% intervals come from 2,000 signer bootstrap resamples.
- The paired difference is computed on the same resamples, so it removes the large between-signer variation.

| Model | CER [95% CI] | Exact match | Letters-only CER [95% CI] |
|---|---|---|---|
| Conv baseline, 8 epochs | 6.52% [5.20, 7.81] | 46.5% | 8.10% [6.29, 9.83] |
| Conv baseline, 30 epochs | 6.10% [4.89, 7.30] | 48.9% | 7.56% [5.87, 9.24] |
| **Model A, 30 epochs** | **4.25% [3.19, 5.35]** | **62.3%** | **6.30% [4.69, 7.92]** |
| Model B, lr 2e-3 | 5.56% [4.25, 6.87] | 52.9% | 7.94% [6.18, 9.67] |
| Model B, lr 1e-3 | 5.21% [3.98, 6.47] | 55.7% | 7.12% [5.38, 8.80] |
| **Model B, lr 1e-3, temporal augmentation (final)** | **4.73% [3.61, 5.90]** | **58.7%** | **6.71% [5.19, 8.20]** |
| Model B streaming, lr 2e-3 | 8.43% [6.92, 9.87] | 36.1% | 10.73% [8.77, 12.56] |
| **Model B streaming, lr 1e-3 (chosen)** | **7.38% [5.99, 8.74]** | **42.1%** | **9.44% [7.48, 11.32]** |

| Paired comparison | CER difference [95% CI] | Bootstrap samples where the second model is better |
|---|---|---|
| conv 8 epochs vs conv 30 epochs | −0.42 points [−0.59, −0.22] | 100% |
| conv 30 epochs vs model A | −1.86 points [−2.20, −1.55] | 100% |
| model B lr 2e-3 vs lr 1e-3 | −0.35 points [−0.50, −0.20] | 100% |
| model B streaming vs model B (both lr 2e-3) | −2.87 points [−3.23, −2.53] | 100% |
| model B streaming lr 2e-3 vs lr 1e-3 | −1.04 points [−1.20, −0.89] | 100% |
| model B streaming vs model B (both lr 1e-3) | −2.18 points [−2.51, −1.88] | 100% |
| conv 30 epochs vs model B (lr 1e-3) | −0.90 points [−1.20, −0.61] | 100% |
| model B (lr 1e-3) vs model A | −0.96 points [−1.16, −0.74] | 100% |
| model B vs model B with temporal augmentation | −0.48 points [−0.61, −0.34] | 100% |
| model B with temporal augmentation vs model A | −0.48 points [−0.63, −0.35] | 100% |

Results:
- [results/recognition-val.json](results/recognition-val.json): conv, A, B and B streaming (both lr 1e-3), paired on the same clips.
- [results/recognition-val-B.json](results/recognition-val-B.json): model B and its streaming variant at both learning rates.
- [results/recognition-val-B-temporal.json](results/recognition-val-B-temporal.json): A, B and B with temporal augmentation.

Model B (5.21%) lies between the conv baseline (6.10%) and model A (4.25%), and both gaps hold in every signer resample. At the same size and with the same front end, attention and convolution beat recurrence by about one CER point.
Future context matters most: the streaming variant, which sees no later frames, is 2.2 points worse than its bidirectional twin at lr 1e-3 (2.9 at lr 2e-3).
With temporal augmentation, B reaches 4.73% and halves its gap to model A, which was trained without augmentation.

**What the numbers say.**
- **Letters-only phrases are harder.** Names and places have a higher CER than the full split, which includes digits and URLs. These are the phrases the app is used for.
- **Comparison with published results.** OpenFS reports 93.7% letter accuracy (6.3% CER) on the FSboard test set with 8.8M parameters. On our test split, model A reaches 4.20% and model B 4.57% with about 3M parameters ([Test split](#test-split-final-models-run-once)). Preprocessing and clip filtering differ, so this is indicative rather than a controlled comparison.
- **CPU latency** (2 threads, laptop, one clip of 3–12 s): conv 59–67 ms, model A 72–90 ms.

#### Test split (final models, run once)

**Setup.**
- Run once, on 2026-12-05, after every choice had been made on validation: models, learning rates, augmentation, temperatures, calibrators and letter thresholds.
- Recognition: 12,521 clips from the 15 test signers, signer bootstrap as above.
- Scoring: all 2,610 letters-only test clips, each model with its frozen validation calibration.
- Commands: runbook step 9. Results: [results/recognition-test.json](results/recognition-test.json), [results/scoring-test-A.json](results/scoring-test-A.json), [results/scoring-test-B.json](results/scoring-test-B.json).

| Model | Test CER [95% CI] | Exact match | Letters-only CER [95% CI] | Validation CER |
|---|---|---|---|---|
| Conv baseline, 30 epochs | 5.91% [3.92, 8.35] | 54.2% | 7.72% [4.84, 11.07] | 6.10% |
| **Model A** | **4.20% [2.59, 6.20]** | **65.1%** | **6.74% [4.13, 9.73]** | 4.25% |
| Model B, lr 1e-3, no augmentation | 5.14% [3.09, 7.75] | 60.2% | 7.27% [4.27, 10.91] | 5.21% |
| **Model B, final (temporal augmentation)** | **4.57% [2.75, 6.87]** | **63.2%** | **6.91% [3.99, 10.43]** | 4.73% |
| Model B streaming, lr 1e-3 | 7.47% [5.02, 10.56] | 47.0% | 9.90% [6.25, 14.11] | 7.38% |

| Paired comparison on test | CER difference [95% CI] | Bootstrap samples where the second model is better |
|---|---|---|
| conv vs model A | −1.71 points [−2.28, −1.21] | 100% |
| conv vs model B (final) | −1.33 points [−1.75, −0.96] | 100% |
| model B without vs with temporal augmentation | −0.57 points [−0.90, −0.30] | 100% |
| model B (final) vs model A | −0.38 points [−0.70, −0.13] | 100% |
| model B streaming vs model B (final) | −2.89 points [−3.74, −2.18] | 100% |

| Scoring on test | Word AUROC, all | Word AUROC, extra letter | Letter F1 | Correct attempts with a red letter | ECE | Mean score, correct / wrong | Baseline: word AUROC / letter F1 / red on correct |
|---|---|---|---|---|---|---|---|
| Model A (demo) | 0.944 | 0.844 | 0.909 | 5.7% | 0.070 | 81 / 22 | 0.795 / 0.824 / 23.2% |
| Model B (final) | 0.948 | 0.851 | 0.924 | 6.4% | 0.069 | 82 / 21 | 0.793 / 0.806 / 24.3% |

- **Validation predicted test well.** Every model's test CER is within 0.2 points of its validation CER, and every paired difference keeps its sign and excludes zero.
- **The temporal-augmentation gain holds on test:** 0.57 points, against 0.48 on validation.
- **Model A stays ahead of the final B, by 0.38 points.** B was trained with temporal augmentation and A without, so the architecture comparison favours B here; even so, A wins.
- **Scoring generalizes, slightly worse than on validation.** Word AUROC is 0.944–0.948 (0.958–0.960 on the validation evaluation signers), and 5.7–6.4% of correct attempts get a red letter (4.4–5.0%). The thresholds were tuned on validation, so a small drop is expected. The likelihood tests stay far ahead of decode-and-compare, which flags about 24% of correct attempts.
- **Intervals are wider than on validation**, because CER varies more across the 15 test signers.

#### Scoring results

**Setup.**
- Model: the 8-epoch conv baseline above. The run reads the validation split only.
- Command: `python -m fingercoach.scoring.evaluate --checkpoint <best.pt> --out <dir>`. It takes about 3 minutes on a laptop CPU.
- Clips: the 2,349 validation clips whose phrase uses only letters and spaces (names and places).
- Signer split:
  - 7 signers (1,199 clips) fit the calibrator and pick `flag_below`.
  - 8 other signers (1,149 clips) give every number below.
  - On those 1,149 clips the recognizer's CER is 7.3% and exact match is 43.4%.

**Synthetic mistakes.** FSboard has no recordings of wrong attempts. Instead, each real clip is scored against its true label (a correct attempt) and against five perturbed targets, as if the learner had been asked for the target but signed the label:

| Mistake | Target |
|---|---|
| substitute | one letter changed to a random letter |
| confusable | one letter changed to a look-alike (A/S/T, M/N, U/V, R/U, H/U, K/P, G/Q, G/H, I/J, C/O) |
| skip | a letter inserted, so the learner "skipped" it |
| extra | a letter removed |
| swap | two neighboring letters exchanged |

**Baseline: decode and compare.**
- Greedy transcript vs target.
- Word level: transcript CER against the target.
- Letter level: target letters that are not matched in a minimum-edit alignment.

Word level: detecting that an attempt is wrong (AUROC; 1,149 wrong attempts per kind against 1,149 correct ones).

| Mistake | Calibrated score | Baseline |
|---|---|---|
| substitute | 0.988 | 0.751 |
| confusable | 0.981 | 0.752 |
| skip | 0.983 | 0.732 |
| extra | 0.802 | 0.758 |
| swap | 0.981 | 0.882 |
| all | **0.947** | 0.775 |

**Calibration.**
- ECE 0.068 and Brier score 0.098, on the 50%-prior mix.
- Mean score: 81 for correct attempts, 25 for wrong ones.

Letter level: localizing the mistake.
- A mistake counts as found if a red letter lies at its position.
- Precision is the share of red letters that lie at a mistake.
- Measured over the correct attempts and the substitute, confusable, skip and swap attempts.

| | Precision | Recall | F1 | Correct attempts with a red letter |
|---|---|---|---|---|
| Scorer (`flag_below` 0.001) | 0.943 | 0.951 | **0.947** | **4.4%** |
| same, without spillover suppression | 0.896 | 0.955 | 0.925 | 4.4% |
| Baseline: transcript diff | 0.645 | 0.995 | 0.783 | 31.4% |

- **Ranking.** Per letter, 1 − conf ranks wrong letters above right ones with AUROC 0.995.
- **Diagnosis.** Among found mistakes, the red letter names the right "looked like" letter for 96% of substitutions and 97% of look-alike substitutions. It says "missing" for 99% of skips.

**What this means.**
- The likelihood tests know the target, so a recognizer misread does not automatically turn into a red letter. The baseline flags 31% of correct attempts by native signers; the scorer flags 4%.
- **Weak spot: extra letters.** There is no insertion test, so an extra signed letter barely lowers the score (AUROC 0.80) and no letter is flagged. Testing `y` with a letter inserted at each gap would fix this.
- **Caveat: synthetic mistakes are a proxy.** They are clean letters signed by Deaf signers, which is easier than a learner's half-right handshape. `flag_below` (0.001) is strict for that reason. It should be revisited with the webcam check.

**Scoring by recognizer.** Same evaluation as above: 1,149 clips from 8 evaluation signers. T = temperature. The baseline is decode-and-compare.

| Recognizer | T | Word AUROC, all | Word AUROC, extra letter | Letter F1 | Correct attempts with a red letter | ECE | Baseline: word AUROC / letter F1 / red on correct |
|---|---|---|---|---|---|---|---|
| conv, 8 epochs | 1 | 0.947 | 0.802 | **0.947** | 4.4% | **0.068** | 0.775 / 0.783 / 31.4% |
| conv, 30 epochs | 1 | 0.956 | 0.839 | 0.944 | **4.0%** | 0.079 | 0.791 / 0.806 / 28.3% |
| conv, 30 epochs | 1.6 | 0.952 | 0.820 | 0.943 | 4.4% | 0.074 | same |
| model A | 1 | **0.961** | **0.878** | 0.927 | 5.8% | 0.089 | 0.819 / 0.846 / 23.0% |
| **model A (demo)** | 2.0 | 0.958 | 0.862 | 0.924 | 4.4% | 0.081 | same |
| model B streaming, lr 2e-3 | 1.2 | 0.914 | 0.714 | 0.908 | 8.7% | 0.053 | 0.740 / 0.707 / 44.3% |
| model B streaming, lr 1e-3 | 1.8 | 0.923 | 0.756 | 0.902 | 9.2% | 0.050 | 0.753 / 0.738 / 38.0% |
| model B, lr 2e-3 | 1.2 | 0.946 | 0.814 | 0.932 | 6.8% | 0.069 | 0.775 / 0.787 / 30.5% |
| model B, lr 1e-3 | 1.8 | 0.955 | 0.848 | 0.937 | 6.0% | 0.075 | 0.788 / 0.805 / 27.9% |
| **model B, final (temporal augmentation)** | 1.5 | **0.960** | 0.865 | **0.943** | 5.0% | 0.077 | 0.798 / 0.822 / 25.6% |

- **Better recognition mostly helps word-level detection.** Detecting an extra letter improves the most, from 0.80 to 0.88. Letter localization stays at F1 0.92–0.95; these differences of about 0.02 have no confidence interval yet.
- **Temperature scaling.**
  - It cuts the likelihood loss on the true labels by about 40%: 0.557 → 0.346 per character for model A. For model A, correct attempts with a red letter drop from 5.8% to 4.4%, and ECE improves slightly.
  - Ranking metrics hardly change. The letter threshold is re-tuned on the same signers, and per-letter AUROC stays at 0.994.
- **The baseline improves with the recognizer but stays clearly behind.** Its letter F1 rises from 0.78 to 0.85, and its rate of red letters on correct attempts falls from 31% to 23%.
- **Model B scores about as well as model A** (word AUROC 0.955 vs 0.958, letter F1 0.937 vs 0.924) despite a CER about one point higher, but flags more correct attempts (6.0% vs 4.4%).
- **The weaker the recognizer, the larger the scorer's lead.** With the streaming variant (CER 8.4%), decode-and-compare puts a red letter on 44% of correct attempts; the likelihood tests on 8.7%.

#### Error analysis

Command: `python -m fingercoach.error_analysis --letters-only` on the full-validation transcripts (2,349 phrases of letters and spaces, 30,609 letters).
Model B here is the lr 1e-3 run without augmentation, not the final B; the error analysis was not rerun for the final B.
Results:
- Reports: `results/errors-val-<model>.json` for [A](results/errors-val-A.json), [B](results/errors-val-B.json), [conv](results/errors-val-conv.json) and [B streaming](results/errors-val-B-stream.json).
- Confusion matrices: [A](results/confusion-val-A.png), [B](results/confusion-val-B.png), [conv](results/confusion-val-conv.png), [B streaming](results/confusion-val-B-stream.png).

| | Model A | Model B (lr 1e-3) | Conv, 30 epochs | Model B streaming (lr 1e-3) |
|---|---|---|---|---|
| Letter macro-F1 | **0.964** | 0.956 | 0.959 | 0.947 |
| Letters substituted / missed / inserted | 493 / 606 / 341 | 594 / 711 / 402 | 531 / 819 / 359 | 710 / 1,099 / 360 |
| Missed: letter that repeats its neighbor ("ll", 2,042 letters) | 5.6% | 6.9% | 6.7% | 8.9% |
| Missed: other letters | 1.7% | 2.0% | 2.4% | 3.2% |
| Most frequent substitutions | R→U 36, E→O 22, I→Y 18, S→A 15 | R→U 51, E→O 26, I→Y 24, U→R 18 | R→U 42, E→O 40, I→Y 26, E→A 15 | R→U 48, E→O 31, I→Y 23, O→E 22 |
| Share of letter substitutions between known look-alikes | 22% | 23% | 23% | 20% |
| Lowest letter F1 | U 0.90, Q 0.91, Y 0.93, P 0.95 | U 0.89, Q 0.89, Y 0.92, X 0.93 | U 0.90, Q 0.92, Y 0.93, X 0.94 | U 0.87, Q 0.87, Y 0.91, P 0.92 |
| CER by signer (15 signers): min / median / max | 2.0% / 6.2% / 12.6% | 1.7% / 7.4% / 13.5% | 1.7% / 6.9% / 14.5% | 3.0% / 10.5% / 16.3% |

- **The three bidirectional models fail on the same letters.** R→U, E→O and I→Y lead every list, and U, Q and Y have the lowest F1 for all of them. Model A makes fewer errors of every kind; it does not fix a different set of letters.
- **Model B inserts and substitutes more than the conv baseline but misses fewer letters** (711 vs 819). The two make about as many letter errors in total (1,707 vs 1,709), and B's macro-F1 is slightly below conv's although its CER is lower.
- **Missing letters, not wrong ones, are the largest error.** Future context mostly fixes deletions: the streaming variant misses 1,099 letters, the bidirectional model 711.
- **Double letters are a CTC weak spot.** A letter that repeats its neighbor is missed 3.5× as often as other letters, because CTC needs a blank between the two copies: the signer must visibly reset the handshape.
- **Look-alike handshapes account for only about a quarter of substitutions**, led by R→U (crossed vs parallel fingers). E→O and I→Y are next; Q, X and U have the lowest F1.
- **Signers differ more than models.** CER varies eightfold across the 15 held-out signers, which is why every interval above resamples signers.

#### Augmentation ablation

**Setup.**
- Conv baseline, trained on a fixed random subset of 20,000 training clips for 30 epochs, seed 0, on Kaggle T4s. Each run takes about 4–5 minutes.
- Four modes: `none`, `spatial`, `temporal`, `combined`. Strengths are in [docs/augmentation.md](docs/augmentation.md): spatial is ±5° rotation, 0.95–1.05 scale and coordinate noise; temporal is 0.8–1.2× speed and up to 5% dropped frames.
- Commands: `scripts/kaggle_remaining.sh ablation`, then `scripts/summarize_runs.py` and `python -m fingercoach.evaluate` on the full validation split.
- Results: [results/augmentation-ablation.json](results/augmentation-ablation.json) (training) and [results/augmentation-val.json](results/augmentation-val.json) (full validation).

| Augmentation | Val CER [95% CI] | Exact | Letters-only CER | vs `none`, paired [95% CI] | Min val loss (epoch) | Final val / train loss |
|---|---|---|---|---|---|---|
| none | 9.16% [7.43, 10.81] | 33.5% | 10.88% | – | 0.390 (6) | 0.53 / 0.057 |
| spatial | 9.16% [7.46, 10.77] | 34.0% | 10.82% | 0.00 points [−0.12, +0.10] | 0.386 (6) | 0.52 / 0.061 |
| temporal | 8.17% [6.70, 9.61] | 37.6% | 9.75% | **−0.98 points [−1.31, −0.69]** | 0.357 (12) | 0.41 / 0.114 |
| **combined** | **8.13% [6.64, 9.57]** | **38.5%** | **9.57%** | **−1.03 points [−1.36, −0.70]** | 0.358 (11) | 0.41 / 0.117 |

- **Temporal augmentation is what helps.** It lowers CER by about 1 point (11% relative), in every signer resample. Spatial augmentation changes nothing, alone or on top of temporal: combined vs temporal is −0.04 points [−0.21, +0.14].
- **It works as a regularizer.** Without it, validation loss bottoms out at epoch 6 and then rises while training loss keeps falling. With it, the minimum moves to epoch 11–12 and the final validation loss is 0.41 instead of 0.53.
- **Spatial augmentation is probably redundant with preprocessing.** Coordinates are already wrist-centered and divided by palm size, which removes most of what small rotations and scalings vary. Its strengths are untuned, so this is a result for these settings only.
- **Caveats.** One training seed per mode, so the intervals cover signer variation but not run-to-run variation. Seeds 1 and 2 (`kaggle_remaining.sh seeds`) would measure that. The conv baseline on a 20k subset is a proxy. The gain carries over to model B: retrained with temporal augmentation (the final B), it improves by 0.48 points on validation and 0.57 on test. Model A was not retrained with augmentation.

#### Robustness: signing speed and camera frame rate

**Setup.**
- Command: `python -m fingercoach.robustness`. Results: [results/robustness-val.json](results/robustness-val.json) (A, B) and [results/robustness-val-B-temporal.json](results/robustness-val-B-temporal.json) (final B).
- Clips: 1,149 letters-only clips from the 8 scoring evaluation signers, so each model's frozen calibration stays out of sample. Same synthetic mistakes as in [Scoring results](#scoring-results).
- Speed: the landmark sequence is time-stretched (0.5× = signing twice as slowly).
- Frame rate: the clip is resampled to 15 or 24 fps, as a slower camera would deliver it, then back to 30 fps as the server does.
- Model A and model B (lr 1e-3) were trained without augmentation; the final B with temporal augmentation (0.8–1.2× speed, up to 5% dropped frames).

CER [95% CI] (signer bootstrap); in parentheses, word AUROC and the share of correct attempts with a red letter.

| Condition | Model A | Model B (lr 1e-3) | Model B, final (temporal augmentation) |
|---|---|---|---|
| original (30 fps, 7 frames per letter) | 5.42% [3.8, 7.7] (0.958, 4.4%) | 6.45% [4.5, 9.1] (0.955, 6.0%) | 6.05% [4.5, 8.3] (0.960, 5.0%) |
| speed 0.5× (14 frames per letter) | 7.93% [6.2, 10.3] (0.933, 9.1%) | 8.97% [6.5, 12.2] (0.941, 9.7%) | 7.11% [5.3, 9.7] (0.953, 7.0%) |
| speed 0.75× | 5.88% [4.4, 7.9] (0.954, 5.9%) | 6.45% [4.7, 8.8] (0.953, 7.4%) | 5.89% [4.5, 7.8] (0.960, 6.3%) |
| speed 1.25× | 7.07% [4.9, 10.3] (0.942, 5.1%) | 8.43% [5.7, 12.3] (0.935, 8.4%) | 7.27% [5.1, 10.4] (0.948, 5.6%) |
| speed 1.5× (4.7 frames per letter) | 8.80% [6.1, 12.8] (0.915, 7.0%) | 11.51% [7.9, 16.5] (0.908, 11.1%) | 9.85% [6.7, 14.2] (0.926, 6.8%) |
| camera 24 fps | 6.39% [4.3, 9.2] (0.955, 5.0%) | 7.17% [5.0, 10.0] (0.950, 6.4%) | 6.79% [5.1, 9.3] (0.958, 5.0%) |
| camera 15 fps | 7.32% [4.9, 10.4] (0.946, 6.1%) | 8.71% [6.2, 12.2] (0.942, 6.5%) | 8.18% [6.0, 11.3] (0.950, 5.7%) |

- **Slower signing is tolerated, faster signing is not.** Down to 0.75× CER barely moves. At 1.5× it rises by about 60% for A and 80% for B: with under 5 frames per letter, short letters fall between the stride-2 output steps.
- **Learners sign slowly, which is the easier direction.** But 0.5× still costs 2.5 points, so the speed range in training (FSboard signers are fluent) matters.
- **A 15 fps camera costs 1.9 (A) to 2.3 (B) points.** The app should ask for 30 fps; 24 fps is nearly free.
- **Scoring degrades more gently than recognition.** Word AUROC stays at 0.91 or above in every condition, against 0.71–0.82 for decode-and-compare.
- **Temporal augmentation makes model B more robust, most where it is needed.** The final B beats B without augmentation in every condition. The gain grows with the distortion: 0.4 points on original clips, 1.9 at 0.5× and 1.7 at 1.5×. At 0.5×, CER rises by only 1.1 points over its own original, against 2.5 without augmentation. Training saw only 0.8–1.2×.
- **On slow signing, the final B now matches or beats A** (0.5×: 7.11% vs 7.93%). A stays ahead on original clips and fast signing; 1.5× is still the weak spot of both. These comparisons are point estimates: the robustness script does not pair models.

**Does augmentation help here?** Same conditions, run on the ablation checkpoints (conv, 20k training clips, seed 0; see [Augmentation ablation](#augmentation-ablation)).
- Clips: all 2,349 letters-only validation clips from 15 signers, recognition only, since these runs have no calibration. CER is therefore not comparable with the A/B table above.
- Results: [results/robustness-augmentation-val.json](results/robustness-augmentation-val.json).

| Condition | none | temporal | combined |
|---|---|---|---|
| original | 10.88% | 9.75% | 9.57% |
| speed 0.5× | 16.76% | 14.85% | 13.84% |
| speed 0.75× | 11.68% | 10.43% | 10.05% |
| speed 1.25× | 13.19% | 11.47% | 11.28% |
| speed 1.5× | 16.42% | 13.93% | 13.42% |
| camera 24 fps | 11.97% | 10.66% | 10.42% |
| camera 15 fps | 13.93% | 12.27% | 11.72% |

- **Augmentation helps more as conditions get harder.** The gap between `none` and `combined` grows from 1.3 points on original clips to 2.9–3.0 points at 0.5× and 1.5×. Training only saw 0.8–1.2×, yet the benefit extends beyond that range.
- **The relative loss shrinks too.** At 1.5× CER rises by 51% without augmentation, and by 40% with combined augmentation.
- These are point estimates; each model's signer interval is about ±2 points, and the robustness script does not pair models. Model B confirms it: with temporal augmentation it is more robust in every condition (final B in the table above). Model A was not retrained with augmentation.

#### Train/deploy mismatch: HandLandmarker vs training landmarks

**Setup.**
- 300 validation clips of letters-only phrases, 20 from each of the 15 signers. Validation, not test, so the test split stays untouched.
- Each video is tracked as the web app tracks a webcam: MediaPipe HandLandmarker (Tasks API, the same float16 model, one hand), frames downscaled to 1280 px on the long side (a 720p webcam), then the server's own code (`frames_to_hands`, `normalize_clip`).
- Command: `python scripts/handlandmarker_check.py extract --clips 300` (about 85 minutes on a laptop CPU), then `compare`. Videos are deleted after tracking. Results: [results/handlandmarker-val.json](results/handlandmarker-val.json).
- **Pitfall.** Many Pixel videos are stored landscape with a rotation tag. OpenCV must apply it (`CAP_PROP_ORIENTATION_AUTO`); otherwise the hand is tracked sideways and the shape error is 1.6 palm lengths instead of 0.04.

| Comparison on the same videos | Result |
|---|---|
| Hand-shape error (landmarks 1–20 relative to the wrist, palm units, frames both trackers detected) | median 0.044, p90 0.12, p95 0.17; 8 of 300 clips above 0.2 |
| Frames with a hand, HandLandmarker / Holistic | median 1.03 (p5 0.99) |
| Mirroring decision (left-hand geometry) | same for 100% of clips |

- On the same videos, the web app's tracker gives almost the training landmarks: the typical error is 4% of a palm length.

**Effect on recognition and scoring.** Same videos, each model run on both landmark versions. Clips: the 160 from the 8 scoring evaluation signers, so the calibrations stay out of sample.

| Model | Landmarks | CER [95% CI] | Exact | Word AUROC | Letter F1 | Mean score, correct attempts | Correct attempts with a red letter |
|---|---|---|---|---|---|---|---|
| A | training (Holistic) | 7.19% [4.8, 9.6] | 50.6% | 0.925 | 0.894 | 78.2 | 8.7% |
| A | web app (HandLandmarker) | 7.19% [4.9, 9.4] | 49.4% | 0.933 | 0.900 | 79.1 | 8.7% |
| B (lr 1e-3) | training (Holistic) | 8.21% [5.1, 11.3] | 46.9% | 0.935 | 0.923 | 80.5 | 8.1% |
| B (lr 1e-3) | web app (HandLandmarker) | 7.45% [4.7, 9.9] | 48.8% | 0.938 | 0.929 | 81.4 | 8.7% |

- **Switching trackers costs nothing measurable.** CER, word AUROC and letter F1 move by less than the interval width, and not consistently in one direction.
- Model B here is the lr 1e-3 run without augmentation; the final B was not run on these clips.
- The webcam check covers what this does not: lighting, distance and camera angle of a real webcam.

#### Efficiency

Default architectures with random weights (latency does not depend on the weights) on a 2020 laptop CPU (Intel i5-1030NG7), 2 threads, median of 40 runs.
Command: `python scripts/benchmark.py --untrained`; results in [results/benchmark-untrained.json](results/benchmark-untrained.json).

| Model | Params | ONNX size | PyTorch, 3 / 6 / 12 s clip | ONNX Runtime, 3 / 6 / 12 s | Full scorer, 6 letters, 6 s clip |
|---|---|---|---|---|---|
| Conv baseline | 0.93M | 3.7 MB | 10 / 12 / 16 ms | 3 / 6 / 11 ms | 23 ms |
| Model A | 3.16M | 12.7 MB | 25 / 34 / 49 ms | 11 / 18 / 33 ms | 46 ms |
| Model B | 3.05M | 12.2 MB | 37 / 60 / 121 ms | 12 / 22 / 42 ms | 75 ms |
| Model B, streaming | 2.98M | 11.9 MB | 30 / 55 / 100 ms | 14 / 26 / 50 ms | 66 ms |

- The ONNX graphs match PyTorch to within 2e-6 for clips of 1 to 361 frames.
- ONNX Runtime is 2–3× faster than PyTorch. The GRU is the slowest on long clips because recurrence is sequential.
- Every model scores a clip in well under 0.2 s on this slow laptop.
- The earlier CPU latency above (conv 59–67 ms, model A 72–90 ms) was measured on another laptop with another setup, so the two sets of numbers are not directly comparable.

## Deployment

| | Online app | Local backup |
|---|---|---|
| Open | https://dennischow0403.github.io/fingercoach/ | `python -m server.app`, then http://localhost:8000 |
| Recognizer and scorer run | in the browser (ONNX Runtime Web, WebAssembly) | in the local Python server (PyTorch) |
| Sent over the network | nothing | hand landmarks, to localhost only |
| Recorded samples tab | 24 validation clips, hand landmarks only (`model/samples.json`, 2 MB) | the same 24 clips, from `data/processed/validation.npz` |

Both use the same front end ([web/](web/)), model A for scoring and model B's streaming variant for the live preview.

### Online app (GitHub Pages)

GitHub Pages only serves files, so the page does the server's work itself:
1. MediaPipe HandLandmarker tracks the hand, as in the local demo.
2. [web/engine.js](web/engine.js) runs the server's preprocessing and scorer, ported function by function from `data/preprocess.py`, `ctc.py`, `scoring/core.py`, `scoring/align.py`, `scoring/calibration.py` and `server/app.py`.
3. Model A (ONNX, 12.8 MB) scores the attempt, and streaming B (11.9 MB) gives the live preview. Both run with ONNX Runtime Web in a worker ([web/infer-worker.js](web/infer-worker.js)), so inference never blocks hand tracking.

**Checked against the server.** Command: `python scripts/web_parity.py` (needs Node; once: `cd tests/web && npm install`).
- Input: 200 letters-only validation clips, each turned into browser frames:
  - drawn into a 1280×720 video at a random size and place, mirrored for some clips;
  - 24 or 30 fps with timestamp jitter, and 5% of the frames without a hand.
- Each clip is scored against its label and two synthetic mistakes. Recorded-sample scoring, live previews and invalid inputs are included: 1,360 results with 16,744 letters.
- Every result matches the server: transcript, word score, letter statuses (all four kinds occur), "looks like" letters, aligned steps and replay times. Letter confidences differ by at most 6e-6 (ONNX Runtime vs PyTorch).
- The same comparison in headless Chrome, through the page's own worker and ONNX Runtime Web, matches on all 78 attempts tried.
- [tests/test_web_engine.py](tests/test_web_engine.py) runs a small synthetic version of the check.

**Speed.** In Chrome on an Apple M1 laptop, scoring an attempt takes 54 ms (median), 0.3 s at most. WebAssembly runs single-threaded here, because GitHub Pages cannot send the headers that threads need. The first visit downloads about 50 MB: the two models, ONNX Runtime and MediaPipe. Later visits load them from the browser cache.

**Rebuild and publish.**

```bash
python scripts/build_pages.py --samples --out ~/Personal_website/DennisChow0403.github.io/fingercoach   # exports and checks the ONNX models
cd ~/Personal_website/DennisChow0403.github.io && git add fingercoach && git commit -m "Update FingerCoach" && git push
```

`python scripts/build_pages.py` alone builds into `build/pages/`; try that with `python -m http.server -d build/pages 8001`.
`--samples` adds the recorded samples, and the published site has them. They are hand landmarks only (no video, no face) and derive from OpenFS, whose licence allows non-commercial research use; the site is a non-commercial course demo.

## Repository layout

```
scripts/inspect_fsboard.py   # FSboard shard inspector + integrity check (no TensorFlow needed)   [done]
scripts/check_openfs.py      # sanity checks for the OpenFS FSboard npz files                   [done]
scripts/kaggle_run.py        # run fingercoach.train on a free Kaggle T4                        [done]
scripts/kaggle_remaining.sh  # queue of the remaining Kaggle runs: model B, augmentation ablation [done]
scripts/handlandmarker_check.py  # web-app tracker (HandLandmarker) vs training landmarks: extract, compare  [done]
scripts/benchmark.py         # parameters, ONNX size, CPU latency of recognizers and scorer       [done]
scripts/webcam_check.py      # rescore webcam attempts recorded with server --record-dir          [done]
scripts/summarize_runs.py    # table of training runs by augmentation mode, paired with "none" by seed  [done]
scripts/deploy_space.py      # assemble and push the Hugging Face Space (deploy/huggingface/)     [done]
scripts/build_pages.py       # the static site (GitHub Pages): ONNX models + web app, scored in the browser  [done]
scripts/web_parity.py        # checks web/engine.js against the server, field by field          [done]
fingercoach/
  data/preprocess.py         #   stage 1 normalize_clip + stage 2 featurize (training and server)   [done]
  data/fsboard.py            #   FSboard metadata, OpenFS reader, processed-split I/O, vocab       [done]
  data/build.py              #   python -m fingercoach.data.build -> data/processed/                [done]
  data/augment.py            #   four augmentation modes; stretch() for speed changes, owner Shining   [done]
  data/dataset.py            #   CTCDataset, length-bucketed batches, padding                      [done]
  models/base.py, conv.py    #   CTCModel interface + conv-only baseline ("conv")                  [done]
  models/conformer.py        #   model A "conformer" (Conformer-lite, rotary positions)          [done]
  models/bigru.py            #   model B "bigru" (BiGRU) and its streaming variant                [done]
  ctc.py, metrics.py         #   greedy decoding; CER (corpus and per clip), exact match          [done]
  evaluate.py                #   python -m fingercoach.evaluate: full split, signer bootstrap CIs, paired comparison  [done]
  robustness.py              #   python -m fingercoach.robustness: CER and scoring vs signing speed and camera fps  [done]
  error_analysis.py, plots.py #  per-letter P/R/F1, confusion matrix figure, look-alikes, double letters, signers  [done]
  export.py                  #   ONNX export, checked against ONNX Runtime                         [done]
  train.py                   #   python -m fingercoach.train                                       [done]
  scoring/core.py            #   letter tests, word features, score(), Scorer, quality gate        [done]
  scoring/align.py           #   Viterbi forced alignment, letter replay windows                   [done]
  scoring/calibration.py     #   logistic calibrator; AUROC, AUPRC, EER, ECE, Brier                [done]
  scoring/negatives.py       #   synthetic wrong attempts with ground-truth error positions        [done]
  scoring/evaluate.py        #   python -m fingercoach.scoring.evaluate (validation; test with a frozen calibration)  [done]
tests/                       # pytest unit tests                                                  [done for the above]
server/app.py                # FastAPI app: POST /api/score, recorded samples, attempt recording (python -m server.app)  [prototype]
web/                         # front end with MediaPipe Tasks JS (index.html, app.js); engine.js and
                             #   infer-worker.js score in the browser on the static site          [done]
tests/web/                   # Node runner for scripts/web_parity.py (onnxruntime-node)
notebooks/                   # Kaggle notebooks (planned)
```

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# FSboard is public: single files download without a Kaggle login.
python -c "import kagglehub; print(kagglehub.dataset_download('googleai/fsboard', path='daun_v3/metadata/daun_v3-test.json'))"   # 9 MB
python -c "import kagglehub; print(kagglehub.dataset_download('googleai/fsboard', path='daun_v3/landmarks/daun_v3-validation.arrow-00006-of-00020'))"   # 0.4 GB
python scripts/inspect_fsboard.py <path printed above> --show 1   # shows the corruption

# OpenFS re-extracted FSboard hand landmarks (5.9 GB)
pip install gdown
mkdir -p data/openfs && gdown 1M6jOtBfsoyGdhP4--8qimGA2BVqhwtTa -O data/openfs/fingerspelling_fsboard_raw.zip
unzip data/openfs/fingerspelling_fsboard_raw.zip -d data/openfs/ -x "__MACOSX/*"   # 7.0 GB unzipped

# Sanity-check it. Takes about 3 minutes and 1.4 GB of RAM.
# --metadata-dir: FSboard root holding daun_v3/metadata and dmk_v3/metadata (download the JSONs with kagglehub as above)
# --shards: optional, FSboard v13 landmark shards to compare against Google's landmarks 0-6
python scripts/check_openfs.py --openfs-dir data/openfs/fingerspelling_fsboard_raw \
    --metadata-dir <fsboard root> --shards <shard> ... --plot hands.png
```

Build the processed splits. This takes about 6 minutes and writes `data/processed/{train,validation,test}.npz` plus `vocab.json`.
Loading the OpenFS train file needs about 8 GB of RAM (its right-hand array alone is 4.85 GB).
On a smaller machine, build only `--splits validation test` (about 1 minute): that is all evaluation, the robustness checks and the demo need.

```bash
python -m fingercoach.data.build --openfs-dir data/openfs/fingerspelling_fsboard_raw \
    --metadata-dir <fsboard root> --out data/processed
python -m pytest tests
```

```python
from fingercoach.data import fsboard, preprocess
train = fsboard.ProcessedSplit("data/processed/train.npz")   # loads in ~1.5 s
clip = train[0]                                   # landmarks [T,21,2], times, source_frames, label, clip, signer, hand
x = preprocess.featurize(clip["landmarks"])      # [T, 84] model input (apply augmentation before this)
tokens = fsboard.load_vocab("data/processed/vocab.json")   # 60 tokens, CTC blank = 0
y = fsboard.encode(clip["label"], tokens)
```

Train:

```bash
# Local sanity check on CPU: 100 training clips should reach a CER near 0
# (it reaches 0.003 after 30 epochs, ~4 s per epoch single-threaded).
OMP_NUM_THREADS=1 python -m fingercoach.train --out runs/overfit100 --overfit 100 --epochs 150 \
    --max-frames 4000 --eval-every 10

# On a free Kaggle T4. This uses the weekly GPU quota (30 h; check with `kaggle quota`).
# Outputs are downloaded to runs/kaggle/<name>/.
python scripts/kaggle_run.py conv-baseline --wait -- --model conv --epochs 30
```

On BlueHive A100s (Daiming's account).
- BlueHive accepts only password + Duo logins, so open an SSH master connection once in your own terminal.
- The processed data lives in `/scratch/dzhou9/fingercoach/data/processed`.
- Non-interactive shells there do not load modules, hence the full path to `sbatch`.

```bash
ssh -M -S ~/.ssh/cm-bluehive -fN dzhou9@bluehive3.circ.rochester.edu
scripts/bluehive_sync.sh                       # copy the code to ~/fingercoach
ssh -S ~/.ssh/cm-bluehive dzhou9@bluehive3.circ.rochester.edu 'cd ~/fingercoach &&
    /sfw/rhel9-x86_64/slurm/24.05.0.b1/bin/sbatch -J conv-a100 scripts/slurm/train.sbatch conv-a100 --model conv --epochs 8'
```

Results are written to `/scratch/dzhou9/fingercoach/runs/<name>/`, and logs to `~/fingercoach/logs/`.

Evaluate and run the local demo:

```bash
# Model A on a Kaggle T4: about 42 minutes (83 s per epoch)
python scripts/kaggle_run.py conformer-30ep --wait -- --model conformer --epochs 30

# Recognition on the full validation split with signer bootstrap CIs and a paired comparison (CPU, ~20 min)
python -m fingercoach.evaluate --checkpoint conv=runs/kaggle/conv-30ep/run/best.pt \
    --checkpoint conformer=runs/kaggle/conformer-30ep/run/best.pt --out results/recognition-val.json

# Scoring: fits the temperature, word-score calibrator and letter threshold on half of the
# validation signers and reports on the other half (CPU, ~5 min)
python -m fingercoach.scoring.evaluate --checkpoint runs/kaggle/conformer-30ep/run/best.pt \
    --out runs/kaggle/conformer-30ep/scoring
python scripts/fetch_web_assets.py   # optional, once: MediaPipe copies in web/vendor/, so the demo runs offline
python -m server.app        # open http://localhost:8000 in Chrome or Safari
```

### Remaining experiments (runbook)

Run these in order.
Step 1 needs a Kaggle account that can read the processed dataset (see [Getting the processed data](#getting-the-processed-data-team)); the rest runs on a laptop CPU.

```bash
# 1. GPU runs on Kaggle, about 3 GPU-hours: model B, its streaming variant, augmentation ablation (seed 0)
export KAGGLE_USERNAME=<you>
scripts/kaggle_remaining.sh all          # add --dataset <you>/<slug> to use your own copy of data/processed
scripts/kaggle_remaining.sh seeds        # seeds 1 and 2, if an augmentation mode looks better

# 2. scoring for model B: fits temperature, calibrator and letter threshold on half the validation signers
python -m fingercoach.scoring.evaluate --checkpoint runs/kaggle/bigru-30ep-lr1e-3/run/best.pt \
    --out runs/kaggle/bigru-30ep-lr1e-3/scoring

# 3. recognition: conv, A, B and B streaming on the full validation split, paired signer bootstrap
python -m fingercoach.evaluate --checkpoint conv=runs/kaggle/conv-30ep/run/best.pt \
    --checkpoint A=runs/kaggle/conformer-30ep/run/best.pt --checkpoint B=runs/kaggle/bigru-30ep-lr1e-3/run/best.pt \
    --checkpoint B-stream=runs/kaggle/bigru-stream-30ep-lr1e-3/run/best.pt --out results/recognition-val.json

# 3b. augmentation ablation: training summary, then the seed-0 checkpoints on the full validation split
python scripts/summarize_runs.py "runs/kaggle/aug-*" --out results/augmentation-ablation.json
python -m fingercoach.evaluate --checkpoint none=runs/kaggle/aug-none-s0/run/best.pt \
    --checkpoint spatial=runs/kaggle/aug-spatial-s0/run/best.pt \
    --checkpoint temporal=runs/kaggle/aug-temporal-s0/run/best.pt \
    --checkpoint combined=runs/kaggle/aug-combined-s0/run/best.pt --out results/augmentation-val.json

# 3c. error analysis per model: per-letter P/R/F1, confusion matrix, look-alike pairs, double letters, signers
python -m fingercoach.error_analysis --predictions results/recognition-val.predictions.csv --model B \
    --out results/errors-val-B.json --plot results/confusion-val-B.png       # repeat with --model A

# 4. robustness: signing speed 0.5-1.5x, camera at 15 and 24 fps (letters-only phrases, evaluation signers)
python -m fingercoach.robustness --run A=runs/kaggle/conformer-30ep --run B=runs/kaggle/bigru-30ep-lr1e-3 \
    --out results/robustness-val.json

# 5. train/deploy mismatch: 300 validation clips re-tracked with HandLandmarker (about 1.5 h on a laptop CPU)
python scripts/handlandmarker_check.py extract --clips 300
python scripts/handlandmarker_check.py compare --run A=runs/kaggle/conformer-30ep \
    --run B=runs/kaggle/bigru-30ep-lr1e-3 --out results/handlandmarker-val.json

# 6. efficiency: parameters, ONNX size, CPU latency
python scripts/benchmark.py --checkpoint A=runs/kaggle/conformer-30ep/run/best.pt \
    --checkpoint B=runs/kaggle/bigru-30ep-lr1e-3/run/best.pt --out results/benchmark.json

# 7. webcam sanity check: spell a few dozen words, some with a deliberate mistake, then rescore
python -m server.app --record-dir data/webcam
python scripts/webcam_check.py --run A=runs/kaggle/conformer-30ep --run B=runs/kaggle/bigru-30ep-lr1e-3 \
    --out results/webcam-check.json

# 8. deploy (server/README.md)
python scripts/deploy_space.py --run runs/kaggle/<chosen run> --space <user>/fingercoach --push

# 9. final report, once: test split with the chosen models and their frozen validation calibration
python -m fingercoach.evaluate --split test --final --checkpoint conv=runs/kaggle/conv-30ep/run/best.pt \
    --checkpoint A=runs/kaggle/conformer-30ep/run/best.pt --checkpoint B-noaug=runs/kaggle/bigru-30ep-lr1e-3/run/best.pt \
    --checkpoint B=runs/kaggle/bigru-30ep-lr1e-3-temporal/run/best.pt \
    --checkpoint B-stream=runs/kaggle/bigru-stream-30ep-lr1e-3/run/best.pt --out results/recognition-test.json
for run in conformer-30ep bigru-30ep-lr1e-3-temporal; do   # copied to results/scoring-test-{A,B}.json
  python -m fingercoach.scoring.evaluate --split test --final --checkpoint runs/kaggle/$run/run/best.pt \
      --calibration runs/kaggle/$run/scoring/calibration.json --out runs/kaggle/$run/scoring-test
done
```

`results/*.json` summaries are committed. Per-clip predictions (`*.predictions.csv`) are not.
The final runs are committed under `runs/kaggle/` (`runs/` is gitignored, so they were added with `git add -f`):
- `conformer-30ep/` (model A) and `conv-30ep/` (conv baseline).
- `bigru-30ep-lr1e-3-temporal/` (model B, final), `bigru-30ep-lr1e-3/` (model B without augmentation, used in the analyses above) and `bigru-stream-30ep-lr1e-3/` (streaming B, the demo's live preview).
- Each has `run/best.pt` (weights, with the model config and alphabet), `run/config.json`, `run/metrics.jsonl` (per-epoch curves), `run/val_report.json`, `scoring/calibration.json` and `scoring/report.json`.
- `last.pt`, logs and other runs stay local.

The demo defaults to `runs/kaggle/conformer-30ep/`, so it runs from a fresh clone. For the presentation setup (model A scoring, live preview from streaming B, no internet needed):

```bash
python scripts/fetch_web_assets.py     # once, with internet
python -m server.app --preview-checkpoint runs/kaggle/bigru-stream-30ep-lr1e-3/run/best.pt
```

Pass another model with `--checkpoint` and `--calibration`; see [server/README.md](server/README.md) for options and the API.

Build results:

| | train | validation | test |
|---|---|---|---|
| clips kept | 125,061 | 12,015 | 12,521 |
| dropped | 497 sensitive, 575 too short for CTC, 1 too slow | – | – |
| signing hand labelled left by MediaPipe | 16.0% | 7.6% | 0.07% |
| mirrored (decided by hand shape) | 15.9% | 7.5% | 0.02% |
| label overridden by hand shape | 327 | 18 | 8 |
| clips that still look left-handed after mirroring (ambiguous shape) | 89 (0.07%) | 11 (0.09%) | 1 (0.01%) |
| frames per clip (median) | 171 | 145 | 161 |
| frames per character (median) | 7.9 | 8.6 | 9.5 |

Train is 44% MacKenzie phrases (`dpan-mackenzie`) and 56% addresses, URLs, phone numbers and names.
The vocabulary has 59 characters: lowercase letters, digits, space and punctuation.

Do **not** run OpenFS's `scripts/download/download_data_train.sh` as is.
In the "Raw FSboard" step it moves the npz files into `data/fingerspelling_fsboard` and then runs `rm -r data/fingerspelling_fsboard`, which deletes them.
If gdown is rate-limited, download the zip manually from their [Drive folder](https://drive.google.com/drive/folders/1NB5wVgeTmoZIGjq58ueejj80mFmtebSg).

FSboard itself can also be attached as a notebook input; it then appears under `/kaggle/input/fsboard/`.
Never download the whole of FSboard: it is 1.45 TB.

### Getting the processed data (team)

The processed splits are **not** in git. They live in a private Kaggle dataset, [`daimingzhou/mediapipe-processed`](https://www.kaggle.com/datasets/daimingzhou/mediapipe-processed) (title: MediaPipe_processed).
Ask Daiming to add you as a collaborator.

- **In a Kaggle notebook:** Add Input → Datasets → MediaPipe_processed. The files then appear under `/kaggle/input/mediapipe-processed/`.
- **Locally:**
  ```bash
  kaggle datasets download daimingzhou/mediapipe-processed -p data/processed --unzip
  ```
- **Publishing a new version** after preprocessing changes: rebuild, then run
  ```bash
  kaggle datasets version -p data/processed -m "<git commit>: <what changed>"
  ```
  `data/processed/dataset-metadata.json` holds the dataset's id and description.

**Kaggle CLI credentials.** Kaggle CLI 2.x does not read new `KGAT_…` API tokens from `kaggle.json`.
Either save the token as `~/.kaggle/access_token` (`chmod 600`), or run `export KAGGLE_API_TOKEN=…`, or use `kaggle auth login`.
Keep tokens outside the repository. `.kaggle/`, `kaggle.json` and `access_token` are gitignored as a safety net.

The dataset is derived from OpenFS (non-commercial research only) and FSboard (CC BY 4.0). Keep it private and do not redistribute.

## Team

Split rationale: **Daiming owns the path from landmarks to scores. Shining owns everything that touches MediaPipe or the user** (video re-extraction, browser capture, serving).
Each person also builds one model.

| Workstream | Daiming | Shining |
|---|---|---|
| Data | OpenFS npz loader and sanity checks, fps recovery, `preprocess.py`, filtering | FSboard metadata (word lists, fps per clip), HandLandmarker re-extraction of a test subset, measuring the Holistic-vs-HandLandmarker mismatch |
| Training | training loop, CTC loss and decoding, CER/accuracy evaluation | augmentation module |
| Model | **A**: Conv1D + Transformer | **B**: BiGRU, plus the unidirectional streaming variant |
| Scoring | letter/word scores, forced alignment, calibration | review; integration into the API |
| Evaluation | synthetic-negative AUROC and letter metrics, confusion analysis | robustness tests (speed, fps, HandLandmarker mismatch), small webcam sanity check, latency benchmarks |
| App | agree on the API contract | browser capture and UI, FastAPI backend, ONNX export, Gradio fallback |
| Report | data, model A, scoring | model B, deployment, UX |

Interfaces, so that work can proceed in parallel:

- **Preprocessing:**
  - `preprocess.normalize_clip(hands, fps, hand=None) -> Clip` (landmarks `[T,21,2]`, times, source_frames, hand, mirrored, scale);
  - `preprocess.featurize(landmarks) -> [T, 84]`.
- **Augmentation** (Shining): `augment(landmarks [T,21,2], times [T], rng) -> (landmarks, times)`. It runs between the two preprocessing stages and must never mirror.
- **Model:**
  - Subclass `models.base.CTCModel` and register the class in `models/__init__.py`.
  - The forward pass is `forward(features [B,T,84], lengths [B]) -> (log_probs [B,T',60], out_lengths [B])`: log-softmax with blank = 0, tokens from `vocab.json`. Call `self.normalize(features, lengths)` first.
  - Train it with `python -m fingercoach.train --model <name> --model-args '{...}'`.
- **Scoring:**
  - `scoring.score(log_probs, target, tokens, step_times, calibrator) -> {score, ok, reason, decoded, features, letters: [{char, conf, status, looks_like, sub_margin, del_margin, steps, t_start, t_end}]}`.
  - `scoring.Scorer(...)(landmarks, times, target)` runs the model first.
- **API:** `POST /api/score` with the target and per-frame landmarks in video pixels. The JSON schema is in [server/README.md](server/README.md).

Workflow: one branch per feature, with pull requests reviewed by the other person.
Kaggle notebooks are committed to `notebooks/`.
Experiment results go into a shared CSV under `results/`.

## Course requirements

These come from the DS 5660 Final Project Instruction (local copy is gitignored).

- **Compute.** The project must be feasible with free or limited cloud resources.
  - Our design fits this: MediaPipe is a frozen feature extractor, the models are compact (about 3M parameters on 84 features per frame), and inference runs on CPU.
  - We train on free Kaggle GPUs (30 GPU-hours per week per account). Measured: the conv baseline takes about 50 s per full-train epoch on a T4, after a slower first epoch of 400 s. An 8-epoch run used 0.25 GPU-hours, so a 30-epoch run is about half an hour.
  - Daiming also has access to A100s on the University of Rochester BlueHive cluster (SLURM). We use them to run experiments in parallel, never as a requirement: everything stays runnable on Kaggle.
- **Data.** We use a public dataset with documented provenance, license, splits, leakage, class balance and bias. We do not build our own dataset: the self-recorded webcam clips are only a small deployment sanity check of a few dozen words.
- **Individual accountability.** Each student needs an identifiable technical contribution (a model, experiments or evaluation), not only the website or the report. Reports (`FirstName_LastName_VUID_Report.md`) and videos (`FirstName_LastName_VUID_Video.mp4`, 3–8 minutes) are individual and must differ.
- **Deployment.** We need a working URL with real model inference and a local runnable backup. Browser camera access requires HTTPS. We chose a static page with in-browser ONNX inference on GitHub Pages, https://dennischow0403.github.io/fingercoach/; the local server is the backup. See [Deployment](#deployment).
- **Gen-AI use** must be explained in both the report and the video. Log it as you go in [docs/genai_log.md](docs/genai_log.md).

## Milestones

| Dates (2026) | Milestone | Daiming | Shining |
|---|---|---|---|
| Sep 29 – Oct 4 | Data ready (done) | dataset inspection, OpenFS checks, preprocessing, Kaggle dataset | |
| Oct 5 – Oct 11 | Training harness | dataset, CTC training loop, metrics, conv baseline, Kaggle timing run | augmentation module, word lists, webcam capture prototype |
| Oct 12 – **Oct 20** | **Proposal (PDF) due Oct 20** | model A v1; proposal sections on data, model and compute | model B v1; proposal sections on users, evaluation and deployment |
| Oct 21 – Nov 8 | Scoring and end-to-end demo | scoring module, synthetic-negative evaluation | FastAPI or ONNX app end to end, HandLandmarker mismatch measurement |
| Nov 9 – Nov 29 | Full experiments | full-data training, ablations, error analysis (A) | streaming variant, robustness tests, error analysis (B), online deployment |
| Nov 30 – **Dec 10** | **Poster/report due Dec 10** | shared | shared |
| Dec 11 – **Dec 15** | **Final submission due Dec 15**: URL, individual report, individual video | own report and video | own report and video |

## Responsible use

- Faces are **not blurred** in FSboard. Blur any face before showing frames in slides, the report or the demo. Never try to re-identify signers, and never generate content from their likeness.
- Do not overstate the impact: this is a practice aid, and fingerspelling is a small part of ASL.
- The app sends landmarks only, never video.
- Exclude `sensitiveContent` phrases. If possible, have Deaf users or ASL instructors test the app.

## References

- M. Georg et al. *FSboard: Over 3 million characters of ASL fingerspelling collected via smartphones.* arXiv:2407.15806, 2024.
- J. Cha, J. Kim, H.-M. Park. *OpenFS: Multi-Hand-Capable Fingerspelling Recognition with Implicit Signing-Hand Detection and Frame-Wise Letter-Conditioned Synthesis.* CVPR 2026 ([arXiv:2602.22949](https://arxiv.org/abs/2602.22949), [code](https://github.com/AIRC-KETI/OpenFS)).
- Google – American Sign Language Fingerspelling Recognition, Kaggle competition, 2023.
- S. Witt and S. Young. *Phone-level pronunciation scoring and assessment for interactive language learning.* Speech Communication, 2000 (GOP).
- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
