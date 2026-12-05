# FingerCoach: Real-Time Feedback for ASL Fingerspelling Practice

DS 5660 final project · Shining & Daiming

Pick a word, fingerspell it to your webcam, and get an overall score plus the letters that were unclear.
FingerCoach is a **practice aid** for ASL learners (students, hearing parents of deaf children, beginners).
It is not a sign-language translator, and fingerspelling is only one small part of ASL.

## Status (2026-11-11)

- [x] Inspected the FSboard dataset (v13): layout, metadata, two landmark shards
- [x] Found that the **FSboard v13 landmark files are corrupted** (confirmed by a Kaggle discussion and by the OpenFS authors), see [Known issue](#known-issue-fsboard-v13-landmarks)
- [x] Downloaded the OpenFS re-extracted FSboard hand landmarks and sanity-checked them: all checks pass (see [Data plan](#data-plan))
- [x] Preprocessing implemented and run on all splits: `data/processed/` holds 125,061 / 12,015 / 12,521 clips (train / val / test), 2.5 GB in total
- [x] Training harness. Overfit check: 100 clips reach CER 0 on CPU.
- [x] Conv baseline on a free Kaggle T4, full train, 8 epochs: **val CER 6.5%**, exact match 46.4% (3,000-clip val subset). About 50 s per epoch; the whole run used 0.25 GPU-hours (see [Results so far](#results-so-far)).
- [x] Augmentation module with four modes (Shining); the ablation runs are still to do.
- [x] Scoring module: word score, per-letter feedback, forced alignment, calibration. On held-out validation signers with synthetic mistakes it reaches word-level AUROC 0.95 (decode-and-compare baseline 0.78) and letter localization F1 0.95 (baseline 0.78); see [Scoring results](#scoring-results).
- [x] Local demo prototype ([server/](server/), [web/](web/)): webcam practice with MediaPipe in the browser, plus recorded validation samples. Run `python -m server.app` and open http://localhost:8000.
- [x] Model A (Conformer-lite, 3.2M parameters), 30 epochs on a Kaggle T4 (42 min). On the full validation split: **CER 4.25%** [3.19, 5.35], against 6.10% for the conv baseline trained the same way. The paired difference, −1.86 points [−2.20, −1.55], favours model A in every signer bootstrap sample. See [Results so far](#results-so-far). The demo now uses model A.
- [ ] Model B, augmentation ablation, webcam sanity check, online deployment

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
   - **Mismatch measurement:** run MediaPipe HandLandmarker (the model the web app uses) on a few hundred official test clips and compare with the Holistic landmarks. Also evaluate the model on these clips.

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
| **A** | Conv1D + Transformer encoder (Conformer-lite, 4–6 blocks, d = 192) |
| **B** | Conv1D front end + 3-layer BiGRU, plus a unidirectional variant for live preview |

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
| Robustness | CER and AUROC versus signing speed (0.5–1.5×), frame rate (15 vs 30), a few hundred test clips re-extracted with HandLandmarker, a small self-recorded webcam sanity check |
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

Validation results use a random subset of 3,000 validation clips (seed 0). Validation and test signers are disjoint from train, and no val/test phrase occurs in train. The test split has not been used yet.

| Model | Params | Training | Val CER | Val exact | Letters-only CER | Time / epoch |
|---|---|---|---|---|---|---|
| Conv baseline (`conv`, defaults) | 0.93M | full train, 8 epochs, Kaggle T4 | 6.5% | 46.4% | 6.8% | ~50 s (first epoch 400 s) |
| same, rerun | 0.93M | full train, 8 epochs, BlueHive A100 40GB | 6.5% | 46.7% | 7.1% | 13 s (first epoch 18 s) |
| Conv baseline | 0.93M | full train, 30 epochs, Kaggle T4 | 5.95% | 49.7% | 6.4% | 40 s |
| **Model A** (`conformer`, defaults) | 3.16M | full train, 30 epochs, Kaggle T4 | **4.18%** | **63.3%** | **5.4%** | 83 s (1.4 GB GPU memory) |

The T4 and A100 runs agree to within GPU nondeterminism. Each used about 0.56 GB of GPU memory.
All runs use the same recipe (AdamW, lr 2e-3, cosine, no augmentation).
Both 30-epoch runs overfit in loss: validation loss bottoms out around epoch 14–20 and then rises while CER keeps improving slowly. Augmentation should help here.

**Full validation split.** Command: `python -m fingercoach.evaluate`.
- 12,015 clips from 15 signers.
- 95% intervals come from 2,000 signer bootstrap resamples.
- The paired difference is computed on the same resamples, so it removes the large between-signer variation.

| Model | CER [95% CI] | Exact match | Letters-only CER [95% CI] |
|---|---|---|---|
| Conv baseline, 8 epochs | 6.52% [5.20, 7.81] | 46.5% | 8.10% [6.29, 9.83] |
| Conv baseline, 30 epochs | 6.10% [4.89, 7.30] | 48.9% | 7.56% [5.87, 9.24] |
| **Model A, 30 epochs** | **4.25% [3.19, 5.35]** | **62.3%** | **6.30% [4.69, 7.92]** |

| Paired comparison | CER difference [95% CI] | Bootstrap samples where the second model is better |
|---|---|---|
| conv 8 epochs vs conv 30 epochs | −0.42 points [−0.59, −0.22] | 100% |
| conv 30 epochs vs model A | −1.86 points [−2.20, −1.55] | 100% |

**What the numbers say.**
- **Letters-only phrases are harder.** Names and places have a higher CER than the full split, which includes digits and URLs. These are the phrases the app is used for.
- **Comparison with published results.** OpenFS reports 93.7% letter accuracy (6.3% CER) on the FSboard test set with 8.8M parameters. Model A's 4.25% is on validation, so it is not directly comparable; the test split is still untouched.
- **CPU latency** (2 threads, laptop, one clip of 3–12 s): conv 59–67 ms, model A 72–90 ms.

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

- **Better recognition mostly helps word-level detection.** Detecting an extra letter improves the most, from 0.80 to 0.88. Letter localization stays at F1 0.92–0.95; these differences of about 0.02 have no confidence interval yet.
- **Temperature scaling.**
  - It cuts the likelihood loss on the true labels by about 40%: 0.557 → 0.346 per character for model A. For model A, correct attempts with a red letter drop from 5.8% to 4.4%, and ECE improves slightly.
  - Ranking metrics hardly change. The letter threshold is re-tuned on the same signers, and per-letter AUROC stays at 0.994.
- **The baseline improves with the recognizer but stays clearly behind.** Its letter F1 rises from 0.78 to 0.85, and its rate of red letters on correct attempts falls from 31% to 23%.

## Repository layout

```
scripts/inspect_fsboard.py   # FSboard shard inspector + integrity check (no TensorFlow needed)   [done]
scripts/check_openfs.py      # sanity checks for the OpenFS FSboard npz files                   [done]
scripts/kaggle_run.py        # run fingercoach.train on a free Kaggle T4                        [done]
fingercoach/
  data/preprocess.py         #   stage 1 normalize_clip + stage 2 featurize (training and server)   [done]
  data/fsboard.py            #   FSboard metadata, OpenFS reader, processed-split I/O, vocab       [done]
  data/build.py              #   python -m fingercoach.data.build -> data/processed/                [done]
  data/augment.py            #   augment(landmarks, times, rng), owner Shining                    (four configurable modes)
  data/dataset.py            #   CTCDataset, length-bucketed batches, padding                      [done]
  models/base.py, conv.py    #   CTCModel interface + conv-only baseline ("conv")                  [done]
  models/conformer.py        #   model A "conformer" (Conformer-lite, rotary positions)          [done]
  models/                    #   model B "bigru"                                                  (planned)
  ctc.py, metrics.py         #   greedy decoding; CER (corpus and per clip), exact match          [done]
  evaluate.py                #   python -m fingercoach.evaluate: full split, signer bootstrap CIs, paired comparison  [done]
  train.py                   #   python -m fingercoach.train                                       [done]
  scoring/core.py            #   letter tests, word features, score(), Scorer, quality gate        [done]
  scoring/align.py           #   Viterbi forced alignment, letter replay windows                   [done]
  scoring/calibration.py     #   logistic calibrator; AUROC, AUPRC, EER, ECE, Brier                [done]
  scoring/negatives.py       #   synthetic wrong attempts with ground-truth error positions        [done]
  scoring/evaluate.py        #   python -m fingercoach.scoring.evaluate (validation only)          [done]
tests/                       # pytest unit tests                                                  [done for the above]
server/app.py                # FastAPI app: POST /api/score, recorded samples (python -m server.app)  [prototype]
web/                         # static front end with MediaPipe Tasks JS (index.html, app.js)  [prototype]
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

Build the processed splits. This takes about 6 minutes and 1.3 GB of RAM, and writes `data/processed/{train,validation,test}.npz` plus `vocab.json`:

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
python -m server.app        # open http://localhost:8000 in Chrome or Safari
```

`results/*.json` summaries are committed. Per-clip predictions (`*.predictions.csv`) are not.
The two 30-epoch runs are committed under `runs/kaggle/` (`runs/` is gitignored, so they were added with `git add -f`):
- `conformer-30ep/` (model A) and `conv-30ep/` (conv baseline).
- Each has `run/best.pt` (weights, with the model config and alphabet), `run/config.json`, `run/metrics.jsonl` (per-epoch curves), `run/val_report.json`, `scoring/calibration.json` and `scoring/report.json`.
- `last.pt`, logs and other runs stay local.

The demo defaults to `runs/kaggle/conformer-30ep/`, so it runs from a fresh clone.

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
- **Deployment.** We need a working URL with real model inference and a local runnable backup. Browser camera access requires HTTPS, so we will use Hugging Face Spaces (free CPU) or a static page with in-browser ONNX inference.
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
