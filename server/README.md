# FingerCoach server

A FastAPI app ([app.py](app.py)) that serves the front end in [`web/`](../web) and scores fingerspelling attempts.

The online app needs no server: it runs the same pipeline in the browser (see [Deployment](../README.md#deployment)). This server is the local backup.

**Pipeline.**
1. The browser runs MediaPipe HandLandmarker (Tasks JS) on the webcam. It is loaded from `web/vendor/` if `scripts/fetch_web_assets.py` has put local copies there, otherwise from the CDNs.
2. The browser sends **hand landmarks only** to the server.
3. The server scores them:
   - the preprocessing used in training: `preprocess.normalize_clip` and `featurize`;
   - the CTC recognizer;
   - the practice-mode scorer (`fingercoach.scoring`).

## Run locally

From the repository root:

```bash
pip install -r requirements.txt
python scripts/fetch_web_assets.py        # optional, once: MediaPipe in web/vendor/ (26 MB), so the demo needs no internet
python -m server.app                      # http://localhost:8000
```

**Defaults.**
- Checkpoint: `runs/kaggle/conformer-30ep/run/best.pt` (model A)
- Calibration: `runs/kaggle/conformer-30ep/scoring/calibration.json`, written by `python -m fingercoach.scoring.evaluate`; it also holds the temperature and letter thresholds
- Samples: `data/processed/validation.npz`
- Override with `--checkpoint`, `--calibration`, `--data`, `--host` and `--port` (default 8000, or `$PORT`).

**Other options.**
- `--export-samples PATH` writes the 24 recorded samples to a small npz (landmarks only, about 0.1 MB) and exits; `--samples PATH` loads them instead of the validation split. The Hugging Face Space uses this, so it does not need the dataset.
- `--preview-checkpoint PATH` turns on the live preview: while recording, the page sends the frames so far to `POST /api/preview` every 0.5 s and shows the greedy transcript of this model (meant for model B's causal streaming variant). Off by default.
- `--record-dir DIR` saves every webcam attempt as `DIR/<time>-<target>-<id>.json`: the target, the landmarks of every frame and the result. This is the input of the webcam sanity check (`scripts/webcam_check.py`). Landmarks only, never video, and off by default.

**Startup.**
- Without a calibration file, letters are still scored, but the word score is `null`.
- Without `validation.npz`, the "Recorded samples" tab is empty.
- Startup takes a few seconds: it loads the validation split and picks 24 short names and places. 18 of them are clips the model reads correctly, and 6 are clips it misreads.

**Browser and network.**
- The camera needs a secure context. `http://localhost` qualifies; a LAN address such as `http://192.168.x.x` does not.
- The hand tracker (about 8 MB of WebAssembly and model files) downloads from jsDelivr and Google Cloud Storage on first use, so the browser needs internet access.

## API

### `POST /api/score`

Score one webcam attempt.

```json
{
  "target": "hello",
  "frames": [
    {"t": 0.000, "landmarks": [[812.4, 455.1], ...21 points...], "handedness": "Right"},
    {"t": 0.033, "landmarks": null, "handedness": null}
  ]
}
```

- **`target`**: letters a–z and single spaces, at most 30 characters. It is lower-cased and trimmed; anything else returns 400.
- **`frames`**: every processed video frame, including frames without a hand (`landmarks: null`). At most 3,600 frames.
  - `t`: seconds since the recording started.
  - `landmarks`: 21 points in **video pixels**, MediaPipe's normalized x × video width and y × video height. A z value is accepted and ignored.
  - `handedness`: MediaPipe's label, used only when the hand's shape is ambiguous.
- **Frame rate.** The server estimates the frame rate from the timestamps and turns them into frame indices. Frames without a hand become gaps, as in training.

Response:

```json
{
  "ok": true, "reason": null, "target": "hello", "score": 87.3, "decoded": "hello",
  "letters": [
    {"char": "h", "conf": 0.998, "status": "ok", "looks_like": "u", "sub_margin": 7.1, "del_margin": 9.0,
     "steps": [3, 3], "t_start": 0.20, "t_end": 0.47}
  ],
  "features": {"ll_per_char": -0.31, "min_log_conf": -0.12},
  "replay": {"landmarks": [[[x, y], ...21...], ...], "times": [0.0, 0.033, ...]},
  "frames": 92, "hand_frames": 88, "fps": 30.0, "mirrored": false, "latency_ms": 41.2
}
```

**Letters.**
- `status` is one of:
  - `ok`;
  - `unclear` (yellow);
  - `wrong` (red): the letter looked like `looks_like`;
  - `missing` (red): the letter seems to be skipped.
- `looks_like` is the strongest substitute even when the status is `ok`. Show it only for `wrong`.
- Spaces have `conf: null` and are always `ok`.
- `t_start` and `t_end` give the replay window in seconds, on the same clock as `replay.times`.

**Replay.**
- `replay` holds the preprocessed landmarks in palm units: the wrist median is at the origin, and the hand is mirrored to right-hand geometry when `mirrored` is true.
- The front end draws this skeleton.

**When an attempt cannot be scored**, `ok` is `false`, and `reason` is one of:
- `no_hand`;
- `hand_not_visible`: the hand was seen in under 50% of frames;
- `too_short`: too few frames for the word.

### `POST /api/preview`

Live preview while recording, if the server was started with `--preview-checkpoint`; 404 otherwise.
The request is `{"frames": [...]}` as for `/api/score`, with the frames so far. The response is `{"text": "hel", "hand_frames": 41}`: the preview model's greedy transcript.

### Recorded samples

These are validation clips (FSboard signers, landmarks only) for demos without fingerspelling yourself.

- `GET /api/samples` returns `[{"id": 0, "label": "birdman"}, ...]`.
- `GET /api/samples/{id}` returns `{"id", "label", "replay"}`.
- `POST /api/samples/{id}/score` with `{"target": "burdman"}` scores the clip against any target. The response is the same as `/api/score`, plus `signed`, the clip's true label.

### `GET /api/info`

Returns the model name, parameter count, training epochs, `flag_below`, number of samples, the CTC stride and whether the live preview is on.

## Deployment

`scripts/deploy_space.py` assembles a Docker Space (`deploy/huggingface/`: Dockerfile, Space card, CPU-only requirements) with the code, `web/` and the model, and uploads it with `--push`:

```bash
python scripts/deploy_space.py --run runs/kaggle/conformer-30ep                       # build/space/ only
cd build/space && python -m server.app --checkpoint model/best.pt \
    --calibration model/calibration.json --samples model/samples.npz                   # try it locally
python scripts/deploy_space.py --run runs/kaggle/conformer-30ep --space <user>/fingercoach --push
```

- **HTTPS.** Hugging Face serves the Space over HTTPS, which the camera needs. Share the app's own address, `https://<user>-fingercoach.hf.space`; the embedded page on huggingface.co may not get camera access.
- **Samples.** Pass `--samples` to ship the recorded samples (see Licensing). Without them the "Recorded samples" tab is empty.
- **Token.** Pushing needs a Hugging Face write token (`hf auth login`, or `HF_TOKEN`).

## Notes

- **Licensing.** The samples come from OpenFS's re-extraction of FSboard, which is for non-commercial research only. Fine for a local demo; decide as a team before serving them publicly (`deploy_space.py --samples`).
- **Tests.** `tests/test_server.py` covers the endpoints, attempt recording, the samples file and `scripts/webcam_check.py` with a small random model and no data files.
