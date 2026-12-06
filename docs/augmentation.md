# Four augmentation ablations

Run from the repository root with its virtual environment active. These are
online transforms of normalized `landmarks [T,21,2]`, before `featurize` computes
84 features. Original NPZ files and labels are preserved. Only training is
augmented; validation is unchanged and training never reads the test split.

| CLI value | Spatial | Temporal |
|---|---|---|
| `none` (default) | off | off |
| `spatial` | on | off |
| `temporal` | off | on |
| `combined` | on | on |

Spatial transforms apply with probability 0.8 per clip: one rotation sampled
uniformly from ±5 degrees, one scale from [0.95, 1.05], and independent Gaussian
coordinate noise with standard deviation 0.005 palm units. Rotation and scale
are shared by all frames and joints. No mirroring is performed. These strengths
are initial hypotheses, not experimentally established optima.

Temporal transforms apply with probability 0.8: speed is uniform in [0.8, 1.2],
where >1 is faster and <1 slower. Landmark sequences are linearly resampled along
the frame-index axis, and timestamps follow the same source positions and speed.
Interpolation across source intervals longer than 1.5/30 seconds is discarded,
so detection gaps are not filled. A drop probability sampled from [0, 0.05] is
then applied independently to frames; the two endpoints are retained. One-frame
clips are unchanged temporally. Combined mode applies temporal then spatial
transforms, each with its own probability gate.

## CTC and memory safeguards

The dataset checks original training clips against the model's declared
`ctc_stride`, whose contract is output length `ceil(T / stride)`. CTC requires
`len(label) + number_of_adjacent_repeated_characters` output steps. Invalid
original training clips raise an error; an augmentation that makes a valid clip
too short falls back to the entire original sample. This avoids silently losing
training examples through `zero_infinity=True`. Existing validation loss behavior
is unchanged; this training safeguard does not repair invalid validation clips.
Future models must declare an accurate output-length contract before using this
integration (models with a different length formula need a corresponding adapter).

Batches reserve the maximum possible stretched length, including fallback. A
single clip exceeding `--max-frames` raises an explanatory error: increase the
budget or inspect that clip. Temporal modes can use smaller batches and different
numbers of optimizer steps than non-temporal modes at the same padded-frame
budget. Record this distinction when interpreting equal-epoch comparisons.

RNG is derived from seed, epoch, and dataset item. Runs are reproducible across
DataLoader worker counts. Feature normalization statistics use unaugmented
training clips. `--overfit` always disables augmentation, including when combined
was requested. `config.json` and checkpoints store both the requested mode and
`augmentation_config`, which records the effective mode and all strengths.

## Run the four experiments

Point `--data` at the folder containing `train.npz`, `validation.npz`, and
`vocab.json`. In Kaggle, use the actual mounted dataset path. Each run needs a
fresh output directory because `metrics.jsonl` is append-only.

```bash
for mode in none spatial temporal combined; do
  python -m fingercoach.train \
    --data /kaggle/input/mediapipe-processed \
    --out "runs/aug-${mode}-seed0" \
    --augmentation "$mode" --seed 0 \
    --model conv --epochs 30 --train-subset 20000 --val-subset 3000 \
    --max-frames 30000
done
```

On Kaggle, `scripts/kaggle_remaining.sh ablation` queues the same four runs
(seed 0) as `aug-<mode>-s0`, and `scripts/kaggle_remaining.sh seeds` adds seeds 1
and 2; outputs go to `runs/kaggle/aug-<mode>-s<seed>/run/`.

`python scripts/summarize_runs.py "runs/kaggle/aug-*"` then prints one row per
mode (mean ± sd over seeds, and the CER difference to `none` paired by seed). For
the final comparison, evaluate the checkpoints on the full validation split
with signer-bootstrap intervals (`python -m fingercoach.evaluate`, see the
README runbook).

Use the same data, model, subset sizes, epochs, and seeds for all modes. Start
with a short smoke run, then the subset experiment above. Compare the best
validation CER, exact match, training time, and peak GPU memory in the run
outputs. Repeat promising comparisons with seeds 1 and 2 before claiming a
consistent gain. Decide settings on validation; use test only for final reporting.
Do not use `--overfit` for ablations because it disables augmentation.

For CPU smoke runs, set `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`, use a small model
(e.g. `--model-args '{"dim":32,"depth":2}'`), and select a small train subset.

Run correctness tests with:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest tests
```

The tests cover nonmutation, dtype/shape, reproducibility, geometry, temporal
speed/detection gaps/frame drops, repeated-label CTC limits, batch budgets,
validation isolation, and multi-worker consistency. Synthetic training checks
establish pipeline behavior, not real-data recognition gains.

## Results (seed 0)

On the full validation split (12,015 clips, signer bootstrap), temporal
augmentation lowers the conv baseline's CER from 9.16% to 8.17%, a paired
difference of −0.98 points [−1.31, −0.69]. Spatial augmentation changes nothing
(0.00 points [−0.12, +0.10]), and combined is indistinguishable from temporal
(−0.04 points [−0.21, +0.14]). Details, loss curves
and caveats: README, "Augmentation ablation"; numbers in
`results/augmentation-ablation.json` and `results/augmentation-val.json`.
