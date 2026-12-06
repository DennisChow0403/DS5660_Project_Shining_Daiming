#!/bin/bash
# The remaining GPU runs on free Kaggle T4s, one after another (scripts/kaggle_run.py --wait each).
# Kaggle allows 2 GPU sessions at once, so two of these queues can run side by side
# (e.g. `lr` and `ablation`); a push that finds no free session waits and retries.
# Outputs land in runs/kaggle/<name>/run/. About 3 GPU-hours of the 30-hour weekly quota.
#
#   export KAGGLE_USERNAME=<your Kaggle user>          # the kernels are created under this account
#   scripts/kaggle_remaining.sh [model|lr|ablation|seeds|temporal|all] [--dataset <owner>/<slug>]
#
# model     model B (BiGRU) and its streaming variant, 30 epochs on the full train split, same recipe as A
# lr        both again with learning rate 1e-3 (2e-3 made the GRU's training loss rise mid-run)
# ablation  the four augmentation modes on the conv baseline, 20K training clips, 30 epochs, seed 0
# seeds     the same ablation with seeds 1 and 2 (run after `ablation` if a mode looks better)
# temporal  model B at lr 1e-3 again, with temporal augmentation (the mode that won the ablation)
# Then, on a CPU: see "Remaining experiments" in the README for scoring, comparison and robustness.
set -euo pipefail
cd "$(dirname "$0")/.."
what=${1:-all}
shift || true
PY=${PYTHON:-python}

run() {  # run <name> <fingercoach.train args...>
  local name=$1
  shift
  if [ -f "runs/kaggle/$name/run/best.pt" ]; then
    echo "== $name: already done"
    return
  fi
  echo "== $name"
  # A push right after another session ends can sit in Kaggle's queue forever (and hold a session slot):
  # give Kaggle a few minutes to release the previous session first.
  sleep "${PUSH_DELAY:-180}"
  "$PY" scripts/kaggle_run.py "$name" --wait ${KAGGLE_ARGS[@]+"${KAGGLE_ARGS[@]}"} -- "$@"
}

KAGGLE_ARGS=("$@")
if [[ $what == model || $what == all ]]; then
  run bigru-30ep --model bigru --epochs 30
  run bigru-stream-30ep --model bigru --model-args '{"bidirectional": false}' --epochs 30
fi
if [[ $what == lr || $what == all ]]; then
  run bigru-30ep-lr1e-3 --model bigru --epochs 30 --lr 1e-3
  run bigru-stream-30ep-lr1e-3 --model bigru --model-args '{"bidirectional": false}' --epochs 30 --lr 1e-3
fi
ablation() {  # ablation <seed>
  for mode in none spatial temporal combined; do
    run "aug-$mode-s$1" --model conv --epochs 30 --train-subset 20000 --val-subset 3000 \
      --augmentation "$mode" --seed "$1"
  done
}
if [[ $what == ablation || $what == all ]]; then
  ablation 0
fi
if [[ $what == seeds ]]; then
  ablation 1
  ablation 2
fi
if [[ $what == temporal || $what == all ]]; then
  run bigru-30ep-lr1e-3-temporal --model bigru --epochs 30 --lr 1e-3 --augmentation temporal
fi
