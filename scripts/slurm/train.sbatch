#!/bin/bash
# Train on one A100 of the BlueHive cluster (University of Rochester CIRC). Submit from ~/fingercoach:
#   sbatch -J <run-name> scripts/slurm/train.sbatch <run-name> [fingercoach.train args ...]
#   e.g. sbatch -J conv-a100 scripts/slurm/train.sbatch conv-a100 --model conv --epochs 8
# Data: $FINGERCOACH_DATA (default /scratch/$USER/fingercoach/data/processed)
# Runs: $FINGERCOACH_RUNS/<run-name> (default /scratch/$USER/fingercoach/runs)
# Log:  logs/<job-name>-<job-id>.out
# Most gpu-partition A100 nodes are reserved for other labs. A short --time lets the scheduler backfill
# the job into idle GPUs; pass a longer one (e.g. sbatch --time=8:00:00 ...) for long runs. For short jobs,
# `sbatch -p preempt --gres=gpu:1 ...` also works: it often has idle GPUs, but jobs can be preempted.
#SBATCH --job-name=fingercoach
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail

# Python of the pytorch/2.4 module (torch 2.4, CUDA 12.4); `module load` is unreliable in batch shells.
PYTHON=${PYTHON:-/sfw/rhel9-x86_64/pytorch/2.4/bin/python}
DATA=${FINGERCOACH_DATA:-/scratch/$USER/fingercoach/data/processed}
RUNS=${FINGERCOACH_RUNS:-/scratch/$USER/fingercoach/runs}
name=$1
shift

cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
"$PYTHON" -m fingercoach.train --data "$DATA" --out "$RUNS/$name" --workers 4 "$@"
