#!/bin/bash
# Prints the training queue for K-fold cross-validation (one 24 h job per line, feeder.sh format).
# Runs are named unet_f<k>_s<seed> and raft_f<k>_s<seed>; a run that already finished exits in seconds.
# Usage:  bash scripts/slurm/cv_queue.sh "0 1 2" >> ~/queue.txt        (seeds; default 0 1 2; K=5)
SEEDS="${1:-0 1 2}"; K="${2:-5}"
for s in $SEEDS; do for k in $(seq 0 $((K - 1))); do
  echo "1 scripts/slurm/train_height.sbatch --splits outputs/folds/fold$k.json --name unet_f${k}_s$s --seed $s"
done; done
for s in $SEEDS; do for k in $(seq 0 $((K - 1))); do
  echo "1 scripts/slurm/train_raft.sbatch --splits outputs/folds/fold$k.json --name raft_f${k}_s$s --seed $s"
done; done
