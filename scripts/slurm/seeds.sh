#!/bin/bash
# Submits extra training seeds for Path A (U-Net) and Path B (RAFT-Stereo).
# Seed 0 is the existing runs/unet_r34 and runs/raft. Each seed is a chain of N jobs
# (resumes from the last checkpoint; a finished run just exits).
# Usage (repo folder on PCAD):  bash scripts/slurm/seeds.sh "1 2 3 4" [N=2]
SEEDS="${1:-1 2 3 4}"; N="${2:-2}"
for s in $SEEDS; do
  bash scripts/slurm/chain.sh scripts/slurm/train_height.sbatch "$N" --name "unet_r34_s$s" --seed "$s"
  bash scripts/slurm/chain.sh scripts/slurm/train_raft.sbatch "$N" --name "raft_s$s" --seed "$s"
done
