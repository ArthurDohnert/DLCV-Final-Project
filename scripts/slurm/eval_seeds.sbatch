#!/bin/bash
#SBATCH --job-name=eval_seeds
#SBATCH --partition=tupi
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Evaluates every available seed on the test split, then runs the seed/tile statistics.
# Seed 0 = runs/unet_r34 + runs/raft; seed k = runs/unet_r34_sk + runs/raft_sk.
# Usage:  sbatch scripts/slurm/eval_seeds.sbatch            (default seeds 0-4)
#         sbatch scripts/slurm/eval_seeds.sbatch "0 1 2"
source "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate sat3d
export HF_HUB_OFFLINE=1   # Depth Anything weights come from the HF cache filled on the front-end
DATA="$HOME/data/dfc2019/track2"
SEEDS="${1:-0 1 2 3 4}"; OUTS=()
for s in $SEEDS; do
  if [ "$s" = 0 ]; then A=runs/unet_r34/best.pt; B=runs/raft/best.pt; else A=runs/unet_r34_s$s/best.pt; B=runs/raft_s$s/best.pt; fi
  if [ ! -f "$A" ] || [ ! -f "$B" ]; then echo "seed $s: missing $A or $B, skipped"; continue; fi
  O=outputs/eval_test_s$s
  if [ ! -f "$O/por_par.csv" ] || ! head -1 "$O/por_par.csv" | grep -q "_sae"; then
    python -m src.evaluate --height "$A" --stereo "$B" --data "$DATA" --split test --out "$O" --save-preds 0
  fi
  OUTS+=("$O")
done
python -m src.stats --runs "${OUTS[@]}" --methods A B AB_relevo AB_relevo_geo --ref AB_relevo_geo | tee outputs/stats_test.txt
