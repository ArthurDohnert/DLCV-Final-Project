#!/bin/bash
#SBATCH --job-name=eval_cv
#SBATCH --partition=tupi
#SBATCH --nodes=1
#SBATCH --time=23:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Evaluates every finished fold/seed on its own test tiles, then pools the folds of each seed
# and runs the statistics (tile = unit, now over all tiles). Already evaluated folds are skipped.
# Usage:  sbatch scripts/slurm/eval_cv.sbatch            (seeds 0 1 2, K=5)
#         sbatch scripts/slurm/eval_cv.sbatch "0 1 2 3 4" 5
source "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate sat3d
DATA="$HOME/data/dfc2019/track2"
SEEDS="${1:-0 1 2}"; K="${2:-5}"; RUNS=()
for s in $SEEDS; do
  ok=1
  for k in $(seq 0 $((K - 1))); do
    A=runs/unet_f${k}_s$s/best.pt; B=runs/raft_f${k}_s$s/best.pt; O=outputs/cv/f${k}_s$s
    if [ ! -f "$A" ] || [ ! -f "$B" ]; then echo "fold $k seed $s: not trained yet, skipped"; ok=0; continue; fi
    if [ ! -f "$O/por_par.csv" ] || ! head -1 "$O/por_par.csv" | grep -q "B_autop_sae" || ! grep -q '"eval_version": 3' "$O/metrics.json"; then
      python -m src.evaluate --height "$A" --stereo "$B" --data "$DATA" --splits outputs/folds/fold$k.json \
        --split test --out "$O" --save-preds 0
    fi
  done
  [ $ok = 1 ] && RUNS+=("outputs/cv/f*_s$s") || echo "seed $s incomplete: left out of the statistics"
done
[ ${#RUNS[@]} -gt 0 ] && python -m src.stats --runs "${RUNS[@]}" --methods A B B_auto B_autop AB_relevo AB_relevo_auto AB_relevo_autop \
  --ref AB_relevo_autop | tee outputs/stats_cv.txt
