#!/bin/bash
#SBATCH --job-name=eval_ens
#SBATCH --partition=tupi
#SBATCH --nodes=1
#SBATCH --time=23:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Seed ensemble per fold: mean of the U-Nets and mean of the RAFT-Stereo disparities of the given seeds,
# evaluated on the fold's test tiles; then statistics over all tiles (one "run": the ensemble).
# Usage:  sbatch scripts/slurm/eval_cv_ens.sbatch            (seeds 0 1 2, K=5)
source "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate sat3d
export HF_HUB_OFFLINE=1   # Depth Anything weights come from the HF cache filled on the front-end
DATA="$HOME/data/dfc2019/track2"
SEEDS="${1:-0 1 2}"; K="${2:-5}"
for k in $(seq 0 $((K - 1))); do
  A=(); B=()
  for s in $SEEDS; do A+=("runs/unet_f${k}_s$s/best.pt"); B+=("runs/raft_f${k}_s$s/best.pt"); done
  O=outputs/cv_ens/f$k
  if [ ! -f "$O/metrics.json" ] || ! grep -q '"eval_version": 3' "$O/metrics.json"; then
    python -m src.evaluate --height "${A[@]}" --stereo "${B[@]}" --data "$DATA" --splits outputs/folds/fold$k.json \
      --split test --out "$O" --save-preds 0
  fi
done
python -m src.stats --runs "outputs/cv_ens/f*" --methods A B B_autop AB_relevo AB_relevo_autop \
  --ref AB_relevo_autop | tee outputs/stats_cv_ens.txt
