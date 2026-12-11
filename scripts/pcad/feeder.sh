#!/bin/bash
# Keeps the SLURM queue full without exceeding the per-user job limit (QOSMaxSubmitJobPerUser).
# Queue file: one item per line, consumed from the top; append lines at any time.
#   <n_jobs> [after:JOBID] <sbatch file> [training args...]
# n_jobs chained 24 h jobs (each resumes the same --name); after:JOBID waits for an existing job.
# Lines starting with # are ignored. Submissions are logged to <queue>.log.
# Usage (front-end, inside tmux, from the repo folder):  bash scripts/pcad/feeder.sh ~/queue.txt [limit=10]
Q="$1"; LIMIT="${2:-10}"; LOG="$Q.log"
mkdir -p logs
while true; do
  line=$(grep -v '^[[:space:]]*#' "$Q" | grep -v '^[[:space:]]*$' | head -1)
  if [ -z "$line" ]; then sleep 300; continue; fi
  set -- $line; n="$1"; shift
  dep=""; if [[ "$1" == after:* ]]; then dep="${1#after:}"; shift; fi
  f="$1"; shift
  used=$(squeue -u "$USER" -h | wc -l)
  if [ $((used + n)) -gt "$LIMIT" ]; then sleep 120; continue; fi
  ids=()
  for i in $(seq 1 "$n"); do
    opt=(); [ -n "$dep" ] && opt=(--dependency=afterany:"$dep")
    jid=$(sbatch --parsable "${opt[@]}" "$f" "$@") || { echo "$(date '+%F %T') FAILED: $line" >> "$LOG"; break; }
    ids+=("$jid"); dep="$jid"
  done
  echo "$(date '+%F %T') submitted ${ids[*]}: $line" | tee -a "$LOG"
  awk -v L="$line" '!done && $0==L {done=1; next} 1' "$Q" > "$Q.tmp" && mv "$Q.tmp" "$Q"
  sleep 5
done
