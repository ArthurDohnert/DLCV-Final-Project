"""What has run, what is running, what is left: one overview of runs/, outputs/ and SLURM.

  python -m src.status            (on PCAD, inside the sat3d env, from the repo folder)
  python -m src.status --days 30  (SLURM history window)

Per run: kind, seed, epochs done / planned, best validation value (RMSE m for height,
EPE px for stereo), epoch of best.pt, and state: done / partial / empty, plus the SLURM job
currently attached to it (matched by --name in the submit line).
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

DEFAULT_NAME = {"train_height.sbatch": "unet_r34", "train_raft.sbatch": "raft", "train_stereo.sbatch": "psmnet"}


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def slurm_jobs(days):
    """[(jobid, name, state, elapsed, run_name)] from sacct; run_name parsed from SubmitLine."""
    out = sh(["sacct", "-X", "-n", "-P", "-S", f"now-{days}days",
              "--format=JobID,JobName,State,Elapsed,SubmitLine"])
    jobs = []
    for line in out.splitlines():
        parts = line.split("|", 4)
        if len(parts) < 5:
            continue
        jid, jname, state, elapsed, submit = parts
        m = re.search(r"--name[ =](\S+)", submit)
        run = m.group(1) if m else next((v for k, v in DEFAULT_NAME.items() if k in submit), "")
        jobs.append((jid, jname, state.split()[0], elapsed, run, submit))
    return jobs


def ckpt_info(path):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck.get("epoch"), ck.get("best"), ck.get("args", {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--days", type=int, default=14)
    args = ap.parse_args()

    jobs = slurm_jobs(args.days)
    active = {}
    for jid, _, state, elapsed, run, _ in jobs:
        if state in ("RUNNING", "PENDING") and run:
            active.setdefault(run, []).append(f"{jid}:{state[:4]}")

    print(f"{'run':18s} {'kind':7s} {'seed':>4s} {'epochs':>8s} {'best':>8s} {'@ep':>4s}  {'state':8s} slurm")
    for d in sorted(p for p in Path(args.runs).iterdir() if p.is_dir()):
        a = json.loads((d / "args.json").read_text()) if (d / "args.json").exists() else {}
        kind = "raft" if a.get("model") == "raft" or "valid_iters" in a else ("height" if "encoder" in a else "stereo")
        if a.get("overfit"):
            kind += "*"
        planned = a.get("epochs", "?")
        done_ep, best, bep = None, None, None
        if (d / "last.pt").exists():
            done_ep, best, _ = ckpt_info(d / "last.pt")
        if (d / "best.pt").exists():
            bep = ckpt_info(d / "best.pt")[0]
        n_done = 0 if done_ep is None else done_ep + 1
        state = "empty" if done_ep is None else ("done" if isinstance(planned, int) and n_done >= planned else "partial")
        unit = "m" if kind.startswith("height") else "px"
        best_s = f"{best:.3f}{unit}" if isinstance(best, (int, float)) else "-"
        print(f"{d.name:18s} {kind:7s} {a.get('seed', '-')!s:>4s} {n_done:>3d}/{planned!s:<4s} {best_s:>8s} "
              f"{'-' if bep is None else bep:>4}  {state:8s} {' '.join(active.get(d.name, []))}")
    print("(* = overfit sanity run)")

    print("\nEvaluations in outputs/:")
    for d in sorted(Path(args.outputs).glob("eval*")):
        f = d / "por_par.csv"
        if not f.exists():
            print(f"  {d.name:22s} no por_par.csv"); continue
        lines = f.read_text().splitlines()
        new = "_sae" in lines[0]
        print(f"  {d.name:22s} {len(lines) - 1:4d} pairs  {'per-pixel sums' if new else 'old format (RMSE only)'}")
    st = Path(args.outputs) / "stats_test.txt"
    print(f"  stats_test.txt: {'present' if st.exists() else 'not yet'}")

    if jobs:
        print(f"\nSLURM jobs, last {args.days} days:")
        print(f"  {'job':>8s} {'state':11s} {'elapsed':>11s}  run / submit line")
        for jid, jname, state, elapsed, run, submit in jobs:
            print(f"  {jid:>8s} {state:11s} {elapsed:>11s}  {run or jname:16s} {submit[:90]}")
    else:
        print("\n(sacct returned nothing: not on PCAD, or no jobs in the window)")


if __name__ == "__main__":
    main()
