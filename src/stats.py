"""Seed and tile statistics for evaluate.py outputs.

Each --runs directory holds one por_par.csv (one training seed per directory).
The tile (e.g. JAX_467) is the statistical unit, since pairs of the same tile are correlated.

  python -m src.stats --runs outputs/eval_s0 outputs/eval_s1 outputs/eval_s2 --ref AB_relevo_geo

Reports, per method, pixel-pooled MAE / RMSE / <1 m as mean +- std over seeds; then, for the
reference method against every other one, the seed-averaged difference with a 95% tile-bootstrap
interval and an exact paired Wilcoxon signed-rank test over tiles (Holm-corrected per metric).
Older CSVs with only <method>_rmse columns fall back to the mean of per-pair RMSE.
"""
import argparse
import csv
import glob
import re
from pathlib import Path

import numpy as np


def tile_of(pair):
    """Same rule as src/data/inspect_track2.py: JAX_156_013_008_ -> JAX_156, OMA276_004_003_ -> OMA_276."""
    m = re.match(r"([A-Z]+)_?(\d+)_", pair)
    return f"{m.group(1)}_{m.group(2)}" if m else pair.split("_")[0]


def load_run(spec):
    """One run = one CSV/dir, or several joined by commas or matched by a glob (e.g. CV folds of one seed)."""
    parts = []
    for item in spec.split(","):
        parts += sorted(glob.glob(item)) if any(c in item for c in "*?[") else [item]
    if not parts:
        raise SystemExit(f"nothing matches {spec}")
    rows = {}
    for item in parts:
        p = Path(item)
        p = p / "por_par.csv" if p.is_dir() else p
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                if r["par"] in rows:
                    raise SystemExit(f"pair {r['par']} appears twice in {spec}")
                rows[r["par"]] = r
    return rows


def detect(rows):
    cols = next(iter(rows.values())).keys()
    exact = sorted(c[:-4] for c in cols if c.endswith("_sae"))
    if exact and "n" in cols:
        return exact, True
    return sorted(c[:-5] for c in cols if c.endswith("_rmse")), False


def tile_sums(runs, pairs, tiles, methods, exact):
    """Arrays of shape (runs, tiles) per method and quantity."""
    idx = {t: i for i, t in enumerate(tiles)}
    R, T = len(runs), len(tiles)
    keys = ("sae", "sse", "lt1") if exact else ("rmse",)
    out = {m: {k: np.zeros((R, T)) for k in keys} for m in methods}
    n = np.zeros((R, T))
    for r, rows in enumerate(runs):
        for p in pairs:
            t = idx[tile_of(p)]
            row = rows[p]
            n[r, t] += float(row["n"]) if exact else 1.0
            for m in methods:
                for k in keys:
                    out[m][k][r, t] += float(row[f"{m}_{k}"])
    return out, n


def metric(s, n, name, w=None):
    """Pooled metric per run. w: optional (B, T) tile weights from the bootstrap."""
    def agg(x):
        return x.sum(-1) if w is None else w @ x.T          # -> (R,) or (B, R)
    nn = agg(n)
    if name == "mae":
        return agg(s["sae"]) / nn
    if name == "rmse":
        return np.sqrt(agg(s["sse"]) / nn)
    if name == "lt1":
        return agg(s["lt1"]) / nn
    if name == "pair_rmse":
        return agg(s["rmse"]) / nn
    raise ValueError(name)


def per_tile(s, n, name):
    """Metric of each tile, averaged over runs -> (T,)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        if name == "mae":
            v = s["sae"] / n
        elif name == "rmse":
            v = np.sqrt(s["sse"] / n)
        elif name == "lt1":
            v = s["lt1"] / n
        else:
            v = s["rmse"] / n
    return v.mean(0)


def wilcoxon_exact(d):
    """Two-sided exact Wilcoxon signed-rank p-value (zeros dropped, average ranks for ties)."""
    d = np.asarray(d, float)
    d = d[np.abs(d) > 1e-12]
    k = d.size
    if k == 0:
        return 1.0
    a = np.abs(d)
    order = np.argsort(a)
    ranks = np.empty(k)
    sa = a[order]
    i = 0
    while i < k:
        j = i
        while j + 1 < k and np.isclose(sa[j + 1], sa[i]):
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    r2 = np.round(ranks * 2).astype(int)                     # integer half-ranks
    w = int(r2[d > 0].sum())
    dist = np.zeros(r2.sum() + 1)
    dist[0] = 1.0
    for r in r2:                                             # each rank is + or - with prob 1/2
        dist[r:] = dist[r:] + dist[:-r] if r else dist
    dist /= dist.sum()
    cdf = np.cumsum(dist)
    lo = cdf[w]
    hi = 1.0 - (cdf[w - 1] if w > 0 else 0.0)
    return float(min(1.0, 2 * min(lo, hi)))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="one per seed: eval dir/CSV, or comma list / quoted glob of fold dirs")
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--ref", default=None, help="method compared against all others (default: last)")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    runs = [load_run(r) for r in args.runs]
    pairs = sorted(set.intersection(*(set(r) for r in runs)))
    methods, exact = zip(*(detect(r) for r in runs))
    exact = all(exact)
    common = sorted(set.intersection(*(set(m) for m in methods)))
    methods = args.methods or common
    missing = [m for m in methods if m not in common]
    if missing:
        raise SystemExit(f"methods not in every CSV: {missing}; available: {common}")
    ref = args.ref or methods[-1]
    tiles = sorted({tile_of(p) for p in pairs})
    sums, n = tile_sums(runs, pairs, tiles, methods, exact)
    names = ("mae", "rmse", "lt1") if exact else ("pair_rmse",)
    if len(tiles) < 5:
        print(f"WARNING: only {len(tiles)} tile(s); bootstrap intervals and tests are not meaningful")

    print(f"{len(runs)} run(s), {len(pairs)} pairs, {len(tiles)} tiles"
          + ("" if exact else "  [old CSV: only mean per-pair RMSE available]"))
    head = "".join(f"{x:>17s}" for x in names)
    print(f"\n{'method':22s}{head}")
    for m in methods:
        cells = []
        for x in names:
            v = metric(sums[m], n, x)
            if x == "lt1":
                v = v * 100
            cells.append(f"{v.mean():9.3f}" + (f" ±{v.std(ddof=1):6.3f}" if len(v) > 1 else " " * 8))
        print(f"{m:22s}" + "".join(f"{c:>17s}" for c in cells))

    rng = np.random.default_rng(args.seed)
    T = len(tiles)
    w = rng.multinomial(T, np.full(T, 1 / T), size=args.boot).astype(float)  # (B, T) tile resampling
    others = [m for m in methods if m != ref]
    print(f"\n{ref} minus other (negative = {ref} better for errors; positive = better for <1 m)")
    print("95% CI: tile bootstrap; p: exact Wilcoxon over tiles, Holm-corrected within each metric")
    for x in names:
        rows, ps = [], []
        for o in others:
            diff = metric(sums[ref], n, x).mean() - metric(sums[o], n, x).mean()
            bd = (metric(sums[ref], n, x, w) - metric(sums[o], n, x, w)).mean(1)
            lo, hi = np.percentile(bd, [2.5, 97.5])
            dt = per_tile(sums[ref], n, x) - per_tile(sums[o], n, x)
            p = wilcoxon_exact(dt[np.isfinite(dt)])
            sd = metric(sums[ref], n, x).std(ddof=1) if len(runs) > 1 else float("nan")
            k = 100 if x == "lt1" else 1
            rows.append((o, diff * k, lo * k, hi * k, sd * k, (dt > 0).sum(), (dt < 0).sum()))
            ps.append(p)
        print(f"\n  [{x}]  {'vs':20s}{'diff':>9s}{'95% CI':>20s}{'seed sd':>9s}{'tiles +/-':>11s}{'p_holm':>9s}")
        for (o, d, lo, hi, sd, up, dn), pa in zip(rows, holm(ps)):
            print(f"         {o:20s}{d:9.3f}   [{lo:7.3f}, {hi:7.3f}]{sd:9.3f}{up:6d}/{dn:<4d}{pa:9.4f}")


if __name__ == "__main__":
    main()
