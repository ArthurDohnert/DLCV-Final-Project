"""K-fold cross-validation splits over geographic tiles, stratified by city.

Every tile is test exactly once. For fold k: test = tiles of fold k; val = a fixed fraction of
the remaining tiles (for best.pt selection); train = the rest. Output files have the same format
as outputs/inspect/splits.json, so --splits outputs/folds/fold<k>.json works everywhere.

  python -m src.data.make_folds                       # reads outputs/inspect/splits.json
  python -m src.data.make_folds --k 5 --val-frac 0.15 --seed 0
"""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path


def tile_id(base):
    m = re.match(r"([A-Z]+)_?(\d+)_", base)
    return f"{m.group(1)}_{m.group(2)}" if m else base.split("_")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="outputs/inspect/splits.json", help="any split file; all its pairs are used")
    ap.add_argument("--out", default="outputs/folds")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--val-frac", type=float, default=0.15, help="fraction of ALL tiles used as validation per fold")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = json.loads(Path(args.splits).read_text())
    pairs = sorted({p for v in src.values() for p in v["pairs"]})
    by_tile = defaultdict(list)
    for p in pairs:
        by_tile[tile_id(p)].append(p)
    rng = random.Random(args.seed)

    fold_of = {}
    for city in sorted({t.split("_")[0] for t in by_tile}):
        tiles = sorted(t for t in by_tile if t.split("_")[0] == city)
        rng.shuffle(tiles)
        for i, t in enumerate(tiles):
            fold_of[t] = i % args.k

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n_val_city = {}
    for city in sorted({t.split("_")[0] for t in by_tile}):
        n_city = sum(t.split("_")[0] == city for t in by_tile)
        n_val_city[city] = max(1, round(args.val_frac * n_city))
    for k in range(args.k):
        split = {"train": [], "val": [], "test": []}
        for city, n_val in n_val_city.items():
            test = sorted(t for t in by_tile if t.split("_")[0] == city and fold_of[t] == k)
            rest = sorted(t for t in by_tile if t.split("_")[0] == city and fold_of[t] != k)
            random.Random(args.seed * 1000 + k).shuffle(rest)
            split["test"] += test
            split["val"] += rest[:n_val]
            split["train"] += rest[n_val:]
        res = {s: {"tiles": sorted(v), "pairs": sorted(p for t in v for p in by_tile[t])} for s, v in split.items()}
        (out / f"fold{k}.json").write_text(json.dumps(res, indent=1))
        print(f"fold{k}: " + ", ".join(f"{s} {len(res[s]['tiles'])} tiles / {len(res[s]['pairs'])} pairs" for s in res))
    print(f"{len(by_tile)} tiles, {len(pairs)} pairs -> {out}/fold0..{args.k - 1}.json")


if __name__ == "__main__":
    main()
