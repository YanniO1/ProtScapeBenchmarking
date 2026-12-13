"""Steps 3 and 4 of the ladder: four embedding variants, five seeds, paired.

Runs ProtScape / ESM-2 / ProstT5 / random on identical splits and reports
per-seed numbers, mean +/- sd, and paired differences. Also reports the
popularity-only baseline, which uses no embeddings at all and is the floor
every variant has to clear.

Three controls that running baseline.py by hand would not give:

  1. Shared gene universe. The sequence models do not cover every gene
     ProtScape has. If each variant used its own covered set, the usable
     pairs - and so the test set - would differ between variants, and the
     comparison would not be paired. Here the gene set is intersected once
     and shared, so for a given seed every variant sees the same split, the
     same positives and the same negatives.

  2. Optional dimension matching (--match-dim). ProtScape is 1536-d, ESM-2 3B
     is 2560-d, ProstT5 is 1024-d; more dimensions means more capacity for the
     linear head, which is a confound. PCA all of them down to the smallest
     width to check the ranking survives.

  3. The random variant uses ProtScape's width, so it is the same model
     capacity with no biology in it.

Usage:
  python -I experiment.py
  python -I experiment.py --match-dim
  python -I experiment.py --disease-space MONDO_grouped
  python -I experiment.py --features concat --negatives uniform   # broken design
"""

import argparse
import json
import os
import statistics
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline  # noqa: E402
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[4])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

OUT_DIR = f"{_BASE}/outputs"
VARIANTS = ("protscape", "esm2", "prostt5", "random")


def shared_universe(genes, mats):
    """Keep only genes every source actually provides a vector for."""
    keep = np.ones(len(genes), dtype=bool)
    for name, M in mats.items():
        has = np.abs(M).sum(axis=1) > 0
        print(f"  {name:<10} covers {int(has.sum()):,} genes")
        keep &= has
    idx = np.flatnonzero(keep)
    print(f"shared gene universe: {len(idx):,} genes "
          f"({len(genes) - len(idx):,} dropped)")
    return [genes[i] for i in idx], {k: M[idx] for k, M in mats.items()}


def match_dim(mats):
    """PCA every matrix down to the smallest width among them."""
    from sklearn.decomposition import PCA
    k = min(M.shape[1] for M in mats.values())
    print(f"matching dimensions to {k} by PCA")
    return {name: PCA(n_components=k, random_state=0)
            .fit_transform(M).astype(np.float32)
            for name, M in mats.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--disease-space", default="MONDO",
                    choices=["MONDO", "MONDO_grouped", "both"])
    ap.add_argument("--features", default="hadamard",
                    choices=["hadamard", "concat", "both",
                             "overlap", "hadamard+overlap",
                             "pairsim", "pairsim-z"])
    ap.add_argument("--negatives", default="matched",
                    choices=["matched", "uniform"])
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--match-dim", action="store_true")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    genes, Xps = baseline.build_gene_means()
    mats = {
        "protscape": Xps,
        "esm2": baseline.load_esm2(genes),
        "prostt5": baseline.load_prostt5(genes),
    }
    genes, mats = shared_universe(genes, mats)
    if args.match_dim:
        mats = match_dim(mats)

    gene_pos = {g: i for i, g in enumerate(genes)}
    with open(baseline.COV, "rb") as f:
        import pickle
        cov = pickle.load(f)

    print()
    for name, M in mats.items():
        print(f"{name:<10} dim {M.shape[1]}")

    results = {v: {"auprc": [], "auroc": []} for v in VARIANTS}
    results["popularity"] = {"auprc": [], "auroc": []}

    for seed in seeds:
        print(f"\n{'-' * 56}\nseed {seed}\n{'-' * 56}")
        mats["random"] = np.random.RandomState(seed).normal(
            size=(len(genes), mats["protscape"].shape[1])).astype(np.float32)
        pop_done = False
        for v in VARIANTS:
            Xtr, ytr, Xte, yte, meta = baseline.build_dataset(
                cov, gene_pos, mats[v], args.disease_space, seed,
                features=args.features, negatives=args.negatives)
            auprc, auroc = baseline.run(Xtr, ytr, Xte, yte, seed)
            results[v]["auprc"].append(auprc)
            results[v]["auroc"].append(auroc)
            print(f"  {v:<10} AUPRC {auprc:.4f}   AUROC {auroc:.4f}")
            if not pop_done:
                pa, pr = baseline.popularity_baseline(meta)
                results["popularity"]["auprc"].append(pa)
                results["popularity"]["auroc"].append(pr)
                print(f"  {'popularity':<10} AUPRC {pa:.4f}   AUROC {pr:.4f}")
                pop_done = True

    # ------------------------------------------------------------- summary
    rows = list(VARIANTS) + ["popularity"]
    print(f"\n{'=' * 64}")
    print(f"SUMMARY   space={args.disease_space}  features={args.features}  "
          f"negatives={args.negatives}")
    print(f"          seeds={len(seeds)}  match_dim={args.match_dim}")
    print("=" * 64)
    print(f"{'variant':<12}{'AUPRC':>18}{'AUROC':>18}")
    for v in rows:
        a, r = results[v]["auprc"], results[v]["auroc"]
        sa = statistics.stdev(a) if len(a) > 1 else 0.0
        sr = statistics.stdev(r) if len(r) > 1 else 0.0
        print(f"{v:<12}{statistics.mean(a):>11.4f} ± {sa:.4f}"
              f"{statistics.mean(r):>11.4f} ± {sr:.4f}")

    print(f"\n{'-' * 64}\nPAIRED DIFFERENCES IN AUPRC (same split each seed)\n{'-' * 64}")
    pairs = (("protscape", "esm2"), ("protscape", "prostt5"),
             ("protscape", "random"), ("protscape", "popularity"),
             ("esm2", "random"), ("prostt5", "random"))
    for a, b in pairs:
        d = [x - y for x, y in zip(results[a]["auprc"], results[b]["auprc"])]
        wins = sum(1 for x in d if x > 0)
        sd = statistics.stdev(d) if len(d) > 1 else 0.0
        print(f"{a} - {b:<12} mean {statistics.mean(d):+.4f} ± {sd:.4f}   "
              f"{a} ahead on {wins}/{len(d)} seeds")
    print("\nSign agreement on every seed is the claim to make with 5 runs.")
    print("A mean difference smaller than its own spread is not a result.")
    print("protscape - popularity is the comparison that decides whether any of")
    print("this is about proteins rather than about how often a drug is used.")

    os.makedirs(OUT_DIR, exist_ok=True)
    name = (f"ladder_{args.disease_space}_{args.features}_{args.negatives}"
            f"{'_matchdim' if args.match_dim else ''}.json")
    path = os.path.join(OUT_DIR, name)
    with open(path, "w") as f:
        json.dump({"config": vars(args), "n_genes": len(genes),
                   "dims": {k: int(M.shape[1]) for k, M in mats.items()},
                   "results": results}, f, indent=2)
    print(f"\nwritten to {path}")


if __name__ == "__main__":
    main()
