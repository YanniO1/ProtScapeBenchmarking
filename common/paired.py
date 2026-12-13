#!/usr/bin/env -S python -I
"""paired.py : paired intervals for the graph arms, from the per-disease rows.

summary.csv averages each arm over diseases and draws, then takes the standard
deviation ACROSS SEEDS. That interval answers "how much does retraining move
the mean", not "is arm C above arm A", and it is unpaired: the same disease
appears in both arms but the two means are compared as if independent.

This script pairs on the disease. For each arm and disease it averages the
draws, then the seeds; a contrast is the mean over diseases of the per-disease
difference, with a 95 percent interval from a bootstrap over diseases (the
diseases are the sample; the seeds are repeated measurement of the same ones).
It also prints the per-seed difference, so the reader can see whether the sign
survives every training run.

Read-only. No GPU. Minutes on a login node.

  python -I paired.py
  python -I paired.py --direction fwd --metric ap10
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[1])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

ROWS = f"{_CAGNN_ROOT}/diagnostic/paper_metric"
# (new, old) : the contrasts the benchmark rests on.
PAIRS = [("C", "A"), ("C", "B"), ("B", "A"), ("D", "C"), ("D", "E"),
         ("J", "K"), ("G", "A"), ("F", "A"), ("J", "A")]
PUB = {"TxGNN (published)": 0.7990,
       "TxGNN-U (published)": 0.8156,
       "CellAwareGNN (published)": 0.8264}


def load(rows_dir, direction, metric):
    fs = sorted(glob.glob(os.path.join(rows_dir, "rows_seed*.csv")))
    if not fs:
        raise SystemExit("no rows_seed*.csv in " + rows_dir)
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    n0 = len(d)
    # seed 1 was written twice (the eval appended a second time); identical rows,
    # so the published means are unharmed, but every count doubles. Drop them.
    d = d.drop_duplicates(["arm", "seed", "direction", "disease", "draw"])
    print("rows read %d, after dropping re-written duplicates %d" % (n0, len(d)))
    d = d[d.direction == direction]
    print("direction %s   arms %s   seeds %s"
          % (direction, sorted(d.arm.unique()), sorted(d.seed.unique())))
    print("diseases scored: %d   held-out drugs per disease: median %d, mean %.2f, max %d"
          % (d.disease.nunique(), int(d.k.median()), d.k.mean(), int(d.k.max())))
    # mean over draws -> one number per (arm, seed, disease)
    g = d.groupby(["arm", "seed", "disease"])[metric].mean().reset_index()
    return g.pivot_table(index="disease", columns=["arm", "seed"], values=metric)


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan, np.nan
    idx = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return x.mean(), *np.percentile(m, (2.5, 97.5))


T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}


def across_seeds(per):
    """Interval over the SEEDS: does the gain survive retraining?

    n is 4 or 5, so a t interval, not a bootstrap. This is the question the
    paper's own half-width of 0.0086 answers, and it is the harder test.
    """
    v = np.array(list(per.values()), float)
    if len(v) < 2:
        return np.nan, np.nan, np.nan
    se = v.std(ddof=1) / np.sqrt(len(v))
    t = T975.get(len(v) - 1, 1.96)
    return v.mean(), v.mean() - t * se, v.mean() + t * se


def arm_mean(w, arm):
    """Per-seed means for one arm, and the mean over seeds."""
    cols = [c for c in w.columns if c[0] == arm]
    per = {c[1]: w[c].mean() for c in sorted(cols, key=lambda c: c[1])}
    return per, float(np.mean(list(per.values())))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", default=ROWS)
    p.add_argument("--direction", default="rev", choices=["fwd", "rev"])
    p.add_argument("--metric", default="auprc")
    p.add_argument("--draws", type=int, default=10000)
    a = p.parse_args()

    w = load(a.rows, a.direction, a.metric)
    arms = sorted({c[0] for c in w.columns})

    print("\n--- each arm, %s, mean over diseases then seeds -------------------" % a.metric)
    print("  arm    seeds              mean      per seed")
    for arm in arms:
        per, mu = arm_mean(w, arm)
        print("  %-5s  %-16s  %.4f    %s"
              % (arm, " ".join(str(s) for s in per), mu,
                 "  ".join("%d:%.4f" % (s, v) for s, v in per.items())))
    for k, v in PUB.items():
        print("  %-40s %.4f" % (k, v))

    print("\n--- contrasts, paired on the disease ------------------------------")
    print("  TWO intervals, and they answer different questions.")
    print("  over diseases: bootstrap over the %d diseases, seeds averaged."
          % len(w.index))
    print("    How precisely do we know the gain FOR THESE TRAINED MODELS.")
    print("  over seeds: t interval on the per-seed mean differences.")
    print("    Does the gain SURVIVE RETRAINING. This is the honest test, and")
    print("    the one comparable to the paper's half-width of 0.0086.\n")
    for new, old in PAIRS:
        cn = {c[1] for c in w.columns if c[0] == new}
        co = {c[1] for c in w.columns if c[0] == old}
        shared = sorted(cn & co)
        if not shared:
            continue
        per = {s: (w[(new, s)] - w[(old, s)]).mean() for s in shared}
        d = pd.concat([w[(new, s)] - w[(old, s)] for s in shared], axis=1).mean(axis=1)
        m, lo, hi = boot(d.values, a.draws)
        sm, slo, shi = across_seeds(per)
        verdict = ("holds" if slo > 0 else "reverses" if shi < 0
                   else "NOT established across seeds")
        print("  %s - %s  (seeds %s)" % (new, old, " ".join(map(str, shared))))
        print("     over diseases  %+.4f  [%+.4f, %+.4f]   up in %d of %d diseases"
              % (m, lo, hi, int((d > 0).sum()), int(np.isfinite(d).sum())))
        print("     over seeds     %+.4f  [%+.4f, %+.4f]   %s"
              % (sm, slo, shi, verdict))
        print("     per seed  %s   %s"
              % ("  ".join("%d:%+.4f" % (s, v) for s, v in per.items()),
                 "same sign in all" if len({np.sign(v) for v in per.values()}) == 1
                 else "sign flips between seeds"))

    print("\n--- self-check against summary.csv -------------------------------")
    sp = os.path.join(a.rows, "summary.csv")
    if os.path.exists(sp):
        s = pd.read_csv(sp)
        s = s[s.direction == a.direction].set_index("arm")
        print("  arm   here     summary.csv  diff      (same recipe, so these must match)")
        for arm in arms:
            if arm in s.index:
                _, mu = arm_mean(w, arm)
                pub = float(s.loc[arm, a.metric + "_mean"])
                flag = "" if abs(mu - pub) < 5e-4 else "   <<< CHECK"
                print("  %-5s %.4f   %.4f      %+.4f%s" % (arm, mu, pub, mu - pub, flag))
        nd = int(s[a.metric + "_mean"].notna().sum() and s.n_diseases.iloc[0])
        print("\n  summary.csv says n_diseases = %d; the rows hold %d distinct diseases."
              % (nd, len(w.index)))
        if nd != len(w.index):
            print("  The gap is seed 1's duplicated rows: n_diseases was read from"
                  "\n  seed 1 as rows-per-draw, and every row there is present twice."
                  "\n  The means are unaffected; the count is not. Report %d."
                  % len(w.index))
    print()


if __name__ == "__main__":
    main()
