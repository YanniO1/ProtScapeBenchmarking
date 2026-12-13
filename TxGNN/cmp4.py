
#!/usr/bin/env -S python -I
"""cmp4.py : read drug4's per-disease rows and say what they mean.

  python cmp4.py                       the ABMIL arms against each other
  python cmp4.py --rows DIR            also pair them with the graph arms

Every comparison is paired on the disease, so the mix of diseases cancels.
The graph arms' rows are the ones diagnostic/paper_metric wrote; the column
named there is auprc, on the disease-to-drug direction, which is the number
CellAwareGNN's paper reports.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[2])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

OUT = f"{_CAGNN_ROOT}/why/drug4"
ROWS = f"{_CAGNN_ROOT}/diagnostic/paper_metric"
PUB = {"TxGNN (published)": 0.7990, "TxGNN-U (published)": 0.8156,
       "CellAwareGNN (published)": 0.8264}


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (np.nan, np.nan, np.nan)
    b = x[np.random.default_rng(0).integers(0, len(x), (10000, len(x)))]
    return x.mean(), *np.percentile(b.mean(1), (2.5, 97.5))


def gap(name, a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    m, lo, hi = ci(d)
    print("  %-46s %+.4f [%+.4f, %+.4f] up in %d of %d"
          % (name, m, lo, hi, int((d > 0).sum()), int(np.isfinite(d).sum())))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=OUT)
    p.add_argument("--rows", default=None)
    p.add_argument("--metric", default="auprc")
    a = p.parse_args()
    fs = sorted(glob.glob(os.path.join(a.out, "*.csv")))
    if not fs:
        raise SystemExit("no files in " + a.out)
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d = d.drop_duplicates(["arm", "disease"])
    print("rows %d, arms %s" % (len(d), sorted(d.arm.unique())))
    w = d.pivot(index="disease", columns="arm", values=a.metric)
    kk = d.drop_duplicates("disease").set_index("disease")["k"]
    w = w.dropna()
    print("diseases scored by every arm: %d (median %d held-out drugs)"
          % (len(w), int(kk.reindex(w.index).median())))

    print("\n%s per disease, mean over diseases" % a.metric)
    for c in w.columns:
        m, lo, hi = ci(w[c])
        print("  %-20s %.4f  [%.4f, %.4f]" % (c, m, lo, hi))
    print("\npaired differences")
    if {"psseq", "seqm"} <= set(w):
        gap("ProtScape+sequence - sequence alone (matched, seqm)", w.psseq, w.seqm)
    if {"psseq", "scram"} <= set(w):
        gap("ProtScape+sequence - scrambled version", w.psseq, w.scram)
    if {"ps", "seqm"} <= set(w):
        gap("ProtScape alone - sequence alone (matched, seqm)", w.ps, w.seqm)
    if {"seqm", "seq"} <= set(w):
        # `seq` picks its targets differently from psseq and lacks its drug-level ESM-2 term, so it is NOT
        # a clean baseline; this line measures that difference. Do not compare psseq with `seq`.
        gap("matched - unmatched sequence arm (construction effect only)", w.seqm, w.seq)
    if {"psseq", "ridge"} <= set(w):
        gap("ABMIL - ridge on the averaged contexts", w.psseq, w.ridge)

    if not a.rows:
        return
    rs = sorted(glob.glob(os.path.join(a.rows, "rows_seed*.csv")))
    if not rs:
        raise SystemExit("no rows_seed*.csv in " + a.rows)
    g = pd.concat([pd.read_csv(f) for f in rs], ignore_index=True)
    g = g[g.direction == "rev"]
    gm = g.groupby(["arm", "disease"])[a.metric].mean().unstack(0)
    idx = d.drop_duplicates("disease").set_index("disease")["node_index"]
    w2 = w.copy()
    w2["node_index"] = idx.reindex(w2.index)
    w2 = w2.dropna(subset=["node_index"])
    w2["node_index"] = w2.node_index.astype(int)
    j = w2.join(gm, on="node_index", how="inner", rsuffix="_g")
    print("\ngraph arms matched on %d of %d diseases" % (len(j), len(w2)))
    if not len(j):
        print("  the disease ids do not line up; check the node_index column")
        return
    base = "A" if "A" in j else sorted(c for c in gm.columns if c in j)[0]
    print("\n%s on those diseases, mean" % a.metric)
    for c in [x for x in w.columns] + [x for x in gm.columns if x in j]:
        m, lo, hi = ci(j[c])
        print("  %-20s %.4f  [%.4f, %.4f]" % (c, m, lo, hi))
    print("\ngain over %s (TxGNN as the repository ships it)" % base)
    for c in [x for x in w.columns] + [x for x in gm.columns if x in j
                                       and x != base]:
        gap(c + " - " + base, j[c], j[base])
    print("\nfor reference, published over all diseases")
    for k, v in PUB.items():
        print("  %-28s %.4f" % (k, v))
    print("  CellAwareGNN - TxGNN         %+.4f (of which the cell layer "
          "%+.4f)" % (PUB["CellAwareGNN (published)"] - PUB["TxGNN "
          "(published)"], PUB["CellAwareGNN (published)"]
          - PUB["TxGNN-U (published)"]))


if __name__ == "__main__":
    main()

