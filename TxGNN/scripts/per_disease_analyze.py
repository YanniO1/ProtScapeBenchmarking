#!/usr/bin/env python
"""Analyse des ``oof_*.npz`` : tableau par variante et contrastes appaires avec bootstrap sur les medicaments positifs.

La regle (seuil 0,03, IC 95 % bootstrap excluant 0, contrastes primaires a-c et a-b) est ECRITE dans
``docs/per-disease-abmil.md`` AVANT tout run ; ce script ne fait que l'appliquer, sans parametre a regler.
CPU uniquement. Usage : python -I scripts/per_disease_analyze.py --disease parkinson --source 1536
"""

import argparse
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common", "src"))
from protscape_cagnn.perdisease import evalmetrics as EM  # noqa: E402
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[3])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

OUT = f"{_CAGNN_ROOT}/per_disease/results"
THRESHOLD = 0.03
NEG_SEED, N_DRAWS = 0, 10
CONTRASTS = (("a_abmil_real", "c_abmil_permuted"), ("a_abmil_real", "b_mean_real"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--disease", default="parkinson")
    ap.add_argument("--source", default="1536")
    ap.add_argument("--dir", default=OUT)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    files = sorted(glob.glob(os.path.join(a.dir, "oof_%s_%s_seed*.npz" % (a.disease, a.source))))
    if not files:
        print("aucun fichier oof pour", a.disease, a.source)
        return 1
    records, per = [], {}
    for f in files:
        z = np.load(f, allow_pickle=False)
        seed = int(f.rsplit("seed", 1)[1].split(".")[0])
        y, fo = z["y"], z["fold_of"]
        variants = [str(v) for v in z["variants"]]
        sc = {v: z["s_" + v] for v in variants}
        for k in sorted(set(fo[fo >= 0])):
            te = np.flatnonzero(fo == k)
            if np.isnan(sc[variants[0]][te]).any():
                continue                                  # pli non execute (essai)
            draws = EM.balanced_negatives(te[y[te] == 1], te[y[te] == 0], seed, int(k), N_DRAWS, NEG_SEED)
            for v in variants:
                m = EM.fold_metrics(np.nan_to_num(sc[v], nan=0.0), y, te, draws)
                per.setdefault(v, []).append(m)
            for d in draws:
                records.append({"pos": te[y[te] == 1], "neg": d, "scores": {v: np.nan_to_num(sc[v], nan=0.0) for v in variants}})
    print("fichiers : %d graines ; listes (graine, pli, tirage) : %d" % (len(files), len(records)))
    cols = ("bal_auprc", "full_auprc", "full_auroc", "ap10", "recall10", "bal_chance")
    print("%-18s %10s %10s %10s %8s %8s %8s %9s   (hasard : bal_chance pour la liste equilibree ; prevalence pour le pool)" % (("variante", "bal_auprc", "full_auprc", "auroc", "ap10", "recall10", "prevalence", "bal_chance")))
    rows = []
    for v, ms in per.items():
        mv = {c: float(np.nanmean([m[c] for m in ms if c in m])) for c in cols}
        mv["prevalence"] = float(np.mean([m["prevalence"] for m in ms]))
        mv["variant"] = v
        rows.append(mv)
        print("%-18s %10.3f %10.4f %10.3f %8.3f %8.3f %8.4f %9.3f" % (v, mv["bal_auprc"], mv["full_auprc"], mv["full_auroc"], mv["ap10"], mv["recall10"], mv["prevalence"], mv["bal_chance"]))
    verdicts = []
    for x, yv in CONTRASTS:
        if x not in per or yv not in per:
            continue
        r = EM.paired_bootstrap(records, x, yv, n_boot=a.n_boot)
        ok = r["diff"] >= THRESHOLD and (r["lo"] > 0 or r["hi"] < 0)
        r.update(contrast="%s - %s" % (x, yv), demonstrated=bool(ok))
        verdicts.append(r)
        print("CONTRASTE %-40s diff %+.4f  IC95%% bootstrap [%+.4f, %+.4f]  -> %s" % (r["contrast"], r["diff"], r["lo"], r["hi"], "DEMONTRE" if ok else "non demontre"))
    tag = "%s_%s" % (a.disease, a.source)
    with open(os.path.join(a.dir, "summary_%s.csv" % tag), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(a.dir, "contrasts_%s.csv" % tag), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in verdicts for k in r}))
        w.writeheader(); w.writerows(verdicts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
