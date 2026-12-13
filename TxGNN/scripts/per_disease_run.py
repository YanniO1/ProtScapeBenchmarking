#!/usr/bin/env python
"""ABMIL par maladie : cinq variantes, validation croisee groupee repetee, UNE graine par appel (NON EXECUTE SUR GPU).

Variantes (memes plis, memes graines) :
  a_abmil_real     ABMIL sur les vecteurs reels          b_mean_real      moyenne, meme classifieur
  c_abmil_permuted ABMIL, vecteurs permutes entre genes  d_abmil_random   ABMIL, un vecteur aleatoire fixe par gene
  e_popularity     regression logistique (nb d'indications d'AUTRES maladies, nb de cibles), sans embeddings

Sorties dans ``--out-dir`` (un fichier par maladie, source et graine) :
  oof_<maladie>_<source>_seed<s>.npz   score hors-pli de chaque variante pour chaque candidat + pli + etiquettes
  folds_<maladie>_<source>_seed<s>.csv metriques par pli et par variante (primaire : bal_auprc)
Lecture seule sur kg1/ et sur le cache. Analyse : ``scripts/per_disease_analyze.py``.
"""

import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common", "src"))

from protscape_cagnn.perdisease import evalmetrics as EM  # noqa: E402
from protscape_cagnn.perdisease import folds as F  # noqa: E402
from protscape_cagnn.perdisease import inputs as I  # noqa: E402
from protscape_cagnn.perdisease import labels as L  # noqa: E402
from protscape_cagnn.perdisease import train as T  # noqa: E402
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[3])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

KG = f"{_CAGNN_ROOT}/kg1"
CACHE = f"{_CAGNN_ROOT}/per_disease/cache"
OUT = f"{_CAGNN_ROOT}/per_disease/results"
FEATURES = f"{_CAGNN_ROOT}/features"
PARKINSON_MONDO = "0005180"
VARIANTS = ("a_abmil_real", "b_mean_real", "c_abmil_permuted", "d_abmil_random", "e_popularity")
NEG_SEED = 0
N_DRAWS = 10


def load_task(cache: str, source: str, disease: str):
    import pandas as pd
    nodes = pd.read_csv(os.path.join(KG, "node.csv"), sep="\t", dtype=str)
    kg = L.read_kg(KG)
    keys = np.load(os.path.join(cache, "gene_keys.npy"))
    store = I.GeneStore(keys, np.load(os.path.join(cache, "offsets.npy")),
                        np.load(os.path.join(cache, "x1536.npy" if source == "1536" else "x100.npy"), mmap_mode="r"))
    table = L.build_drug_table(kg, keys)
    d = L.find_disease(nodes, PARKINSON_MONDO) if disease == "parkinson" else int(disease)
    return kg, table, store, d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--disease", default="parkinson", help="'parkinson' ou un node_index de maladie")
    ap.add_argument("--seed", type=int, required=True, help="graine de validation croisee (1..5)")
    ap.add_argument("--source", choices=["1536", "100"], default="1536")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--cache", default=CACHE)
    ap.add_argument("--out-dir", default=OUT)
    ap.add_argument("--max-epochs", type=int, default=T.MAX_EPOCHS)
    ap.add_argument("--only-folds", default="", help="essai : liste de plis, ex. 0 (vide = tous)")
    a = ap.parse_args(argv)

    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", dev, flush=True)
    kg, table, store_raw, dis = load_task(a.cache, a.source, a.disease)
    y = L.disease_labels(kg, table, dis)
    groups = F.signatures(table.targets)
    n_other = L.n_ind_other(kg, table, dis)
    ntc = np.asarray([len(t) for t in table.targets])
    print("maladie %d (%s) : %d candidats, %d positifs, %d groupes de signature (%d medicaments partagent une signature)"
          % (dis, kg.names[dis], len(y), y.sum(), len(set(groups)), len(y) - len(set(groups))), flush=True)
    store = store_raw.standardize()
    cfg = T.TrainConfig(max_epochs=a.max_epochs)
    variants = a.variants.split(",")
    real = I.build_variant("real", store, table.targets, a.seed)
    perm = I.build_variant("permuted", store, table.targets, a.seed) if "c_abmil_permuted" in variants else None
    rnd = I.build_variant("random", store, table.targets, a.seed) if "d_abmil_random" in variants else None
    if perm is not None:
        print("taille de sac, reel -> permute :", I.size_shift(real, perm), flush=True)
    tabs = {"real": torch.from_numpy(real.table).to(dev)}
    spec = {"a_abmil_real": (real, False, tabs["real"]), "b_mean_real": (real, True, tabs["real"])}
    if perm is not None:
        spec["c_abmil_permuted"] = (perm, False, tabs["real"])        # meme table, autre correspondance gene -> sac
    if rnd is not None:
        spec["d_abmil_random"] = (rnd, False, torch.from_numpy(rnd.table).to(dev))

    folds = F.outer_folds(y, groups, a.seed)
    only = {int(f) for f in a.only_folds.split(",") if f != ""}
    oof = {v: np.full(len(y), np.nan) for v in variants}
    fold_of = np.full(len(y), -1)
    rows = []
    for k, (tr, te) in enumerate(folds):
        fold_of[te] = k
        if only and k not in only:
            continue
        assert not set(groups[tr]) & set(groups[te]), "fuite : une signature est dans deux plis"
        fit, val = F.inner_split(tr, y, groups, a.seed * 100 + k)
        neg_te = te[y[te] == 0]
        draws = EM.balanced_negatives(te[y[te] == 1], neg_te, a.seed, k, N_DRAWS, NEG_SEED)
        for v in variants:
            t0 = time.time()
            if v == "e_popularity":
                sc = T.popularity_scores(n_other, ntc, y, tr)
                info = {}
            else:
                vin, uniform, tab = spec[v]
                model, tab, info = T.train_one(vin, uniform, y, fit, val, a.seed * 100 + k, dev, cfg, table_t=tab)
                sc = np.full(len(y), np.nan)
                sc[te] = T.predict(model, vin, tab, te, dev, cfg.eval_chunk)
            oof[v][te] = sc[te]
            m = EM.fold_metrics(np.nan_to_num(sc, nan=0.0), y, te, draws)
            m.update(variant=v, seed=a.seed, fold=k, secs=round(time.time() - t0, 1), **info)
            rows.append(m)
            print("seed %d pli %d %-18s pos %d  bal_auprc %.3f (hasard %.3f)  full_auprc %.4f (hasard %.4f)  auroc %.3f  %s"
                  % (a.seed, k, v, m["n_pos"], m.get("bal_auprc", float("nan")), m.get("bal_chance", float("nan")), m.get("full_auprc", float("nan")),
                     m["prevalence"], m.get("full_auroc", float("nan")), info), flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    tag = "%s_%s_seed%d" % (a.disease, a.source, a.seed)
    np.savez(os.path.join(a.out_dir, "oof_%s.npz" % tag), y=y, fold_of=fold_of, drugs=table.drugs, groups=groups,
             variants=np.asarray(variants), **{"s_" + v: oof[v] for v in variants})
    cols = sorted({k for r in rows for k in r})
    with open(os.path.join(a.out_dir, "folds_%s.csv" % tag), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print("ecrit", tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
