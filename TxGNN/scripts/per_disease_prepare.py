#!/usr/bin/env python
"""Prepare les donnees de l'ABMIL « par maladie » : etiquettes, candidats, sacs 1536-d et 100-d.

Disjoint de toute maladie : les candidats (medicaments avec >= 1 cible couverte) et leurs sacs sont les MEMES pour
toutes les maladies, donc UN cache sert Parkinson et les maladies secondaires.

  --labels-only : n'ecrit RIEN, imprime les comptes (positifs, candidats, medicaments ecartes, tailles de sac) et les
                  5 maladies secondaires. Sans torch, quelques Go de memoire, utilisable sur la session de login.
  (sans option) : lit les 1536-d dans le .pt de 6,9 Go (mmap) -> a lancer par sbatch (voir slurm/per_disease_prepare.sbatch).
  --max-genes N : essai de lecture sur les N premiers genes cibles seulement (verification d'alignement, petite memoire).
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common", "src"))

from protscape_cagnn.features.io import load_feature_dir  # noqa: E402
from protscape_cagnn.injection.match import load_node_table, match_symbols  # noqa: E402
from protscape_cagnn.perdisease import labels as L  # noqa: E402
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[3])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

KG = f"{_CAGNN_ROOT}/kg1"
FEATURES = f"{_CAGNN_ROOT}/features"
EMB = f"{_BASE}/Protscape_release_final/embeddings/s2gae_att_k1_fixed_do04_uni5e6_paper_20260510/protein_embeddings.pt"
OUT = f"{_CAGNN_ROOT}/per_disease/cache"
PARKINSON = "0005180"


def covered_genes(nodes_full):
    """``(symbols_protscape, cle_gene)`` des genes ProtScape appariennt a un noeud, par symbole MAJUSCULE (match.py)."""
    feat = load_feature_dir(FEATURES)
    g = nodes_full[nodes_full.node_type == "gene/protein"]
    prime = {}
    for idx, nm in zip(g.node_index.astype(int), g.node_name):
        if isinstance(nm, str):
            prime.setdefault(nm.upper(), []).append(int(idx))
    frows, nrows, rep = match_symbols(feat.genes, prime)
    print(rep.summary())
    return feat, np.asarray(feat.genes)[frows], nrows


def main(argv=None):
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-only", action="store_true")
    ap.add_argument("--max-genes", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)

    nodes = pd.read_csv(os.path.join(KG, "node.csv"), sep="\t", dtype=str)
    kg = L.read_kg(KG)
    feat, sym, keys = covered_genes(nodes)
    table = L.build_drug_table(kg, keys)
    pd_ = L.find_disease(nodes, PARKINSON)
    y = L.disease_labels(kg, table, pd_)
    bag_genes = sorted({int(g) for t in table.targets for g in t})
    gi = {int(k): s for k, s in zip(keys, sym)}
    sizes = np.diff(feat.offsets)
    fsz = {s: int(sizes[i]) for i, s in enumerate(feat.genes)}
    drug_bag = np.asarray([sum(fsz[gi[int(g)]] for g in t) for t in table.targets])
    contra = {int(d) for d, s in kg.other if int(s) == pd_}
    print("MALADIE Parkinson : node_index %d (%s)" % (pd_, kg.names[pd_]))
    print("medicaments avec cible dans le KG : %d ; ecartes (aucune cible couverte) : %d ; candidats : %d"
          % (table.n_drugs_with_targets, table.n_dropped, len(table)))
    print("positifs parmi les candidats : %d / %d indications du KG ; negatifs : %d ; prevalence %.4f"
          % (y.sum(), sum(1 for d, s in kg.ind if int(s) == pd_), (1 - y).sum(), y.mean()))
    print("negatifs contre-indiques / hors AMM pour Parkinson (restent negatifs) : %d"
          % sum(1 for d in table.drugs[y == 0] if int(d) in contra))
    print("cibles couvertes par medicament : moyenne %.2f, mediane %.0f ; taille de sac (instances) : moyenne %.1f, mediane %.0f, max %d"
          % (np.mean([len(t) for t in table.targets]), np.median([len(t) for t in table.targets]),
             drug_bag.mean(), np.median(drug_bag), drug_bag.max()))
    print("genes cibles distincts : %d ; instances 1536-d a extraire : %d (%.2f Go en float32)"
          % (len(bag_genes), sum(fsz[gi[g]] for g in bag_genes), sum(fsz[gi[g]] for g in bag_genes) * 1536 * 4 / 1e9))
    cnt = L.positives_per_disease(kg, table)
    sec = L.pick_secondary(cnt, pd_, 5)
    print("MALADIES SECONDAIRES (plus de positifs candidats, hors Parkinson, egalites -> plus petit node_index) :")
    for d, c in sec:
        print("  node_index %d  %-60s %d positifs" % (d, kg.names[d], c))
    if a.labels_only:
        return 0

    import torch
    from protscape_cagnn.perdisease import extract as X
    os.makedirs(a.out, exist_ok=True)
    wanted = [gi[g] for g in bag_genes]
    if a.max_genes:
        wanted = wanted[:a.max_genes]
    blob = torch.load(EMB, map_location="cpu", weights_only=True, mmap=True)
    cell_ids = list(blob["cell_ids"])
    genes, offsets, ctx_pos, src_row = X.plan_rows(blob["protein_names"], cell_ids, wanted)
    print("genes lus : %d, instances : %d" % (len(genes), len(ctx_pos)))
    x1536 = X.read_1536(blob["embeddings"], cell_ids, ctx_pos, src_row)
    x100 = X.read_100(feat, genes, offsets, ctx_pos)
    s2k = {s: int(k) for k, s in zip(keys, sym)}
    out = a.out if not a.max_genes else a.out + "_probe"
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "gene_keys.npy"), np.asarray([s2k[g] for g in genes], dtype=np.int64))
    np.save(os.path.join(out, "offsets.npy"), offsets)
    np.save(os.path.join(out, "ctx_pos.npy"), ctx_pos)
    np.save(os.path.join(out, "x1536.npy"), x1536)
    np.save(os.path.join(out, "x100.npy"), x100)
    with open(os.path.join(out, "symbols.txt"), "w") as fh:
        fh.write("\n".join(genes) + "\n")
    with open(os.path.join(out, "report.json"), "w") as fh:
        json.dump({"n_genes": len(genes), "n_instances": int(len(ctx_pos)), "dtype_1536": str(x1536.dtype),
                   "bytes_1536": int(x1536.nbytes), "max_genes": a.max_genes}, fh, indent=1)
    print("ecrit dans %s : x1536 %s %s (%.2f Go), x100 %s" % (out, x1536.shape, x1536.dtype, x1536.nbytes / 1e9, x100.shape))
    return 0


if __name__ == "__main__":
    sys.exit(main())
