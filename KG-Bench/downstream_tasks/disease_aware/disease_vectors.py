"""Build the fixed disease vectors e_d once, for all 15 diseases.

e_d = mean protein vector over the disease's Open Targets genetic_association
genes (indirect, any score), minus the disease's own labelled proteins
(positives and negatives), as chosen at the step-2 gate. Two versions:
  protscape  context-averaged ProtScape vectors (hc_means.pt)
  esm2       ESM2 sequence vectors (BOS, release file), for the control arm
Each is standardised with atlas-wide per-dimension statistics of its own
protein table: label-free and independent of which diseases are trained on.

Usage: python -m downstream_tasks.disease_aware.disease_vectors [--force]
"""

import argparse
import json

import numpy as np
import torch

from ..data.loaders import load_esm_embeddings
from .gate import genetic_gene_sets, load_label_sets
from .settings import DISEASES, load_settings


def standardised_means(table, gene_index, gene_sets, diseases):
    mu = table.mean(axis=0)
    sd = np.maximum(table.std(axis=0), 1e-8)
    vecs, counts = [], {}
    for d in diseases:
        rows = [gene_index[g] for g in sorted(gene_sets[d]) if g in gene_index]
        if not rows:
            raise ValueError(f"No genes left for {d}")
        counts[d] = len(rows)
        vecs.append((table[rows].mean(axis=0) - mu) / sd)
    return torch.from_numpy(np.stack(vecs).astype(np.float32)), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    settings = load_settings()
    out = settings.cache_dir / "disease_vectors.pt"
    if out.exists() and not args.force:
        print(f"[SKIP] {out} exists")
        return

    D = list(DISEASES)
    pos, neg = load_label_sets(settings, D)
    hc = torch.load(settings.cache_dir / "hc_means.pt", weights_only=True)
    atlas = {g: i for i, g in enumerate(hc["genes"])}
    G = genetic_gene_sets(settings, D, atlas)
    # Same genes for both versions (atlas-covered), so only the representation differs.
    sets = {d: (set(G[d]) & set(atlas)) - pos[d] - neg[d] for d in D}

    e_ps, n_ps = standardised_means(hc["means"].numpy(), atlas, sets, D)
    esm = load_esm_embeddings(settings.esm2_embeddings)
    esm_genes = sorted(esm)
    e_esm, n_esm = standardised_means(
        np.stack([esm[g] for g in esm_genes]), {g: i for i, g in enumerate(esm_genes)}, sets, D
    )
    torch.save(
        {"diseases": D, "protscape": e_ps, "esm2": e_esm,
         "n_genes": {"protscape": n_ps, "esm2": n_esm},
         "genes": {d: sorted(sets[d]) for d in D}},
        out,
    )
    print(json.dumps({"protscape_n_genes": n_ps, "esm2_n_genes": n_esm}))
    print(f"[OK] {out}")


if __name__ == "__main__":
    main()
