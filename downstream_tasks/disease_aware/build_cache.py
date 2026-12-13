"""Read protein_embeddings.pt once and write a compact per-protein cache.

Outputs in <cache_dir>:
  hc_means.pt  context-averaged ProtScape vector for every atlas protein
               (used for genetic-evidence disease vectors and as a mean-pool control)
  hc_bags.pt   ragged context bags for the union of the 15 task cohorts, flat:
               X [M, d], ptr [n+1], ctx [M] (cell id per row)
  esm2.pt      ESM2 sequence vectors for the same cohort union
  meta.json    provenance

Usage: python -m downstream_tasks.disease_aware.build_cache [--max-cells N] [--diseases ...]
"""

import argparse
import json
import time

import numpy as np
import torch

from ..data.loaders import build_gene_contexts_from_hc, build_gene_means_from_hc, load_esm_embeddings
from ..data.partitions import load_task_partition
from .settings import DISEASES, load_settings, task_name


def cohort_union(settings, diseases):
    genes = set()
    for disease in diseases:
        cohort, _, _, _ = load_task_partition(task_name(disease), settings.label_csv(disease))
        genes.update(cohort)
    return sorted(genes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diseases", nargs="*", default=list(DISEASES))
    parser.add_argument("--max-cells", type=int, default=None, help="Local smoke test only.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    settings = load_settings()
    out = settings.cache_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out / "meta.json").exists() and not args.force:
        print(f"[SKIP] cache exists: {out} (use --force to rebuild)")
        return

    t0 = time.time()
    genes = cohort_union(settings, args.diseases)
    print(f"cohort union over {len(args.diseases)} diseases: {len(genes)} proteins", flush=True)

    src = settings.protein_embeddings
    print(f"loading {src} (mmap)", flush=True)
    emb = torch.load(src, map_location="cpu", weights_only=True, mmap=True)
    if args.max_cells is not None:
        keep = list(emb["embeddings"])[: args.max_cells]
        emb = {**emb, "embeddings": {c: emb["embeddings"][c] for c in keep}}

    # All atlas proteins: context-averaged vectors.
    means, cells = build_gene_means_from_hc(emb)
    mean_genes = sorted(means)
    torch.save(
        {
            "genes": mean_genes,
            "means": torch.from_numpy(np.stack([means[g] for g in mean_genes])),
            "n_ctx": torch.tensor([len(cells[g]) for g in mean_genes]),
        },
        out / "hc_means.pt",
    )
    print(f"hc_means: {len(mean_genes)} proteins ({time.time() - t0:.0f}s)", flush=True)

    # Cohort proteins: full context bags.
    vecs, ctx = build_gene_contexts_from_hc(emb, set(genes))
    missing = [g for g in genes if g not in vecs]
    if missing and args.max_cells is None:
        raise ValueError(f"{len(missing)} cohort proteins have no contexts, e.g. {missing[:5]}")
    bag_genes = [g for g in genes if g in vecs]
    sizes = torch.tensor([len(vecs[g]) for g in bag_genes])
    ptr = torch.zeros(len(bag_genes) + 1, dtype=torch.long)
    ptr[1:] = torch.cumsum(sizes, 0)
    torch.save(
        {
            "genes": bag_genes,
            "X": torch.from_numpy(np.concatenate([np.stack(vecs[g]) for g in bag_genes])),
            "ptr": ptr,
            "ctx": torch.tensor([int(c) for g in bag_genes for c in ctx[g]]),
            "cell_ids": [int(c) for c in emb["cell_ids"]],
            "cell_names": [str(c) for c in emb["cell_names"]],
        },
        out / "hc_bags.pt",
    )
    print(
        f"hc_bags: {len(bag_genes)} proteins, {int(ptr[-1])} instances, bag size "
        f"min/median/max {int(sizes.min())}/{int(sizes.median())}/{int(sizes.max())} "
        f"({time.time() - t0:.0f}s)",
        flush=True,
    )
    del emb

    esm = load_esm_embeddings(settings.esm2_embeddings)
    esm_genes = [g for g in bag_genes if g in esm]
    torch.save(
        {"genes": esm_genes, "X": torch.from_numpy(np.stack([esm[g] for g in esm_genes]))},
        out / "esm2.pt",
    )
    print(f"esm2: {len(esm_genes)} proteins, dim {len(esm[esm_genes[0]])}", flush=True)

    meta = {
        "source": str(src),
        "source_bytes": src.stat().st_size,
        "inference_model": settings.inference_model,
        "esm2_source": str(settings.esm2_embeddings),
        "diseases": args.diseases,
        "max_cells": args.max_cells,
        "dim": int(next(iter(means.values())).shape[0]),
        "n_atlas_proteins": len(mean_genes),
        "n_cohort_proteins": len(bag_genes),
        "seconds": round(time.time() - t0, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print("[OK]", json.dumps(meta))


if __name__ == "__main__":
    main()
