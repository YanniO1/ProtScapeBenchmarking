"""Step 2 gate: do candidate disease vectors carry target information?

For each candidate disease representation, correlate its disease x disease
cosine-similarity matrix with the Jaccard overlap of the diseases' positive
target sets (Spearman over the off-diagonal pairs, one-sided Mantel
permutation p-value), and list each disease's nearest neighbours.

Candidates
  text      frozen biomedical text encoder ([CLS]) on "<name>. <description>"
            from the Open Targets disease table of the labels' release
  text_name the same on the name only (reference)
  genetic   mean context-averaged ProtScape vector over the disease's Open
            Targets genetic_association genes (indirect, i.e. incl. descendants,
            matching the label definition). No ChEMBL / drug evidence.
  ref_genetic_jaccard  Jaccard of the genetic gene sets themselves: how much
            of 'genetic' is gene identity rather than embedding geometry.

Usage: python -m downstream_tasks.disease_aware.gate [--diseases ...] [--force]
"""

import argparse
import json
import time

import numpy as np
import torch
from scipy.stats import spearmanr

from ..data.partitions import load_task_partition
from ..data_processing.therapeutic_target_processing import (
    detect_table_files,
    iter_records,
    load_association_scores,
    load_target_symbols,
)
from .settings import DISEASE_NAMES, DISEASES, load_settings, task_name


# ---------------------------------------------------------------- labels
def load_label_sets(settings, diseases):
    pos, neg = {}, {}
    for d in diseases:
        genes, labels, _, _ = load_task_partition(task_name(d), settings.label_csv(d))
        y = labels[:, 0] > 0
        pos[d] = {g for g, v in zip(genes, y) if v}
        neg[d] = {g for g, v in zip(genes, y) if not v}
    return pos, neg


def jaccard_matrix(sets, diseases):
    n = len(diseases)
    J = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = sets[diseases[i]], sets[diseases[j]]
            J[i, j] = J[j, i] = len(a & b) / max(len(a | b), 1)
    return J


# ---------------------------------------------------------------- text vectors
def disease_texts(settings, diseases):
    files, fmt = detect_table_files(settings.ot_root / settings.ot_release / "disease", "parquet")
    rows = {
        r["id"]: r
        for r in iter_records(files, fmt, columns=["id", "name", "description"],
                              filters=[("id", "in", list(diseases))])
    }
    missing = set(diseases) - set(rows)
    if missing:
        raise ValueError(f"Diseases absent from the OT disease table: {sorted(missing)}")
    return {d: (str(rows[d]["name"]), str(rows[d]["description"] or "")) for d in diseases}


@torch.no_grad()
def encode_texts(model_dir, texts):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True).eval()
    batch = tok(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
    return model(**batch).last_hidden_state[:, 0].numpy()  # [CLS], as in SapBERT


# ---------------------------------------------------------------- genetic vectors
def genetic_gene_sets(settings, diseases, atlas_genes):
    ot = settings.ot_root / settings.ot_release
    symbols = load_target_symbols(ot / "target", "parquet", ppi_genes=set(atlas_genes))
    assoc = load_association_scores(
        ot / "association_by_datatype_indirect", diseases, symbols, "parquet", settings.ot_release
    )
    return {
        d: {g: s["genetic_association"] for g, s in assoc[d].items() if "genetic_association" in s}
        for d in diseases
    }


# ---------------------------------------------------------------- statistics
def cosine(V, center):
    V = V - V.mean(axis=0, keepdims=True) if center else V
    V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    return V @ V.T


def mantel(S, J, n_perm, seed):
    """Spearman(S, J) over the upper triangle; one-sided permutation p (H1: rho > 0)."""
    n = S.shape[0]
    iu = np.triu_indices(n, 1)
    if len(iu[0]) < 3:
        return float("nan"), float("nan")
    rho = spearmanr(S[iu], J[iu]).correlation
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        p = rng.permutation(n)
        if spearmanr(S[np.ix_(p, p)][iu], J[iu]).correlation >= rho:
            hits += 1
    return float(rho), (hits + 1) / (n_perm + 1)


def neighbours(S, diseases, k=3):
    out = {}
    for i, d in enumerate(diseases):
        order = [j for j in np.argsort(-S[i]) if j != i][:k]
        out[d] = [(diseases[j], round(float(S[i, j]), 3)) for j in order]
    return out


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diseases", nargs="*", default=list(DISEASES))
    parser.add_argument(
        "--exclude-own-cohort", action="store_true",
        help="Drop each disease's own labelled proteins (positives and negatives) from its "
             "genetic gene set, so the vector cannot encode the label-exclusion rule.",
    )
    parser.add_argument("--min-genetic-scores", nargs="*", type=float, default=[0.0, 0.5])
    parser.add_argument("--n-perm", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    settings = load_settings()
    out_dir = settings.output_dir / "gate"
    out_json = out_dir / ("gate_exclude_own.json" if args.exclude_own_cohort else "gate.json")
    if out_json.exists() and not args.force:
        print(f"[SKIP] {out_json} exists (use --force)")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    D = list(args.diseases)
    short = {d: DISEASE_NAMES.get(d, d) for d in D}

    pos, neg = load_label_sets(settings, D)
    J = jaccard_matrix(pos, D)

    hc = torch.load(settings.cache_dir / "hc_means.pt", weights_only=True)
    atlas = {g: i for i, g in enumerate(hc["genes"])}
    means = hc["means"].numpy()

    candidates = {}  # name -> (similarity matrix centered, raw, description)
    texts = disease_texts(settings, D)
    full = [f"{n}. {desc}".strip() for n, desc in (texts[d] for d in D)]
    names = [texts[d][0] for d in D]
    Vt = encode_texts(settings.text_model_dir, full)
    Vn = encode_texts(settings.text_model_dir, names)
    candidates["text"] = Vt
    candidates["text_name"] = Vn

    G = genetic_gene_sets(settings, D, atlas)
    coverage = {}
    for thr in args.min_genetic_scores:
        sets = {
            d: {g for g, s in G[d].items() if s >= thr and g in atlas}
            - ((pos[d] | neg[d]) if args.exclude_own_cohort else set())
            for d in D
        }
        empty = [d for d in D if not sets[d]]
        coverage[thr] = {d: len(sets[d]) for d in D}
        if empty:
            print(f"[WARN] genetic>= {thr}: no atlas genes for {empty}; candidate skipped")
            continue
        candidates[f"genetic_min{thr:g}"] = np.stack(
            [means[[atlas[g] for g in sorted(sets[d])]].mean(axis=0) for d in D]
        )
        candidates[f"ref_genetic_jaccard_min{thr:g}"] = jaccard_matrix(sets, D)

    results = {}
    for name, V in candidates.items():
        if name.startswith("ref_"):
            sims = {"set": V}
        else:
            sims = {"centered": cosine(V, True), "raw": cosine(V, False)}
        results[name] = {}
        for kind, S in sims.items():
            rho, p = mantel(S, J, args.n_perm, args.seed)
            results[name][kind] = {"spearman": rho, "mantel_p": p, "neighbours": neighbours(S, D)}
        print(f"{name:32s} " + "  ".join(
            f"{k}: rho={v['spearman']:+.3f} p={v['mantel_p']:.4f}" for k, v in results[name].items()
        ), flush=True)

    # Leakage audit: genetic genes vs the task's own labels. Negatives were meant to
    # exclude any non-literature association, so genetic genes in the cohort skew positive.
    audit = {}
    for d in D:
        g = set(G[d])
        n_gc = len(g & (pos[d] | neg[d]))
        audit[d] = {
            "pos_rate_cohort": round(len(pos[d]) / max(len(pos[d]) + len(neg[d]), 1), 3),
            "pos_rate_genetic_in_cohort": round(len(g & pos[d]) / n_gc, 3) if n_gc else None,
            "n_genetic": len(g),
            "n_genetic_in_atlas": len(g & set(atlas)),
            "n_pos": len(pos[d]),
            "n_neg": len(neg[d]),
            "genetic_and_pos": len(g & pos[d]),
            "genetic_and_neg": len(g & neg[d]),
            "frac_pos_genetic": round(len(g & pos[d]) / max(len(pos[d]), 1), 3),
        }

    report = {
        "diseases": D,
        "names": short,
        "texts": {d: {"name": texts[d][0], "description": texts[d][1]} for d in D},
        "n_pairs": len(D) * (len(D) - 1) // 2,
        "n_perm": args.n_perm,
        "mantel": "one-sided, H1 rho>0, simultaneous row/column permutation, p=(hits+1)/(n+1)",
        "jaccard": J.tolist(),
        "jaccard_neighbours": neighbours(J, D),
        "genetic_coverage": {str(k): v for k, v in coverage.items()},
        "results": results,
        "leakage_audit": audit,
        "text_model": settings.text_model,
        "ot_release": settings.ot_release,
        "exclude_own_cohort": args.exclude_own_cohort,
        "seconds": round(time.time() - t0, 1),
    }
    out_json.write_text(json.dumps(report, indent=2))
    print(f"[OK] {out_json} ({report['seconds']}s)")


if __name__ == "__main__":
    main()
