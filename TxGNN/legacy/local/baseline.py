"""Step 2 of the ladder: pooling + a DistMult-style scorer on drug indication.

Drug    -> mean of embeddings of its target proteins, L2-normalised
Disease -> mean of embeddings of its associated proteins, L2-normalised

Pair features (--features):
  hadamard  x_d * x_k           logistic regression on this is DistMult with a
                                learned diagonal relation matrix, i.e. the same
                                decoder family as TxGNN / CellAwareGNN
  concat    [x_d, x_k]          additive only: the score is w_d.x_d + w_k.x_k,
                                which cannot express drug-disease compatibility.
                                Kept to document that this is why the first run
                                scored the same as random vectors.
  both      [x_d, x_k, x_d*x_k]

Negative sampling (--negatives):
  matched   for each positive (d, k), emit (d', k) with the disease held fixed
            and d' drawn from the empirical drug-degree distribution. Every
            disease then appears equally often in both classes, and drug
            popularity is matched between classes, so neither identity leaks.
  uniform   d' drawn uniformly over all drugs. This leaks: positives follow the
            true drug-degree distribution, negatives do not, so the model can
            score a pair from drug identity alone.

Split follows CellAwareGNN: 30% of each disease's indication edges to test
(at least one). Reverse edges never enter, since coverage.pkl already holds
deduplicated pairs.

Every run also prints a popularity-only baseline (train-set degree of the drug
and of the disease, no embeddings at all). Any embedding result must beat it.

First run caches a 14,782 x 1536 gene matrix (~91 MB) so later runs never
touch the 6.5 GB tensor again.

Usage:
  python -I baseline.py
  python -I baseline.py --embedding random
  python -I baseline.py --embedding esm2
  python -I baseline.py --features concat --negatives uniform   # the broken design
  python -I baseline.py --disease-space MONDO_grouped
"""

import argparse
import os
import pickle
import random

import numpy as np
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[4])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

EMB_DIR = f"{_BASE}/Protscape_release_final/embeddings/s2gae_att_k1_fixed_do04_uni5e6"
EMB = os.path.join(EMB_DIR, "protein_embeddings.pt")
COV = f"{_BASE}/coverage/coverage.pkl"
CACHE_DIR = f"{_BASE}/coverage"
GENE_CACHE = os.path.join(CACHE_DIR, "gene_means_protscape.npz")
SEQ_DIR = f"{_BASE}/Protscape_release_final/data/sequence_embeddings"
ESM_PLK = os.path.join(SEQ_DIR, "gene_protein_embeddings_esm2_3B_layer33.plk")
PROSTT5_PLK = os.path.join(SEQ_DIR, "gene_protein_embeddings_prostt5_1024.plk")


# ----------------------------------------------------------------- caching
def build_gene_means():
    """Mean-pool each gene's context vectors into one row. Cached to npz."""
    if os.path.exists(GENE_CACHE):
        z = np.load(GENE_CACHE, allow_pickle=True)
        print(f"gene cache: {GENE_CACHE}")
        return list(z["genes"]), z["X"]

    import torch
    print("building gene cache from the 6.5 GB tensor (mmap, one pass)")
    d = torch.load(EMB, map_location="cpu", weights_only=True, mmap=True)
    embs, names = d["embeddings"], d["protein_names"]

    gene_idx = {}
    rows = []
    dim = None
    for cell_id, t in embs.items():
        nm = names.get(cell_id) or names.get(str(cell_id))
        if nm is None:
            continue
        if dim is None:
            dim = int(t.shape[1])
        n = min(int(t.shape[0]), len(nm))
        arr = np.asarray(t[:n], dtype=np.float32)
        for i in range(n):
            g = str(nm[i]).upper()
            j = gene_idx.get(g)
            if j is None:
                j = gene_idx[g] = len(rows)
                rows.append([np.zeros(dim, dtype=np.float64), 0])
            rows[j][0] += arr[i]
            rows[j][1] += 1

    genes = sorted(gene_idx, key=lambda g: gene_idx[g])
    X = np.vstack([(rows[gene_idx[g]][0] / rows[gene_idx[g]][1]) for g in genes]).astype(np.float32)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez_compressed(GENE_CACHE, genes=np.array(genes, dtype=object), X=X)
    print(f"cached {X.shape[0]:,} genes x {X.shape[1]} dims -> {GENE_CACHE}")
    return genes, X


def read_seq_plk(path):
    """The .plk files are two-column DataFrames: gene_name, <Model>-Embeddings."""
    import pandas as pd
    with open(path, "rb") as f:
        df = pickle.load(f)
    if not isinstance(df, pd.DataFrame):
        raise SystemExit(f"{path}: expected a DataFrame, got {type(df)}")
    name_col = "gene_name"
    vec_col = [c for c in df.columns if c != name_col][0]
    out = {}
    for g, v in zip(df[name_col].astype(str), df[vec_col]):
        out[g.upper()] = np.asarray(v, dtype=np.float32).ravel()
    return out, vec_col


def load_sequence(genes, path):
    """One sequence embedding per gene, aligned to `genes`. Missing rows stay 0."""
    raw, col = read_seq_plk(path)
    dim = len(next(iter(raw.values())))
    X = np.zeros((len(genes), dim), dtype=np.float32)
    hit = 0
    for i, g in enumerate(genes):
        v = raw.get(g)
        if v is not None:
            X[i] = v
            hit += 1
    print(f"{col}: {hit:,}/{len(genes):,} genes matched, dim {dim} "
          f"({len(raw):,} genes in file)")
    return X


def load_esm2(genes):
    return load_sequence(genes, ESM_PLK)


def load_prostt5(genes):
    return load_sequence(genes, PROSTT5_PLK)


# -------------------------------------------------------------------- data
def pool(bag, gene_pos, X):
    """Mean of the rows of X for the genes in bag, L2-normalised."""
    idx = [gene_pos[g] for g in bag if g in gene_pos]
    if not idx:
        return None
    v = X[idx].mean(axis=0)
    n = np.linalg.norm(v)
    return v / n if n > 0 else None


def entity_bags(cov, gene_pos, space):
    """The covered gene set of each drug and each disease, as frozensets."""
    dbag = {d: frozenset(g for g in bag if g in gene_pos)
            for d, bag in cov["drug_targets"].items()}
    kbag = {}
    for key, bag in cov["disease_proteins"].items():
        key = tuple(key)
        if space != "both" and key[0] != space:
            continue
        kbag[key] = frozenset(g for g in bag if g in gene_pos)
    return dbag, kbag


def entity_index(cov, gene_pos, space):
    """Gene row indices of each drug and each disease, for pairwise similarity."""
    didx = {}
    for d, bag in cov["drug_targets"].items():
        a = np.array(sorted({gene_pos[g] for g in bag if g in gene_pos}), dtype=np.int32)
        if a.size:
            didx[d] = a
    kidx = {}
    for key, bag in cov["disease_proteins"].items():
        key = tuple(key)
        if space != "both" and key[0] != space:
            continue
        a = np.array(sorted({gene_pos[g] for g in bag if g in gene_pos}), dtype=np.int32)
        if a.size:
            kidx[key] = a
    return didx, kidx


def pair_feats(ia, ib, Xn):
    """Order statistics of the |A| x |B| cosine matrix between the two bags.

    The mean is what pooling each bag first and taking a dot product computes:
        <mean(A), mean(B)> = mean over all pairs of <a, b>
    so a single mechanistic pair is diluted by |A||B| - 1 irrelevant ones. The
    max and the top-k means express "one target is close to one disease protein"
    instead, which is the hypothesis the task is actually about.
    """
    S = (Xn[ia] @ Xn[ib].T).ravel()
    S = np.sort(S)[::-1]
    k3 = S[:3].mean()
    k10 = S[:10].mean()
    return np.array([S[0], k3, k10, S.mean(), S[-1]], dtype=np.float32)


def disease_background(keys, didx, kidx, Xn, deg_pool, rng, n=20):
    """Mean and sd of the similarity features over n arbitrary drugs, per disease.

    The raw max similarity scales with |B|, which runs from 2 to 997 across
    diseases. A single global linear model cannot know that 0.6 is remarkable
    for a disease with two proteins and unremarkable for one with 997. Scoring
    each pair against what ordinary drugs obtain on the SAME disease removes
    that scale, and turns the feature into "closer than a typical drug?".
    """
    bg = {}
    for key in keys:
        ib = kidx[key]
        rows = []
        for _ in range(n):
            d = rng.choice(deg_pool)
            if d in didx:
                rows.append(pair_feats(didx[d], ib, Xn))
        M = np.vstack(rows)
        bg[key] = (M.mean(axis=0), np.maximum(M.std(axis=0), 1e-6))
    return bg


def struct_feats(A, B):
    """Set-overlap features only. No embedding content whatsoever."""
    inter = len(A & B)
    uni = len(A | B)
    return np.array([
        np.log1p(len(A)),
        np.log1p(len(B)),
        np.log1p(inter),
        inter / uni if uni else 0.0,
        inter / min(len(A), len(B)) if A and B else 0.0,
    ], dtype=np.float32)


def entity_vectors(cov, gene_pos, X, space):
    drug_vec, dis_vec = {}, {}
    for drug, bag in cov["drug_targets"].items():
        v = pool(bag, gene_pos, X)
        if v is not None:
            drug_vec[drug] = v
    for key, bag in cov["disease_proteins"].items():
        key = tuple(key)
        if space != "both" and key[0] != space:
            continue
        v = pool(bag, gene_pos, X)
        if v is not None:
            dis_vec[key] = v
    return drug_vec, dis_vec


def featurise(pairs, drug_vec, dis_vec, mode, dbag=None, kbag=None,
              didx=None, kidx=None, Xn=None, bg=None):
    out = []
    for d, k in pairs:
        if mode in ("pairsim", "pairsim-z"):
            v = pair_feats(didx[d], kidx[k], Xn)
            if mode == "pairsim-z":
                m, s = bg[k]
                v = (v - m) / s
            out.append(np.concatenate([v, struct_feats(dbag[d], kbag[k])]))
            continue
        a, b = drug_vec[d], dis_vec[k]
        if mode == "overlap":
            out.append(struct_feats(dbag[d], kbag[k]))
        elif mode == "hadamard":
            out.append(a * b)
        elif mode == "hadamard+overlap":
            out.append(np.concatenate([a * b, struct_feats(dbag[d], kbag[k])]))
        elif mode == "concat":
            out.append(np.concatenate([a, b]))
        else:
            out.append(np.concatenate([a, b, a * b]))
    return np.vstack(out)


def build_dataset(cov, gene_pos, X, space, seed,
                  features="hadamard", negatives="matched", pairs="all"):
    drug_vec, dis_vec = entity_vectors(cov, gene_pos, X, space)
    dbag, kbag = entity_bags(cov, gene_pos, space)
    didx, kidx = entity_index(cov, gene_pos, space)
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)

    pos = [(d, tuple(k)) for d, k in cov["indications"]
           if d in drug_vec and tuple(k) in dis_vec]
    print(f"usable positive pairs: {len(pos):,}   "
          f"drugs {len(drug_vec):,}   diseases {len(dis_vec):,}")
    if not pos:
        raise SystemExit("no usable pairs for this disease space")

    # every true indication, so a pair filtered out below can never be
    # handed back as a negative
    all_pos = set(pos)

    n_disjoint = sum(1 for d, k in pos if not (dbag[d] & kbag[k]))
    print(f"positives with no shared protein: {n_disjoint:,} "
          f"({100 * n_disjoint / len(pos):.1f}%)")

    # how much a mean over all |A|x|B| protein pairs dilutes one mechanism
    prod = np.array([len(dbag[d]) * len(kbag[k]) for d, k in pos])
    qs = np.percentile(prod, [50, 75, 90, 99])
    print(f"|A|x|B| over positives: median {qs[0]:.0f}  p75 {qs[1]:.0f}  "
          f"p90 {qs[2]:.0f}  p99 {qs[3]:.0f}  max {prod.max():,}")
    print(f"  share of positives with >20 protein pairs: "
          f"{100 * (prod > 20).mean():.1f}%")

    def ok(d, k):
        if pairs == "disjoint":
            return not (dbag[d] & kbag[k])
        if pairs == "overlapping":
            return bool(dbag[d] & kbag[k])
        return True

    if pairs != "all":
        pos = [p for p in pos if ok(*p)]
        print(f"after --pairs {pairs}: {len(pos):,} positives")
        if len(pos) < 50:
            raise SystemExit("too few positives left to split")

    # --- CellAwareGNN split: 30% of each disease's edges to test, min 1
    rng = random.Random(seed)
    by_dis = {}
    for p in pos:
        by_dis.setdefault(p[1], []).append(p)
    train_pos, test_pos = [], []
    for key, edges in sorted(by_dis.items()):
        rng.shuffle(edges)
        k = max(1, int(round(0.3 * len(edges))))
        test_pos += edges[:k]
        train_pos += edges[k:]

    pos_set = all_pos
    drugs = sorted(drug_vec)
    # empirical drug-degree distribution over indications, for matched sampling
    degree = {d: 0 for d in drugs}
    for d, _ in pos:
        degree[d] += 1
    deg_pool = [d for d in drugs for _ in range(degree[d])] or drugs

    # shared across the train and test calls, so a negative pair drawn for one
    # split can never be drawn again for the other
    seen = set()

    def sample_negatives(positives):
        """One negative per positive, disease held fixed."""
        out = []
        for _, key in positives:
            for _ in range(200):
                d = (rng.choice(deg_pool) if negatives == "matched"
                     else rng.choice(drugs))
                if (d, key) in pos_set or (d, key) in seen:
                    continue
                if not ok(d, key):
                    continue
                seen.add((d, key))
                out.append((d, key))
                break
        return out

    train_neg = sample_negatives(train_pos)
    test_neg = sample_negatives(test_pos)

    # audit: the four sets must be pairwise disjoint
    clash = set(train_neg) & set(test_neg)
    leak = (set(train_pos) | set(train_neg)) & (set(test_pos) | set(test_neg))
    print(f"audit: train/test negative collisions {len(clash)}   "
          f"any shared pair {len(leak)}")

    bg = None
    if features == "pairsim-z":
        keys = {k for _, k in train_pos + test_pos + train_neg + test_neg}
        print(f"building background over {len(keys):,} diseases, 20 drugs each")
        bg = disease_background(keys, didx, kidx, Xn, deg_pool, rng)

    def F(p):
        return featurise(p, drug_vec, dis_vec, features, dbag, kbag,
                         didx, kidx, Xn, bg)

    Xtr = np.vstack([F(train_pos), F(train_neg)])
    ytr = np.r_[np.ones(len(train_pos)), np.zeros(len(train_neg))]
    Xte = np.vstack([F(test_pos), F(test_neg)])
    yte = np.r_[np.ones(len(test_pos)), np.zeros(len(test_neg))]
    print(f"features={features}  negatives={negatives}  pairs={pairs}   "
          f"train {Xtr.shape}   test {Xte.shape}")

    meta = {"train_pos": train_pos, "train_neg": train_neg,
            "test_pos": test_pos, "test_neg": test_neg}
    return Xtr, ytr, Xte, yte, meta


# ------------------------------------------------------------------- model
def run(Xtr, ytr, Xte, yte, seed, verbose=False):
    import time

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, C=1.0, random_state=seed)
    t0 = time.time()
    clf.fit(sc.transform(Xtr), ytr)
    dt = time.time() - t0
    n_it = int(np.ravel(clf.n_iter_)[0])
    if verbose:
        conv = "converged" if n_it < 3000 else "HIT max_iter, NOT converged"
        print(f"fit: {dt:.2f}s   lbfgs iterations {n_it}/3000   {conv}")
        tr = clf.predict_proba(sc.transform(Xtr))[:, 1]
        print(f"train AUPRC {average_precision_score(ytr, tr):.4f}   "
              f"(gap to test shows how much is memorised)")
    p = clf.predict_proba(sc.transform(Xte))[:, 1]
    return average_precision_score(yte, p), roc_auc_score(yte, p)


def popularity_baseline(meta):
    """No embeddings: score a test pair by train-set degree of each side."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    dcount, kcount = {}, {}
    for d, k in meta["train_pos"]:
        dcount[d] = dcount.get(d, 0) + 1
        kcount[k] = kcount.get(k, 0) + 1

    pairs = meta["test_pos"] + meta["test_neg"]
    y = np.r_[np.ones(len(meta["test_pos"])), np.zeros(len(meta["test_neg"]))]
    s = np.array([np.log1p(dcount.get(d, 0)) + np.log1p(kcount.get(k, 0))
                  for d, k in pairs])
    return average_precision_score(y, s), roc_auc_score(y, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--disease-space", default="MONDO",
                    choices=["MONDO", "MONDO_grouped", "both"])
    ap.add_argument("--embedding", default="protscape",
                    choices=["protscape", "esm2", "prostt5", "random"])
    ap.add_argument("--features", default="hadamard",
                    choices=["hadamard", "concat", "both",
                             "overlap", "hadamard+overlap",
                             "pairsim", "pairsim-z"])
    ap.add_argument("--negatives", default="matched",
                    choices=["matched", "uniform"])
    ap.add_argument("--pairs", default="all",
                    choices=["all", "disjoint", "overlapping"])
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    genes, X = build_gene_means()

    if args.embedding == "esm2":
        X = load_esm2(genes)
    elif args.embedding == "prostt5":
        X = load_prostt5(genes)
    elif args.embedding == "random":
        rs = np.random.RandomState(args.seed)
        X = rs.normal(size=X.shape).astype(np.float32)
        print(f"random control: dim {X.shape[1]}")

    gene_pos = {g: i for i, g in enumerate(genes)}
    with open(COV, "rb") as f:
        cov = pickle.load(f)

    Xtr, ytr, Xte, yte, meta = build_dataset(
        cov, gene_pos, X, args.disease_space, args.seed,
        features=args.features, negatives=args.negatives, pairs=args.pairs)
    auprc, auroc = run(Xtr, ytr, Xte, yte, args.seed, verbose=True)
    pop_auprc, pop_auroc = popularity_baseline(meta)

    print()
    print("=" * 62)
    print(f"embedding={args.embedding}  features={args.features}  "
          f"negatives={args.negatives}  pairs={args.pairs}")
    print(f"space={args.disease_space}  seed={args.seed}")
    print(f"AUPRC = {auprc:.4f}     AUROC = {auroc:.4f}")
    print(f"popularity-only baseline   AUPRC = {pop_auprc:.4f}   "
          f"AUROC = {pop_auroc:.4f}")
    print("=" * 62)


if __name__ == "__main__":
    main()
