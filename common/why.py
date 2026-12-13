#!/usr/bin/env -S python -I
#SBATCH --job-name=why
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=logs/why_%j.log
"""why.py : why did the light-route test say that cellular context does not help?

On the cluster:   sbatch why.py        (CPU only, the GPU is just the way in)

Independent of every other script of the project: everything is rebuilt from
kg.csv and protein_embeddings.pt.

It separates three explanations.
  1. The wiring is broken    (vectors attached to the wrong proteins).
  2. The exam is wrong       (it rewards famous drugs, so no description of
                              proteins could ever win).
  3. The content is useless  (even a fair exam sees nothing).

Words used in the output
  popularity  how many OTHER diseases a drug treats + how many proteins it has
  name tags   WHICH proteins a drug touches, knowing nothing about them
  sequence    what these proteins are made of (ESM-2), no cells involved
  ProtScape   what these proteins are like in cells + the list of those cells
  scrambled   the same ProtScape data handed to the wrong proteins. The only
              fair control: same shapes, same sizes, no meaning. 99 copies.

Three exams
  old   true drugs against ANY other drug, even those that treat nothing at all
  fair  true drugs against drugs that treat OTHER diseases and are equally
        popular (this is the kind of exam used in ProtScape's own paper)
  new   the fair exam, only on drugs sharing no target with the true drugs seen
        in training: name tags cannot help there, only content can

Two ways to describe a drug
  as run    every linked protein, enzymes and pumps included, flat bag
  repaired  true targets only, one vote per protein, each cell's average removed

RULES FIXED BEFORE ANY RUN ON REAL DATA (repaired version, lambda 1)
  R1 wiring works     protein partners look alike: AUROC >= 0.60, and on planted
                      diseases ProtScape - scrambled >= 0.05 in exam "new"
  R2 old exam biased  popularity loses >= 0.10 AUROC from "old" to "fair"
  To "win" = beat ALL 99 scrambled copies, and their average by 0.02 or more.
  R3 content helps    ProtScape wins in "fair"
  R4 real biology     ProtScape wins in "new"
  R5 cells matter     the list of cells alone, without any vector, wins in "fair"
  R6 adding helps     popularity + tags + sequence + ProtScape does better than
                      the same without ProtScape in "fair" (95% interval above
                      0) and beats ALL 99 versions with scrambled ProtScape
  The 0.02 margin was set on invented worlds where proteins do not matter: there
  ProtScape still beats the copies by up to 0.006, because drugs often hit
  several proteins of one family. Everything is printed whatever the outcome.

Checks on invented data, where the right answer is known
  python why.py --fake cells    cell programmes decide which drug works
  python why.py --fake family   protein families decide, cells are irrelevant
  python why.py --fake null     nothing about proteins matters
"""
import argparse
import csv
import json
import os
import pickle
import time

os.environ.setdefault("OMP_NUM_THREADS",
                      os.environ.get("SLURM_CPUS_PER_TASK", "8"))
import numpy as np                                                  # noqa: E402
from scipy import sparse                                            # noqa: E402
from scipy.linalg import cho_factor, cho_solve                      # noqa: E402
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[2])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

REL = f"{_BASE}/Protscape_release_final/"
KG = f"{_BASE}/primekg/kg.csv"
EMB = (REL + "embeddings/s2gae_att_k1_fixed_do04_uni5e6_paper_20260510/"
       "protein_embeddings.pt")
ESM = REL + "data/sequence_embeddings/gene_protein_embeddings_esm2_3B_layer33.plk"
OUT = f"{_CAGNN_ROOT}/why"
BINS = np.array([1, 2, 3, 4, 5, 7, 10, 15, 25])     # classes of popularity
PS, CELL = "ProtScape", "  its cell list alone"
POP, ADD = "popularity", "popularity + ProtScape"
ALL0, ALL1 = "everything but ProtScape", "everything + ProtScape"
RUN = "ProtScape, as run"
T0 = time.time()


def say(*a):
    print(*a, flush=True)


def title(s):
    say("\n" + "=" * 78 + "\n" + s + "\n" + "=" * 78)


def unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


# ------------------------------------------------------------------ real data
def read_kg(path):
    """links: drug -> {gene: {types}} ; ind: {(drug, disease)} ; ppi: {(g, g)}"""
    links, ind, name, ppi, n = {}, set(), {}, set(), {}
    with open(path, encoding="utf-8", newline="") as fh:
        head = next(csv.reader([fh.readline()]))
        if head[0] != "relation":
            raise SystemExit("unexpected header in kg.csv: %s" % head)
        c = {k: i for i, k in enumerate(head)}
        keep = ("drug_protein,", "indication,", "protein_protein,")
        for r in csv.reader(line for line in fh if line.startswith(keep)):
            rel = r[0]
            n[rel] = n.get(rel, 0) + 1
            if rel == "protein_protein":
                ppi.add((r[c["x_name"]].upper(), r[c["y_name"]].upper()))
                continue
            a, b = ("x", "y") if r[c["x_type"]] == "drug" else ("y", "x")
            d = r[c[a + "_id"]]
            if rel == "drug_protein":
                g = r[c[b + "_name"]].upper()
                links.setdefault(d, {}).setdefault(g, set()).add(
                    r[c["display_relation"]].strip().lower())
            else:
                k = (r[c[b + "_source"]], r[c[b + "_id"]])
                ind.add((d, k))
                name[k] = r[c[b + "_name"]]
    say("kg.csv rows: %s (expected drug_protein 51306, indication 18776)" % n)
    labels = {t for S in links.values() for ts in S.values() for t in ts}
    if "target" not in labels:
        raise SystemExit("no link is labelled 'target', found: %s" % labels)
    return links, ind, name, ppi


def read_vectors(path, genes):
    """One pass over the 207 cell contexts, only for the proteins we need."""
    import torch
    blob = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    emb, names = blob["embeddings"], blob["protein_names"]
    pos = {g: i for i, g in enumerate(genes)}
    G, C = len(genes), len(emb)
    raw = ctr = None
    cnt, pres = np.zeros(G), np.zeros((G, C), dtype=bool)
    s1 = s2 = 0.0
    cm, cn = [], []
    for ci_, (cid, t) in enumerate(emb.items()):
        nm = names[cid] if cid in names else names[str(cid)]
        A = t.float().numpy()
        if raw is None:
            raw, ctr = np.zeros((G, A.shape[1])), np.zeros((G, A.shape[1]))
        hit = [(i, pos[str(g).upper()]) for i, g in enumerate(nm[:len(A)])
               if str(g).upper() in pos]
        if not hit:
            continue
        ri, gi = np.array(hit).T
        x = A[ri].astype(np.float64)
        np.add.at(raw, gi, x)
        np.add.at(ctr, gi, x - A.mean(0, dtype=np.float64))
        np.add.at(cnt, gi, 1)
        pres[gi, ci_] = True
        s1, s2 = s1 + x.sum(0), s2 + (x ** 2).sum(0)
        cm.append(x.mean(0))
        cn.append(len(x))
    say("ProtScape: %d cell contexts, %d of %d linked proteins found" % (
        C, (cnt > 0).sum(), G))
    return finish(raw, ctr, cnt, pres, s1, s2, cm, cn)


def finish(raw, ctr, cnt, pres, s1, s2, cm, cn):
    N = cnt.sum()
    m = s1 / N
    var = np.maximum(s2 / N - m ** 2, 1e-12)
    w = np.maximum(cnt, 1)[:, None]
    raw, ctr = raw / w, ctr / w
    cell = (np.array(cn)[:, None] * (np.array(cm) - m) ** 2).sum()
    prot = (cnt[:, None] * (ctr - (cnt[:, None] * ctr).sum(0) / N) ** 2).sum()
    return {"std": (raw - m) / np.sqrt(var), "ctr": ctr, "cnt": cnt,
            "pres": pres, "cell": cell / N / var.sum(),
            "prot": prot / N / var.sum()}


def read_sequence(path, genes):
    """ESM-2: one vector per protein, from its amino acids alone."""
    with open(path, "rb") as fh:
        df = pickle.load(fh)                    # file of the ProtScape release
    col = [c for c in df.columns if c != "gene_name"][0]
    vec = {str(g).upper(): v for g, v in zip(df["gene_name"], df[col])}
    dim = np.asarray(next(iter(vec.values()))).size
    X, hit = np.zeros((len(genes), dim)), np.zeros(len(genes), dtype=bool)
    for i, g in enumerate(genes):
        if g in vec:
            X[i], hit[i] = np.asarray(vec[g], dtype=np.float64).ravel(), True
    X[hit] -= X[hit].mean(0)
    say("sequence vectors (ESM-2): found for %d of %d proteins" % (
        hit.sum(), len(genes)))
    return X


# ------------------------------------------------------------- invented worlds
def read_ctx(path, genes, dim, say):
    """X[c, g]: protein g in cell c, centred, shrunk to dim by a fixed random
    projection. cellv[c]: the cell's own offset (the centre we removed).

    dim <= 0, or dim at least the file's own width, keeps the full 1,536
    numbers and applies NO projection at all (not even a square one, which
    would still rotate and rescale). Memory: 207 x genes x 1536 x 4 bytes,
    which is 3.6 GB for the 2,793 proteins of the drug task.
    """
    import torch
    blob = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    say("file keys: %s" % list(blob.keys()))
    for k in ("dataset_mode", "model_type", "contextual_only",
              "raw_input_offset"):
        if k in blob:
            say("  %s = %s" % (k, blob[k]))
    emb, names = blob["embeddings"], blob["protein_names"]
    cn = blob.get("cell_names")
    say("  cell_names: type %s" % type(cn).__name__)
    pos = {g: i for i, g in enumerate(genes)}
    G, C = len(genes), len(emb)
    rng = np.random.default_rng(0)
    P = X = pres = cellv = None
    ids, cname = [], []
    for ci, (cid, t) in enumerate(emb.items()):
        ids.append(str(cid))
        nm_ = None
        if isinstance(cn, dict):
            nm_ = cn.get(cid, cn.get(str(cid)))
        elif isinstance(cn, (list, tuple)) and ci < len(cn):
            nm_ = cn[ci]
        cname.append(str(nm_) if nm_ is not None else str(cid))
        nm = names[cid] if cid in names else names[str(cid)]
        A = t.float().numpy()
        if X is None:
            d_in = A.shape[1]
            full = dim <= 0 or dim >= d_in
            d_out = d_in if full else dim
            # P None means identity: skip the matmul instead of multiplying by
            # an identity matrix, which at 1536 x 1536 would cost more than the
            # rest of the loader put together.
            P = None if full else (rng.standard_normal((d_in, d_out)) /
                                   np.sqrt(d_out)).astype(np.float32)
            say("  contexts kept at full width %d, no projection" % d_in
                if full else
                "  contexts projected %d -> %d (fixed gaussian sketch)"
                % (d_in, d_out))
            X = np.zeros((C, G, d_out), np.float32)
            pres = np.zeros((G, C), dtype=bool)
            cellv = np.zeros((C, d_out), np.float32)

        def pr(M, _P=None):
            return M if P is None else M @ P

        cellv[ci] = pr(A.mean(0))
        hit = [(i, pos[str(g).upper()]) for i, g in enumerate(nm[:len(A)])
               if str(g).upper() in pos]
        if not hit:
            continue
        ri, gi = np.array(hit).T
        np.add.at(X[ci], gi, pr(A[ri] - A.mean(0)))
        pres[gi, ci] = True
    return X, pres, cellv, ids, cname


def fake_world(kind, seed):
    """Same sizes and same imbalances as the real data, with a known truth."""
    r = np.random.default_rng(seed)
    G, D, C, dim = 2793, 6282, 207, 768
    kinds = np.array(["target"] * 2560 + ["enzyme"] * 110 + ["transporter"] * 108
                     + ["carrier"] * 15)
    fam = np.empty(G, dtype=int)
    i = f = 0
    while i < 2560:                                  # families of 1 to 40
        s = min(1 + int(r.pareto(1.1) * 2), 40, 2560 - i)
        fam[i:i + s] = f
        i, f = i + s, f + 1
    for a, b, k in ((2560, 2670, 8), (2670, 2778, 10), (2778, 2793, 2)):
        fam[a:b] = f + r.integers(0, k, b - a)
        f += k
    members = [np.flatnonzero(fam == q) for q in range(f)]
    idx = {t: np.flatnonzero(kinds == t) for t in sorted(set(kinds))}
    pr = {}
    for t in idx:
        w = r.pareto(1.2, len(idx[t])) + .05
        pr[t] = w / w.sum()
    approved = r.random(D) < 0.27
    M = []
    for d in range(D):
        S = {}
        k = 1 + (r.geometric(.42) - 1 if approved[d] else
                 (0 if r.random() < .7 else r.geometric(.5)))
        g0 = int(r.choice(idx["target"], p=pr["target"]))
        S[g0] = "target"
        for _ in range(k - 1):                       # mostly the same family
            q = members[fam[g0]] if r.random() < .75 else idx["target"]
            S[int(r.choice(q))] = "target"
        for t, lam in (("enzyme", 2.2), ("transporter", 1.2), ("carrier", .4)):
            for g in r.choice(idx[t], size=r.poisson(
                    lam if approved[d] else lam * .12), p=pr[t]):
                S.setdefault(int(g), t)
        M.append(S)
    # proteins: a family (known by the sequence) and a cell programme
    P, T = 14, 15
    prog = np.where(r.random(G) < .4, r.integers(0, P, f)[fam],
                    r.integers(0, P, G))
    on = np.zeros((P, T))
    for q in range(P):
        on[q, r.choice(T, 3, replace=False)] = 2.6
    tis = r.integers(0, T, C)
    logit = np.clip(r.normal(-1.3, 1.2, G), -4, 2.5)[:, None] + on[prog][:, tis]
    pres = r.random((G, C)) < 1 / (1 + np.exp(-logit))
    pres[pres.sum(1) == 0, 0] = True
    fv = r.normal(size=(f, dim))
    gv = (fv[fam] * .42 + r.normal(size=(P, dim))[prog] * .3
          + r.normal(size=(G, dim)) * .62)
    off = r.normal(size=(T, dim))[tis] * .6 + r.normal(size=(C, dim)) * .5
    raw, ctr, cnt = np.zeros((G, dim)), np.zeros((G, dim)), pres.sum(1) * 1.
    s1 = s2 = 0.
    cm, cn = [], []
    for c in range(C):
        gi = np.flatnonzero(pres[:, c])
        x = off[c] + gv[gi] + r.normal(size=(len(gi), dim)) * .6
        raw[gi] += x
        ctr[gi] += x - x.mean(0)
        s1, s2 = s1 + x.sum(0), s2 + (x ** 2).sum(0)
        cm.append(x.mean(0))
        cn.append(len(x))
    V = finish(raw, ctr, cnt, pres, s1, s2, cm, cn)
    esm = fv[fam] * .6 + r.normal(size=(G, dim)) * .6
    # diseases
    ap = np.flatnonzero(approved)
    love = r.pareto(1.3, D) + .3
    ind, name = set(), {}
    big = [q for q in range(f) if 4 <= len(members[q])
           and kinds[members[q][0]] == "target"]
    for k in range(700):
        key = ("FAKE", str(k))
        name[key] = "invented disease %d" % k
        n = int(np.clip(r.pareto(.9) * 4 + 1, 1, 140))
        if kind == "cells":
            m = np.flatnonzero(prog[:2560] == r.integers(P))
            mech = r.choice(m, size=min(len(m), 45), replace=False)
        else:
            mech = np.concatenate([members[q] for q in r.choice(
                big, size=r.integers(1, 4), replace=False)])
            if kind == "null":
                mech = r.choice(idx["target"], size=len(mech), replace=False,
                                p=pr["target"])
        mech = set(mech.tolist())
        hit = np.array([any(t == "target" and g in mech
                            for g, t in M[d].items()) for d in ap])
        w = love[ap] * np.where(hit, 1., .012)
        for d in r.choice(ap, size=min(n, int(hit.sum() * .7) + 1),
                          replace=False, p=w / w.sum()):
            ind.add(("D%d" % d, key))
    links = {"D%d" % d: {"G%d" % g: {t} for g, t in S.items()}
             for d, S in enumerate(M)}
    ppi = {("G%d" % a, "G%d" % b) for q in members for a in q[:12]
           for b in q[:12] if a != b}
    return links, ind, name, ppi, V, esm - esm.mean(0), ["G%d" % g
                                                         for g in range(G)]


# ----------------------------------------------------------------------- exams
class Exam:
    """Who is compared with whom. Entirely fixed before any model is fitted."""

    def __init__(self, Y, ntot, npro, M, modes, seeds):
        self.nd, self.seeds, self.folds = Y.shape[1], seeds, []
        self.lp, self.lo = np.log1p(npro), np.log1p(ntot[:, None] - Y)
        self.w = {m: np.zeros(self.nd) for m in modes}
        g = np.unique([r.tobytes() for r in M > 0], return_inverse=True)[1]
        Ms, Yf = sparse.csr_matrix(M > 0, dtype=np.float64), Y.astype(float)
        for s in range(seeds):
            fo = np.random.default_rng(1000 + s).integers(0, 5, g.max() + 1)[g]
            for f in range(5):
                te, tr = np.flatnonzero(fo == f), np.flatnonzero(fo != f)
                seen = (Ms[te] @ ((Ms[tr].T @ Yf[tr]) > 0).astype(float)) > 0
                Q = []
                for k in range(self.nd):
                    y = Y[te, k]
                    if not y.any() or Y[tr, k].sum() < 5:
                        continue
                    b = np.digitize(ntot[te] - y, BINS)
                    for m in modes:
                        if m == "old":
                            parts = [(y, ~y)]
                        else:
                            ok = b > 0
                            if m == "new":
                                ok = ok & ~seen[:, k]
                            parts = [(y & ok & (b == j), ~y & ok & (b == j))
                                     for j in np.unique(b[y & ok])]
                        for p, q in parts:
                            if p.any() and q.sum() >= 3:
                                Q.append((m, k, np.flatnonzero(p),
                                          np.flatnonzero(q)))
                                self.w[m][k] += p.sum()
                self.folds.append((te, tr, Yf[tr], Q))

    def fit(self, K, lam=1.0, pop=False):
        """Ridge regression on similarities. pop=True: popularity is given to
        the model as well, for free, so anything gained comes on top of it."""
        out = []
        for te, tr, Yt, _ in self.folds:
            nd, n = self.nd, len(tr)
            c = None
            if K is not None:
                A = K[np.ix_(tr, tr)].astype(np.float64)
                A[np.diag_indices_from(A)] += lam
                c = cho_factor(A, lower=True, overwrite_a=True,
                               check_finite=False)
            if not pop:
                out.append(K[np.ix_(te, tr)] @ cho_solve(
                    c, Yt - Yt.mean(0), check_finite=False))
                continue
            B = np.c_[np.ones(n), self.lp[tr], self.lo[tr], Yt]
            VB = B if c is None else cho_solve(c, B, check_finite=False)
            S, al = np.empty((len(te), nd)), np.empty((n, nd))
            for k in range(nd):
                j = [0, 1, 2 + k]
                beta = np.linalg.solve(B[:, j].T @ VB[:, j],
                                       VB[:, j].T @ Yt[:, k])
                S[:, k] = (beta[0] + beta[1] * self.lp[te]
                           + beta[2] * self.lo[te, k])
                al[:, k] = VB[:, 2 + nd + k] - VB[:, j] @ beta
            out.append(S if K is None else S + K[np.ix_(te, tr)] @ al)
        return out

    def grade(self, S):
        """AUROC per disease: chance that a true drug beats a wrong one."""
        names = list(S)
        tot = {m: np.zeros((len(names), self.nd)) for m in self.w}
        for i, (_, _, _, Q) in enumerate(self.folds):
            P = np.stack([S[n][i] for n in names])
            for m, k, p, q in Q:
                d = P[:, p, k][:, :, None] - P[:, q, k][:, None, :]
                tot[m][:, k] += ((d > 0).mean(2) + .5 * (d == 0).mean(2)).sum(1)
        return {m: {n: np.where(w >= 3 * self.seeds, tot[m][j] / np.maximum(w, 1),
                                np.nan) for j, n in enumerate(names)}
                for m, w in self.w.items()}

    def balanced(self, S, draws=10):
        """Score used by the light route: AUPRC, as many wrong as true drugs."""
        out = {}
        for n in S:
            t = np.zeros(self.nd)
            for i, (_, _, _, Q) in enumerate(self.folds):
                for m, k, p, q in Q:
                    r, c = np.random.default_rng((i, k)), len(p)
                    for _ in range(draws):
                        s = np.r_[S[n][i][p, k],
                                  S[n][i][r.choice(q, c, replace=False), k]]
                        y = np.r_[np.ones(c), np.zeros(c)]
                        y = y[np.lexsort((r.random(2 * c), -s))]
                        pr = np.cumsum(y) / np.arange(1, 2 * c + 1)
                        t[k] += pr[y == 1].mean() * c / draws
            w = self.w["old"]
            out[n] = np.where(w >= 3 * self.seeds, t / np.maximum(w, 1), np.nan)
        return out


def ci(x):
    x = x[np.isfinite(x)]
    b = x[np.random.default_rng(0).integers(0, len(x), (10000, len(x)))].mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def line(n, v, pd=None, extra=""):
    p = "" if pd is None else "   " + (
        " n/a " if not np.isfinite(v[pd]) else "%.3f" % v[pd])
    say("  %-30s %.3f  [%.3f, %.3f]%s%s" % ((n,) + ci(v) + (p, extra)))


def gap(n, a, b):
    d = a - b
    say("  %-44s %+.3f [%+.3f, %+.3f] up in %d of %d diseases" % (
        (n,) + ci(d) + (int((d > 0).sum()), int(np.isfinite(d).sum()))))


# ------------------------------------------------------------------------ main
def plant(B1, M, rng, n=60, size=30):
    """Invented diseases DEFINED by ProtScape: treated by drugs that hit a small
    neighbourhood of similar proteins. A pipeline that works must see them."""
    S, Mp = B1 @ B1.T, M > 0
    ok = np.flatnonzero(Mp.sum(0) >= 2)
    Y = np.zeros((len(M), n), dtype=bool)
    for k in range(n):
        hit = np.zeros(len(M), dtype=bool)
        for g in np.argsort(-S[rng.choice(ok)]):
            hit |= Mp[:, g]
            if hit.sum() >= size * 1.4:
                break
        c = np.flatnonzero(hit)
        Y[rng.choice(c, min(size, len(c)), replace=False), k] = True
    return Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default=KG)
    ap.add_argument("--emb", default=EMB)
    ap.add_argument("--esm", default=ESM)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--fake", choices=["cells", "family", "null"])
    ap.add_argument("--world", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--scrambles", type=int, default=99)
    ap.add_argument("--min-pos", type=int, default=20)
    ap.add_argument("--skip-old", action="store_true")
    a = ap.parse_args()
    N = a.scrambles

    if a.fake:
        say("INVENTED WORLD (%s), not real data" % a.fake)
        links, ind, name, ppi, V, esm, genes = fake_world(a.fake, a.world)
    else:
        for p in (a.kg, a.emb, a.esm):
            if not os.path.exists(p):
                raise SystemExit("file not found: " + p)
        links, ind, name, ppi = read_kg(a.kg)
        want = sorted({g for S in links.values() for g in S})
        V = read_vectors(a.emb, want)
        ok = np.flatnonzero(V["cnt"] > 0)
        genes = [want[i] for i in ok]
        for k in ("std", "ctr", "cnt", "pres"):
            V[k] = V[k][ok]
        esm = read_sequence(a.esm, genes)
    say("loaded in %.0f s" % (time.time() - T0))

    title("0. WHAT WE FED THE MODEL")
    gi = {g: i for i, g in enumerate(genes)}
    drugs = sorted(d for d, S in links.items() if any(g in gi for g in S))
    di, D, G = {d: i for i, d in enumerate(drugs)}, len(drugs), len(genes)
    Ma, Mt = np.zeros((D, G)), np.zeros((D, G))
    kinds, use = {}, {}
    for d in drugs:
        for g, ts in links[d].items():
            if g in gi:
                Ma[di[d], gi[g]] = 1
                if "target" in ts:
                    Mt[di[d], gi[g]] = 1
                for t in ts:
                    kinds[t] = kinds.get(t, 0) + 1
                use.setdefault(g, set()).update(ts)
    tot = sum(kinds.values())
    say("links drug-protein: " + ", ".join("%s %d (%.0f%%)" % (
        t, c, 100 * c / tot) for t, c in sorted(kinds.items(),
                                                key=lambda q: -q[1])))

    def top(rows, k=8):
        s = Ma[rows].sum(0)
        return ", ".join("%s %d (%s)" % (genes[i], s[i], "/".join(
            sorted(use[genes[i]]))) for i in np.argsort(-s, kind="stable")[:k])
    ntot, by = np.zeros(D, dtype=int), {}
    for d, k in ind:
        if d in di:
            ntot[di[d]] += 1
            by.setdefault(k, []).append(di[d])
    say("drugs %d, proteins %d" % (D, G))
    say("drugs that treat nothing at all in the graph: %d of %d (%.0f%%)" % (
        (ntot == 0).sum(), D, 100 * (ntot == 0).mean()))
    say("enzymes, pumps and carriers per drug: %.2f if it treats something, "
        "%.2f if not" % ((Ma - Mt)[ntot > 0].sum(1).mean(),
                         (Ma - Mt)[ntot == 0].sum(1).mean()))
    say("most frequent proteins in drugs that treat something:\n  "
        + top(ntot > 0))
    say("a ProtScape vector describes: %.0f%% the cell, %.0f%% the protein, "
        "%.0f%% this protein in this cell" % (
            100 * V["cell"], 100 * V["prot"], 100 * (1 - V["cell"] - V["prot"])))

    pk = [k for k in by if "arkinson" in name[k] and len(by[k]) >= 15]
    keys, sets = [], []
    for k in sorted(by, key=lambda q: (q not in pk, -len(by[q]), str(q))):
        s = set(by[k])
        if (len(s) < a.min_pos and k not in pk) or any(
                len(s & t) / len(s | t) >= .5 for t in sets):
            continue                        # too small, or a duplicate disease
        keys.append(k)
        sets.append(s)
    Y = np.zeros((D, len(keys)), dtype=bool)
    for j, s in enumerate(sets):
        Y[sorted(s), j] = True
    pd = 0 if pk else None
    say("diseases examined: %d (at least %d known drugs, duplicates removed)" % (
        len(keys), a.min_pos))
    if pk:
        y = Y[:, 0]
        say("Parkinson (%s): %d drugs, %d linked proteins, only %d are targets"
            % (name[keys[0]], y.sum(), Ma[y].sum(), Mt[y].sum()))
        say("  most frequent: " + top(y))

    # ------------------------------------------------------------ similarities
    npro, res = Ma.sum(1), {"diseases": [name[k] for k in keys]}
    sel = np.flatnonzero((ntot > 0) & (Mt.sum(1) > 0))
    same, rng = np.arange(G), np.random.default_rng(7)
    perms = [rng.permutation(G) for _ in range(N)]
    few = range(min(5, N))
    B1 = unit(V["ctr"] - V["ctr"].mean(0))
    B2 = unit(V["pres"] - V["pres"].mean(0))
    Ss, As = sparse.csr_matrix(Mt[sel]), sparse.csr_matrix(Ma)

    def sim(X):
        X = np.asarray(X, dtype=np.float32)
        K = X @ X.T
        return K / np.diag(K).mean()

    def flat(R, p, rows=slice(None)):       # every context weighs the same
        W = As[rows] @ sparse.diags(V["cnt"][p])
        return sim(sparse.diags(1 / np.asarray(W.sum(1)).ravel()) @ W @ R[p])

    tag, seq = sim(unit(Ss.toarray())), sim(unit(Ss @ unit(esm)))

    def arms(p):                            # p: which protein gets which data
        v, c = sim(unit(Ss @ B1[p])), sim(unit(Ss @ B2[p]))
        return v, {PS: ((v + c) / 2, False), CELL: (c, False),
                   ALL1: ((tag + seq + (v + c) / 2) / 3, True),
                   RUN: (flat(V["std"], p, sel), False)}

    # --------------------------------------------------------------- 1. wiring
    title("1. IS THE WIRING BROKEN?")
    e = np.array([(gi[x], gi[z]) for x, z in sorted(ppi)
                  if x in gi and z in gi and x < z])
    q = rng.integers(0, G, (len(e) * 2, 2))
    q = q[q[:, 0] != q[:, 1]]

    def partners(B):
        neg = np.sort((B[q[:, 0]] * B[q[:, 1]]).sum(1))
        s = (B[e[:, 0]] * B[e[:, 1]]).sum(1)
        return np.searchsorted(neg, s).mean() / len(neg)
    al = partners(B1)
    say("proteins known to bind each other should look alike (%d pairs, 0.5 = "
        "coin toss)\n  ProtScape %.3f    scrambled %.3f" % (
            len(e), al, partners(B1[perms[0]])))
    Yp = plant(B1, Mt[sel], np.random.default_rng(3))
    E = Exam(Yp, ntot[sel] + Yp.sum(1), npro[sel], Mt[sel], ["new"], 2)
    S = {"name tags": E.fit(tag), PS: E.fit(arms(same)[1][PS][0])}
    S.update({i: E.fit(arms(perms[i])[1][PS][0]) for i in few})
    g = E.grade(S)["new"]
    g["scrambled"] = np.mean([g[i] for i in few], 0)
    say("60 planted diseases, defined by ProtScape itself, exam \"new\", AUROC")
    for n in ("name tags", PS, "scrambled"):
        line(n, g[n])
    planted = ci(g[PS] - g["scrambled"])[0]

    # ---------------------------------------------------------------- 2. old
    old = None
    if not a.skip_old:
        title("2. THE OLD EXAM, the one the light route ran")
        E = Exam(Y, ntot, npro, Ma, ["old"], a.seeds)
        ps = flat(V["std"], same)
        rnd = np.random.default_rng(5).normal(size=V["std"].shape)
        count = (Ma - Mt).sum(1)[:, None]
        S = {POP: E.fit(None, pop=True), ADD: E.fit(ps, pop=True),
             "name tags": E.fit(flat(rnd, same)), RUN: E.fit(ps),
             "counting enzymes and pumps": [
                 np.repeat(count[te], E.nd, 1) for te, _, _, _ in E.folds]}
        S.update({i: E.fit(flat(V["std"], perms[i])) for i in few})
        old, bal = E.grade(S)["old"], E.balanced(S)
        order = [POP, ADD, "name tags", RUN, "scrambled",
                 "counting enzymes and pumps"]
        for z, t in ((old, "AUROC, chance 0.5"),
                     (bal, "balanced AUPRC (light-route score)")):
            z["scrambled"] = np.mean([z[i] for i in few], 0)
            say("%-34s mean  95%% CI%s" % (t, "          Parkinson" if pk
                                          else ""))
            for n in order:
                line(n, z[n], pd)
        gap("ProtScape - scrambled", old[RUN], old["scrambled"])
        gap("ProtScape - popularity", old[RUN], old[POP])
        gap("adding ProtScape to popularity", old[ADD], old[POP])
        res["old"] = {n: old[n].tolist() for n in order}
        res["old_balanced"] = {n: bal[n].tolist() for n in order}
        del ps, S
        say("[%.0f s]" % (time.time() - T0))

    # ----------------------------------------------------------- 3, 4. fair
    title("3. THE FAIR EXAM, against equally popular drugs")
    say("%d drugs that treat at least one disease" % len(sel))
    E = Exam(Y[sel], ntot[sel], npro[sel], Mt[sel], ["fair", "new"], a.seeds)
    v, real = arms(same)
    S = {POP: E.fit(None, pop=True), ADD: E.fit(real[RUN][0], pop=True),
         "name tags": E.fit(tag),
         "sequence (ESM-2)": E.fit(seq), "  its vectors alone": E.fit(v),
         ALL0: E.fit((tag + seq) / 2, pop=True)}
    S.update({n: E.fit(K, pop=p) for n, (K, p) in real.items()})
    R = E.grade(S)
    dist = {m: {n: [] for n in real} for m in R}
    for lo in range(0, N, 10):
        S = {(i, n): E.fit(K, pop=p) for i in range(lo, min(N, lo + 10))
             for n, (K, p) in arms(perms[i])[1].items()}
        z = E.grade(S)
        for m in R:
            for i, n in S:
                dist[m][n].append(float(np.nanmean(z[m][i, n])))
    won = {}
    for m in ("fair", "new"):
        if m == "new":
            title("4. SAME EXAM, ONLY DRUGS WITH TARGETS NEVER SEEN IN TRAINING")
        w = E.w[m] / E.seeds
        say("diseases %d, true drugs tested per disease and seed: median %.0f" % (
            (w >= 3).sum(), np.median(w[w >= 3])))
        say("%-34s mean  95%% CI       %s   scrambled copies: mean, best, beaten"
            % ("AUROC, chance 0.5", "   Parkinson" if pk else ""))
        for n in (POP, ADD, "name tags", "sequence (ESM-2)", PS,
                  "  its vectors alone", CELL, ALL0, ALL1, RUN):
            x = ""
            if n in real:
                s = np.array(dist[m][n])
                won[m, n] = int((np.nanmean(R[m][n]) > s).sum())
                x = "     %.3f  %.3f  %d of %d" % (s.mean(), s.max(),
                                                  won[m, n], N)
            line(n, R[m][n], pd, x)
        gap("ProtScape - name tags", R[m][PS], R[m]["name tags"])
        gap("ProtScape - sequence", R[m][PS], R[m]["sequence (ESM-2)"])
        gap("adding ProtScape to popularity", R[m][ADD], R[m][POP])
        gap("adding ProtScape to everything else", R[m][ALL1], R[m][ALL0])
        res[m] = {n: R[m][n].tolist() for n in R[m]}
        res[m + "_scrambled"] = dist[m]

    say("\nsame comparison with another regularisation, 19 scrambled copies")
    for lam in (.1, 10.):
        S = {"r": E.fit(real[PS][0], lam)}
        S.update({i: E.fit(arms(perms[i])[1][PS][0], lam)
                  for i in range(min(19, N))})
        z = E.grade(S)
        for m in z:
            b = [np.nanmean(z[m][i]) for i in range(min(19, N))]
            x = np.nanmean(z[m]["r"])
            say("  lambda %-4g %-5s ProtScape %.3f, scrambled %.3f, beaten %d of %d"
                % (lam, m, x, np.mean(b), sum(x > t for t in b), len(b)))

    title("5. VERDICT, by the rules written at the top of the file")

    def yes(ok):
        return "YES" if ok else "NO "
    say("R1 the wiring works ................... %s (partners %.3f, planted %+.3f)"
        % (yes(al >= .6 and planted >= .05), al, planted))
    if old:
        o, n = np.nanmean(old[POP]), np.nanmean(R["fair"][POP])
        say("R2 the old exam rewards popularity .... %s (%.3f, then %.3f once fair)"
            % (yes(o - n >= .1), o, n))
    for r, m, n, t in (("R3", "fair", PS, "ProtScape content helps ........."),
                       ("R4", "new", PS, "also on targets never seen ......"),
                       ("R5", "fair", CELL, "the list of cells alone helps ...")):
        d = np.nanmean(R[m][n]) - np.mean(dist[m][n])
        say("%s %s... %s (%+.3f over the scrambled copies, beats %d of %d)" % (
            r, t, yes(won[m, n] == N and d >= .02), d, won[m, n], N))
    d, w = ci(R["fair"][ALL1] - R["fair"][ALL0]), won["fair", ALL1]
    say("R6 adding it to all the rest helps .... %s (%+.3f [%+.3f, %+.3f], beats "
        "%d of %d)" % ((yes(d[1] > 0 and w == N),) + d + (w, N)))
    if not a.fake:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "why.json"), "w") as fh:
            json.dump(res, fh)
        say("per-disease numbers saved in %s/why.json" % a.out)
    say("done in %.0f s" % (time.time() - T0))


if __name__ == "__main__":
    main()

