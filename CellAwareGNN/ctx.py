#!/usr/bin/env -S python -I
#SBATCH --job-name=ctx
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=28G
#SBATCH --time=02:00:00
#SBATCH --output=logs/ctx_%j.log
"""ctx.py : does choosing the RIGHT cell contexts for each disease help?

On the cluster:   sbatch ctx.py        (CPU only, the GPU is just the way in)
Needs common/why.py (it reuses its exam, which is unchanged).

why.py averaged all 207 cell contexts into one vector per protein, the same for
every disease. Here, for each disease, the contexts are CHOSEN from the drugs
already known for that disease (training drugs only, never the drugs being
tested):  a context is picked when the proteins hit by those drugs are present
in it more often than proteins hit by drugs in general. The k best contexts are
averaged, the rest are ignored.

  all contexts      the average of every context (what why.py did)
  picked            the k contexts picked for this disease
  random            k contexts drawn at random (same size, no choice). The fair
                    control: it separates "choosing" from "using fewer contexts"

Same exams as why.py (fair, and fair on targets never seen), same drugs, same
folds, same diseases. Nothing is scored on a drug used to pick the contexts.

Checks on invented data where the answer is known:
  python ctx.py --fake cells    the right contexts carry the signal
  python ctx.py --fake null     no context carries any signal
"""
import argparse
import importlib.util
import json
import os
import time

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[2])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

# Repository root. Slurm runs a COPY of a submitted file, so its own location is
# only the first guess; otherwise the clone is expected under CAGNN_ROOT.
_HERE = _Path(__file__).resolve().parents[1]
REPO = os.environ.get("REPO_DIR") or (str(_HERE) if (_HERE / "common" / "why.py").is_file()
                                      else f"{_CAGNN_ROOT}/ProtScapeBenchmarking")
OUT = f"{_CAGNN_ROOT}/why"
T0 = time.time()


def load_why():
    spec = importlib.util.spec_from_file_location(
        "why_mod", os.path.join(REPO, "common", "why.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- real data
def read_contexts(path, genes, dim, say):
    """Every context kept apart: X[c, g] = centred vector of protein g in
    context c, shrunk to dim numbers by one fixed random projection."""
    import torch
    blob = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    say("file keys: %s" % list(blob.keys()))
    emb, names = blob["embeddings"], blob["protein_names"]
    pos = {g: i for i, g in enumerate(genes)}
    G, C = len(genes), len(emb)
    rng = np.random.default_rng(0)
    P = X = pres = None
    ids = []
    for ci, (cid, t) in enumerate(emb.items()):
        ids.append(str(cid))
        nm = names[cid] if cid in names else names[str(cid)]
        A = t.float().numpy()
        if P is None:
            P = (rng.standard_normal((A.shape[1], dim)) /
                 np.sqrt(dim)).astype(np.float32)
            X = np.zeros((C, G, dim), np.float32)
            pres = np.zeros((G, C), dtype=bool)
        hit = [(i, pos[str(g).upper()]) for i, g in enumerate(nm[:len(A)])
               if str(g).upper() in pos]
        if not hit:
            continue
        ri, gi = np.array(hit).T
        np.add.at(X[ci], gi, (A[ri] - A.mean(0)) @ P)
        pres[gi, ci] = True
    return X, pres, ids


def real_world(a, why, say):
    links, ind, name, ppi = why.read_kg(a.kg)
    want = sorted({g for S in links.values() for g in S})
    X, pres, ids = read_contexts(a.emb, want, a.dim, say)
    ok = np.flatnonzero(pres.any(1))
    genes = [want[i] for i in ok]
    X, pres = X[:, ok], pres[ok]
    gi = {g: i for i, g in enumerate(genes)}
    drugs = sorted(d for d, S in links.items() if any(g in gi for g in S))
    di, D, G = {d: i for i, d in enumerate(drugs)}, len(drugs), len(genes)
    Ma, Mt = np.zeros((D, G)), np.zeros((D, G))
    for d in drugs:
        for g, ts in links[d].items():
            if g in gi:
                Ma[di[d], gi[g]] = 1
                if "target" in ts:
                    Mt[di[d], gi[g]] = 1
    ntot, by = np.zeros(D, dtype=int), {}
    for d, k in ind:
        if d in di:
            ntot[di[d]] += 1
            by.setdefault(k, []).append(di[d])
    pk = [k for k in by if "arkinson" in name[k] and len(by[k]) >= 15]
    keys, sets = [], []
    for k in sorted(by, key=lambda q: (q not in pk, -len(by[q]), str(q))):
        s = set(by[k])
        if (len(s) < a.min_pos and k not in pk) or any(
                len(s & t) / len(s | t) >= .5 for t in sets):
            continue
        keys.append(k)
        sets.append(s)
    Y = np.zeros((D, len(keys)), dtype=bool)
    for j, s in enumerate(sets):
        Y[sorted(s), j] = True
    sel = np.flatnonzero((ntot > 0) & (Mt.sum(1) > 0))
    return dict(genes=genes, X=X, pres=pres, ids=ids, Mt=Mt[sel], Y=Y[sel],
                ntot=ntot[sel], npro=Ma.sum(1)[sel],
                names=[name[k] for k in keys], pd=0 if pk else None)


# ------------------------------------------------------------ invented worlds
def fake_world(kind, seed=0):
    """Proteins have a home group of contexts. In "cells", a protein's family
    signal shows only in its home contexts, where it is also present more often,
    and each disease is a family neighbourhood inside one group. In "null", the
    contexts hold pure noise and a disease is a random set of proteins."""
    r = np.random.default_rng(seed)
    G, C, D, dim, ND, ng = 500, 40, 500, 16, 24, 4
    home, grp = r.integers(0, ng, G), np.arange(C) % ng
    on = home[:, None] == grp[None, :]
    f = r.standard_normal((G, 8)) @ r.standard_normal((8, dim))
    pres = r.random((G, C)) < (np.where(on, .9, .4) if kind == "cells" else .6)
    X = r.standard_normal((C, G, dim)).astype(np.float32) * (1.0 if kind == "cells" else 1.5)
    if kind == "cells":
        X += (on.T[:, :, None] * f[None] * 3).astype(np.float32)
    X *= pres.T[:, :, None]
    Mt = np.zeros((D, G))
    for d in range(D):
        Mt[d, r.choice(G, r.integers(2, 5), replace=False)] = 1
    Y = np.zeros((D, ND), dtype=bool)
    for k in range(ND):
        if kind == "cells":
            h = k % ng
            c = r.choice(np.flatnonzero(home == h))
            cand = np.flatnonzero(home == h)
            S = cand[np.argsort(((f[cand] - f[c]) ** 2).sum(1))[:30]]
        else:
            S = r.choice(G, 30, replace=False)
        hit = np.flatnonzero(Mt[:, S].sum(1) > 0)
        Y[r.choice(hit, min(35, len(hit)), replace=False), k] = True
    for d in np.flatnonzero(Y.sum(1) == 0):
        Y[d, r.integers(0, ND)] = True
    return dict(genes=["P%d" % i for i in range(G)], X=X, pres=pres,
                ids=["g%d_c%d" % (grp[c], c) for c in range(C)], Mt=Mt, Y=Y,
                ntot=Y.sum(1), npro=Mt.sum(1), names=["d%d" % k for k in
                                                       range(ND)], pd=None)


# -------------------------------------------------------------------- the run
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default=None)
    ap.add_argument("--emb", default=None)
    ap.add_argument("--fake", choices=["cells", "null"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--draws", type=int, default=19)
    ap.add_argument("--k", type=int, default=20, help="contexts kept")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--min-pos", type=int, default=20)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    why = load_why()
    say, title = why.say, why.title
    a.kg, a.emb = a.kg or why.KG, a.emb or why.EMB
    LAMS = (1.0, 10.0)

    if a.fake:
        say("INVENTED WORLD (%s), not real data" % a.fake)
        W = fake_world(a.fake)
    else:
        for p in (a.kg, a.emb):
            if not os.path.exists(p):
                raise SystemExit("file not found: " + p)
        W = real_world(a, why, say)
    X, pres, Mt, Y = W["X"], W["pres"], W["Mt"], W["Y"]
    C, G = X.shape[0], X.shape[1]
    say("loaded in %.0f s" % (time.time() - T0))

    title("0. THE CONTEXTS")
    say("%d contexts, %d proteins, %d drugs, %d diseases, %d vector numbers" % (
        C, G, len(Mt), Y.shape[1], X.shape[2]))
    say("proteins present per context: min %d, median %d, max %d" % (
        pres.sum(0).min(), np.median(pres.sum(0)), pres.sum(0).max()))
    say("first context names: " + ", ".join(W["ids"][:25]))
    rel = why.REL
    for sub in ("", "data/"):
        if os.path.isdir(rel + sub):
            say("%s: %s" % (rel + sub, ", ".join(sorted(os.listdir(rel + sub))[:40])))

    cnt = pres.sum(1)
    base = X.sum(0) / np.maximum(cnt, 1)[:, None]        # every context averaged
    Ss = sparse.csr_matrix(Mt)

    def desc(B):
        B = B - B.mean(0)
        return why.unit(Ss @ why.unit(B))

    Dall = desc(base)
    Kall = Dall @ Dall.T

    def kernel(S):
        n = pres[:, S].sum(1)
        B = np.where((n > 0)[:, None], X[S].sum(0) / np.maximum(n, 1)[:, None],
                     base)                      # absent from all picked: average
        D_ = desc(B)
        return D_ @ D_.T

    def fit(K, tr, te, y, lam):
        A = K[np.ix_(tr, tr)] + lam * np.eye(len(tr))
        c = cho_factor(A, lower=True, overwrite_a=True, check_finite=False)
        return K[np.ix_(te, tr)] @ cho_solve(c, y - y.mean(), check_finite=False)

    E = why.Exam(Y, W["ntot"], W["npro"], Mt, ["fair", "new"], a.seeds)
    nd, N, k = E.nd, a.draws, min(a.k, C)
    arms = ["all contexts", "picked"] + ["random %d" % i for i in range(N)]
    S = {lam: {n: [np.zeros((len(f[0]), nd)) for f in E.folds] for n in arms}
         for lam in LAMS}
    picks = {}
    title("1. CHOOSING CONTEXTS DISEASE BY DISEASE (k = %d of %d)" % (k, C))
    for fi, (te, tr, Yt, Q) in enumerate(E.folds):
        na = Mt[tr].sum(0)
        bg = (na[:, None] * pres).sum(0) / na.sum()
        for d in sorted({q[1] for q in Q}):
            hit = Mt[tr][Yt[:, d] > 0].sum(0)
            enr = ((hit[:, None] * pres).sum(0) / hit.sum() + 1e-3) / (bg + 1e-3)
            pick = np.argsort(-enr, kind="stable")[:k]
            picks.setdefault(d, []).append(pick)
            rng = np.random.default_rng((fi, d))
            Ks = {"all contexts": Kall, "picked": kernel(pick)}
            for i in range(N):
                Ks["random %d" % i] = kernel(rng.choice(C, k, replace=False))
            for lam in LAMS:
                for n, K in Ks.items():
                    S[lam][n][fi][:, d] = fit(K, tr, te, Yt[:, d], lam)
        if fi % 5 == 4:
            say("  fold %d of %d done  [%.0f s]" % (fi + 1, len(E.folds),
                                                   time.time() - T0))
    stab = []
    for d, ps in picks.items():
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                stab.append(len(set(ps[i]) & set(ps[j])) / len(set(ps[i]) | set(ps[j])))
    say("how stable is the choice? overlap of the contexts picked in two "
        "different folds for the same disease (1 = identical, a random pick "
        "would give %.2f): %.2f" % (k / (2 * C - k), np.mean(stab)))

    res, pd = {}, W["pd"]
    for lam in LAMS:
        G_ = E.grade(S[lam])
        res[lam] = G_
        for m, t in (("fair", "THE FAIR EXAM"),
                     ("new", "FAIR EXAM, ONLY TARGETS NEVER SEEN IN TRAINING")):
            title("2. %s, lambda %g" % (t, lam))
            g = G_[m]
            rnd = np.array([np.nanmean(g["random %d" % i]) for i in range(N)])
            say("AUROC, chance 0.5          mean  95%% CI%s   random subsets: "
                "mean, best, beaten" % ("          Parkinson" if pd is not None else ""))
            why.line("all contexts averaged", g["all contexts"], pd)
            why.line("contexts picked per disease", g["picked"], pd,
                     "     %.3f  %.3f  %d of %d" % (rnd.mean(), rnd.max(),
                                                    (np.nanmean(g["picked"]) > rnd).sum(), N))
            rm = np.nanmean([g["random %d" % i] for i in range(N)], axis=0)
            why.gap("picked - all contexts", g["picked"], g["all contexts"])
            why.gap("picked - random subsets (their mean)", g["picked"], rm)
            why.gap("random subsets - all contexts", rm, g["all contexts"])

    title("3. WHICH CONTEXTS WERE PICKED")
    gain = res[1.0]["fair"]["picked"] - res[1.0]["fair"]["all contexts"]
    show = ([pd] if pd is not None else []) + [
        int(i) for i in np.argsort(-np.nan_to_num(gain, nan=-9))[:3] if i != pd]
    for d in show:
        cc = np.bincount(np.concatenate(picks[d]), minlength=C)
        top = np.argsort(-cc, kind="stable")[:8]
        say("%s: picked in %d folds each: %s" % (W["names"][d], len(picks[d]),
            ", ".join("%s (%d)" % (W["ids"][c], cc[c]) for c in top)))
    os.makedirs(a.out, exist_ok=True)
    json.dump({"k": k, "diseases": W["names"], "contexts": W["ids"],
               "stability": float(np.mean(stab)),
               "auroc": {str(l): {m: {n: res[l][m][n].tolist() for n in arms
                                      if n in ("all contexts", "picked")}
                                  for m in res[l]} for l in LAMS}},
              open(os.path.join(a.out, "ctx.json" if not a.fake
                                else "ctx_%s.json" % a.fake), "w"))
    say("saved; done in %.0f s" % (time.time() - T0))


if __name__ == "__main__":
    main()

