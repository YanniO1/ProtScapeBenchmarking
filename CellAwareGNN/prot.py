#!/usr/bin/env -S python -I
#SBATCH --job-name=prot
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=28G
#SBATCH --time=02:00:00
#SBATCH --output=logs/prot_%j.log
"""prot.py : ProtScape on its own task, one protein at a time.

On the cluster:   sbatch prot.py       (needs common/why.py and ctx.py)

The task is ProtScape's own "therapeutic target" task: for each of 15 diseases, a
list of ~1500 proteins, some of them targets of drugs for that disease. The
question is about the PROTEIN, not about a drug: is this protein a target?
Splits are the 6 folds that ship with the data.

Because some proteins are hit by many drugs and others by none, "how many drugs
touch this protein" can win by itself, the same trap as popularity for drugs.
So every score is shown twice:
  raw      all proteins together
  matched  positives compared only with negatives hit by about as many drugs

What describes a protein
  degree     only how many drugs touch it (the shortcut, no biology)
  sequence   ESM-2, its amino acids only
  ProtScape  its vectors averaged over all 207 cell contexts
  + degree   the same, with the degree given for free
  scrambled  ProtScape vectors handed to the wrong proteins (99 copies)
  picked     per disease, the 20 contexts where that disease's TRAINING targets
             are most often present
  random     20 contexts drawn at random (19 draws): the control for "picked"

Invented-data checks:  python prot.py --fake cells | null
"""
import argparse
import csv
import importlib.util
import json
import os
import re
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import rankdata
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[2])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

# Repository root. Slurm runs a COPY of a submitted file, so its own location is
# only the first guess; otherwise the clone is expected under CAGNN_ROOT.
_HERE = _Path(__file__).resolve().parents[1]
REPO = os.environ.get("REPO_DIR") or (str(_HERE) if (_HERE / "common" / "why.py").is_file()
                                      else f"{_CAGNN_ROOT}/ProtScapeBenchmarking")
TASK = (f"{_BASE}/Protscape_release_final/data/downstream_tasks/"
        "therapeutic_target_dataset/")
DRUGBANK = (f"{_BASE}/Protscape_release_final/data/reference_data/"
            "drugbank/all_approved_oct2022.csv")
OUT = f"{_CAGNN_ROOT}/why"
T0 = time.time()


def load(name):
    spec = importlib.util.spec_from_file_location(
        name + "_mod", os.path.join(REPO, "common" if name == "why" else "CellAwareGNN",
                                    name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def auc(y, s):
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def matched_auc(y, s, deg):
    b = np.digitize(deg, [1, 2, 3, 5, 10])
    num = den = 0.0
    for j in np.unique(b):
        m = b == j
        n1 = y[m].sum()
        n0 = m.sum() - n1
        if n1 > 0 and n0 > 0:
            num += auc(y[m], s[m]) * n1 * n0
            den += n1 * n0
    return num / den if den else np.nan


# ------------------------------------------------------------------ real data
def real_world(a, why, ctx, say):
    rows = list(csv.DictReader(open(TASK + "therapeutic_target_summary.csv")))
    ids = [r["disease_id"] for r in rows]
    D, genes_all = [], set()
    for did in ids:
        z = np.load(TASK + "splits/therapeutic_target_%s.npz" % did.lower(),
                    allow_pickle=False)
        g = [str(x).upper() for x in z["genes"]]
        folds = [z["fold_%d" % f] for f in range(6)]
        D.append(dict(id=did, genes=g, y=z["labels"][:, 0] > 0.5, folds=folds))
        genes_all |= set(g)
    genes_all = sorted(genes_all)
    X, pres, cids = ctx.read_contexts(a.emb, genes_all, a.dim, say)
    ok = pres.any(1)
    esm = why.read_sequence(a.esm, genes_all)
    hasq = np.abs(esm).sum(1) > 0
    keep = ok & hasq
    say("proteins in the 15 tasks: %d; with ProtScape vectors %d; with ESM-2 %d; "
        "both %d" % (len(genes_all), ok.sum(), hasq.sum(), keep.sum()))
    deg = {}
    with open(DRUGBANK, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("Species", "").strip() != "Humans":
                continue
            g = r["Gene Name"].strip().upper()
            deg.setdefault(g, set()).update(re.findall(r"DB\d+", r["Drug IDs"]))
    degree = np.array([len(deg.get(g, ())) for g in genes_all], dtype=float)
    say("DrugBank: %d human proteins with at least one approved drug" % len(deg))
    gi = {g: i for i, g in enumerate(genes_all)}
    dis = []
    for d in D:
        idx = np.array([gi[g] for g in d["genes"]])
        k = keep[idx]
        newpos = -np.ones(len(idx), dtype=int)
        newpos[k] = np.arange(k.sum())
        folds = [newpos[f][k[f]] for f in d["folds"]]
        dis.append(dict(id=d["id"], idx=idx[k], y=d["y"][k], folds=folds,
                        dropped=int((~k).sum()),
                        pos=[d["genes"][i] for i in np.flatnonzero(d["y"] & k)]))
    return dict(X=X, pres=pres, esm=esm, degree=degree, genes=genes_all,
                dis=dis, cids=cids)


# ------------------------------------------------------------- invented worlds
def fake_world(kind, seed=0):
    r = np.random.default_rng(seed)
    G, C, dim, ng = 900, 40, 16, 4
    home, grp = r.integers(0, ng, G), np.arange(C) % ng
    on = home[:, None] == grp[None, :]
    f = r.standard_normal((G, 8)) @ r.standard_normal((8, dim))
    pres = r.random((G, C)) < (np.where(on, .9, .4) if kind == "cells" else .6)
    X = r.standard_normal((C, G, dim)).astype(np.float32)
    if kind == "cells":
        X += (on.T[:, :, None] * f[None] * 3).astype(np.float32)
    X *= pres.T[:, :, None]
    esm = f + r.standard_normal((G, dim)) * 1.5
    degree = r.poisson(1.0, G).astype(float)
    dis = []
    for k in range(8):
        if kind == "cells":
            cand = np.flatnonzero(home == k % ng)
            c = r.choice(cand)
            pos = cand[np.argsort(((f[cand] - f[c]) ** 2).sum(1))[:40]]
        else:
            pos = r.choice(G, 40, replace=False)
        degree[pos] += 2
        neg = r.choice(np.setdiff1d(np.arange(G), pos), 400, replace=False)
        idx = np.r_[pos, neg]
        y = np.r_[np.ones(40, bool), np.zeros(400, bool)]
        fo = r.integers(0, 6, len(idx))
        dis.append(dict(id="d%d" % k, idx=idx, y=y, dropped=0,
                        folds=[np.flatnonzero(fo == i) for i in range(6)],
                        pos=["P%d" % i for i in pos[:8]]))
    return dict(X=X, pres=pres, esm=esm, degree=degree,
                genes=["P%d" % i for i in range(G)], dis=dis,
                cids=["g%d_c%d" % (grp[c], c) for c in range(C)])


# ------------------------------------------------------------------------ run
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default=None)
    ap.add_argument("--esm", default=None)
    ap.add_argument("--fake", choices=["cells", "null"])
    ap.add_argument("--scrambles", type=int, default=99)
    ap.add_argument("--draws", type=int, default=19)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    why, ctx = load("why"), load("ctx")
    say, title = why.say, why.title
    a.emb, a.esm = a.emb or why.EMB, a.esm or why.ESM
    LAMS = (1.0, 10.0)
    if a.fake:
        say("INVENTED WORLD (%s), not real data" % a.fake)
        W = fake_world(a.fake)
    else:
        for p in (a.emb, a.esm, DRUGBANK, TASK + "therapeutic_target_summary.csv"):
            if not os.path.exists(p):
                raise SystemExit("file not found: " + p)
        W = real_world(a, why, ctx, say)
    X, pres, esm, degree = W["X"], W["pres"], W["esm"], W["degree"]
    C, G = X.shape[0], X.shape[1]
    say("loaded in %.0f s" % (time.time() - T0))

    cnt = pres.sum(1)
    base = X.sum(0) / np.maximum(cnt, 1)[:, None]
    zdeg = np.log1p(degree)
    zdeg = (zdeg - zdeg.mean()) / max(zdeg.std(), 1e-9)

    def feat(B):
        return why.unit(B - B.mean(0))
    P, Eq = feat(base), feat(esm)
    rng0 = np.random.default_rng(11)
    perms = [rng0.permutation(G) for _ in range(a.scrambles)]
    kk = min(a.k, C)

    title("0. THE TASK")
    for d in W["dis"]:
        say("%-14s %4d proteins, %3d targets (%.1f%%), %d dropped for missing "
            "vectors   e.g. %s" % (d["id"], len(d["y"]), d["y"].sum(),
                                  100 * d["y"].mean(), d["dropped"],
                                  ", ".join(d["pos"][:6])))

    def fit(K, tr, te, y, lam):
        A = K[np.ix_(tr, tr)] + lam * np.eye(len(tr))
        c = cho_factor(A, lower=True, overwrite_a=True, check_finite=False)
        return K[np.ix_(te, tr)] @ cho_solve(c, y[tr] - y[tr].mean(),
                                             check_finite=False)

    arms = ["degree only", "sequence", "ProtScape", "sequence + degree",
            "ProtScape + degree", "picked", "scr_mean"]
    R = {l: {m: {n: [] for n in arms + ["scr_best", "scr_beat", "rnd_mean",
                                        "rnd_best", "rnd_beat"]}
             for m in ("raw", "matched")} for l in LAMS}
    Kdeg = None
    for di, d in enumerate(W["dis"]):
        idx, y, folds = d["idx"], d["y"], d["folds"]
        n, dg = len(idx), degree[idx]
        zd = zdeg[idx][:, None]
        Kdeg = zd @ zd.T
        lin = lambda F: F[idx] @ F[idx].T                    # noqa: E731
        Kp, Ke = lin(P), lin(Eq)
        base_K = {"degree only": Kdeg, "sequence": Ke, "ProtScape": Kp,
                  "sequence + degree": Ke + Kdeg, "ProtScape + degree": Kp + Kdeg}
        te_all = [(f, np.setdiff1d(np.arange(n), f)) for f in folds]
        oof = {l: {} for l in LAMS}

        def run(name, K_of_fold):
            for l in LAMS:
                s = np.zeros(n)
                for fi, (te, tr) in enumerate(te_all):
                    s[te] = fit(K_of_fold(fi), tr, te, y.astype(float), l)
                oof[l][name] = s
        for nme, K in base_K.items():
            run(nme, lambda fi, K=K: K)
        # scrambled copies of ProtScape
        scr = {l: [] for l in LAMS}
        for pi, pm in enumerate(perms):
            Ks = lin(P[pm])
            for l in LAMS:
                s = np.zeros(n)
                for te, tr in te_all:
                    s[te] = fit(Ks, tr, te, y.astype(float), l)
                scr[l].append(s)
        # picked and random contexts, chosen on the training part only
        Kpick, Krnd = [], [[] for _ in range(a.draws)]
        for fi, (te, tr) in enumerate(te_all):
            bg = pres[idx[tr]].mean(0)
            hit = pres[idx[tr][y[tr]]].mean(0)
            S = np.argsort(-((hit + 1e-3) / (bg + 1e-3)), kind="stable")[:kk]

            def kern(S_):
                nn = pres[np.ix_(idx, S_)].sum(1)
                B = np.where((nn > 0)[:, None],
                             X[S_][:, idx].sum(0) / np.maximum(nn, 1)[:, None],
                             base[idx])
                B = why.unit(B - B.mean(0))
                return B @ B.T
            Kpick.append(kern(S))
            rr = np.random.default_rng((di, fi))
            for j in range(a.draws):
                Krnd[j].append(kern(rr.choice(C, kk, replace=False)))
        run("picked", lambda fi: Kpick[fi])
        rnd = {l: [] for l in LAMS}
        for j in range(a.draws):
            for l in LAMS:
                s = np.zeros(n)
                for fi, (te, tr) in enumerate(te_all):
                    s[te] = fit(Krnd[j][fi], tr, te, y.astype(float), l)
                rnd[l].append(s)

        def both(s):
            return auc(y, s), matched_auc(y, s, dg)
        for l in LAMS:
            for nme in arms[:-1]:
                r_, m_ = both(oof[l][nme])
                R[l]["raw"][nme].append(r_)
                R[l]["matched"][nme].append(m_)
            sv = np.array([both(s) for s in scr[l]])
            rv = np.array([both(s) for s in rnd[l]])
            for j, m in enumerate(("raw", "matched")):
                R[l][m]["scr_mean"].append(sv[:, j].mean())
                R[l][m]["scr_best"].append(sv[:, j].max())
                R[l][m]["scr_beat"].append(
                    int((R[l][m]["ProtScape"][-1] > sv[:, j]).sum()))
                R[l][m]["rnd_mean"].append(rv[:, j].mean())
                R[l][m]["rnd_best"].append(rv[:, j].max())
                R[l][m]["rnd_beat"].append(
                    int((R[l][m]["picked"][-1] > rv[:, j]).sum()))
        say("  %s done  [%.0f s]" % (d["id"], time.time() - T0))

    A = lambda l, m, n: np.array(R[l][m][n])                 # noqa: E731
    for l in LAMS:
        for m, t in (("raw", "ALL PROTEINS TOGETHER"),
                     ("matched", "MATCHED ON HOW MANY DRUGS TOUCH THE PROTEIN")):
            title("1. AUROC, %s, lambda %g" % (t, l))
            say("chance 0.5               mean  95% CI          first disease"
                "   scrambled / random: mean, best, beaten")
            for n_ in ("degree only", "sequence", "ProtScape", "sequence + degree",
                       "ProtScape + degree", "picked"):
                ex = ""
                if n_ == "ProtScape":
                    ex = "    %.3f %.3f %d of %d" % (
                        A(l, m, "scr_mean").mean(), A(l, m, "scr_best").mean(),
                        np.mean(A(l, m, "scr_beat")), a.scrambles)
                if n_ == "picked":
                    ex = "    %.3f %.3f %d of %d" % (
                        A(l, m, "rnd_mean").mean(), A(l, m, "rnd_best").mean(),
                        np.mean(A(l, m, "rnd_beat")), a.draws)
                why.line(n_, A(l, m, n_), 0, ex)
            why.gap("ProtScape - scrambled", A(l, m, "ProtScape"),
                    A(l, m, "scr_mean"))
            why.gap("ProtScape - sequence", A(l, m, "ProtScape"),
                    A(l, m, "sequence"))
            why.gap("ProtScape+degree - sequence+degree",
                    A(l, m, "ProtScape + degree"), A(l, m, "sequence + degree"))
            why.gap("picked - ProtScape (all contexts)", A(l, m, "picked"),
                    A(l, m, "ProtScape"))
            why.gap("picked - random contexts", A(l, m, "picked"),
                    A(l, m, "rnd_mean"))
    title("2. PER DISEASE, matched, lambda 1")
    say("%-14s %6s %9s %9s %9s %9s" % ("disease", "targets", "degree", "sequence",
                                        "ProtScape", "picked"))
    for i, d in enumerate(W["dis"]):
        say("%-14s %6d %9.3f %9.3f %9.3f %9.3f" % (
            d["id"], d["y"].sum(), A(1.0, "matched", "degree only")[i],
            A(1.0, "matched", "sequence")[i], A(1.0, "matched", "ProtScape")[i],
            A(1.0, "matched", "picked")[i]))
    os.makedirs(a.out, exist_ok=True)
    json.dump({"diseases": [d["id"] for d in W["dis"]],
               "results": {str(l): R[l] for l in LAMS}},
              open(os.path.join(a.out, "prot.json" if not a.fake
                                else "prot_%s.json" % a.fake), "w"))
    say("saved; done in %.0f s" % (time.time() - T0))


if __name__ == "__main__":
    main()

