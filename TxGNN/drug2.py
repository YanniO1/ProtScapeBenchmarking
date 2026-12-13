#!/usr/bin/env -S python -I
#SBATCH --job-name=drug2
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/drug2_%j.log
"""drug2.py : the prot2.py lesson, applied to the drug-disease task.

On the cluster:   sbatch drug2.py     (needs common/why.py)

The task is the one CellAwareGNN answers: given a drug and a disease, is the
drug a treatment? Here a drug is the bag of the proteins it targets, and the
exam is the fair one of why.py (true drugs against equally popular drugs
that treat other diseases; a second exam keeps only drugs whose targets were
never seen in training).

prot2.py found that ProtScape helps once JOINED with sequence (and checked
against a scrambled copy), and that the gain shows in AUPRC more than in AUROC.
why.py never ran that exact test at the drug level: its joined arm also
carried the name tags, and it scored AUROC only.

Arms (all drugs described by their true targets):
  sequence                         ESM-2 of the targets
  ProtScape                        its vectors + its list of cells
  sequence + ProtScape             the joined description (the prot2 test)
  name tags + sequence             which proteins, knowing nothing about them
  name tags + sequence + ProtScape
  popularity + tags + sequence     (+ ProtScape)   popularity given for free
  and, for the three joined arms, ProtScape SCRAMBLED over the proteins
  (19 copies): the control.
Scores per disease: AUROC; AUPRC and R-precision on lists with as many wrong
drugs as true ones (the score of the light route).

Invented-data checks:  python drug2.py --fake cells | null | family
"""
import argparse
import importlib.util
import json
import os
import time

import numpy as np
from scipy import sparse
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
SEQ, PSN, JS = "sequence (ESM-2)", "ProtScape", "sequence + ProtScape"
TG, TS, TSP = "name tags", "tags + sequence", "tags + sequence + ProtScape"
POP, A0, A1 = ("popularity", "popularity + tags + sequence",
               "popularity + tags + sequence + ProtScape")
METS = ("AUROC", "AUPRC", "R-precision")


def load(name):
    spec = importlib.util.spec_from_file_location(
        name + "_mod", os.path.join(REPO, "common" if name == "why" else "TxGNN",
                                    name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def bal(E, S, mode, draws):
    """AUPRC and R-precision on lists with as many wrong drugs as true ones."""
    names = list(S)
    ap = {n: np.zeros(E.nd) for n in names}
    rp = {n: np.zeros(E.nd) for n in names}
    for i, (_, _, _, Q) in enumerate(E.folds):
        for m, k, p, q in Q:
            if m != mode:
                continue
            r, c = np.random.default_rng((i, k)), len(p)
            mm = min(c, len(q))           # as many wrong as true drugs
            y0 = np.r_[np.ones(mm), np.zeros(mm)]
            for _ in range(draws):
                qq = r.choice(q, mm, replace=False)
                pp = p if mm == c else r.choice(p, mm, replace=False)
                tie = r.random(2 * mm)
                for n in names:
                    s = np.r_[S[n][i][pp, k], S[n][i][qq, k]]
                    y = y0[np.lexsort((tie, -s))]
                    pr = np.cumsum(y) / np.arange(1, 2 * mm + 1)
                    ap[n][k] += pr[y == 1].mean() * c / draws
                    rp[n][k] += y[:mm].sum() / mm * c / draws
    w = E.w[mode]
    ok = w >= 3 * E.seeds
    f = lambda t: np.where(ok, t / np.maximum(w, 1), np.nan)    # noqa: E731
    return {n: f(ap[n]) for n in names}, {n: f(rp[n]) for n in names}


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--kg", default=None)
    ap_.add_argument("--emb", default=None)
    ap_.add_argument("--esm", default=None)
    ap_.add_argument("--out", default=OUT)
    ap_.add_argument("--fake", choices=["cells", "family", "null"])
    ap_.add_argument("--world", type=int, default=0)
    ap_.add_argument("--seeds", type=int, default=5)
    ap_.add_argument("--scrambles", type=int, default=19)
    ap_.add_argument("--draws", type=int, default=6)
    ap_.add_argument("--min-pos", type=int, default=20)
    a = ap_.parse_args()
    why = load("why")
    say, title, unit, line, gap = why.say, why.title, why.unit, why.line, why.gap
    a.kg, a.emb, a.esm = a.kg or why.KG, a.emb or why.EMB, a.esm or why.ESM
    N, LAMS = a.scrambles, (1.0, 10.0)
    if a.fake:
        say("INVENTED WORLD (%s), not real data" % a.fake)
        links, ind, name, ppi, V, esm, genes = why.fake_world(a.fake, a.world)
    else:
        for p in (a.kg, a.emb, a.esm):
            if not os.path.exists(p):
                raise SystemExit("file not found: " + p)
        links, ind, name, ppi = why.read_kg(a.kg)
        want = sorted({g for S in links.values() for g in S})
        V = why.read_vectors(a.emb, want)
        ok = np.flatnonzero(V["cnt"] > 0)
        genes = [want[i] for i in ok]
        for k in ("std", "ctr", "cnt", "pres"):
            V[k] = V[k][ok]
        esm = why.read_sequence(a.esm, genes)
    say("loaded in %.0f s" % (time.time() - T0))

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
    pd = 0 if pk else None
    title("0. THE TASK")
    say("drugs %d, proteins %d, diseases examined %d" % (D, G, len(keys)))

    npro = Ma.sum(1)
    sel = np.flatnonzero((ntot > 0) & (Mt.sum(1) > 0))
    rng = np.random.default_rng(7)
    perms = [rng.permutation(G) for _ in range(N)]
    B1 = unit(V["ctr"] - V["ctr"].mean(0))
    B2 = unit(V["pres"] - V["pres"].mean(0))
    Ss = sparse.csr_matrix(Mt[sel])

    def sim(X):
        X = np.asarray(X, dtype=np.float32)
        K = X @ X.T
        return K / np.diag(K).mean()
    tag, seq = sim(unit(Ss.toarray())), sim(unit(Ss @ unit(esm)))

    def ps(p):
        return (sim(unit(Ss @ B1[p])) + sim(unit(Ss @ B2[p]))) / 2
    PS0 = ps(np.arange(G))
    say("%d drugs that treat at least one disease" % len(sel))

    E = why.Exam(Y[sel], ntot[sel], npro[sel], Mt[sel],
                        ["fair", "new"], a.seeds)
    real = {SEQ: (seq, False), PSN: (PS0, False),
            JS: ((seq + PS0) / 2, False), TG: (tag, False),
            TS: ((tag + seq) / 2, False),
            TSP: ((tag + seq + PS0) / 3, False),
            A0: ((tag + seq) / 2, True), A1: ((tag + seq + PS0) / 3, True)}
    fam = {JS: lambda P: ((seq + P) / 2, False),
           TSP: lambda P: ((tag + seq + P) / 3, False),
           A1: lambda P: ((tag + seq + P) / 3, True)}
    R, dist, scr = {}, {}, {}
    for lam in LAMS:
        S = {n: E.fit(K, lam, pop=p) for n, (K, p) in real.items()}
        S[POP] = E.fit(None, lam, pop=True)
        g = E.grade(S)
        b = {m: bal(E, S, m, a.draws) for m in ("fair", "new")}
        R[lam] = {m: {"AUROC": g[m], "AUPRC": b[m][0], "R-precision": b[m][1]}
                  for m in ("fair", "new")}
        dist[lam] = {m: {x: {f: [] for f in fam} for x in METS}
                     for m in ("fair", "new")}
        keep = {m: {x: {f: [] for f in fam} for x in METS}
                for m in ("fair", "new")}
        for lo in range(0, N, 5):
            S = {}
            for i in range(lo, min(N, lo + 5)):
                P = ps(perms[i])
                for f, mk in fam.items():
                    K, p = mk(P)
                    S[(i, f)] = E.fit(K, lam, pop=p)
            g = E.grade(S)
            for m in ("fair", "new"):
                ba, br = bal(E, S, m, a.draws)
                for key in S:
                    for x, z in (("AUROC", g[m][key]), ("AUPRC", ba[key]),
                                 ("R-precision", br[key])):
                        dist[lam][m][x][key[1]].append(float(np.nanmean(z)))
                        keep[m][x][key[1]].append(z)
        scr[lam] = {m: {x: {f: np.mean(keep[m][x][f], 0) for f in fam}
                        for x in METS} for m in ("fair", "new")}
        say("  lambda %g done  [%.0f s]" % (lam, time.time() - T0))

    for lam in LAMS:
        for m, tm in (("fair", "THE FAIR EXAM (equally popular wrong drugs)"),
                      ("new", "ONLY DRUGS WITH TARGETS NEVER SEEN IN TRAINING")):
            for x in METS:
                title("1. %s, %s, lambda %g" % (x, tm, lam))
                say("%-36s mean  95%% CI %s   scrambled: mean, best, beaten" % (
                    "(chance 0.5 for AUROC; 0.5 for AUPRC here)",
                    "   Parkinson" if pk else ""))
                r = R[lam][m][x]
                for n in (POP, TG, SEQ, PSN, JS, TS, TSP, A0, A1):
                    ex = ""
                    if n in fam:
                        s = np.array(dist[lam][m][x][n])
                        ex = "     %.3f  %.3f  %d of %d" % (
                            s.mean(), s.max(), (np.nanmean(r[n]) > s).sum(), N)
                    line(n, r[n], pd, ex)
                sc = scr[lam][m][x]
                gap("sequence + ProtScape - sequence", r[JS], r[SEQ])
                gap("sequence + ProtScape - scrambled version", r[JS], sc[JS])
                gap("tags+seq+ProtScape - tags+seq", r[TSP], r[TS])
                gap("tags+seq+ProtScape - scrambled version", r[TSP], sc[TSP])
                gap("popularity+...+ProtScape - popularity+...", r[A1], r[A0])
                gap("popularity+...+ProtScape - scrambled version", r[A1],
                    sc[A1])
                gap("ProtScape alone - sequence", r[PSN], r[SEQ])
    os.makedirs(a.out, exist_ok=True)
    if not a.fake:
        json.dump({"%g" % l: {m: {x: {n: v.tolist() for n, v in r.items()}
                                  for x, r in R[l][m].items()}
                              for m in R[l]} for l in R},
                  open(os.path.join(a.out, "drug2.json"), "w"))
    say("done in %.0f s" % (time.time() - T0))


if __name__ == "__main__":
    main()

