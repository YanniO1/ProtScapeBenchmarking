#!/usr/bin/env -S python -I
#SBATCH --job-name=drug3
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/drug3_%j.log
"""drug3.py : ABMIL on drug bags, for Parkinson's disease alone.

On the cluster:   sbatch drug3.py        (needs common/why.py)
Invented check:   python drug3.py --fake cells | null

This takes the drug-level question literally. ProtScape pools the 207
contexts of ONE protein with gated attention. Here the bag of a DRUG is every
(target protein, context) pair, so the attention may prefer some proteins and
some cells at once. The embeddings stay frozen; only the attention and the
classifier are trained, and they are trained for Parkinson's only.

Arms, all trained by the same code on the same folds:
  sequence              bag = the targets, each described by ESM-2
  ProtScape             bag = (target, context), the frozen contextual vector
  ProtScape + sequence  the same bag, ESM-2 of the targets fused at the end
  scrambled + sequence  ProtScape vectors handed to the wrong proteins, N copies
and, for reference on the same folds, kernel ridge on the averaged vectors,
which is what drug2.py scored.

Exam: the fair one of why.py (true Parkinson drugs against equally popular
drugs that treat other diseases), plus the "targets never seen in training"
variant. Scores: AUROC, and AUPRC / R-precision on lists holding as many wrong
drugs as true ones, which is the format CellAwareGNN's paper uses.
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
SEQ, PSN, JS = "sequence (ESM-2)", "ProtScape", "ProtScape + sequence"
RID, RIDJ = "ridge, averaged contexts", "ridge, averaged + sequence"
METS = ("AUROC", "AUPRC", "R-precision")


def load(name):
    spec = importlib.util.spec_from_file_location(
        name + "_mod", os.path.join(REPO, "common" if name == "why" else "TxGNN",
                                    name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def score_folds(E, S, mode, draws):
    """One disease, so the replicates are the folds, not the diseases. Returns
    AUROC, AUPRC and R-precision per fold; the last two on lists holding as
    many wrong drugs as true ones."""
    names, F = list(S), len(E.folds)
    au = {n: np.full(F, np.nan) for n in names}
    ap = {n: np.full(F, np.nan) for n in names}
    rp = {n: np.full(F, np.nan) for n in names}
    for i, (_, _, _, Q) in enumerate(E.folds):
        w = 0
        ta = {n: 0.0 for n in names}
        tp = {n: 0.0 for n in names}
        tr = {n: 0.0 for n in names}
        for m, k, p, q in Q:
            if m != mode:
                continue
            w += len(p)
            for n in names:
                d = S[n][i][p, k][:, None] - S[n][i][q, k][None, :]
                ta[n] += ((d > 0).mean(1) + .5 * (d == 0).mean(1)).sum()
            r, c = np.random.default_rng((i, k)), len(p)
            mm = min(c, len(q))
            y0 = np.r_[np.ones(mm), np.zeros(mm)]
            for _ in range(draws):
                qq = r.choice(q, mm, replace=False)
                pp = p if mm == c else r.choice(p, mm, replace=False)
                tie = r.random(2 * mm)
                for n in names:
                    s = np.r_[S[n][i][pp, k], S[n][i][qq, k]]
                    y = y0[np.lexsort((tie, -s))]
                    pr = np.cumsum(y) / np.arange(1, 2 * mm + 1)
                    tp[n] += pr[y == 1].mean() * c / draws
                    tr[n] += y[:mm].sum() / mm * c / draws
        if w:
            for n in names:
                au[n][i], ap[n][i], rp[n][i] = ta[n] / w, tp[n] / w, tr[n] / w
    return au, ap, rp


def gapf(say, ci, n, a, b):
    """Paired difference across folds."""
    d = a - b
    say("  %-44s %+.3f [%+.3f, %+.3f] up in %d of %d folds" % (
        (n,) + ci(d) + (int((d > 0).sum()), int(np.isfinite(d).sum()))))


# ------------------------------------------------------------- the bag of a drug
def build_bags(Mt, pres, cap):
    """For every drug, the list of (target, context) pairs. Targets are capped
    at `cap`, keeping those present in the most contexts, so the bags fit."""
    n, C = len(Mt), pres.shape[1]
    L = cap * C
    IG = np.zeros((n, L), np.int32)
    IC = np.zeros((n, L), np.int32)
    MK = np.zeros((n, L), bool)
    ntg = np.zeros(n, int)
    for i in range(n):
        tg = np.flatnonzero(Mt[i] > 0)
        if len(tg) > cap:
            tg = tg[np.argsort(-pres[tg].sum(1))[:cap]]
        ntg[i] = len(tg)
        j = 0
        for g in tg:
            cs = np.flatnonzero(pres[g])
            IG[i, j:j + len(cs)] = g
            IC[i, j:j + len(cs)] = cs
            MK[i, j:j + len(cs)] = True
            j += len(cs)
    return IG, IC, MK, ntg


def seq_bags(Mt, cap, pres=None):
    """The same drug as a bag of its targets, with no cell dimension.

    pres given: cap the targets exactly as build_bags does, keeping those
    present in the most contexts, so that a sequence arm and a ProtScape arm
    describe the SAME proteins. pres None keeps the old behaviour (the first
    `cap` by index), which is what the 12 dec run used and which made
    psseq - seq unfair for the 16% of drugs with more than `cap` targets.
    """
    n = len(Mt)
    IG = np.zeros((n, cap), np.int32)
    MK = np.zeros((n, cap), bool)
    for i in range(n):
        tg = np.flatnonzero(Mt[i] > 0)
        if len(tg) > cap:
            tg = (tg[np.argsort(-pres[tg].sum(1))[:cap]] if pres is not None
                  else tg[:cap])
        IG[i, :len(tg)] = tg
        MK[i, :len(tg)] = True
    return IG, np.zeros_like(IG), MK, np.zeros(n, int)


# ------------------------------------------------------- the attention network
def abmil_scores(dev, src, IG, IC, MK, Es, y, folds, epochs, tag, say):
    """One out-of-fold score per drug. src: tensor (C, G, d) gathered by the
    index pairs; Es: per-drug sequence vector or None. Same trainer always."""
    import torch
    import torch.nn as nn
    n, L = IG.shape
    out = [None] * len(folds)
    yt = torch.from_numpy(y.astype(np.float32)).to(dev)
    tIG = torch.from_numpy(IG.astype(np.int64)).to(dev)
    tIC = torch.from_numpy(IC.astype(np.int64)).to(dev)
    tMK = torch.from_numpy(MK).to(dev)
    d = src.shape[-1]
    tE = None if Es is None else torch.from_numpy(Es).float().to(dev)

    class Net(nn.Module):
        def __init__(s, d, e, h=64):
            super().__init__()
            s.V, s.U, s.w = nn.Linear(d, h), nn.Linear(d, h), nn.Linear(h, 1)
            s.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(d + e, 1))

        def forward(s, B, Mk, E, train):
            a = s.w(torch.tanh(s.V(B)) * torch.sigmoid(s.U(B))).squeeze(-1)
            if train:
                keep = Mk & (torch.rand_like(a) > 0.3)
                Mk = torch.where(keep.any(1, keepdim=True), keep, Mk)
            a = a.masked_fill(~Mk, -1e9).softmax(1)
            z = [(a.unsqueeze(-1) * B).sum(1)]
            if E is not None:
                z.append(E)
            return s.out(torch.cat(z, 1)).squeeze(1)

    def grab(ix, mu, sd):
        B = src[tIC[ix], tIG[ix]]
        if mu is not None:
            B = (B - mu) / sd
        return B * tMK[ix].unsqueeze(-1).float(), tMK[ix]

    for fi, (te, tr) in enumerate(folds):
        rg = np.random.default_rng((7, fi))
        trp = rg.permutation(tr)
        nv = max(2, int(0.2 * len(trp)))
        va, trf = trp[:nv], trp[nv:]
        if y[trf].sum() == 0 or y[va].sum() == 0:
            trf, va = trp, trp
        with torch.no_grad():
            smp = torch.from_numpy(
                rg.choice(tr, min(len(tr), 256), replace=False)).to(dev)
            Bs = src[tIC[smp], tIG[smp]][tMK[smp]]
            mu, sd = Bs.mean(0), Bs.std(0) + 1e-6
            del Bs
        E = None
        if tE is not None:
            tix = torch.from_numpy(tr).to(dev)
            m_, s_ = tE[tix].mean(0), tE[tix].std(0) + 1e-6
            E = (tE - m_) / s_
        torch.manual_seed(1000 + fi)
        net = Net(d, 0 if E is None else E.shape[1]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
        npos = float(y[trf].sum())
        lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(
            (len(trf) - npos) / max(npos, 1.0), device=dev))

        def sc(ix):
            net.eval()
            r = []
            with torch.no_grad():
                for b in np.array_split(ix, max(1, len(ix) // 128)):
                    bi = torch.from_numpy(b).to(dev)
                    B, Mk = grab(bi, mu, sd)
                    r.append(net(B, Mk, None if E is None else E[bi], False))
            return torch.cat(r).cpu().numpy()

        best, keep = -1.0, None
        for ep in range(epochs):
            net.train()
            order = torch.from_numpy(rg.permutation(trf)).to(dev)
            for bi in order.split(128):
                opt.zero_grad()
                B, Mk = grab(bi, mu, sd)
                lo = lossf(net(B, Mk, None if E is None else E[bi], True),
                           yt[bi])
                lo.backward()
                opt.step()
            if ep % 3 == 2 or ep == epochs - 1:
                v = sc(va)
                o = np.argsort(-v)
                hit = y[va][o]
                pr = np.cumsum(hit) / np.arange(1, len(hit) + 1)
                vap = pr[hit == 1].mean() if hit.any() else 0.0
                if vap > best:
                    best, keep = vap, sc(te)
        out[fi] = (keep if keep is not None else sc(te))[:, None]
    say("    %s done  [%.0f s]" % (tag, time.time() - T0))
    return out


# -------------------------------------------------------------- invented world
def fake_world(kind, seed=0):
    r = np.random.default_rng(seed)
    G, C, dim, ng, D = 500, 30, 16, 4, 700
    home, grp = r.integers(0, ng, G), np.arange(C) % ng
    on = home[:, None] == grp[None, :]
    f = r.standard_normal((G, 8)) @ r.standard_normal((8, dim))
    pres = r.random((G, C)) < (np.where(on, .9, .4) if kind == "cells" else .6)
    pres[~pres.any(1), 0] = True
    X = r.standard_normal((C, G, dim)).astype(np.float32)
    if kind == "cells":
        X += (on.T[:, :, None] * f[None] * 3).astype(np.float32)
    X *= pres.T[:, :, None]
    esm = (f + r.standard_normal((G, dim)) * 1.5).astype(np.float32)
    Mt = np.zeros((D, G))
    for i in range(D):
        Mt[i, r.choice(G, r.integers(1, 4), replace=False)] = 1
    if kind == "cells":
        c = r.choice(np.flatnonzero(home == 0))
        w = (Mt @ ((f - f[c]) ** 2).sum(1)) / np.maximum(Mt.sum(1), 1)
        pos = np.argsort(w)[:26]
    else:
        pos = r.choice(D, 26, replace=False)
    y = np.zeros(D, bool)
    y[pos] = True
    ntot = r.poisson(2.0, D) + 1 + y * 2
    return X, pres, esm, Mt, y, ntot


# ----------------------------------------------------------------------- real
def real_world(a, why, say):
    links, ind, name, ppi = why.read_kg(a.kg)
    want = sorted({g for S in links.values() for g in S})
    X, pres, cellv, ids, cname = why.read_ctx(a.emb, want, a.dim, say)
    keep = np.flatnonzero(pres.sum(1) > 0)
    genes = [want[i] for i in keep]
    X, pres = X[:, keep], pres[keep]
    esm = why.read_sequence(a.esm, genes)
    say("proteins with ProtScape vectors: %d of %d" % (len(genes), len(want)))
    gi = {g: i for i, g in enumerate(genes)}
    drugs = sorted(d for d, S in links.items() if any(g in gi for g in S))
    di, D, G = {d: i for i, d in enumerate(drugs)}, len(drugs), len(genes)
    Mt = np.zeros((D, G))
    for d in drugs:
        for g, ts in links[d].items():
            if g in gi and "target" in ts:
                Mt[di[d], gi[g]] = 1
    ntot, by = np.zeros(D, dtype=int), {}
    for d, k in ind:
        if d in di:
            ntot[di[d]] += 1
            by.setdefault(k, []).append(di[d])
    pk = [k for k in by if "arkinson" in name[k]]
    if not pk:
        raise SystemExit("no disease with 'parkinson' in its name")
    k = max(pk, key=lambda q: len(by[q]))
    say("Parkinson's disease: %s (%s), %d known drugs in the graph"
        % (k, name[k], len(set(by[k]))))
    y = np.zeros(D, bool)
    y[sorted(set(by[k]))] = True
    return X, pres, esm.astype(np.float32), Mt, y, ntot


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--kg", default=None)
    ap_.add_argument("--emb", default=None)
    ap_.add_argument("--esm", default=None)
    ap_.add_argument("--out", default=OUT)
    ap_.add_argument("--fake", choices=["cells", "null"])
    ap_.add_argument("--dim", type=int, default=128)
    ap_.add_argument("--cap", type=int, default=4)
    ap_.add_argument("--seeds", type=int, default=3)
    ap_.add_argument("--epochs", type=int, default=30)
    ap_.add_argument("--scrambles", type=int, default=3)
    ap_.add_argument("--draws", type=int, default=10)
    a = ap_.parse_args()
    why = load("why")
    say, title, unit, line, gap = why.say, why.title, why.unit, why.line, why.gap
    a.kg, a.emb, a.esm = a.kg or why.KG, a.emb or why.EMB, a.esm or why.ESM
    if a.fake:
        say("INVENTED WORLD (%s), not real data" % a.fake)
        X, pres, esm, Mt, y, ntot = fake_world(a.fake)
        a.epochs, a.scrambles = 12, 2
    else:
        for p in (a.kg, a.emb, a.esm):
            if not os.path.exists(p):
                raise SystemExit("file not found: " + p)
        X, pres, esm, Mt, y, ntot = real_world(a, why, say)
    say("loaded in %.0f s" % (time.time() - T0))

    sel = np.flatnonzero((ntot > 0) & (Mt.sum(1) > 0))
    Mt, y, ntot = Mt[sel], y[sel], ntot[sel]
    npro = Mt.sum(1)
    n, C, G = len(sel), X.shape[0], X.shape[1]
    title("0. THE TASK")
    say("drugs that treat something and have a target: %d" % n)
    say("Parkinson's drugs among them: %d" % int(y.sum()))
    say("contexts %d, proteins %d, targets per drug: median %.0f, max %d"
        % (C, G, np.median(npro), int(npro.max())))

    E = why.Exam(y[:, None], ntot, npro, Mt, ["fair", "new"], a.seeds)
    folds = [(te, tr) for te, tr, _, _ in E.folds]
    say("folds: %d (%d seeds x 5); fair-exam positives scored: %.0f"
        % (len(folds), a.seeds, E.w["fair"][0]))

    # reference: kernel ridge on the averaged contexts, as in drug2.py
    Ss = sparse.csr_matrix(Mt)
    B = unit((X * pres.T[:, :, None]).sum(0) /
             np.maximum(pres.sum(1)[:, None], 1))
    B = unit(B - B.mean(0))
    Eu = unit(esm)

    def sim(Z):
        Z = np.asarray(Z, dtype=np.float32)
        K = Z @ Z.T
        return K / np.diag(K).mean()
    kps, kseq = sim(unit(Ss @ B)), sim(unit(Ss @ Eu))
    S = {RID: E.fit(kps, 1.0), RIDJ: E.fit((kps + kseq) / 2, 1.0)}
    say("ridge reference fitted  [%.0f s]" % (time.time() - T0))

    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    say("network device: %s" % dev)
    IG, IC, MK, _ = build_bags(Mt, pres, a.cap)
    say("bag: at most %d instances, median %d actual"
        % (IG.shape[1], int(np.median(MK.sum(1)))))
    JG, JC, JM, _ = seq_bags(Mt, a.cap)

    Edr = (Ss @ Eu) / np.maximum(npro[:, None], 1)
    src = torch.from_numpy(X).to(dev)
    srcE = torch.from_numpy(Eu[None]).to(dev)

    title("1. TRAINING, Parkinson's only")
    S[SEQ] = abmil_scores(dev, srcE, JG, JC, JM, None, y, folds, a.epochs,
                          SEQ, say)
    S[PSN] = abmil_scores(dev, src, IG, IC, MK, None, y, folds, a.epochs,
                          PSN, say)
    S[JS] = abmil_scores(dev, src, IG, IC, MK, Edr.astype(np.float32), y,
                         folds, a.epochs, JS, say)
    del src
    rng = np.random.default_rng(7)
    sgs = []
    for i in range(a.scrambles):
        p = rng.permutation(G)
        sp = torch.from_numpy(X[:, p]).to(dev)
        nm = "scrambled %d + sequence" % (i + 1)
        S[nm] = abmil_scores(dev, sp, IG, IC, MK, Edr.astype(np.float32), y,
                             folds, a.epochs, nm, say)
        sgs.append(nm)
        del sp
        if dev == "cuda":
            torch.cuda.empty_cache()

    R = {}
    for m in ("fair", "new"):
        au, ap2, rp = score_folds(E, S, m, a.draws)
        R[m] = {"AUROC": au, "AUPRC": ap2, "R-precision": rp}
    order = [RID, RIDJ, SEQ, PSN, JS] + sgs
    for m, tm in (("fair", "THE FAIR EXAM (equally popular wrong drugs)"),
                  ("new", "ONLY DRUGS WITH TARGETS NEVER SEEN IN TRAINING")):
        for x in METS:
            title("2. %s, %s" % (x, tm))
            say("%-32s mean over folds, 95%% CI   (chance 0.5)" % "")
            for nme in order:
                line(nme, R[m][x][nme])
            sc = np.mean([R[m][x][s] for s in sgs], 0)
            gapf(say, why.ci, "ProtScape+seq - sequence alone",
                 R[m][x][JS], R[m][x][SEQ])
            gapf(say, why.ci, "ProtScape+seq - scrambled version",
                 R[m][x][JS], sc)
            gapf(say, why.ci, "ProtScape alone - sequence alone",
                 R[m][x][PSN], R[m][x][SEQ])
            gapf(say, why.ci, "ABMIL ProtScape+seq - ridge averaged+seq",
                 R[m][x][JS], R[m][x][RIDJ])
            gapf(say, why.ci, "ABMIL ProtScape - ridge averaged",
                 R[m][x][PSN], R[m][x][RID])
    os.makedirs(a.out, exist_ok=True)
    json.dump({m: {x: {nme: np.asarray(v).tolist() for nme, v in r.items()}
                   for x, r in R[m].items()} for m in R},
              open(os.path.join(a.out, "drug3%s.json" % (
                  "" if not a.fake else "_" + a.fake)), "w"))
    say("done in %.0f s" % (time.time() - T0))


if __name__ == "__main__":
    main()

