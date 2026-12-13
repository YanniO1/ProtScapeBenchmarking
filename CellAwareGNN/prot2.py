#!/usr/bin/env -S python -I
#SBATCH --job-name=prot2
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=28G
#SBATCH --time=03:00:00
#SBATCH --output=$CAGNN_ROOT/logs/prot2_%j.log
"""prot2.py : prot.py redone the way the ProtScape paper does it.

On the cluster:   sbatch prot2.py     (needs why.py in the same folder as prot.py)

prot.py found ProtScape (averaged over contexts) tied with sequence (ESM-2).
The paper (Extended Data Table 4) gets its gain from three things we skipped:
  1. JOINING sequence and ProtScape in one model (mean-pooled + ESM2 beats ESM2
     by ~10 points of AUPRC in the paper)
  2. ATTENTION over the contexts instead of an average (ABMIL, +6 to +9)
  3. each context carries the CELL's own vector next to the protein's vector
     (we had centred every context, which removes exactly that)
and it scores AUPRC and 'how many proteins to screen', not only AUROC.

Same task, same 15 diseases, same 6 folds as prot.py. Scores, per disease:
  AUROC, AUROC matched on drug count, AUPRC, share of targets in the top 10%.
Arms (kernel ridge on vectors, lambda 1 and 10):
  sequence | mean | mean + sequence | mean with cell offset (+ sequence)
  scrambled mean + sequence   (ProtScape given to wrong proteins: the control)
  brain contexts + sequence   (contexts picked BY NAME, not by data) and a
  random set of the same size
Arms (small attention network, same trainer for all):
  sequence | contexts | contexts + sequence | scrambled contexts + sequence

Invented-data checks:  python prot2.py --fake cells | null
"""
import argparse
import importlib.util
import json
import os
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import rankdata
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[1])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

DIR = os.environ.get("PROT_DIR", f"{_CAGNN_ROOT}/protscape-cagnn")
OUT = f"{_CAGNN_ROOT}/why"
T0 = time.time()
BRAIN = ["neuron", "neural", "glia", "astro", "oligodend", "microglia", "brain",
         "cortex", "cortical", "cerebell", "hippocamp", "purkinje", "dopamin",
         "striat", "midbrain", "nigra", "motor", "schwann", "opc"]
METS = ("AUROC", "AUROC matched", "AUPRC", "top 10% share")


def load(name):
    spec = importlib.util.spec_from_file_location(
        name + "_mod", os.path.join(DIR, name + ".py"))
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


def ap_score(y, s):
    o = np.argsort(-s, kind="stable")
    yy = y[o]
    prec = np.cumsum(yy) / np.arange(1, len(y) + 1)
    return float(prec[yy].mean())


def top_share(y, s, q=0.10):
    k = max(1, int(round(q * len(y))))
    o = np.argsort(-s, kind="stable")[:k]
    return float(y[o].sum() / y.sum())


def mets(y, s, dg):
    return (auc(y, s), matched_auc(y, s, dg), ap_score(y, s), top_share(y, s))


# ------------------------------------------------------------------ real data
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


def real_world(a, why, say):
    import csv
    import re
    prot = load("prot")
    TASK, DRUGBANK = prot.TASK, prot.DRUGBANK
    rows = list(csv.DictReader(open(TASK + "therapeutic_target_summary.csv")))
    D, genes_all = [], set()
    for r in rows:
        did = r["disease_id"]
        z = np.load(TASK + "splits/therapeutic_target_%s.npz" % did.lower(),
                    allow_pickle=False)
        g = [str(x).upper() for x in z["genes"]]
        D.append(dict(id=did, genes=g, y=z["labels"][:, 0] > 0.5,
                      folds=[z["fold_%d" % f] for f in range(6)]))
        genes_all |= set(g)
    genes_all = sorted(genes_all)
    X, pres, cellv, cids, cname = read_ctx(a.emb, genes_all, a.dim, say)
    esm = why.read_sequence(a.esm, genes_all)
    keep = pres.any(1) & (np.abs(esm).sum(1) > 0)
    deg = {}
    with open(DRUGBANK, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("Species", "").strip() != "Humans":
                continue
            g = r["Gene Name"].strip().upper()
            deg.setdefault(g, set()).update(re.findall(r"DB\d+", r["Drug IDs"]))
    degree = np.array([len(deg.get(g, ())) for g in genes_all], dtype=float)
    gi = {g: i for i, g in enumerate(genes_all)}
    dis = []
    for d in D:
        idx = np.array([gi[g] for g in d["genes"]])
        k = keep[idx]
        newpos = -np.ones(len(idx), dtype=int)
        newpos[k] = np.arange(k.sum())
        dis.append(dict(id=d["id"], idx=idx[k], y=d["y"][k], dropped=int((~k).sum()),
                        folds=[newpos[f][k[f]] for f in d["folds"]]))
    return dict(X=X, pres=pres, cellv=cellv, esm=esm, degree=degree, dis=dis,
                cids=cids, names=cname)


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
    cellv = r.standard_normal((C, dim)).astype(np.float32)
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
                        folds=[np.flatnonzero(fo == i) for i in range(6)]))
    names = [("neuron_%d" if grp[c] == 0 else "other_%d") % c for c in range(C)]
    return dict(X=X, pres=pres, cellv=cellv, esm=esm, degree=degree, dis=dis,
                cids=["c%d" % c for c in range(C)], names=names)


# ------------------------------------------------------- the attention network
def abmil_scores(dev, bag, M, Es, y, te_all, di, epochs, use_bag, use_seq, say0):
    """One out-of-fold score per protein from a gated-attention network.
    bag: n x C x d (all contexts of each protein), M: n x C (which exist),
    Es: n x e (sequence). Same trainer whatever the inputs."""
    import torch
    import torch.nn as nn
    n = len(y)
    out = np.zeros(n)
    yt = torch.from_numpy(y.astype(np.float32)).to(dev)

    class Net(nn.Module):
        def __init__(s, d, e, h=64):
            super().__init__()
            s.d = d
            if d:
                s.V, s.U, s.w = nn.Linear(d, h), nn.Linear(d, h), nn.Linear(h, 1)
            s.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(d + e, 1))

        def forward(s, B, Mk, E, train):
            z = []
            if s.d:
                a = s.w(torch.tanh(s.V(B)) * torch.sigmoid(s.U(B))).squeeze(-1)
                if train:
                    keep = Mk & (torch.rand_like(a) > 0.3)
                    Mk = torch.where(keep.any(1, keepdim=True), keep, Mk)
                a = a.masked_fill(~Mk, -1e9).softmax(1)
                z.append((a.unsqueeze(-1) * B).sum(1))
            if E is not None:
                z.append(E)
            return s.out(torch.cat(z, 1)).squeeze(1)

    for fi, (te, tr) in enumerate(te_all):
        rg = np.random.default_rng((di, fi))
        trp = rg.permutation(tr)
        nv = max(2, int(0.2 * len(trp)))
        va, trf = trp[:nv], trp[nv:]
        if y[trf].sum() == 0 or y[va].sum() == 0:
            trf, va = trp, trp
        B = Mz = E = None
        if use_bag:
            w = M[tr].unsqueeze(-1).float()
            Bt = bag[tr]
            cnt = w.sum()
            mu = (Bt * w).sum((0, 1)) / cnt
            sd = ((((Bt - mu) ** 2) * w).sum((0, 1)) / cnt).sqrt() + 1e-6
            del Bt
            B = ((bag - mu) / sd) * M.unsqueeze(-1).float()
        if use_seq:
            m_, s_ = Es[tr].mean(0), Es[tr].std(0) + 1e-6
            E = (Es - m_) / s_
        torch.manual_seed(1000 * di + fi)
        net = Net(B.shape[-1] if use_bag else 0,
                  E.shape[1] if use_seq else 0).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
        npos = float(y[trf].sum())
        lossf = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor((len(trf) - npos) / max(npos, 1.0),
                                    device=dev))

        def sc(ix):
            net.eval()
            r = []
            with torch.no_grad():
                for b in np.array_split(ix, max(1, len(ix) // 256)):
                    bi = torch.from_numpy(b).to(dev)
                    r.append(net(B[bi] if use_bag else None, M[bi],
                                 E[bi] if use_seq else None, False))
            return torch.cat(r).cpu().numpy()
        best, keep_s = -1.0, None
        for ep in range(epochs):
            net.train()
            order = torch.from_numpy(rg.permutation(trf)).to(dev)
            for bi in order.split(256):
                opt.zero_grad()
                lo = lossf(net(B[bi] if use_bag else None, M[bi],
                               E[bi] if use_seq else None, True), yt[bi])
                lo.backward()
                opt.step()
            v = ap_score(y[va], sc(va))
            if v > best:
                best, keep_s = v, sc(te)
        out[te] = keep_s
        del B, E
    return out


# ------------------------------------------------------------------------ run
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default=None)
    ap.add_argument("--esm", default=None)
    ap.add_argument("--fake", choices=["cells", "null"])
    ap.add_argument("--scr", type=int, default=19)
    ap.add_argument("--scr-net", type=int, default=3)
    ap.add_argument("--rnd", type=int, default=9)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--no-net", action="store_true")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    why = load("why")
    say, title = why.say, why.title
    a.emb, a.esm = a.emb or why.EMB, a.esm or why.ESM
    LAMS = (1.0, 10.0)
    if a.fake:
        say("INVENTED WORLD (%s), not real data" % a.fake)
        W = fake_world(a.fake)
    else:
        W = real_world(a, why, say)
    X, pres, cellv = W["X"], W["pres"], W["cellv"]
    esm, degree, names = W["esm"], W["degree"], W["names"]
    C, G = X.shape[0], X.shape[1]
    say("loaded in %.0f s" % (time.time() - T0))
    cnt = np.maximum(pres.sum(1), 1)[:, None]
    base = X.sum(0) / cnt
    base0 = base + (pres.astype(np.float32) @ cellv) / cnt

    def feat(B):
        return why.unit(B - B.mean(0))
    P, P0, Eq = feat(base), feat(base0), feat(esm)
    rng0 = np.random.default_rng(11)
    perms = [rng0.permutation(G) for _ in range(a.scr)]

    low = [n_.lower() for n_ in names]
    Sb = [i for i, n_ in enumerate(low) if any(k in n_ for k in BRAIN)]
    title("0. THE CONTEXTS AND THE TASK")
    say("%d contexts. Their names:" % C)
    for i in range(0, C, 4):
        say("  " + " | ".join("%d %s" % (j, names[j][:34])
                              for j in range(i, min(i + 4, C))))
    brain = len(Sb) >= 3
    if brain:
        say("brain-like contexts (by name): %d, e.g. %s" % (
            len(Sb), ", ".join(names[i] for i in Sb[:8])))
    else:
        say("fewer than 3 contexts have brain-like names (%d): brain arms are "
            "skipped. Look at the names above and tell me which to use." %
            len(Sb))
    for d in W["dis"]:
        say("%-14s %4d proteins, %3d targets (%.1f%%)" % (
            d["id"], len(d["y"]), d["y"].sum(), 100 * d["y"].mean()))

    def mean_of(S_):
        S_ = np.asarray(S_)
        nn_ = pres[:, S_].sum(1)
        B = np.where((nn_ > 0)[:, None],
                     X[S_].sum(0) / np.maximum(nn_, 1)[:, None], base)
        return feat(B)
    Pb = mean_of(Sb) if brain else None

    def fit(K, tr, te, y, lam):
        A_ = K[np.ix_(tr, tr)] + lam * np.eye(len(tr))
        c = cho_factor(A_, lower=True, overwrite_a=True, check_finite=False)
        return K[np.ix_(te, tr)] @ cho_solve(c, y[tr] - y[tr].mean(),
                                             check_finite=False)

    dev = None
    if not a.no_net:
        import torch
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        say("network device: %s" % dev)
        rp = np.random.default_rng(5)
        Pr = (rp.standard_normal((Eq.shape[1], 256)) / 16).astype(np.float32)
        Esall = Eq.astype(np.float32) @ Pr

    def make_bag(idx_):
        n = len(idx_)
        B = np.concatenate([X[:, idx_].transpose(1, 0, 2),
                            np.broadcast_to(cellv[None], (n, C, cellv.shape[1]))],
                           axis=2)
        return (torch.from_numpy(np.ascontiguousarray(B)).to(dev),
                torch.from_numpy(pres[idx_]).to(dev))

    R = {}

    def put(key, v):
        R.setdefault(key, {m: [] for m in METS})
        for m, x in zip(METS, v):
            R[key][m].append(x)

    for di, d in enumerate(W["dis"]):
        idx, y, folds = d["idx"], d["y"], d["folds"]
        n, dg, yf = len(idx), degree[idx], d["y"].astype(float)
        lin = lambda F: F[idx] @ F[idx].T                        # noqa: E731
        te_all = [(f, np.setdiff1d(np.arange(n), f)) for f in folds]
        Ke, Kp, Kp0 = lin(Eq), lin(P), lin(P0)
        ks = {"sequence": Ke, "mean": Kp, "mean + sequence": Kp + Ke,
              "mean, cell offset kept": Kp0,
              "mean, cell offset kept + sequence": Kp0 + Ke}
        if brain:
            ks["brain + sequence"] = lin(Pb) + Ke
        for l in LAMS:
            def oof(K):
                s = np.zeros(n)
                for te, tr in te_all:
                    s[te] = fit(K, tr, te, yf, l)
                return s
            for k_, K in ks.items():
                put((l, k_), mets(y, oof(K), dg))
            sc = np.array([mets(y, oof(lin(P[pm]) + Ke), dg) for pm in perms])
            put((l, "scrambled mean + sequence"), tuple(sc.mean(0)))
            if brain:
                rr = np.random.default_rng((di, 7))
                rs = np.array([mets(y, oof(lin(mean_of(rr.choice(
                    C, len(Sb), replace=False))) + Ke), dg)
                    for _ in range(a.rnd)])
                put((l, "random same-size contexts + sequence"),
                    tuple(rs.mean(0)))
        if dev is not None:
            bag, M = make_bag(idx)
            Es = torch.from_numpy(Esall[idx]).to(dev)
            kw = dict(dev=dev, y=y, te_all=te_all, di=di, epochs=a.epochs,
                      say0=say)
            put(("net", "sequence"), mets(y, abmil_scores(
                bag=None, M=M, Es=Es, use_bag=False, use_seq=True, **kw), dg))
            put(("net", "contexts"), mets(y, abmil_scores(
                bag=bag, M=M, Es=Es, use_bag=True, use_seq=False, **kw), dg))
            put(("net", "contexts + sequence"), mets(y, abmil_scores(
                bag=bag, M=M, Es=Es, use_bag=True, use_seq=True, **kw), dg))
            del bag
            sv = []
            for pm in perms[:a.scr_net]:
                bs, Ms = make_bag(pm[idx])
                sv.append(mets(y, abmil_scores(
                    bag=bs, M=Ms, Es=Es, use_bag=True, use_seq=True, **kw), dg))
                del bs
            put(("net", "scrambled contexts + sequence"),
                tuple(np.array(sv).mean(0)))
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        say("  %s done  [%.0f s]" % (d["id"], time.time() - T0))

    V = lambda key, m: np.array(R[key][m])                       # noqa: E731
    pdi = [i for i, d in enumerate(W["dis"]) if d["id"] == "MONDO_0005180"]
    pdi = pdi[0] if pdi else 0
    have = lambda key: key in R                                   # noqa: E731

    def table(keys, m, head):
        title(head)
        say("chance for AUROC is 0.5; for AUPRC it is the share of targets "
            "(about 0.03 to 0.2)   mean  95% CI   [last column: first disease]")
        for k in keys:
            if have(k):
                why.line(str(k[1]), V(k, m), pdi)

    def gaps(pairs, m):
        for nm, ka, kb in pairs:
            if have(ka) and have(kb):
                why.gap(nm, V(ka, m), V(kb, m))
    for l in LAMS:
        ks_ = [(l, k) for k in ("sequence", "mean", "mean + sequence",
                                "mean, cell offset kept",
                                "mean, cell offset kept + sequence",
                                "scrambled mean + sequence",
                                "brain + sequence",
                                "random same-size contexts + sequence")]
        for m in METS:
            table(ks_, m, "1. %s, vectors + kernel ridge, lambda %g" % (m, l))
            gaps([("mean + sequence - sequence", (l, "mean + sequence"),
                   (l, "sequence")),
                  ("mean - sequence", (l, "mean"), (l, "sequence")),
                  ("mean + sequence - scrambled + sequence",
                   (l, "mean + sequence"), (l, "scrambled mean + sequence")),
                  ("cell offset kept - centred (both + seq)",
                   (l, "mean, cell offset kept + sequence"),
                   (l, "mean + sequence")),
                  ("brain + seq - all-context mean + seq",
                   (l, "brain + sequence"), (l, "mean + sequence")),
                  ("brain + seq - random same-size + seq",
                   (l, "brain + sequence"),
                   (l, "random same-size contexts + sequence"))], m)
    if dev is not None:
        nk = [("net", k) for k in ("sequence", "contexts", "contexts + sequence",
                                   "scrambled contexts + sequence")]
        for m in METS:
            table(nk, m, "2. %s, attention network over the contexts" % m)
            gaps([("contexts + seq - sequence (same trainer)",
                   ("net", "contexts + sequence"), ("net", "sequence")),
                  ("contexts + seq - scrambled contexts + seq",
                   ("net", "contexts + sequence"),
                   ("net", "scrambled contexts + sequence")),
                  ("contexts alone - sequence", ("net", "contexts"),
                   ("net", "sequence")),
                  ("network contexts + seq - kernel mean + seq",
                   ("net", "contexts + sequence"), (1.0, "mean + sequence"))],
                 m)
    title("3. PER DISEASE, AUPRC")
    say("%-14s %7s %9s %9s %9s %9s" % ("disease", "targets", "sequence",
                                       "mean+seq", "net seq", "net ctx+seq"))
    for i, d in enumerate(W["dis"]):
        g = lambda k: V(k, "AUPRC")[i] if have(k) else float("nan")  # noqa: E731
        say("%-14s %7d %9.3f %9.3f %9.3f %9.3f" % (
            d["id"], d["y"].sum(), g((1.0, "sequence")),
            g((1.0, "mean + sequence")), g(("net", "sequence")),
            g(("net", "contexts + sequence"))))
    os.makedirs(a.out, exist_ok=True)
    json.dump({"diseases": [d["id"] for d in W["dis"]],
               "results": {str(k): v for k, v in R.items()}},
              open(os.path.join(a.out, "prot2.json" if not a.fake
                                else "prot2_%s.json" % a.fake), "w"))
    say("saved; done in %.0f s" % (time.time() - T0))


if __name__ == "__main__":
    main()

