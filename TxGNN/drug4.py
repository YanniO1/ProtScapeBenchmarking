#!/usr/bin/env -S python -I
#SBATCH --job-name=drug4
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/drug4_%A_%a.log
"""drug4.py : one ABMIL per disease, on the graph arms' own test split.

  check the files first:  python drug4.py --peek
  one arm:                sbatch --export=ALL,ARM=psseq drug4.py
  all arms:               see the comment at the end of this file

ProtScape's selling point is an attention head trained for the disease you
care about. Averaging it away to fit one shared model removes the thing being
tested, so here the head stays per disease and we pay for it: one training per
disease, run as an array.

What makes the numbers comparable to CellAwareGNN's paper:
  * the same test split the graph arms used, so each disease pairs up;
  * the paper's own score: for each disease, its held-out drugs against as many
    random drugs, average precision, disease to drug;
  * the reference is TxGNN, reproduced to 0.0014 on that metric (arm A). Both
    CellAwareGNN and this are then read as a gain over the same baseline.

Arms (ARM= or --arm), all trained by the same code:
  seq     bag = the targets, each described by ESM-2
  seqm    the SAME baseline made comparable to psseq: the same targets (capped
          by context coverage, as build_bags does) and the same drug-level
          ESM-2 term fused at the end. psseq - seqm then differs in ONE thing,
          whether the bag holds ProtScape's contextual vectors or ESM-2.
          Use this one; `seq` is kept only to reproduce the run of 12 dec.
  ps      bag = (target, context), the frozen contextual vector
  psseq   the same bag, ESM-2 of the targets fused at the end
  scram   psseq with ProtScape handed to the wrong proteins (the control)
  ridge   kernel ridge on the averaged contexts + ESM-2, no attention

--dim 0 keeps ProtScape's full 1,536 numbers (no random projection). The
default 128 was inherited from the graph route, where the bags had to stay
resident on the GPU across 500 passes over the whole graph; here that
constraint does not apply, and the sketch is measured to cost real signal
(docs/arms-jk.md: AUROC 0.737 against 0.784 for a PCA of the same width).

Diseases with too few known drugs cannot train a head at all; they are skipped
and counted. That gap is a result, not a failure: the graph model reaches them
by sharing across diseases, this cannot.

Invented check:  python drug4.py --fake cells --arm psseq
"""
import argparse
import csv
import hashlib
import importlib.util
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
SPLIT = os.environ.get("SPLIT_DIR", f"{_CAGNN_ROOT}/kg1/"
                       "disease_stratified_1_frac0.3")
OUT = f"{_CAGNN_ROOT}/why/drug4"
T0 = time.time()
ARMS = ("seq", "seqm", "ps", "psseq", "scram", "ridge")
COLS = ("arm", "disease", "source", "name", "node_index", "k", "n_train",
        "n_pool", "auprc", "ap10", "recall10", "mrr10", "secs")


def load(name):
    spec = importlib.util.spec_from_file_location(
        name + "_mod", os.path.join(REPO, "common" if name == "why" else "TxGNN",
                                    name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ----------------------------------------------------------------- the split
def nid(s):
    """The same id written the same way on both sides: 5044.0 and 5044 are
    one disease, and a stray space is not a different drug."""
    s = str(s).strip().strip('"')
    return s[:-2] if s.endswith(".0") else s


def read_split(d, say):
    """The indication edges of the graph arms' own train / test split. The
    split names a disease by its bare id and gives its node index, which is
    what the graph arms' per-disease rows are keyed by."""
    out = {}
    for part in ("train", "test"):
        p = os.path.join(d, part + ".csv")
        if not os.path.exists(p):
            raise SystemExit("file not found: " + p)
        rows = []
        with open(p, encoding="utf-8", newline="") as fh:
            rd = csv.DictReader(fh)
            cols = rd.fieldnames or []
            miss = [c for c in ("relation", "x_type", "x_id", "y_type",
                                "y_id") if c not in cols]
            if miss:
                raise SystemExit("%s: missing columns %s, found %s"
                                 % (p, miss, cols))
            ix = "x_idx" if "x_idx" in cols else "x_index"
            iy = "y_idx" if "y_idx" in cols else "y_index"
            for r in rd:
                if r["relation"] != "indication":
                    continue
                a, b = ("x", "y") if r["x_type"] == "drug" else ("y", "x")
                rows.append((nid(r[a + "_id"]), nid(r[b + "_id"]),
                             nid(r.get({"x": ix, "y": iy}[b], ""))))
        out[part] = rows
        say("  %s.csv: %d indication edges" % (part, len(rows)))
    return out["train"], out["test"]


def peek(a, say):
    for part in ("train", "test"):
        p = os.path.join(a.split, part + ".csv")
        say("--- %s" % p)
        if not os.path.exists(p):
            say("    missing")
            continue
        with open(p, encoding="utf-8", newline="") as fh:
            say("    columns: %s" % next(csv.reader([fh.readline()])))
            for i, ln in enumerate(fh):
                if i >= 2:
                    break
                say("    %s" % ln.rstrip()[:200])
    say("--- kg.csv %s" % ("found" if os.path.exists(a.kg) else "MISSING"))
    say("--- embeddings %s" % ("found" if os.path.exists(a.emb) else "MISSING"))
    say("--- ESM-2 %s" % ("found" if os.path.exists(a.esm) else "MISSING"))


# -------------------------------------------------------------- the metric
def rank_metrics(sp, sn, k, draws, rng):
    """The paper's score: the disease's held-out drugs against as many random
    drugs. Average precision, plus the top-10 numbers of its table."""
    tot = np.zeros(4)
    for _ in range(draws):
        s = np.r_[sp, sn[rng.choice(len(sn), k, replace=False)]]
        y = np.r_[np.ones(k), np.zeros(k)]
        o = np.lexsort((rng.random(2 * k), -s))
        yy = y[o]
        pr = np.cumsum(yy) / np.arange(1, 2 * k + 1)
        top = yy[:10]
        p10 = (np.cumsum(top) / np.arange(1, len(top) + 1))
        fr = np.flatnonzero(top)
        tot += (pr[yy == 1].mean(),
                p10[top == 1].mean() if top.any() else 0.0,
                top.sum() / k,
                1.0 / (fr[0] + 1) if len(fr) else 0.0)
    return tot / draws


def ridge_scores(K, y, tr, te, lam=1.0):
    A = K[np.ix_(tr, tr)].astype(np.float64)
    A[np.diag_indices_from(A)] += lam
    c = cho_factor(A, lower=True, overwrite_a=True, check_finite=False)
    t = y[tr].astype(np.float64)
    return K[np.ix_(te, tr)] @ cho_solve(c, t - t.mean(), check_finite=False)


# -------------------------------------------------------------- invented world
def fake_world(kind, seed=0):
    r = np.random.default_rng(seed)
    G, C, dim, ng, D, ND = 400, 24, 16, 4, 900, 30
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
    tr_, te_, info = [], [], {}
    for k in range(ND):
        if kind == "cells":
            c = r.choice(np.flatnonzero(home == k % ng))
            w = (Mt @ ((f - f[c]) ** 2).sum(1)) / np.maximum(Mt.sum(1), 1)
            pos = np.argsort(w)[:r.integers(12, 40)]
        else:
            pos = r.choice(D, r.integers(12, 40), replace=False)
        cut = max(2, int(.3 * len(pos)))
        key = "d%d" % k
        info[key] = ("FAKE", "fake disease %d" % k)
        te_ += [("D%d" % i, key, str(k)) for i in pos[:cut]]
        tr_ += [("D%d" % i, key, str(k)) for i in pos[cut:]]
    drugs = ["D%d" % i for i in range(D)]
    return X, pres, esm, Mt, drugs, tr_, te_, info


# ----------------------------------------------------------------------- real
def real_world(a, why, say):
    links, ind, name, ppi = why.read_kg(a.kg)
    want = sorted({g for S in links.values() for g in S})
    X, pres, cellv, ids, cname = why.read_ctx(a.emb, want, a.dim, say)
    keep = np.flatnonzero(pres.sum(1) > 0)
    genes = [want[i] for i in keep]
    X, pres = X[:, keep], pres[keep]
    esm = why.read_sequence(a.esm, genes).astype(np.float32)
    say("proteins with ProtScape vectors: %d of %d" % (len(genes), len(want)))
    gi = {g: i for i, g in enumerate(genes)}
    drugs = sorted(d for d, S in links.items()
                   if any(g in gi and "target" in t for g, t in S.items()))
    di = {nid(d): i for i, d in enumerate(drugs)}
    Mt = np.zeros((len(drugs), len(genes)))
    for d in drugs:
        for g, ts in links[d].items():
            if g in gi and "target" in ts:
                Mt[di[nid(d)], gi[g]] = 1
    say("drugs with at least one described target: %d" % len(drugs))
    info, clash = {}, 0
    for (src, did), nm in name.items():
        k = nid(did)
        if k in info and info[k][0] != src:
            clash += 1
            continue
        info[k] = (src, nm)
    say("disease ids from kg.csv: %d (%d with a second source, kept once)"
        % (len(info), clash))
    tr_, te_ = read_split(a.split, say)
    return X, pres, esm, Mt, [nid(d) for d in drugs], tr_, te_, info


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--kg", default=None)
    ap_.add_argument("--emb", default=None)
    ap_.add_argument("--esm", default=None)
    ap_.add_argument("--split", default=SPLIT)
    ap_.add_argument("--out", default=OUT)
    ap_.add_argument("--arm", default=os.environ.get("ARM", "psseq"),
                     choices=ARMS)
    ap_.add_argument("--peek", action="store_true")
    ap_.add_argument("--fake", choices=["cells", "null"])
    ap_.add_argument("--dim", type=int, default=128)
    ap_.add_argument("--cap", type=int, default=4)
    ap_.add_argument("--epochs", type=int, default=25)
    ap_.add_argument("--draws", type=int, default=20)
    ap_.add_argument("--min-train", type=int, default=5)
    ap_.add_argument("--min-test", type=int, default=2)
    ap_.add_argument("--shard", type=int,
                     default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap_.add_argument("--nshards", type=int,
                     default=int(os.environ.get("NSHARDS", 1)))
    a = ap_.parse_args()
    why = load("why")
    drug3 = load("drug3")
    say, title = why.say, why.title
    a.kg, a.emb, a.esm = a.kg or why.KG, a.emb or why.EMB, a.esm or why.ESM
    if a.peek:
        return peek(a, say)
    if a.fake:
        say("INVENTED WORLD (%s), not real data" % a.fake)
        X, pres, esm, Mt, drugs, tr_, te_, info = fake_world(a.fake)
        a.epochs = 12
    else:
        X, pres, esm, Mt, drugs, tr_, te_, info = real_world(
            a, why, say)
    say("loaded in %.0f s" % (time.time() - T0))

    di = {d: i for i, d in enumerate(drugs)}
    pos, lost = {}, 0
    for part, rows in (("train", tr_), ("test", te_)):
        for d, key, idx in rows:
            if d not in di:
                lost += 1
                continue
            e = pos.setdefault(key, {"train": set(), "test": set(),
                                     "idx": idx})
            e[part].add(di[d])
    say("indication edges dropped, drug has no described target: %d" % lost)
    keys = sorted(k for k, e in pos.items()
                  if len(e["train"]) >= a.min_train
                  and len(e["test"]) >= a.min_test)
    title("0. THE TASK")
    say("diseases with an indication in the split: %d" % len(pos))
    say("trainable here (at least %d train and %d test drugs): %d"
        % (a.min_train, a.min_test, len(keys)))
    say("skipped, too few known drugs: %d" % (len(pos) - len(keys)))
    mine = keys[a.shard::max(1, a.nshards)]
    say("this shard: %d of %d diseases (shard %d of %d), arm %s"
        % (len(mine), len(keys), a.shard, a.nshards, a.arm))
    if not mine:
        return

    n, C, G = len(drugs), X.shape[0], X.shape[1]
    Ss = sparse.csr_matrix(Mt)
    Eu = why.unit(esm)
    Edr = ((Ss @ Eu) / np.maximum(Mt.sum(1)[:, None], 1)).astype(np.float32)
    K = None
    if a.arm == "ridge":
        B = why.unit((X * pres.T[:, :, None]).sum(0) /
                     np.maximum(pres.sum(1)[:, None], 1))
        B = why.unit(B - B.mean(0))

        def sim(Z):
            Z = np.asarray(Z, dtype=np.float32)
            M = Z @ Z.T
            return M / np.diag(M).mean()
        K = (sim(why.unit(Ss @ B)) + sim(why.unit(Ss @ Eu))) / 2
        say("ridge kernel built  [%.0f s]" % (time.time() - T0))
        dev = "cpu"
    else:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        say("network device: %s" % dev)
        if a.arm in ("seq", "seqm"):
            IG, IC, MK, _ = drug3.seq_bags(
                Mt, a.cap, pres if a.arm == "seqm" else None)
            src = torch.from_numpy(Eu[None].astype(np.float32)).to(dev)
        else:
            IG, IC, MK, _ = drug3.build_bags(Mt, pres, a.cap)
            Z = X if a.arm != "scram" else X[:, np.random.default_rng(
                7).permutation(G)]
            src = torch.from_numpy(Z).to(dev)
        say("bag: at most %d instances, median %d actual"
            % (IG.shape[1], int(np.median(MK.sum(1)))))

    os.makedirs(a.out, exist_ok=True)
    # The invented world's KIND goes in the name: without it `--fake null`
    # silently overwrote `--fake cells` and the positive half of the check was
    # lost (12 dec).
    path = os.path.join(a.out, "%s_%s%d.csv"
                        % (a.arm, ("fake_%s_" % a.fake) if a.fake else "",
                           a.shard))
    fh = open(path, "w", newline="")
    wr = csv.writer(fh)
    wr.writerow(COLS)
    title("1. ONE MODEL PER DISEASE")
    done = 0
    for key in mine:
        t1 = time.time()
        e = pos[key]
        trp = np.array(sorted(e["train"]))
        tep = np.array(sorted(e["test"] - e["train"]))
        if len(tep) < a.min_test:
            continue
        y = np.zeros(n, dtype=float)
        y[trp] = 1.0
        tr = np.setdiff1d(np.arange(n), tep)
        te = np.setdiff1d(np.arange(n), trp)
        if a.arm == "ridge":
            s = ridge_scores(K, y, tr, te)
        else:
            s = drug3.abmil_scores(
                dev, src, IG, IC, MK,
                Edr if a.arm in ("psseq", "scram", "seqm") else None,
                y, [(te, tr)], a.epochs, key, lambda *x: None)[0][:, 0]
        where = {d: j for j, d in enumerate(te)}
        sp = np.array([s[where[d]] for d in tep])
        pool = np.array([where[d] for d in te if d not in set(tep)])
        k = len(tep)
        if len(pool) < k:
            continue
        m = rank_metrics(sp, s[pool], k, a.draws,
                         np.random.default_rng(
                             int(hashlib.sha256(key.encode()).hexdigest()[:8],
                                 16)))
        src_, nm_ = info.get(key, ("?", "?"))
        wr.writerow([a.arm, key, src_, nm_, e["idx"], k,
                     len(trp), len(pool)] + ["%.5f" % v for v in m]
                    + ["%.1f" % (time.time() - t1)])
        fh.flush()
        done += 1
        if done % 25 == 0:
            say("  %d of %d done  [%.0f s]" % (done, len(mine),
                                               time.time() - T0))
    fh.close()
    say("wrote %s : %d diseases" % (path, done))
    say("done in %.0f s" % (time.time() - T0))


if __name__ == "__main__":
    main()

# To run every arm at once, from the login node:
#   for A in seq ps psseq scram ridge; do
#     sbatch --export=ALL,ARM=$A,NSHARDS=4 --array=0-3 \
#       $CAGNN_ROOT/ProtScapeBenchmarking/TxGNN/drug4.py
#   done

