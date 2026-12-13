#!/usr/bin/env -S python -I
"""pool_targets.py : put TxGNN on ProtScape's protein-target benchmark.

Part (A): TxGNN pooled to ProtScape's protein task.
Everything we did before put ProtScape on TxGNN's benchmark; this does the
reverse, so the two methods finally share one set of labels.

TxGNN cannot score a protein: it scores drug -> disease. So a protein borrows
the score of the best drug that targets it:

    score(protein p, disease d) = max over {drugs t : p in targets(t)} TxGNN(t -> d)

That is the "drug-level pooling" of the question. Then the protein scores are
graded against ProtScape's own released labels (positives are proteins hit by
drugs known to treat the disease), on ProtScape's own protein lists.

THE TRAP, and why this script reports two numbers. The positive class is
*defined* by aggregating over known drugs, and TxGNN was trained on those very
indication edges. Pool its predictions naively and it recovers the labels by
construction. So every table below is given twice:
  all     every protein of the release's list
  clean   proteins NOT targeted by any drug that has an indication edge to this
          disease anywhere in the KG. No circularity can survive this, because
          the drugs that define the label are gone from the pooling.
The gap between the two is itself the measurement of the circularity.

CPU, read-only, minutes. Run it with a baseline first to prove the plumbing:

  python -I pool_targets.py --baseline popularity
  python -I pool_targets.py --baseline random
  python -I pool_targets.py --scores $CAGNN_ROOT/why/pool/scores_A_1.csv

The --scores file is what scripts/score_pairs.py writes on the GPU:
columns disease_node,drug_node,score (extra columns ignored).
"""
import argparse
import csv
import os
import sys

import numpy as np
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[1])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

KG = f"{_CAGNN_ROOT}/kg1"
REL = f"{_BASE}/Protscape_release_final"
TASK = REL + "/data/downstream_tasks/therapeutic_target_dataset/"
MAP = f"{_CAGNN_ROOT}/CellAwareGNN/txgnn/data_splits/mondo_references.csv"
OUT = f"{_CAGNN_ROOT}/why/pool"


def say(*a):
    print(*a, flush=True)


# --------------------------------------------------------------- the labels
def read_task():
    """[(disease_id, genes, labels)] for the 15 released diseases."""
    out = []
    for r in csv.DictReader(open(TASK + "therapeutic_target_summary.csv")):
        did = r["disease_id"]
        z = np.load(TASK + "splits/therapeutic_target_%s.npz" % did.lower(),
                    allow_pickle=True)
        g = np.array([str(x).upper() for x in z["genes"]])
        y = np.asarray(z["labels"]).reshape(len(g)).astype(int)
        out.append((did, g, y))
    return out


def read_map():
    """(ontology, number) -> MONDO number, from TxGNN's own reference table."""
    m = {}
    for r in csv.DictReader(open(MAP)):
        key = (r["ontology"].strip().upper(), r["ontology_id"].strip().lstrip("0"))
        m[key] = r["mondo_id"].strip().lstrip("0")
    return m


def mondo_of(did, m):
    ont, num = did.split("_")
    num = num.lstrip("0")
    if ont.upper() == "MONDO":
        return num
    return m.get((ont.upper(), num))


# ------------------------------------------------------------------ the KG
def read_nodes():
    """node_index -> (type, id, name), plus the disease and drug indexes."""
    dis, drug, gene = {}, {}, {}
    with open(os.path.join(KG, "node.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            t, i = r["node_type"], int(r["node_index"])
            if t == "disease":
                dis.setdefault(r["node_id"], []).append((i, r["node_name"]))
            elif t == "drug":
                drug[i] = r["node_id"]
            elif t == "gene/protein":
                gene[i] = r["node_name"].upper()
    return dis, drug, gene


def disease_nodes(mondo, dis):
    """Every disease node whose id is this MONDO number, grouped ids included."""
    out = []
    for nid, rows in dis.items():
        if mondo in str(nid).split("_"):
            out += rows
    return out


def read_edges(gene):
    """targets[drug_node] = {gene symbol}; ind[disease_node] = {drug_node}."""
    targets, ind = {}, {}
    keep = ("drug_protein,", "indication,")
    with open(os.path.join(KG, "kg.csv"), encoding="utf-8", newline="") as fh:
        head = next(csv.reader([fh.readline()]))
        c = {k: i for i, k in enumerate(head)}
        for r in csv.reader(line for line in fh if line.startswith(keep)):
            rel = r[c["relation"]]
            if rel == "drug_protein":
                # only a mechanism: the same relation also carries enzymes,
                # carriers and transporters.
                if r[c["display_relation"]].strip().lower() != "target":
                    continue
                a, b = ("x", "y") if r[c["x_type"]] == "drug" else ("y", "x")
                g = gene.get(int(r[c[b + "_index"]]))
                if g:
                    targets.setdefault(int(r[c[a + "_index"]]), set()).add(g)
            else:
                a, b = ("x", "y") if r[c["x_type"]] == "drug" else ("y", "x")
                ind.setdefault(int(r[c[b + "_index"]]), set()).add(
                    int(r[c[a + "_index"]]))
    return targets, ind


# ----------------------------------------------------------------- metrics
def ap(s, y, rng):
    """Average precision, ties broken at random (the paper's convention)."""
    o = np.lexsort((rng.random(len(s)), -np.asarray(s, float)))
    h = np.asarray(y)[o]
    if h.sum() == 0:
        return np.nan
    pr = np.cumsum(h) / np.arange(1, len(h) + 1)
    return float(pr[h == 1].mean())


def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y)
    p, n = y.sum(), len(y) - y.sum()
    if p == 0 or n == 0:
        return np.nan
    r = np.empty(len(s), float)
    o = np.argsort(s)
    r[o] = np.arange(1, len(s) + 1)
    # average ranks over ties
    u, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    mean_r = np.zeros(len(u))
    np.add.at(mean_r, inv, r)
    r = (mean_r / cnt)[inv]
    return float((r[y == 1].sum() - p * (p + 1) / 2) / (p * n))


# -------------------------------------------------------------------- main
def main():
    q = argparse.ArgumentParser()
    q.add_argument("--scores", default=None,
                   help="CSV from score_pairs.py: disease_node,drug_node,score")
    q.add_argument("--baseline", choices=["popularity", "random"], default=None,
                   help="score with no model, to prove the plumbing")
    q.add_argument("--how", choices=["max", "mean"], default="max")
    q.add_argument("--out", default=OUT)
    q.add_argument("--tag", default=None)
    a = q.parse_args()
    if not a.scores and not a.baseline:
        raise SystemExit("give --scores FILE or --baseline popularity|random")
    rng = np.random.default_rng(0)

    task, m = read_task(), read_map()
    dis, drug, gene = read_nodes()
    say("nodes: %d diseases ids, %d drugs, %d genes" % (len(dis), len(drug), len(gene)))
    targets, ind = read_edges(gene)
    say("drugs with a 'target' link: %d   diseases with an indication: %d"
        % (len(targets), len(ind)))

    # protein -> drugs that target it
    by_gene = {}
    for d, gs in targets.items():
        for g in gs:
            by_gene.setdefault(g, set()).add(d)

    # ---- the scores
    S = {}            # (disease_node, drug_node) -> score
    if a.scores:
        with open(a.scores) as fh:
            for r in csv.DictReader(fh):
                S[(int(r["disease_node"]), int(r["drug_node"]))] = float(r["score"])
        say("read %d scored pairs from %s" % (len(S), a.scores))
    else:
        pop = {d: float(len([1 for s in ind.values() if d in s])) for d in drug}
        say("baseline %s over %d drugs" % (a.baseline, len(drug)))

    rows, head = [], None
    say("")
    say("%-16s %-28s %5s %5s %6s | %-13s | %-13s"
        % ("disease", "name", "prot", "pos", "noscr", "AUPRC all/clean",
           "AUROC all/clean"))
    for did, g, y in task:
        mondo = mondo_of(did, m)
        nodes = disease_nodes(mondo, dis) if mondo else []
        if not nodes:
            say("%-16s MONDO %-8s NOT IN THE KG, skipped" % (did, mondo))
            continue
        dn, dname = nodes[0]
        known = ind.get(dn, set())

        def score_of(dnode, drugnode):
            if a.scores:
                return S.get((dnode, drugnode))
            if a.baseline == "popularity":
                return pop.get(drugnode)
            return float(rng.random())

        sc, keep, clean = [], [], []
        for gi, gsym in enumerate(g):
            ds = by_gene.get(gsym, set())
            vals = [v for v in (score_of(dn, d) for d in ds) if v is not None]
            if not vals:
                continue
            sc.append(max(vals) if a.how == "max" else float(np.mean(vals)))
            keep.append(gi)
            clean.append(not (ds & known))
        if not keep:
            say("%-16s no protein of the list is targeted by a scored drug" % did)
            continue
        sc = np.asarray(sc)
        yy = y[np.asarray(keep)]
        cl = np.asarray(clean)
        r = {"disease": did, "mondo": mondo, "node": dn, "name": dname,
             "n_prot": len(g), "n_scored": len(keep), "n_pos": int(yy.sum()),
             "n_clean": int(cl.sum()), "n_pos_clean": int(yy[cl].sum()),
             "auprc_all": ap(sc, yy, rng), "auroc_all": auroc(sc, yy),
             "auprc_clean": ap(sc[cl], yy[cl], rng) if cl.sum() else np.nan,
             "auroc_clean": auroc(sc[cl], yy[cl]) if cl.sum() else np.nan,
             "prevalence_all": float(yy.mean()),
             "prevalence_clean": float(yy[cl].mean()) if cl.sum() else np.nan}
        rows.append(r)
        head = list(r)
        say("%-16s %-28.28s %5d %5d %6d | %.3f / %.3f | %.3f / %.3f"
            % (did, dname, len(g), yy.sum(), len(g) - len(keep),
               r["auprc_all"], r["auprc_clean"], r["auroc_all"], r["auroc_clean"]))

    if not rows:
        raise SystemExit("nothing scored")
    say("")
    for k in ("auprc_all", "auprc_clean", "auroc_all", "auroc_clean"):
        v = np.array([r[k] for r in rows], float)
        v = v[np.isfinite(v)]
        say("  mean %-12s %.4f  over %d diseases" % (k, v.mean(), len(v)))
    pv = np.array([r["prevalence_all"] for r in rows]).mean()
    say("  mean prevalence (the AUPRC a coin would get) %.4f" % pv)
    say("  proteins with no scored drug, mean per disease: %.0f of %.0f"
        % (np.mean([r["n_prot"] - r["n_scored"] for r in rows]),
           np.mean([r["n_prot"] for r in rows])))

    os.makedirs(a.out, exist_ok=True)
    tag = a.tag or (a.baseline if a.baseline else
                    os.path.basename(a.scores).replace(".csv", ""))
    p = os.path.join(a.out, "pooled_%s_%s.csv" % (tag, a.how))
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=head)
        w.writeheader()
        w.writerows(rows)
    say("\nwrote " + p)


if __name__ == "__main__":
    main()
