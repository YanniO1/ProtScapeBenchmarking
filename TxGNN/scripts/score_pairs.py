#!/usr/bin/env -S python -I
"""score_pairs.py : raw drug scores for the 15 diseases of ProtScape's target task.

The GPU half of part (A) (TxGNN pooled to proteins). NOTHING IS RETRAINED: it reloads a
saved finetune/ (model.pt + node_embs.pt) exactly as scripts/eval_paper_metric.py
does, then scores (disease -> every drug) for the 15 diseases and writes the raw
scores. pool_targets.py (CPU) does the pooling and the grading.

Why a separate script rather than a flag on eval_paper_metric.py: that script
produced the benchmark table and must not be touched. Everything here is copied
from it, not re-invented, including the direction ('rev', disease -> drug, the
one the paper reports) and the predictor guard.

  sbatch ProtScapeBenchmarking/TxGNN/slurm/score_pairs.sbatch                    # arm A, seed 1
  sbatch --export=ALL,ARM=C,SEED=1 ProtScapeBenchmarking/TxGNN/slurm/score_pairs.sbatch

Output: --out-dir/scores_<arm>_<seed>.csv with
disease_id,mondo,disease_node,drug_node,drug_id,score
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "common" / "src"))
sys.path.insert(0, str(ROOT))

import numpy as np

import pool_targets as PT                      # the label and KG readers
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[3])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

RUNS = Path(f"{_CAGNN_ROOT}/runs")
KG = f"{_CAGNN_ROOT}/kg1"
FEATURES = f"{_CAGNN_ROOT}/features"
TEST_SET = f"{_CAGNN_ROOT}/testset_pkg_seed1/test_edges_nodeid.csv"
CANON = {"fwd": ("drug", "indication", "disease"),
         "rev": ("disease", "rev_indication", "drug")}


def finetune_dir(arm, seed, min_age_s=300.0):
    cands = [RUNS / "arms" / f"TxGNN_{arm}_{seed}_pregenerated_test" / "finetune"]
    if arm == "A" and seed == 1:
        cands.insert(0, RUNS / "reimport" / "TxGNN_1_pregenerated_test" / "finetune")
    if arm == "A" and seed == 2:
        cands.append(RUNS / "A_seed2" / "TxGNN_2_pregenerated_test" / "finetune")
    for d in cands:
        if (d / "model.pt").exists() and (d / "node_embs.pt").exists():
            if time.time() - (d / "model.pt").stat().st_mtime < min_age_s:
                return None, f"{d}: written less than {int(min_age_s)} s ago"
            return d, ""
    return None, "no model.pt + node_embs.pt"


def norm_id(s):
    s = str(s)
    return s[:-2] if s.endswith(".0") else s


def per_type_index():
    """The graph's own per-type node numbering, which is NOT node.csv's node_index.

    node.csv's node_index is global (all node types in one list; diseases reach
    97,569). The DGL graph numbers nodes within each type (diseases 0..17,079,
    drugs 0..7,956), and that numbering is the x_idx / y_idx columns of
    kg_directed.csv. Scoring with the global number is what crashed job 5309901
    ("must be larger than the max ID in the data, but got 17080 and 97569").
    Returns (disease id -> idx, drug id -> idx), ids with any trailing '.0' cut.
    """
    didx, ridx = {}, {}
    with open(os.path.join(KG, "kg_directed.csv")) as fh:
        rd = csv.reader(fh)
        next(rd)
        for xt, xi, _rel, yt, yi, xx, yy in rd:
            if xt == "disease":
                didx[norm_id(xi)] = int(float(xx))
            elif xt == "drug":
                ridx[norm_id(xi)] = int(float(xx))
            if yt == "disease":
                didx[norm_id(yi)] = int(float(yy))
            elif yt == "drug":
                ridx[norm_id(yi)] = int(float(yy))
    return didx, ridx


def main():
    q = argparse.ArgumentParser()
    q.add_argument("--arm", default=os.environ.get("ARM", "A"))
    q.add_argument("--seed", type=int, default=int(os.environ.get("SEED", 1)))
    q.add_argument("--out-dir", default=f"{_CAGNN_ROOT}/why/pool")
    q.add_argument("--device", default="cuda:0")
    q.add_argument("--min-age-s", type=float, default=300.0)
    a = q.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---- which disease nodes, before touching the GPU
    task, m = PT.read_task(), PT.read_map()
    dis, drug_id, _ = PT.read_nodes()
    want = []
    for did, _g, _y in task:
        mondo = PT.mondo_of(did, m)
        nodes = PT.disease_nodes(mondo, dis) if mondo else []
        if not nodes:
            print(f"{did}: MONDO {mondo} not in the KG, skipped", flush=True)
            continue
        want.append((did, mondo, nodes[0][0], nodes[0][1]))
    print(f"{len(want)} diseases to score", flush=True)
    if not want:
        raise SystemExit("no disease mapped")

    # global node_index (node.csv, what pool_targets.py uses) -> the graph's per-type index
    didx, ridx = per_type_index()
    g2nid = {i: nid for nid, rows in dis.items() for (i, _n) in rows}
    dis_t = np.array([didx[norm_id(g2nid[w[2]])] for w in want], dtype=np.int64)
    id2g = {norm_id(v): k for k, v in drug_id.items()}      # drug id -> global node_index
    j2id = {j: i for i, j in ridx.items()}                  # per-type drug idx -> drug id
    if len(j2id) != len(drug_id) or len(set(dis_t.tolist())) != len(want):
        raise SystemExit("index maps are not one-to-one: %d drugs, %d ids; %d diseases"
                         % (len(j2id), len(drug_id), len(want)))

    d, why = finetune_dir(a.arm, a.seed, a.min_age_s)
    if d is None:
        raise SystemExit(f"arm {a.arm} seed {a.seed}: {why}")

    os.environ.setdefault("CAGNN_EXCLUDE_REV", "1")
    sys.path.insert(0, f"{_CAGNN_ROOT}/CellAwareGNN")
    import dgl
    import torch
    from txgnn import TxData, TxGNN
    from protscape_cagnn.features.io import load_feature_dir
    from protscape_cagnn.injection.attach import attach_trainable_attention, make_abmil
    from protscape_cagnn.injection.h1 import attach_h1_injection
    from protscape_cagnn.injection.match import (NTYPE, build_prime_index,
                                                 load_node_table, match_symbols)
    from protscape_cagnn.injection.plan import make_plan
    from protscape_cagnn.runner.arms import ARMS

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device(a.device)
    data = TxData(data_folder_path=KG)
    data.prepare_split(split="pregenerated_test", seed=a.seed, no_kg=False,
                       test_size=0.3, disease_eval_idx=TEST_SET)

    model = TxGNN(data=data, weight_bias_track=False, proj_name="pool",
                  exp_name=f"{a.arm}_{a.seed}", device=a.device)
    model.model_initialize(n_hid=100, n_inp=100, n_out=100, proto=True,
                           proto_num=3, attention=False,
                           sim_measure="all_nodes_profile", agg_measure="rarity")
    embs = torch.load(d / "node_embs.pt", map_location="cpu", weights_only=True)
    for nt, tens in embs.items():
        model.G.nodes[nt].data["inp"] = tens.detach().float()
    n_nodes = embs[NTYPE].shape[0]
    if a.arm == "D":
        f = load_feature_dir(FEATURES)
        fr, nr, _ = match_symbols(f.genes, build_prime_index(data.df, load_node_table(KG)))
        plan = make_plan(ARMS["D"], f, fr, nr, a.seed)
        attach_trainable_attention(model.model, make_abmil(a.seed, 100).to(dev),
                                   torch.from_numpy(plan.instances),
                                   torch.from_numpy(plan.offsets),
                                   torch.from_numpy(plan.node_rows),
                                   embs[NTYPE].detach().float(), dev)
    elif a.arm in ("J", "K"):
        attach_h1_injection(model.model, torch.zeros(n_nodes, 100),
                            torch.zeros(100, 100), dev)
    model.model.load_state_dict(torch.load(d / "model.pt", map_location="cpu",
                                           weights_only=True))      # STRICT
    model.model.eval()
    model.G = model.G.to(dev)
    G = model.G

    n_drug = data.G.number_of_nodes("drug")
    drugs = np.arange(n_drug, dtype=np.int64)
    dis_nodes = dis_t                       # per-type idx, what the graph uses
    src = np.repeat(dis_nodes, n_drug)
    dst = np.tile(drugs, len(dis_nodes))
    print(f"{len(src)} pairs = {len(dis_nodes)} diseases x {n_drug} drugs", flush=True)

    et = CANON["rev"]                       # disease -> drug, the paper's direction
    empty = torch.empty(0, dtype=torch.int64)
    g_data = {e: (empty, empty) for e in G.canonical_etypes}
    g_data[et] = (torch.as_tensor(src), torch.as_tensor(dst))
    g = dgl.heterograph(g_data, num_nodes_dict={nt: G.number_of_nodes(nt)
                                                for nt in G.ntypes}).to(dev)
    n_q = int((g.out_degrees(etype=et) != 0).sum())
    n_k = int((G.out_degrees(etype=et) != 0).sum())
    if n_q == n_k:
        raise RuntimeError(f"{et}: {n_q} queried source nodes = {n_k} of G: "
                           "the predictor would take the training branch")
    t0 = time.time()
    with torch.no_grad():
        s = model.model(G, g, g, pretrain_mode=False, mode="test")[0]
    s = s[et].reshape(-1).detach().cpu().numpy().astype(np.float64)
    print(f"scored in {time.time() - t0:.0f} s", flush=True)

    p = out / f"scores_{a.arm}_{a.seed}.csv"
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["disease_id", "mondo", "disease_node", "drug_node",
                    "drug_id", "score"])
        k = 0
        for (did, mondo, dn, _name) in want:
            for j in range(n_drug):
                # the file is read by pool_targets.py in GLOBAL node_index, so convert back
                did_j = j2id[int(drugs[j])]
                w.writerow([did, mondo, dn, id2g[norm_id(did_j)], did_j, "%.6f" % s[k]])
                k += 1
    print(f"wrote {p} ({k} rows)", flush=True)
    print("now, on CPU:  python -I pool_targets.py --scores %s" % p, flush=True)


if __name__ == "__main__":
    main()
