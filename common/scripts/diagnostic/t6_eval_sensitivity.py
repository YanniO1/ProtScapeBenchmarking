"""Sensitivity to EVALUATION (NOT RUN, untested): what becomes of the test micro AUPRC if the genes' ``inp`` is replaced?

Retrains nothing. Reloads an already finetuned model (``model.pt`` + ``node_embs.pt``), then evaluates the SAME model with:
  orig    : saved ``inp``
  shuffle : the ``inp`` rows of the 27,610 gene/protein shuffled among themselves (fixed seed)
  zeros   : gene/protein ``inp`` set to 0
over 3 draws of test negatives (the negatives are drawn at random by ``evaluate_graph_construct``; the same 3 sets
serve the three variants). The ``orig`` value is NOT identical to that of the training log (different negatives):
the relevant comparison is variant against ``orig`` on the same negatives, and the spread between draws gives the noise.
The other node types keep their ``inp``.

Launch: slurm/diagnostic_eval_sensitivity.sbatch (GPU required: a full-graph pass hardly fits in 8 GB).
"""
import argparse, json, os, sys, time
import numpy as np, torch
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[4])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="dossier finetune/ d'un run (config.pkl, model.pt, node_embs.pt)")
ap.add_argument("--tag", required=True)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", required=True)
ap.add_argument("--draws", type=int, default=3)
a = ap.parse_args()
os.environ.setdefault("CAGNN_EXCLUDE_REV", "1")
sys.path.insert(0, f"{_CAGNN_ROOT}/CellAwareGNN")
from txgnn import TxData, TxGNN
from txgnn.utils import evaluate_fb, evaluate_graph_construct

dev = "cuda:0"
data = TxData(data_folder_path=f"{_CAGNN_ROOT}/kg1")
data.prepare_split(split="pregenerated_test", seed=a.seed, no_kg=False, test_size=0.3,
                   disease_eval_idx=f"{_CAGNN_ROOT}/testset_pkg_seed1/test_edges_nodeid.csv")
model = TxGNN(data=data, weight_bias_track=False, proj_name="diag", exp_name=a.tag, device=dev)
model.load_pretrained(a.run)           # model_initialize(config) + weights + node_embs.pt into G
model.G = model.G.to(dev)
NT = "gene/protein"
orig = torch.load(os.path.join(a.run, "node_embs.pt"), map_location="cpu", weights_only=True)[NT].detach().float().to(dev)
g = torch.Generator().manual_seed(0)
variants = {"orig": orig, "shuffle": orig[torch.randperm(orig.shape[0], generator=g).to(dev)], "zeros": torch.zeros_like(orig)}
res = {"run": a.run, "tag": a.tag, "draws": []}
for d in range(a.draws):
    torch.manual_seed(1000 + d)
    g_neg = evaluate_graph_construct(model.df_test, model.G, "fix_dst", 1, dev)[1]
    row = {}
    for name, inp in variants.items():
        model.G.nodes[NT].data["inp"] = inp
        with torch.no_grad():
            (auroc_rel, auprc_rel, mi_roc, mi_prc, ma_roc, ma_prc), loss, _, _ = evaluate_fb(
                model.best_model, model.g_test_pos, g_neg, model.G, model.dd_etypes, dev, True, mode="test")
        row[name] = {"micro_auprc": float(mi_prc), "micro_auroc": float(mi_roc), "macro_auprc": float(ma_prc), "loss": float(loss)}
        print(f"[{a.tag}] tirage {d} {name:8s} micro AUPRC {mi_prc:.4f}  micro AUROC {mi_roc:.4f}  loss {loss:.4f}", flush=True)
    res["draws"].append(row)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, "w"), indent=2)
