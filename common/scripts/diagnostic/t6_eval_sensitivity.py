"""Sensibilite a l'EVALUATION (NON EXECUTE, non teste) : que devient l'AUPRC micro de test si l'on remplace ``inp`` des genes ?

Ne reentraine rien. Recharge un modele deja affine (``model.pt`` + ``node_embs.pt``), puis evalue le MEME modele avec :
  orig    : ``inp`` sauvegarde
  shuffle : les lignes de ``inp`` des 27 610 gene/protein melangees entre elles (graine fixe)
  zeros   : ``inp`` des gene/protein a 0
sur 3 tirages de negatifs de test (les negatifs sont tires au hasard par ``evaluate_graph_construct`` ; les memes 3 jeux
servent aux trois variantes). La valeur ``orig`` n'est PAS identique a celle du log d'entrainement (negatifs differents) :
la comparaison pertinente est variante contre ``orig`` sur les memes negatifs, et la dispersion entre tirages donne le bruit.
Les autres types de noeuds gardent leur ``inp``.

Lancement : slurm/diagnostic_eval_sensitivity.sbatch (GPU requis : un passage plein-graphe tient mal dans 8 Go).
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
model.load_pretrained(a.run)           # model_initialize(config) + poids + node_embs.pt dans G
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
