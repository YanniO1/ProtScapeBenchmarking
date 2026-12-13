"""Multi-seed 1:1 test evaluation: AUC/AP/F1 per arm x model x seed; mean +- SD over seeds; paired-by-seed deltas."""
import sys, glob, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/ourgessa/ML/bridge")
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score, average_precision_score
from evaluate import load_arm, tm
torch.set_num_threads(1)
R = glob.glob("/home/ourgessa/ML/Benchmark_GNN_OpenTargets/results/*_graph.pt")[0]
G = {"baseline": R, "protscape": "/home/ourgessa/ML/bridge/graphs/protscape_graph.pt", "esm2": "/home/ourgessa/ML/bridge/graphs/esm2_graph.pt"}
rows = []
for arm, gp in G.items():
    for s in range(5):
        d = f"/home/ourgessa/ML/bridge/runs_seeds/{arm}/seed{s}"
        if not glob.glob(f"{d}/training_summary_*.json"): print("skip", arm, s); continue
        g, models = load_arm(d, gp); y = g.test_edge_label.numpy()
        for name, (m, r) in models.items():
            p, _, met = tm.evaluate_model(m, g, g.test_edge_index, g.test_edge_label, r["threshold"])
            rows.append(dict(arm=arm, seed=s, model=name, AUC=roc_auc_score(y, p), AP=average_precision_score(y, p), F1=met["f1"]))
D = pd.DataFrame(rows); D.to_csv("/home/ourgessa/ML/bridge/test_1to1_seeds.csv", index=False)
pd.set_option("display.width", 200)
for m in ["AUC", "AP", "F1"]:
    a = D.groupby(["model", "arm"])[m].agg(["mean", "std", "count"]).reset_index()
    a["s"] = a.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f} (n={int(r['count'])})", axis=1)
    print(f"\n== {m} (mean ± SD across seeds)"); print(a.pivot(index="model", columns="arm", values="s").to_string())
# paired-by-seed AUC deltas
P = D.pivot_table(index=["model", "seed"], columns="arm", values="AUC").reset_index()
print("\n== AUC delta, paired by seed (mean ± SD, seeds with both arms)")
for a, b in [("protscape", "baseline"), ("esm2", "baseline"), ("protscape", "esm2")]:
    t = P.dropna(subset=[a, b]).assign(d=lambda x: x[a] - x[b]).groupby("model").d.agg(["mean", "std", "count"])
    print(f"{a}-{b}"); print(t.round(3).to_string())
