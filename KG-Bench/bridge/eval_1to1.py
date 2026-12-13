"""1:1 test evaluation (graph's stored test set) with bootstrap CIs and paired baseline-vs-protscape deltas."""
import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/ourgessa/ML/bridge")
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score, average_precision_score
from evaluate import load_arm, tm
torch.set_num_threads(1)
R = "/home/ourgessa/ML/Benchmark_GNN_OpenTargets/results/21.06_random_associationByOverallDirect_20261201183824_graph.pt"
ARMS = {"baseline": R, "protscape": "/home/ourgessa/ML/bridge/graphs/protscape_graph.pt", "esm2": "/home/ourgessa/ML/bridge/graphs/esm2_graph.pt"}
NB = 1000
scores = {}
for arm, gp in ARMS.items():
    g, models = load_arm(f"/home/ourgessa/ML/bridge/runs/{arm}", gp)
    y = g.test_edge_label.numpy()
    for name, (m, r) in models.items():
        p, _, _ = tm.evaluate_model(m, g, g.test_edge_index, g.test_edge_label, r["threshold"])
        scores[(arm, name)] = (p, r["threshold"])
    print(arm, "test n =", len(y), "pos =", int(y.sum()))
rng = np.random.default_rng(0)
idx = [rng.integers(0, len(y), len(y)) for _ in range(NB)]  # same resamples for every model/arm
def f1(y, p, t):
    pr = p >= t; tp = (pr & (y == 1)).sum(); fp = (pr & (y == 0)).sum(); fn = (~pr & (y == 1)).sum()
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0
def met(p, t, ii=None):
    yy, pp = (y, p) if ii is None else (y[ii], p[ii])
    return roc_auc_score(yy, pp), average_precision_score(yy, pp), f1(yy, pp, t)
def ci(a): return np.percentile(a, [2.5, 97.5])
rows, drows = [], []
boot = {}
for k, (p, t) in scores.items():
    b = np.array([met(p, t, ii) for ii in idx]); boot[k] = b
    pt = met(p, t)
    for j, mn in enumerate(["AUC", "AP", "F1"]):
        lo, hi = ci(b[:, j]); rows.append(dict(arm=k[0], model=k[1], metric=mn, value=pt[j], lo=lo, hi=hi))
for a, b_ in [("protscape","baseline"),("esm2","baseline"),("protscape","esm2")]:
  for name in [k[1] for k in scores if k[0] == "baseline"]:
    for j, mn in enumerate(["AUC", "AP", "F1"]):
        d = boot[(a, name)][:, j] - boot[(b_, name)][:, j]
        pt = met(*scores[(a, name)])[j] - met(*scores[(b_, name)])[j]
        lo, hi = ci(d); drows.append(dict(contrast=f"{a}-{b_}", model=name, metric=mn, delta=pt, lo=lo, hi=hi, excludes0=(lo > 0 or hi < 0)))
T = pd.DataFrame(rows); D = pd.DataFrame(drows)
T.to_csv("/home/ourgessa/ML/bridge/test_1to1_metrics.csv", index=False); D.to_csv("/home/ourgessa/ML/bridge/test_1to1_delta.csv", index=False)
pd.set_option("display.width", 200)
f = lambda r: f"{r.value:.3f} [{r.lo:.3f},{r.hi:.3f}]"
T["s"] = T.apply(f, axis=1)
print(T.pivot_table(index="model", columns=["metric", "arm"], values="s", aggfunc="first").to_string())
print(D[D.metric=="AUC"].round(3).to_string(index=False))
