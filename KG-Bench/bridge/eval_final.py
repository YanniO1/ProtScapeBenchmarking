"""Final test evaluation: 4 arms x 6 GNNs x 5 seeds x test negative ratios 1:1, 1:10, 1:100.

Fairness:
  * every arm/seed is scored on the SAME test pairs (graph's 127 positives + the graph's own 127 1:1 negatives,
    extended with extra random unlinked drug-disease pairs drawn once with a fixed seed; sets are nested).
  * negatives exclude every known positive (train + val + test), as in 1_create_graph.py.
  * thresholds for F1 are the validation-selected ones stored at training time.
Run dirs: baseline/protscape from runs_seeds; esm2 seeds 1,3 from runs_seeds and 0,2,4 from runs_cluster;
armB from runs_cluster. (Training is deterministic per seed and uses identical code in both trees.)
"""
import sys, glob, json, pickle, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/ourgessa/ML/bridge")
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score, average_precision_score
import evaluate as ev, armB, armD
tm = ev.tm; torch.set_num_threads(8)
B = "/home/ourgessa/ML/bridge"; R = "/home/ourgessa/ML/Benchmark_GNN_OpenTargets"
GB = glob.glob(f"{R}/results/*_graph.pt")[0]
G = {"baseline": GB, "esm2": f"{B}/graphs/esm2_graph.pt", "protscape": f"{B}/graphs/protscape_graph.pt",
     "armB": f"{B}/graphs/armB_graph.pt", "armD": f"{B}/graphs/armB_graph.pt"}
def rundir(arm, s):
    if arm in ("baseline", "protscape"): return f"{B}/runs_seeds/{arm}/seed{s}"
    if arm == "esm2": return f"{B}/runs_seeds/esm2/seed{s}" if s in (1, 3) else f"{B}/runs_cluster/esm2/seed{s}"
    if arm == "armD": return f"{B}/runs_cluster/armD/seed{s}"
    return f"{B}/runs_cluster/armB/seed{s}"
RATIOS = [1, 10, 100]; NB = 1000

# ---- shared test pairs -------------------------------------------------------------------------
g0 = torch.load(GB, map_location="cpu", weights_only=False)
maps = pickle.load(open(glob.glob(f"{R}/processed_data/mappings/all_mappings_*.pkl")[0], "rb"))
drugs = np.array(sorted(maps["drug_key_mapping"].values())); dis = np.array(sorted(maps["disease_key_mapping"].values()))
tp = g0.test_pos_edges.numpy(); assert np.isin(tp[:, 0], drugs).all() and np.isin(tp[:, 1], dis).all(), "pair orientation"
N = int(g0.x.size(0)); enc = lambda p: p[:, 0].astype(np.int64) * N + p[:, 1]
known = np.concatenate([enc(g0.pos_edge_index.numpy().T), enc(g0.val_pos_edges.numpy()), enc(tp)])
lab = g0.test_edge_label.numpy(); ei = g0.test_edge_index.numpy()
neg11 = ei[lab == 0]; assert (ei[lab == 1] == tp).all() or set(map(tuple, ei[lab == 1])) == set(map(tuple, tp))
rng = np.random.default_rng(42); need = len(tp) * max(RATIOS) - len(neg11); extra = []
seen = set(known.tolist()) | set(enc(neg11).tolist())
while len(extra) < need:
    d = rng.choice(drugs, 2 * need); s = rng.choice(dis, 2 * need)
    for a, b in zip(d, s):
        k = int(a) * N + int(b)
        if k not in seen: seen.add(k); extra.append((a, b))
        if len(extra) == need: break
negs = np.concatenate([neg11, np.array(extra)])
SETS = {}
for r in RATIOS:
    n = len(tp) * r; e = np.concatenate([tp, negs[:n]]); l = np.r_[np.ones(len(tp)), np.zeros(n)]
    SETS[r] = (torch.tensor(e, dtype=torch.long), torch.tensor(l, dtype=torch.long))
print({r: (len(v[1]), int(v[1].sum())) for r, v in SETS.items()}, flush=True)

# ---- score every trained model -----------------------------------------------------------------
base = dict(tm.MODEL_CLASSES); rows = []; P = {}; attn = {}
for arm, gp in G.items():
    POOL = {"armB": armB, "armD": armD}
    tm.MODEL_CLASSES = {k: (POOL[arm].wrap(v) if arm in POOL else v) for k, v in base.items()}
    for s in range(5):
        d = rundir(arm, s); g, models = ev.load_arm(d, gp)
        assert len(models) == 6, (arm, s)
        for name, (m, r) in models.items():
            for ratio, (e, l) in SETS.items():
                p, _, met = tm.evaluate_model(m, g, e, l, r["threshold"]); y = l.numpy()
                P[(arm, s, name, ratio)] = p
                rows.append(dict(arm=arm, seed=s, model=name, ratio=ratio, AUC=roc_auc_score(y, p),
                                 AP=average_precision_score(y, p), F1=met["f1"], val_AUC=r["val_metrics"]["auc"]))
            if arm in POOL: attn[(arm, s, name)] = m.pool.last_attn.clone()
        print("done", arm, s, flush=True)
D = pd.DataFrame(rows); D.to_csv(f"{B}/final_test_metrics.csv", index=False)

# ---- tables ------------------------------------------------------------------------------------
pd.set_option("display.width", 250); ARMS = ["baseline", "esm2", "protscape", "armB", "armD"]
out = []
for ratio in RATIOS:
    for m in ["AUC", "AP", "F1"]:
        a = D[D.ratio == ratio].groupby(["model", "arm"])[m].agg(["mean", "std"]).reset_index()
        a["s"] = a.apply(lambda r: f"{r['mean']:.3f}±{r['std']:.3f}", axis=1)
        t = a.pivot(index="model", columns="arm", values="s")[ARMS]
        out.append(f"\n== 1:{ratio}  {m}  (mean±SD over 5 seeds)\n{t.to_string()}")
        allm = D[D.ratio == ratio].groupby(["seed", "arm"])[m].mean().groupby("arm").agg(["mean", "std"]).loc[ARMS]
        out.append("   mean over 6 GNNs: " + "  ".join(f"{k}={v['mean']:.3f}±{v['std']:.3f}" for k, v in allm.iterrows()))

# paired deltas with test-pair bootstrap CI (resampling test pairs, same indices for both arms, seed-averaged AUC)
PAIRS = [("armD", "armB"), ("armD", "protscape"), ("armD", "esm2"), ("armD", "baseline"), ("armB", "protscape"), ("armB", "esm2"), ("armB", "baseline"), ("protscape", "esm2"),
         ("protscape", "baseline"), ("esm2", "baseline")]
rng = np.random.default_rng(0); boot = []
for ratio in RATIOS:
    y = SETS[ratio][1].numpy(); n = len(y); idx = [rng.integers(0, n, n) for _ in range(NB)]
    idx = [i for i in idx if 0 < y[i].sum() < n]
    for model in list(base) + ["ALL"]:
        ms = list(base) if model == "ALL" else [model]
        def auc_arm(arm, i):
            return np.mean([roc_auc_score(y[i], P[(arm, s, mm, ratio)][i]) for s in range(5) for mm in ms])
        pt = {a: auc_arm(a, np.arange(n)) for a in ARMS}
        bs = {a: np.array([auc_arm(a, i) for i in idx]) for a in ARMS}
        for a, b in PAIRS:
            dd = bs[a] - bs[b]
            boot.append(dict(ratio=ratio, model=model, a=a, b=b, delta=pt[a] - pt[b],
                             lo=np.percentile(dd, 2.5), hi=np.percentile(dd, 97.5)))
    print("bootstrap done", ratio, flush=True)
Bt = pd.DataFrame(boot); Bt.to_csv(f"{B}/final_deltas_bootstrap.csv", index=False)
for ratio in RATIOS:
    t = Bt[(Bt.ratio == ratio)].copy(); t["d"] = t.apply(lambda r: f"{r.delta:+.3f} [{r.lo:+.3f},{r.hi:+.3f}]", axis=1)
    t["pair"] = t.a + " - " + t.b
    out.append(f"\n== 1:{ratio} AUC delta (seed-mean) with 95% test-pair bootstrap CI\n" +
               t.pivot(index="model", columns="pair", values="d")[[f"{a} - {b}" for a, b in PAIRS]].to_string())

# ---- ABMIL attention (armB and armC) ------------------------------------------------------------
b = torch.load(f"{B}/graphs/bags.pt"); seg, ctx = b["seg"], b["ctx"]; cnt = torch.bincount(seg, minlength=b["n"])
rows = []
for (arm, s, name), a in attn.items():
    a = a.squeeze(); ent = torch.zeros(b["n"]).index_add_(0, seg, -a * torch.log(a + 1e-12))
    ok = cnt > 1; rel = (ent[ok] / torch.log(cnt[ok].float())).mean().item()
    mx = torch.zeros(b["n"]).scatter_reduce(0, seg, a, "amax", include_self=False)[ok].mean().item()
    rows.append(dict(arm=arm, seed=s, model=name, norm_entropy=rel, mean_max_weight=mx, mean_uniform_weight=(1 / cnt[ok].float()).mean().item()))
A = pd.DataFrame(rows); A.to_csv(f"{B}/final_abmil_attention_summary.csv", index=False)
for arm in ("armB", "armD"):
    cm = pd.DataFrame({"ctx": ctx.numpy(), "w": np.mean([a.squeeze().numpy() for k, a in attn.items() if k[0] == arm], 0), "u": (1 / cnt[seg].float()).numpy()})
    cm = cm.groupby("ctx").agg(mean_w=("w", "mean"), mean_uniform=("u", "mean"), n=("w", "size")); cm["ratio_to_uniform"] = cm.mean_w / cm.mean_uniform
    cm.sort_values("ratio_to_uniform", ascending=False).to_csv(f"{B}/final_{arm}_context_attention.csv")
out.append("\n== ABMIL attention (norm_entropy 1.0 = uniform):\n" + A.groupby(["arm", "model"])[["norm_entropy", "mean_max_weight", "mean_uniform_weight"]].mean().round(3).to_string())
txt = "\n".join(out); open(f"{B}/final_report.txt", "w").write(txt); print(txt)
