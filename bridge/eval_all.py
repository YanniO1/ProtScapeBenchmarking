"""1:1 test eval over arms x models x seeds (AUC/AP/F1), mean±SD and paired-by-seed deltas vs baseline/esm2."""
import sys, glob, json, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,"/home/ourgessa/ML/bridge")
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score, average_precision_score
import evaluate as ev, armB
tm=ev.tm; torch.set_num_threads(2)
R=glob.glob("/home/ourgessa/ML/Benchmark_GNN_OpenTargets/results/*_graph.pt")[0]; B="/home/ourgessa/ML/bridge"
G={"baseline":R,"esm2":f"{B}/graphs/esm2_graph.pt","protscape":f"{B}/graphs/protscape_graph.pt","armB":f"{B}/graphs/armB_graph.pt"}
base=dict(tm.MODEL_CLASSES)
rows=[]
for arm,gp in G.items():
    tm.MODEL_CLASSES={k:(armB.wrap(v) if arm=="armB" else v) for k,v in base.items()}
    for s in range(5):
        d=f"{B}/runs_seeds/{arm}/seed{s}"
        if not glob.glob(f"{d}/training_summary_*.json"): print("skip",arm,s); continue
        g,models=ev.load_arm(d,gp); y=g.test_edge_label.numpy()
        for name,(m,r) in models.items():
            p,_,met=tm.evaluate_model(m,g,g.test_edge_index,g.test_edge_label,r["threshold"])
            rows.append(dict(arm=arm,seed=s,model=name,AUC=roc_auc_score(y,p),AP=average_precision_score(y,p),F1=met["f1"],val_AUC=r["val_metrics"]["auc"]))
D=pd.DataFrame(rows); D.to_csv(f"{B}/test_1to1_seeds.csv",index=False)
pd.set_option("display.width",250)
for m in ["AUC","AP","F1"]:
    a=D.groupby(["model","arm"])[m].agg(["mean","std","count"]).reset_index()
    a["s"]=a.apply(lambda r:f"{r['mean']:.3f}±{r['std']:.3f} (n={int(r['count'])})",axis=1)
    print(f"\n== {m}"); print(a.pivot(index="model",columns="arm",values="s").to_string())
P=D.pivot_table(index=["model","seed"],columns="arm",values="AUC").reset_index()
for a,b in [("protscape","baseline"),("esm2","baseline"),("protscape","esm2"),("armB","baseline"),("armB","esm2"),("armB","protscape")]:
    if a in P and b in P:
        t=P.dropna(subset=[a,b]).assign(d=lambda x:x[a]-x[b]).groupby("model").d.agg(["mean","std","count"]); print(f"\nAUC delta {a}-{b}"); print(t.round(3).to_string())
