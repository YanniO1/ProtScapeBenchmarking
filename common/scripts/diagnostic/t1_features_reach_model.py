import sys, numpy as np, torch, pandas as pd
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[4])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)
sys.path.insert(0,str(_Path(__file__).resolve().parents[2] / "src"))
from protscape_cagnn.injection.match import build_prime_index, load_node_table, match_symbols
kg=f"{_CAGNN_ROOT}/kg1"; F=f"{_CAGNN_ROOT}/features"
df=pd.read_csv(f"{kg}/kg_directed.csv",dtype=str,usecols=["x_type","x_id","y_type","y_id","x_idx","y_idx"])
idx=build_prime_index(df,load_node_table(kg)); genes=[l.strip() for l in open(f"{F}/genes.txt") if l.strip()]
fr,nr,rep=match_symbols(genes,idx); print(rep.summary())
mean=np.load(f"{F}/mean.npy",mmap_mode="r"); print("mean",mean.shape,mean.dtype)
M=torch.from_numpy(np.ascontiguousarray(mean[fr])).float(); nr_t=torch.as_tensor(nr)
def load(p):
    return torch.load(p,map_location="cpu",weights_only=True)
paths={"C pretrain":f"{_CAGNN_ROOT}/runs/arms/TxGNN_C_1_pregenerated_test/pretrain/node_embs.pt",
"C finetune":f"{_CAGNN_ROOT}/runs/arms/TxGNN_C_1_pregenerated_test/finetune/node_embs.pt",
"B finetune":f"{_CAGNN_ROOT}/runs/arms/TxGNN_B_1_pregenerated_test/finetune/node_embs.pt",
"A reimport finetune":f"{_CAGNN_ROOT}/runs/reimport/TxGNN_1_pregenerated_test/finetune/node_embs.pt"}
cov=torch.zeros(27610,dtype=torch.bool); cov[nr_t]=True
embs={}
for k,p in paths.items():
    try: e=load(p)
    except Exception as ex: print(k,"ERREUR",type(ex).__name__,str(ex)[:200]); continue
    g=e["gene/protein"].detach().float(); embs[k]=g
    print(f"\n[{k}] ntypes={len(e)} gene shape={tuple(g.shape)} requires_grad={getattr(e['gene/protein'],'requires_grad',None)} std_all={g.std():.6f}")
    sub=g[nr_t]
    d=(sub-M).norm(); print(f"  couverts: ||inp - mean.npy||_F={d:.6g} | ||mean||_F={M.norm():.6g} | rel={d/M.norm():.3g} | max|diff|={(sub-M).abs().max():.3g} | std couverts={sub.std():.6f} | std mean={M.std():.6f}")
    print(f"  non couverts: std={g[~cov].std():.6f} somme={float(g[~cov].double().sum()):.10f}")
print("\nComparaisons entre modeles (non couverts)")
ks=list(embs)
for i in range(len(ks)):
    for j in range(i+1,len(ks)):
        print(f"  {ks[i]} vs {ks[j]} : non couverts ||diff||={(embs[ks[i]][~cov]-embs[ks[j]][~cov]).norm():.6g} | couverts ||diff||={(embs[ks[i]][cov]-embs[ks[j]][cov]).norm():.6g}")
