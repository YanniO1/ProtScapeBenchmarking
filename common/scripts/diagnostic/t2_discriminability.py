import numpy as np, torch
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[4])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)
F=f"{_CAGNN_ROOT}/features"
X=np.load(f"{F}/mean.npy").astype(np.float64); n,d=X.shape
std=X.std(); rng=np.random.default_rng(0)
b=std*np.sqrt(3); Xv=rng.uniform(-b,b,size=(n,d))
# Xavier REEL du bras A sur les memes noeuds
A=torch.load(f"{_CAGNN_ROOT}/runs/reimport/TxGNN_1_pregenerated_test/finetune/node_embs.pt",map_location="cpu",weights_only=True)["gene/protein"].detach().double().numpy()
import sys; sys.path.insert(0,str(_Path(__file__).resolve().parents[2] / "src"))
import pandas as pd
from protscape_cagnn.injection.match import build_prime_index, load_node_table, match_symbols
kg=f"{_CAGNN_ROOT}/kg1"
df=pd.read_csv(f"{kg}/kg_directed.csv",dtype=str,usecols=["x_type","x_id","y_type","y_id","x_idx","y_idx"])
genes=[l.strip() for l in open(f"{F}/genes.txt") if l.strip()]
fr,nr,_=match_symbols(genes,build_prime_index(df,load_node_table(kg)))
Xa=A[nr][np.argsort(fr)] if False else A[nr]  # lignes alignees sur fr (ordre = genes)
# mean.npy ligne fr[j] <-> noeud nr[j] ; on aligne Xa sur X[fr]
X=X[fr]
print("n,d",n,d,"| std ProtScape",std,"| std Xavier tire",Xv.std(),"| std Xavier A (couverts)",Xa.std())
def cosstats(M,name,npair=2_000_000):
    i=rng.integers(0,len(M),npair); j=rng.integers(0,len(M),npair); k=i!=j; i,j=i[k],j[k]
    c=(M[i]*M[j]).sum(1)/(np.linalg.norm(M[i],axis=1)*np.linalg.norm(M[j],axis=1))
    q=np.quantile(c,[.01,.5,.99])
    print(f"[{name}] cos paires aleatoires ({len(c)}): moy={c.mean():.5f} ecart-type={c.std():.5f} q1%={q[0]:.4f} q50%={q[1]:.4f} q99%={q[2]:.4f} | norme moy des lignes={np.linalg.norm(M,axis=1).mean():.4f} (cv {np.linalg.norm(M,axis=1).std()/np.linalg.norm(M,axis=1).mean():.3f})")
def spectrum(M,name):
    out=[]
    for lab,Z in (("brut",M),("centre",M-M.mean(0))):
        s=np.linalg.svd(Z,compute_uv=False); p=s/s.sum(); er=np.exp(-(p*np.log(p)).sum())
        v=s**2/(s**2).sum(); cv=np.cumsum(v)
        out.append(f"{lab}: rang eff.={er:.2f}/{d}, var PC1={v[0]:.4f} top5={cv[4]:.4f} top20={cv[19]:.4f}")
    print(f"[{name}] "+" | ".join(out))
def highcos(M,name,ths=(0.9,0.5,0.3)):
    Mt=torch.from_numpy(M/np.linalg.norm(M,axis=1,keepdim=True) if False else M/np.linalg.norm(M,axis=1,keepdims=True)).float()
    cnt={t:0 for t in ths}
    for s in range(0,len(Mt),2000):
        C=Mt[s:s+2000]@Mt.T
        r=torch.arange(s,min(s+2000,len(Mt)))
        C[torch.arange(len(r)),r]=-1  # exclut la diagonale
        for t in ths: cnt[t]+=int((C>t).sum())
    tot=len(Mt)*(len(Mt)-1)
    print(f"[{name}] paires non ordonnees cos>seuil sur {tot//2} : "+", ".join(f"{t}: {cnt[t]//2}" for t in ths))
for nm,M in (("ProtScape mean.npy",X),("Xavier tire (meme std)",Xv),("Xavier reel bras A",Xa)):
    cosstats(M,nm); spectrum(M,nm); highcos(M,nm)
# moyenne globale : le vecteur moyen domine-t-il ?
mu=X.mean(0); print("ProtScape : norme du vecteur moyen / norme moyenne des lignes =",np.linalg.norm(mu)/np.linalg.norm(X,axis=1).mean())
print("Xavier tire : idem =",np.linalg.norm(Xv.mean(0))/np.linalg.norm(Xv,axis=1).mean())
