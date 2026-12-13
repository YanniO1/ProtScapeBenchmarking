import sys, numpy as np, torch, pandas as pd, time
from scipy.stats import rankdata
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[4])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)
sys.path.insert(0,str(_Path(__file__).resolve().parents[2] / "src"))
from protscape_cagnn.injection.match import build_prime_index, load_node_table, match_symbols
kg=f"{_CAGNN_ROOT}/kg1"; F=f"{_CAGNN_ROOT}/features"
EMB=f"{_BASE}/Protscape_release_final/embeddings/s2gae_att_k1_fixed_do04_uni5e6_paper_20260510/protein_embeddings.pt"
rng=np.random.default_rng(0)
df=pd.read_csv(f"{kg}/kg_directed.csv",dtype=str,usecols=["x_type","x_id","y_type","y_id","x_idx","y_idx","relation"])
genes=[l.strip() for l in open(f"{F}/genes.txt") if l.strip()]
fr,nr,_=match_symbols(genes,build_prime_index(df,load_node_table(kg)))
node2row={int(n):int(f) for f,n in zip(fr,nr)}            # noeud PrimeKG -> ligne de mean.npy / genes.txt
pw=df[df.relation=="pathway_protein"]
pw=pd.DataFrame({"g":pw.x_idx.astype(float).astype(int),"p":pw.y_idx.astype(float).astype(int)}).drop_duplicates()
pw=pw[pw.g.isin(node2row)]
members=pw.groupby("p").g.apply(list)
members=members[(members.str.len()>=5)&(members.str.len()<=100)]
print("voies PrimeKG avec 5-100 genes couverts:",len(members),"| aretes pathway_protein (genes couverts):",len(pw))
order=rng.permutation(len(members)); sample=set(); chosen=[]
for o in order:
    if len(sample)>=2000: break
    chosen.append(members.index[o]); sample.update(members.iloc[o])
sample=sorted(sample); print("echantillon:",len(sample),"genes via",len(chosen),"voies")
pos_of={g:i for i,g in enumerate(sample)}
# paires meme voie (dans l'echantillon, voies choisies)
same=set()
for p in chosen:
    m=[pos_of[g] for g in members[p] if g in pos_of]
    for a in range(len(m)):
        for b in range(a+1,len(m)): same.add((min(m[a],m[b]),max(m[a],m[b])))
same=np.array(sorted(same)); print("paires meme voie distinctes:",len(same))
# toutes les voies (meme non choisies) pour exclure du hasard
allsh=set(map(tuple,same.tolist()))
for p,mem in pw.groupby("p").g:
    m=[pos_of[g] for g in mem if g in pos_of]
    if 1<len(m)<=2000:
        for a in range(len(m)):
            for b in range(a+1,len(m)): allsh.add((min(m[a],m[b]),max(m[a],m[b])))
if len(same)>200000: same=same[rng.choice(len(same),200000,replace=False)]
rand=[]
while len(rand)<len(same):
    i,j=rng.integers(0,len(sample),2)
    if i!=j and (min(i,j),max(i,j)) not in allsh: rand.append((min(i,j),max(i,j)))
rand=np.array(rand); print("paires tirees:",len(rand),"(meme nombre, ne partageant AUCUNE voie)")
# (a) 1536 dim, moyenne par gene sur les instances de tous les contextes
names=[genes[node2row[g]] for g in sample]; want={n:i for i,n in enumerate(names)}
t=time.time(); blob=torch.load(EMB,map_location="cpu",weights_only=True,mmap=True)
S1=np.zeros((len(sample),1536),np.float64); cnt=np.zeros(len(sample))
for cid in blob["cell_ids"]:
    nm=blob["protein_names"][cid]; E=blob["embeddings"][cid]
    rows=[(k,want[n]) for k,n in enumerate(nm) if n in want]
    if not rows: continue
    k,w=map(np.array,zip(*rows)); S1[w]+=E[torch.from_numpy(k)].numpy().astype(np.float64)
    np.add.at(cnt,w,1)
print("lecture .pt:",round(time.time()-t),"s | genes sans instance:",int((cnt==0).sum()),"| instances/gene med",np.median(cnt))
ok=cnt>0
A1536=S1/np.maximum(cnt,1)[:,None]
B100=np.load(f"{F}/mean.npy").astype(np.float64)[[node2row[g] for g in sample]]
Xav=torch.load(f"{_CAGNN_ROOT}/runs/reimport/TxGNN_1_pregenerated_test/finetune/node_embs.pt",map_location="cpu",weights_only=True)["gene/protein"].detach().double().numpy()[sample]
Ac=A1536-A1536[ok].mean(0)
U,s,Vt=np.linalg.svd(Ac[ok],full_matrices=False); P100=Ac@Vt[:100].T
def cos(M,pairs):
    M=M/np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-12); return (M[pairs[:,0]]*M[pairs[:,1]]).sum(1)
def auroc(M):
    keep=ok[same[:,0]]&ok[same[:,1]]; keepr=ok[rand[:,0]]&ok[rand[:,1]]
    cp=cos(M,same[keep]); cr=cos(M,rand[keepr]); y=np.r_[np.ones(len(cp)),np.zeros(len(cr))]; sc=np.r_[cp,cr]
    r=rankdata(sc); n1=len(cp); n0=len(cr); a=(r[:n1].sum()-n1*(n1+1)/2)/(n1*n0)
    bs=[]
    for _ in range(100):
        i=rng.integers(0,n1,n1); j=rng.integers(0,n0,n0); x=np.r_[cp[i],cr[j]]; rr=rankdata(x); bs.append((rr[:n1].sum()-n1*(n1+1)/2)/(n1*n0))
    return a,np.percentile(bs,[2.5,97.5]),cp.mean(),cr.mean()
print(f"\n{'representation':48s} AUROC [IC95 bootstrap]   cos moyen meme voie / hasard")
for nm,M in (("(a) 1536 dim brut (moyenne par gene)",A1536),("(a) 1536 dim centre par colonne",Ac),
             ("(a') 100 premieres composantes PCA de (a)",P100),("(b) mean.npy 100 dim (projection aleatoire)",B100),("(c) Xavier reel bras A 100 dim",Xav)):
    a,ci,cp,cr=auroc(M); print(f"{nm:48s} {a:.4f} [{ci[0]:.4f},{ci[1]:.4f}]   {cp:.4f} / {cr:.4f}")
