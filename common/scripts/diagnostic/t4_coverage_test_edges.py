import sys, numpy as np, pandas as pd
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[4])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)
sys.path.insert(0,str(_Path(__file__).resolve().parents[2] / "src"))
from protscape_cagnn.injection.match import build_prime_index, load_node_table, match_symbols, normalize_ids
kg=f"{_CAGNN_ROOT}/kg1"; F=f"{_CAGNN_ROOT}/features"
df=pd.read_csv(f"{kg}/kg_directed.csv",dtype=str,usecols=["x_type","x_id","y_type","y_id","x_idx","y_idx","relation"])
genes=[l.strip() for l in open(f"{F}/genes.txt") if l.strip()]
_,nr,_=match_symbols(genes,build_prime_index(df,load_node_table(kg)))
cov=set(map(int,nr)); print("genes couverts",len(cov),"/ 27610 =",round(len(cov)/27610,4))
te=pd.read_csv(f"{_CAGNN_ROOT}/testset_pkg_seed1/test_edges_nodeid.csv",dtype=str)
print(te.relation.value_counts().to_string())
dd=te[(te.source_node_type=="drug")&(te.target_node_type=="disease")|(te.source_node_type=="disease")&(te.target_node_type=="drug")]
print("aretes drug-disease test:",len(dd)); 
def idn(s): return normalize_ids(s)
# voisins proteiques
dp=df[df.relation=="drug_protein"]; dp=pd.DataFrame({"n":idn(dp.x_id),"g":dp.y_idx.astype(float).astype(int)})
sp=df[df.relation=="disease_protein"]; sp=pd.DataFrame({"n":idn(sp.y_id),"g":sp.x_idx.astype(float).astype(int)})
def stats(nodes,nb,label):
    nodes=pd.Series(nodes).unique(); g=nb.groupby("n").g.apply(lambda s:set(s))
    tot=[len(g.get(n,())) for n in nodes]; cv=[len(set(g.get(n,()))&cov) for n in nodes]
    tot=np.array(tot); cv=np.array(cv)
    print(f"{label}: {len(nodes)} noeuds distincts | >=1 voisin proteique: {np.mean(tot>0):.4f} | >=1 voisin couvert: {np.mean(cv>0):.4f} | voisins/noeud moy {tot.mean():.2f} med {np.median(tot):.0f} | couverts/noeud moy {cv.mean():.2f} med {np.median(cv):.0f} | part couverte parmi voisins {cv.sum()/max(tot.sum(),1):.4f}")
    return tot,cv,nodes
res={}
for rel_set,name in ((None,"toutes drug-disease"),(["indication"],"indication"),(["contraindication"],"contraindication"),(["off-label use"],"off-label")):
    sub=dd if rel_set is None else dd[dd.relation.isin(rel_set)]
    sub=sub[~sub.relation.str.startswith("rev_")]
    print(f"\n--- {name} : {len(sub)} aretes")
    if not len(sub): continue
    drugs=np.where(sub.source_node_type=="drug",sub.source_node_id,sub.target_node_id); dis=np.where(sub.source_node_type=="disease",sub.source_node_id,sub.target_node_id)
    stats(idn(pd.Series(drugs)),dp,"medicaments"); stats(idn(pd.Series(dis)),sp,"maladies")
    td,cd,_=stats(idn(pd.Series(drugs)),dp,"") if False else (None,None,None)
    # aretes dont les DEUX extremites ont un voisin couvert
    gd=dp.groupby("n").g.apply(set); gs=sp.groupby("n").g.apply(set)
    dc=np.array([len(gd.get(n,set())&cov)>0 for n in idn(pd.Series(drugs))]); sc=np.array([len(gs.get(n,set())&cov)>0 for n in idn(pd.Series(dis))])
    print(f"aretes : med. couvert {dc.mean():.4f} | maladie couverte {sc.mean():.4f} | les DEUX {np.mean(dc&sc):.4f} | aucun {np.mean(~dc&~sc):.4f}")
# reference: couverture des voisins sur TOUTES les aretes du KG
for rel,col in (("drug_protein","y_idx"),("disease_protein","x_idx")):
    s=df[df.relation==rel][col].astype(float).astype(int); print(f"\nreference {rel}: part des aretes dont la proteine est couverte = {s.isin(cov).mean():.4f} (couverture globale {len(cov)/27610:.4f})")
