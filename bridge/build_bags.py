"""Pack the ragged bags: for each KG-Bench gene node (order of protscape_target_features.pt) all of its
(context) vectors from the frozen release. Saves flat X[M,d], seg[M]=gene position, ctx[M]=context id."""
import os, torch, numpy as np
ML=os.path.expanduser("~/ML"); B=f"{ML}/bridge"
f=torch.load(f"{B}/protscape_target_features.pt",weights_only=False); sym=f["hgnc_symbol"]
e=torch.load(f"{ML}/protscape_release/embeddings/s2gae_att_k1_fixed_do04_uni5e6/protein_embeddings.pt",map_location="cpu",weights_only=True,mmap=True)
gpos={}
for i,s in enumerate(sym):
    if s: gpos.setdefault(s,[]).append(i)
Xs,seg,ctx=[],[],[]
for c in e["cell_ids"]:
    names=e["protein_names"][c]; T=e["embeddings"][c]
    rows=[(i,gpos[p]) for i,p in enumerate(names) if p in gpos]
    if not rows: continue
    r=torch.tensor([i for i,_ in rows]); Xs.append(T[r].float())
    for (_,gs) in rows:
        seg.append(gs[0]); ctx.append(c)
X=torch.cat(Xs); seg=torch.tensor(seg); ctx=torch.tensor(ctx)
n=len(sym); cnt=torch.bincount(seg,minlength=n)
print("M",X.shape,"genes with >=1 ctx",int((cnt>0).sum()),"/",n,"| bag size min/med/max",int(cnt[cnt>0].min()),int(cnt[cnt>0].median()),int(cnt.max()),"| global std",float(X.std()))
torch.save({"X":X,"seg":seg,"ctx":ctx,"n":n,"std":float(X.std())},f"{B}/graphs/bags.pt")
