import glob, os, torch, numpy as np
from sklearn.decomposition import PCA
ML=os.path.expanduser("~/ML"); B=f"{ML}/bridge"
CTX=[48,57,56,152,118,202,187]
f=torch.load(f"{B}/protscape_target_features.pt",weights_only=False)
sym=f["hgnc_symbol"]; idx=f["node_index"]
e=torch.load(f"{ML}/protscape_release/embeddings/s2gae_att_k1_fixed_do04_uni5e6/protein_embeddings.pt",map_location="cpu",weights_only=True,mmap=True)
d=1536; n=len(sym); X=np.zeros((n,len(CTX)*d),np.float32); F=np.ones((n,len(CTX)),np.float32)
for j,c in enumerate(CTX):
    pos={p:i for i,p in enumerate(e["protein_names"][c])}; T=e["embeddings"][c]
    for i,s in enumerate(sym):
        if s in pos: X[i,j*d:(j+1)*d]=T[pos[s]].numpy(); F[i,j]=0
print("coverage per ctx (of %d targets):"%n,(1-F).sum(0).astype(int).tolist())
Z=PCA(64,random_state=0).fit(X).transform(X).astype(np.float32); Z/=Z.std()
src=glob.glob(f"{ML}/Benchmark_GNN_OpenTargets/results/*_graph.pt")[0]
g=torch.load(src,map_location="cpu",weights_only=False)
extra=torch.from_numpy(np.concatenate([Z,F],1)); new=torch.zeros(g.x.shape[0],extra.shape[1]); new[idx]=extra
g.x=torch.cat([g.x.float(),new],1); g.metadata=dict(g.metadata); g.metadata["feature_columns"]=[g.x.shape[1]]
torch.save(g,f"{B}/graphs/armA_graph.pt"); print(g.x.shape)
