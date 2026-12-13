import glob, os, torch
ML=os.path.expanduser("~/ML"); g=torch.load(glob.glob(f"{ML}/Benchmark_GNN_OpenTargets/results/*_graph.pt")[0],map_location="cpu",weights_only=False)
g.x=torch.cat([g.x.float(),torch.zeros(g.x.shape[0],16)],1); g.metadata=dict(g.metadata); g.metadata["feature_columns"]=[g.x.shape[1]]
torch.save(g,f"{ML}/bridge/graphs/armB_graph.pt"); print(g.x.shape)
