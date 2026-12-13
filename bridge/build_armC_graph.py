"""Arm C = ESM2 (2560 + missing flag) AND ABMIL: the esm2 graph plus 16 placeholder columns that armB.wrap fills
with the jointly-trained ABMIL pool output on gene rows."""
import os, torch
ML=os.path.expanduser("~/ML"); g=torch.load(f"{ML}/bridge/graphs/esm2_graph.pt",map_location="cpu",weights_only=False)
g.x=torch.cat([g.x.float(),torch.zeros(g.x.shape[0],16)],1); g.metadata=dict(g.metadata); g.metadata["feature_columns"]=[g.x.shape[1]]
g.metadata["extra_features"]="esm2_3B_layer33_2560+missing_flag + 16 ABMIL placeholder cols (gene rows)"
torch.save(g,f"{ML}/bridge/graphs/armC_graph.pt"); print(g.x.shape)
