"""seeded_train.py, but every architecture is wrapped with the ABMIL pool (jointly trained). usage: <seed> <graph> <out/>"""
import sys, importlib.util
sys.path.insert(0,"/home/ourgessa/ML/bridge"); import armD as armB
seed, graph, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
R="/home/ourgessa/ML/Benchmark_GNN_OpenTargets"; sys.path.insert(0,R)
spec=importlib.util.spec_from_file_location("trainmod",f"{R}/scripts/2_train_models.py")
tm=importlib.util.module_from_spec(spec); spec.loader.exec_module(tm)
_o=tm.set_seed; tm.set_seed=lambda s=42:_o(seed)
tm.enable_full_reproducibility=lambda s=42:(_o(seed),tm.torch.use_deterministic_algorithms(True))
tm.MODEL_CLASSES={k:armB.wrap(v) for k,v in tm.MODEL_CLASSES.items()}
tm.RGCNModel=tm.RGCNModel  # isinstance check in _is_rgcn still holds (subclass)
sys.argv=["x",graph,"--results-path",out,"--config",f"{R}/config.json"]
import os; os.chdir(R); tm.main()
