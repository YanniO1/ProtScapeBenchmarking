"""Run the repo's 2_train_models.py with a chosen seed (its set_seed(42) calls are hard-coded).
usage: seeded_train.py <seed> <graph.pt> <results_dir/>   -- repo file is not modified."""
import sys, importlib.util
seed, graph, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
R = "/home/ourgessa/ML/Benchmark_GNN_OpenTargets"; sys.path.insert(0, R)
spec = importlib.util.spec_from_file_location("trainmod", f"{R}/scripts/2_train_models.py")
tm = importlib.util.module_from_spec(spec); spec.loader.exec_module(tm)
_orig = tm.set_seed
tm.set_seed = lambda s=42: _orig(seed)                      # ignore the hard-coded 42
tm.enable_full_reproducibility = lambda s=42: (_orig(seed), tm.torch.use_deterministic_algorithms(True))
sys.argv = ["x", graph, "--results-path", out, "--config", f"{R}/config.json"]
import os; os.chdir(R); tm.main()
