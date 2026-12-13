"""Reload check: load trained checkpoints via the repo's own classes and
reproduce the validation metrics recorded in training_summary_*.json."""
import sys, json, glob, importlib.util, torch, numpy as np
REPO = "/home/ourgessa/ML/Benchmark_GNN_OpenTargets"
sys.path.insert(0, REPO)
spec = importlib.util.spec_from_file_location("trainmod", f"{REPO}/scripts/2_train_models.py")
tm = importlib.util.module_from_spec(spec); spec.loader.exec_module(tm)

def load_arm(run_dir, graph_path):
    g = torch.load(graph_path, map_location="cpu", weights_only=False)
    g.x = g.x.float()
    summ = json.load(open(sorted(glob.glob(f"{run_dir}/training_summary_*.json"))[-1]))
    nrel = int(g.metadata.get("num_relations", 6))
    models = {}
    for r in summ["all_results"]:
        kw = dict(in_channels=g.x.size(1), hidden_channels=r["hidden_dim"],
                  out_channels=r["hidden_dim"], num_layers=r["num_layers"],
                  dropout_rate=summ["dropout_rate"])
        if r["base_model"] == "RGCNModel": kw["num_relations"] = nrel
        m = tm.MODEL_CLASSES[r["base_model"]](**kw)
        m.load_state_dict(torch.load(r["model_path"], map_location="cpu")); m.eval()
        models[r["base_model"]] = (m, r)
    return g, models

if __name__ == "__main__":
    torch.set_num_threads(1)
    for arm, gp in [("baseline", "/home/ourgessa/ML/Benchmark_GNN_OpenTargets/results/21.06_random_associationByOverallDirect_20261201183824_graph.pt"),
                    ("protscape", "/home/ourgessa/ML/bridge/graphs/protscape_graph.pt")]:
        g, models = load_arm(f"/home/ourgessa/ML/bridge/runs/{arm}", gp)
        print(f"\n== {arm}  x={tuple(g.x.shape)}")
        for name, (m, r) in models.items():
            _, _, met = tm.evaluate_model(m, g, g.val_edge_index, g.val_edge_label, r["threshold"])
            d = abs(met["auc"] - r["val_metrics"]["auc"]); df = abs(met["f1"] - r["val_metrics"]["f1"])
            print(f"{name:17s} val AUC reload={met['auc']:.4f} saved={r['val_metrics']['auc']:.4f} "
                  f"dAUC={d:.1e} dF1={df:.1e} {'OK' if d<1e-4 and df<1e-4 else 'MISMATCH'}")
