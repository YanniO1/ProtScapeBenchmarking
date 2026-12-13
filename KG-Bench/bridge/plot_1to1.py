import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
T = pd.read_csv("/home/ourgessa/ML/bridge/test_1to1_metrics.csv")
arms = [a for a in ["baseline", "protscape", "esm2"] if a in set(T.arm)]
col = {"baseline": "#7f7f7f", "protscape": "#1f77b4", "esm2": "#ff7f0e"}
lab = {"baseline": "Baseline (9 OpenTargets features)", "protscape": "+ ProtScape (1536-d, mean-pooled)", "esm2": "+ ESM2-3B (2560-d)"}
models = ["GCNModel", "SAGEModel", "TransformerModel", "GATModel", "GINModel", "RGCNModel"]
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), sharey=False)
w = 0.8 / len(arms)
for ax, m in zip(axes, ["AUC", "AP", "F1"]):
    for i, a in enumerate(arms):
        d = T[(T.arm == a) & (T.metric == m)].set_index("model").loc[models]
        x = np.arange(len(models)) + (i - (len(arms) - 1) / 2) * w
        ax.bar(x, d.value, w, color=col[a], label=lab[a], yerr=[d.value - d.lo, d.hi - d.value], capsize=2, error_kw=dict(lw=0.8))
    ax.set_xticks(range(len(models))); ax.set_xticklabels([s.replace("Model", "") for s in models], rotation=30)
    ax.set_title(f"Test {m} (1:1, n=254)"); ax.set_ylim(0.4 if m != "F1" else 0.4, 1.0); ax.grid(axis="y", alpha=0.3)
    ax.set_ylabel(m)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=len(arms), frameon=False, title="Node-feature set  (error bars: 95% bootstrap CI)")
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig("/home/ourgessa/ML/bridge/figures/test_1to1_comparison.png", dpi=150)
