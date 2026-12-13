"""Reference arm: the repo's per-disease ABMIL, run unchanged through downstream_tasks.run.

Uses the validation-selected per-disease settings of `abmil8_hc_cell`
(model abmil_hc_cell_gated_8: gated ABMIL, 8 heads, [protein ; cell] instances,
no sequence features) from configs/downstream/therapeutic_target_selected_hyperparameters.csv,
on the same folds as the disease-aware runs, and copies its fold-0 metrics into this module's JSON format.

downstream_tasks.run reads configs/paths.yaml, whose paths are relative to the
working directory (the repo root): the release must be reachable as ../ProtScape_release.

Usage: python -m downstream_tasks.disease_aware.baseline --disease MONDO_0005180 --seed 0
"""

import argparse
import csv
import json
import subprocess
import sys
import time

import numpy as np

from ..config import DEFAULT_OUTPUT_ROOT
from .settings import DISEASES, REPO_ROOT, load_settings, task_name

SELECTED = REPO_ROOT / "configs" / "downstream" / "therapeutic_target_selected_hyperparameters.csv"
READOUT = "abmil8_hc_cell"
INFERENCE_KEY = "s2gae_att_k1_fixed_do04_uni"


def selected_row(task):
    with SELECTED.open() as handle:
        for row in csv.DictReader(handle):
            if row["task"] == task and row["readout_key"] == READOUT and row["inference_key"] == INFERENCE_KEY:
                return row
    raise KeyError(f"No selected {READOUT} configuration for {task}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disease", required=True, choices=DISEASES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--shared-folds", action="store_true",
        help="Run on the shared protein-level folds built by "
             "downstream_tasks.disease_aware.shared_folds, for a leakage-free comparison "
             "against the disease-aware runs.",
    )
    args = parser.parse_args()
    settings = load_settings()
    # Under runs/shared so `gather --tag shared` picks it up beside the shared-fold runs.
    tag = "shared/baseline" if args.shared_folds else "baseline"
    out = settings.output_dir / tag / READOUT / args.disease / f"seed{args.seed}.json"
    if out.exists():
        print(f"[SKIP] {out}")
        return

    task = task_name(args.disease)
    row = selected_row(task)
    key = f"da_baseline_{READOUT}_seed{args.seed}"
    cmd = [
        sys.executable, "-W", "ignore", "-m", "downstream_tasks.run",
        "--task", task, "--inference-model", settings.inference_model,
        "--model", row["base_model_key"], "--seed", str(args.seed),
        "--lr", row["lr"], "--weight-decay", row["weight_decay"],
        "--batch-size", row["batch_size"], "--dropout", row["dropout"],
        "--att-dim", str(int(float(row["att_hidden_dim"]))),
        "--output-model-key", key,
    ]
    if args.shared_folds:
        dataset = settings.tt_dataset_dir.parent / f"{settings.tt_dataset_dir.name}_shared_folds"
        label_csv = dataset / settings.label_csv(args.disease).name
        if not label_csv.is_file():
            raise SystemExit(f"Missing {label_csv}; run downstream_tasks.disease_aware.shared_folds")
        cmd += ["--task-csv", str(label_csv)]
        key += "_shared"
        cmd[cmd.index("--output-model-key") + 1] = key
    print(" ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)

    run_dir = DEFAULT_OUTPUT_ROOT / task / settings.inference_model / key
    if not run_dir.is_absolute():
        run_dir = REPO_ROOT / run_dir
    folds = json.loads((run_dir / "test_fold_metrics.json").read_text())
    result = {
        "mode": "baseline", "shared_folds": bool(args.shared_folds), "readout": READOUT, "model": row["base_model_key"],
        "disease": args.disease, "seed": args.seed,
        "hyperparameters": {k: row[k] for k in ("lr", "weight_decay", "batch_size", "dropout",
                                                "att_hidden_dim", "num_heads", "epochs", "patience")},
        "test_folds": folds,
        "test": {
            "auroc": float(np.mean([f["auroc_macro"] for f in folds])),
            "auprc": float(np.mean([f["auprc_macro"] for f in folds])),
        },
        "run_dir": str(run_dir),
        "seconds": round(time.time() - t0, 1),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"[OK] {out}: test AUROC {result['test']['auroc']:.3f} AUPRC {result['test']['auprc']:.3f}")


if __name__ == "__main__":
    main()
