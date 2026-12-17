#!/usr/bin/env python3
"""Re-run and check the CPU portions of the indirect target benchmark.

Uses the existing P0 extraction and released score export, NOT model retraining.
Run in a fresh external output directory. --check-only compares an existing rerun.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

P3_FILES = ["macro_summary.csv", "mapping_sensitivity_audit.csv"]
P7_FILES = [
    "baselines_macro.csv", "baselines_per_disease.csv", "observed_macro.csv",
    "observed_per_disease.csv", "observed_summary.csv", "reproduction_macro.csv",
    "reproduction_per_disease.csv",
]
P12_FILES = [
    "summary.csv", "contrasts.csv", "configs.csv", "macro.csv", "per_disease.csv",
    "degree_strata_counts.csv", "degree_strata_summary.csv", "degree_strata_per_disease.csv",
]
MATCHED_FILES = [
    "matched_background_summary.csv", "matched_background_contrasts.csv",
    "matched_background_configs.csv", "matched_background_per_disease.csv",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    p.add_argument("--p0", type=Path, required=True, help="Original P0 extraction directory")
    p.add_argument("--out", type=Path, required=True, help="External working directory")
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    repo, p0, out = (v.resolve() for v in (args.repo, args.p0, args.out))
    if out.is_relative_to(repo) or out.is_relative_to(p0) or p0.is_relative_to(out):
        p.error("--out must be separate from both the repository and P0 input directory")
    if not args.check_only and out.exists() and any(out.iterdir()):
        p.error("--out must be empty for a fresh run")
    out.mkdir(parents=True, exist_ok=True)
    scripts = repo / "common/scripts/target_benchmark"
    ref = repo / "common/results/target_benchmark"
    pool = repo / "common/results/pool"
    label = p0 / "benchmark_proteins.csv"
    fold = repo / "KG-Bench/results/disease_aware/shared_folds.json"
    audit = json.loads((ref / "p12/audit.json").read_text())
    source_paths = {name: pool / name for name in audit["hashes"]
                    if name not in {"benchmark_proteins.csv", "shared_folds.json"}}
    source_paths["benchmark_proteins.csv"] = label
    for name, path in source_paths.items():
        if sha(path) != audit["hashes"][name]:
            raise ValueError(f"Input hash differs: {name}")
    assignments = json.loads(fold.read_text())["folds"]
    digest = hashlib.sha256(json.dumps(assignments, sort_keys=True,
        separators=(",", ":")).encode()).hexdigest()
    if digest != audit["semantic_fold_sha256"]:
        raise ValueError("Shared protein assignments differ from the historical P12 run")
    print("PASS: 13 input hashes and shared protein assignments", flush=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", MPLBACKEND="Agg")

    def run(name, *argv):
        subprocess.run([sys.executable, str(scripts / name), *map(str, argv)],
                       cwd=repo, env=env, check=True)

    if not args.check_only:
        run("target_benchmark_P3_P6.py", "--input", p0, "--out", out / "p3",
            "--replicates", 500, "--seed", 42)
        run("p7_observed.py", "--pool", pool, "--p0", p0, "--out", out / "p7")
        run("p12_disease_specificity.py", "--repo", repo, "--labels", label,
            "--out", out / "p12")
        run("p12_matched_background.py", "--repo", repo, "--labels", label,
            "--out", out / "matched")

    checks = []
    for stage, reference, files in [
        ("p3", "tables", P3_FILES), ("p7", "p7", P7_FILES),
        ("p12", "p12", P12_FILES), ("matched", "p12", MATCHED_FILES),
    ]:
        for name in files:
            original = pd.read_csv(ref / reference / name)
            fresh = pd.read_csv(out / stage / name)
            pd.testing.assert_frame_equal(original, fresh, check_exact=False,
                                           rtol=1e-9, atol=1e-10)
            checks.append({"stage": stage, "table": name, "rows": len(fresh)})
            print(f"PASS: {stage}/{name} ({len(fresh)} rows)", flush=True)

    rerun_audit = json.loads((out / "p12/audit.json").read_text())
    if rerun_audit["p10_match_rows"] != 50 or max(
            rerun_audit["p10_max_ap_error"], rerun_audit["p10_max_auc_error"]) > 1e-5:
        raise ValueError("P10 logistic parity check failed")

    # Recreate the plots. P9 uses the saved P8 null summaries, not a new P8 run.
    run("p9_figure.py", "--results", ref, "--out", out / "figures/p9")
    plot_in = out / "p12_plot_inputs"
    plot_in.mkdir(exist_ok=True)
    for stage, name in [("p12", "summary.csv"),
                        ("matched", "matched_background_summary.csv")]:
        (plot_in / name).write_bytes((out / stage / name).read_bytes())
    run("p12_plot.py", "--results", plot_in, "--out", out / "figures/p12")

    versions = {n: importlib.metadata.version(n) for n in
                ["numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl", "matplotlib"]}
    report = {
        "status": "PASS", "python": sys.version.split()[0], "software": versions,
        "checked_tables": checks, "rtol": 1e-9, "atol": 1e-10,
        "input_hashes_verified": len(source_paths),
        "shared_assignment_sha256": digest, "p10_logistic_parity_rows": 50,
        "p10_max_ap_error": rerun_audit["p10_max_ap_error"],
        "p10_max_auc_error": rerun_audit["p10_max_auc_error"],
        "limits": ["P0 reused, not regenerated from raw release",
                   "P8 permutations not rerun; figure uses saved summaries",
                   "P10/P11 neural training not rerun",
                   "Upstream graph-model training not rerun"],
    }
    (out / "reproduction_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: {len(checks)} aggregate tables, 50 matched logistic/baseline rows; plots regenerated.",
          flush=True)


if __name__ == "__main__":
    main()
