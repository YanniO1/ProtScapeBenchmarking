# Target benchmark contribution — P0–P6

Additive overlay for the team's repository. Copy the `common` subtree into the repository root on a separate branch. Existing files should not be replaced without review. The main report-ready section is `common/docs/pooling_bias_analysis.md`; four figures are provided as PNG and SVG, with machine-readable tables and validation details under `common/results/target_benchmark/`.

Regenerate the analysis from your separately saved `TargetBenchmark_results.zip`:

```bash
python -m pip install numpy pandas matplotlib scikit-learn
python common/scripts/target_benchmark/analyze_null_results.py TargetBenchmark_results.zip --out common/results/target_benchmark
```

Original P0–P2 and P3–P6 source scripts are included for provenance. The raw input archive remains separate. The real TxGNN predictions and exact training splits are not included and no model-level conclusions are claimed. Do not commit this archive itself or private cluster datasets to the group repository unless agreed.
