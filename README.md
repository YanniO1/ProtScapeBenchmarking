# ProtScape benchmarking

Does ProtScape's cell-context-specific protein representation improve downstream
drug-discovery prediction? ([ProtScape preprint](https://doi.org/10.64898/2026.09.08.750135))

## Layout

| Folder | What it holds | Start here |
|---|---|---|
| [`TxGNN/`](TxGNN/) | ProtScape against TxGNN: baseline reproduction, ProtScape on TxGNN's task, TxGNN on ProtScape's task | [`TxGNN/README.md`](TxGNN/README.md) |
| [`CellAwareGNN/`](CellAwareGNN/) | The CellAwareGNN question: does the *cell context* help? | [`CellAwareGNN/README.md`](CellAwareGNN/README.md) |
| [`common/`](common/) | Code both of the above rely on: the `protscape_cagnn` package, graph training and scoring, tests, the upstream patch, the report | [`common/README.md`](common/README.md) (French) |
| [`KG-Bench/`](KG-Bench/) | ProtScape on KG-Bench, and disease-aware therapeutic-target scoring | [`KG-Bench/README.md`](KG-Bench/README.md) |

The report on TxGNN and CellAwareGNN (French) is
[`common/docs/rapport/rapport-final-2026-12-13.html`](common/docs/rapport/rapport-final-2026-12-13.html).
It was written before the folders were reorganised: where it cites
`protscape-cagnn/<file>` or `slurm/<script>`, look for that file in `common/`,
`TxGNN/` or `CellAwareGNN/`.

`KG-Bench/` is self-contained; follow its own README, reading its paths as
relative to `KG-Bench/`. The rest of this page is about the other three folders.

## Setup for `common/`, `TxGNN/` and `CellAwareGNN/`

```
$CAGNN_ROOT/                 working folder, holds the data (kg1/, features/, runs/, logs/, why/)
├── ProtScapeBenchmarking/   this repository
└── CellAwareGNN/            clone of the UPSTREAM model (github.com/OHPENLab/CellAwareGNN)
```

- The upstream clone `$CAGNN_ROOT/CellAwareGNN` is **not** the `CellAwareGNN/`
  folder of this repository. Clone this repository inside `$CAGNN_ROOT`, not as
  `$CAGNN_ROOT` itself.
- `CAGNN_ROOT` defaults to the folder that contains this repository.
  `CAGNN_BASE` (holds `primekg/` and `Protscape_release_final/`) defaults to the
  parent of `CAGNN_ROOT`.
- If the clone has another name or lives elsewhere, set `REPO_DIR` to its path.
- Submit batch scripts from `$CAGNN_ROOT`, for example
  `sbatch ProtScapeBenchmarking/common/slurm/run_arm.sbatch`. Their logs go to
  `logs/` and similar folders relative to where you submit.
- To submit a Python script directly (`sbatch drug2.py`), export `CAGNN_ROOT`
  first: Slurm runs a copy of the file, which cannot locate the data by itself.

The run order and the tests are described in [`common/README.md`](common/README.md).
