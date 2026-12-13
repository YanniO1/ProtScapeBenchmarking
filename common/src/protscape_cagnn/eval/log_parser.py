"""Extraction of the metrics from SLURM logs into ``results/runs.csv``.

WHY THIS MODULE EXISTS
----------------------
The upstream training script writes neither the ``Testing Micro AUPRC``, nor the
per-relation AUPRCs, nor the per-epoch losses: all of that only exists in the
SLURM log (docs/00-contexte.md §6.5). And ``/scratch`` can be purged. The log
*is* the result; this module turns it into a durable, versionable CSV.

WHAT THE PARSER REFUSES TO ASSUME
---------------------------------
* **A log is not a result.** Several logs in the folder are runs cancelled in
  the middle of pretraining. Each CSV row therefore carries a ``status`` (see
  :func:`classify`) and only ``complete`` logs have test metrics. No metric is
  invented or extrapolated for an interrupted log.

* **The file name is not the configuration.** The job and the label come from
  the name (``base_5236879.log``) because the log does not print them;
  everything else (split, ``CAGNN_EXCLUDE_REV`` patch, split sizes)
  is read *from* the log when it is there, and left empty otherwise. An empty field
  means "the log does not say", not "false".
* **"Testing" is not enough to say "complete".** ``timing.log`` contains
  a ``Testing Micro AUPRC`` line (0.5195) although its finetuning
  stopped at epoch 0: it is a cost measurement, not a result. The status
  ``short_run`` excludes it from any comparison.
* **Micro and macro are not what one thinks** (§4.7): the macro is the
  unweighted mean of the six drug-disease relations. This module only copies
  the printed figures; it recomputes none. The six per-relation AUPRCs
  are kept so that this check remains possible.

The figures are copied as printed, without rounding (the log gives 4 decimals
for the ``Testing`` lines and ~16 for the relations).

Usage ::

    python -m protscape_cagnn.eval.log_parser results/logs --out results/runs.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

# --- Motifs -----------------------------------------------------------------

# timing.log is timestamped ("14:57:03 Testing ..."); the other logs are not.
# The prefix is removed so that a single set of patterns serves both.
_TS = re.compile(r"^\d{2}:\d{2}:\d{2} ")

_TESTING = re.compile(
    r"Testing Loss (?P<loss>[\d.]+)\s+"
    r"Testing Micro AUROC (?P<micro_auroc>[\d.]+)\s+"
    r"Testing Micro AUPRC (?P<micro_auprc>[\d.]+)\s+"
    r"Testing Macro AUROC (?P<macro_auroc>[\d.]+)\s+"
    r"Testing Macro AUPRC (?P<macro_auprc>[\d.]+)"
)
_VALID = re.compile(
    r"Epoch: (?P<epoch>\d+) LR: (?P<lr>[\d.]+) Validation Loss [\d.]+,\s+"
    r"Validation Micro AUROC [\d.]+ Validation Micro AUPRC (?P<micro_auprc>[\d.]+) "
    r"Validation Macro AUROC [\d.]+ Validation Macro AUPRC [\d.]+ "
    r"\(Best Macro AUROC (?P<best>[\d.]+)\)"
)
_PRETRAIN = re.compile(r"Epoch: (?P<epoch>\d+) Step: (?P<step>\d+) LR:")
_REL_LINE = re.compile(r"^\('(?P<src>[^']+)', '(?P<rel>[^']+)', '(?P<dst>[^']+)'\): (?P<v>[\d.eE+-]+)\s*$")
_RUNNING = re.compile(r"^Running: split=(?P<split>\S+), seed=(?P<seed>\d+), model=(?P<model>\S+)")
_ARM = re.compile(r"^Arm: (?P<arm>[A-GJK]) \| seed=(?P<seed>\d+)")
_PATCH = re.compile(r"\[patch\] exclusion des aretes inverses : (?P<state>ACTIVE|inactive)")
_SIZES = re.compile(r"^test : (?P<test>\d+) \| train : (?P<train>\d+) \| valid : (?P<valid>\d+)")
_CANCEL = re.compile(r"slurmstepd: error: \*\*\* JOB (?P<job>\d+) ON \S+ CANCELLED AT (?P<at>\S+)")
_TIMEOUT = re.compile(r"DUE TO TIME LIMIT")
_TRACEBACK = re.compile(r"^Traceback \(most recent call last\)")
_DISEASE_REL = re.compile(r"^Evaluating relation: (?P<rel>.+?)\s*$")
_DISEASE_AUPRC = re.compile(r"^AUPRC mean: (?P<v>[\d.]+) \(calculated on (?P<n>\d+)/(?P<N>\d+) folds\)")
_FILENAME = re.compile(r"^(?P<label>.+)_(?P<job>\d+)\.log$")

# The six therapeutic relations, in the printing order of the repository. The
# CSV columns are fixed so that two runs can be compared row by row.
RELATIONS = [
    ("drug", "contraindication", "disease"),
    ("drug", "indication", "disease"),
    ("drug", "off-label use", "disease"),
    ("disease", "rev_contraindication", "drug"),
    ("disease", "rev_indication", "drug"),
    ("disease", "rev_off-label use", "drug"),
]

#: Validation epoch from which a 500-epoch finetuning is considered finished
#: (validation every 20 epochs: 0, 20, ..., 480).
DEFAULT_EXPECTED_EPOCHS = 500
_VALID_EVERY = 20


def _rel_key(rel: tuple) -> str:
    return f"{rel[0]}|{rel[1]}|{rel[2]}"


def _col(prefix: str, rel: tuple) -> str:
    return f"{prefix}__{rel[0]}_{rel[1].replace(' ', '-')}_{rel[2]}"


def _fieldnames() -> List[str]:
    cols = [
        "file", "label", "job", "status", "note",
        "arm", "split", "seed", "model", "patch_exclude_rev",
        "n_test", "n_train", "n_valid",
        "pretrain_last_step", "finetune_last_epoch", "finetune_best_macro_auroc_val",
        "test_loss", "test_micro_auroc", "test_micro_auprc",
        "test_macro_auroc", "test_macro_auprc",
    ]
    cols += [_col("test_auprc", r) for r in RELATIONS]
    cols += [_col("test_auroc", r) for r in RELATIONS]
    cols += [
        "disease_auprc_contraindication", "disease_auprc_indication",
        "disease_auprc_off-label-use", "disease_n_folds_contraindication",
        "disease_n_folds_indication", "disease_n_folds_off-label-use",
        "cancelled_at",
    ]
    return cols


FIELDNAMES = _fieldnames()


# --- Lecture d'un log -------------------------------------------------------

def parse_log(path: Path, expected_epochs: int = DEFAULT_EXPECTED_EPOCHS) -> Dict[str, object]:
    """Reads a SLURM log and returns one row of ``runs.csv`` (dict).

    Why read line by line without loading the file: the logs contain ``tqdm``
    progress bars of several hundred bytes per line (400 KB in total for ~3,000
    lines); a pattern anchored at the start of the line ignores them without
    analysing them.

    Why keep the *last* occurrence of each validation pattern:
    ``Best Macro AUROC`` is monotone (it is a running maximum), so the last
    value is that of the model kept for the test (§3.4).
    """
    path = Path(path)
    row: Dict[str, object] = {k: "" for k in FIELDNAMES}
    row["file"] = path.name
    m = _FILENAME.match(path.name)
    row["label"] = m.group("label") if m else path.stem
    row["job"] = m.group("job") if m else ""

    in_test_block = False       # we are past the "Testing Loss" line
    in_auprc_block = False
    in_auroc_block = False
    disease_rel: Optional[str] = None
    cancelled = timed_out = traceback = False

    with path.open("r", errors="replace") as fh:
        for raw in fh:
            line = _TS.sub("", raw.rstrip("\n"))

            if (mm := _RUNNING.match(line)):
                # A single "Running:" per log; keep the first. In
                # reimport_*.log there is also only one (step 1 prints
                # none, it is the export).
                if not row["split"]:
                    row["split"], row["seed"], row["model"] = (
                        mm.group("split"), mm.group("seed"), mm.group("model"))
                continue
            if (mm := _ARM.match(line)):
                # Line printed by runner/train.py: the SLURM file name (array)
                # only carries the task index, not the arm.
                row["arm"] = mm.group("arm")
                continue
            if (mm := _PATCH.search(line)):
                row["patch_exclude_rev"] = "1" if mm.group("state") == "ACTIVE" else "0"
                continue
            if (mm := _SIZES.match(line)):
                row["n_test"], row["n_train"], row["n_valid"] = (
                    mm.group("test"), mm.group("train"), mm.group("valid"))
                continue
            if (mm := _PRETRAIN.match(line)):
                row["pretrain_last_step"] = mm.group("step")
                continue
            if (mm := _VALID.match(line)):
                row["finetune_last_epoch"] = mm.group("epoch")
                row["finetune_best_macro_auroc_val"] = mm.group("best")
                continue
            if (mm := _TESTING.search(line)):
                for k in ("loss", "micro_auroc", "micro_auprc", "macro_auroc", "macro_auprc"):
                    row[f"test_{k}"] = mm.group(k)
                in_test_block = True
                continue

            if in_test_block:
                if line.startswith("----- AUROC Performance"):
                    in_auroc_block, in_auprc_block = True, False
                    continue
                if line.startswith("----- AUPRC Performance"):
                    in_auroc_block, in_auprc_block = False, True
                    continue
                if (mm := _REL_LINE.match(line)) and (in_auprc_block or in_auroc_block):
                    rel = (mm.group("src"), mm.group("rel"), mm.group("dst"))
                    if rel in RELATIONS:
                        prefix = "test_auprc" if in_auprc_block else "test_auroc"
                        row[_col(prefix, rel)] = mm.group("v")
                    continue
                if line.startswith("-----------"):
                    in_auroc_block = in_auprc_block = False

            # Per-disease evaluation (regime 2, §3.6). Only the first
            # "AUPRC mean" line after "Evaluating relation" is the AUPRC;
            # the following "AP@k" lines are other metrics.
            if (mm := _DISEASE_REL.match(line)):
                disease_rel = mm.group("rel").replace(" ", "-")
                continue
            if disease_rel and (mm := _DISEASE_AUPRC.match(line)):
                row[f"disease_auprc_{disease_rel}"] = mm.group("v")
                row[f"disease_n_folds_{disease_rel}"] = f"{mm.group('n')}/{mm.group('N')}"
                disease_rel = None
                continue

            # The SLURM time limit is also printed as
            # "CANCELLED AT ... DUE TO TIME LIMIT": the timeout is tested
            # BEFORE the cancellation, otherwise it would count as cancelled.
            if _TIMEOUT.search(line):
                timed_out = True
            elif (mm := _CANCEL.search(line)):
                cancelled = True
                row["cancelled_at"] = mm.group("at")
            elif _TRACEBACK.match(line):
                traceback = True

    row["status"], row["note"] = classify(row, cancelled, timed_out, traceback, expected_epochs)
    return row


def classify(row: Dict[str, object], cancelled: bool, timed_out: bool,
             traceback: bool, expected_epochs: int = DEFAULT_EXPECTED_EPOCHS):
    """Gives the log a status and says why.

    Statuses:

    ``complete``   ``Testing`` line present AND finetuning reached the last
                   expected validation. Only these logs are results.
    ``short_run``  ``Testing`` line present but finetuning stopped well before
                   ``expected_epochs`` (case of ``timing.log``). Cost measurement.
    ``cancelled``  ``scancel`` or equivalent (``slurmstepd`` message), no test.
    ``timeout``    SLURM time limit reached, no test.
    ``failed``     Python ``Traceback``, no test.
    ``truncated``  none of these signs, but no ``Testing``: log cut off with no
                   visible cause. The cause is not guessed.

    Why the end of finetuning is checked *in addition to* the ``Testing`` line:
    see the warning about ``timing.log`` at the top of the module.
    """
    has_test = bool(row["test_micro_auprc"])
    if has_test:
        last = row["finetune_last_epoch"]
        if last == "" or int(last) < expected_epochs - _VALID_EVERY:
            return "short_run", (
                f"Testing line present but finetuning stopped at epoch {last or '?'} "
                f"of {expected_epochs}: cost measurement, not a result")
        return "complete", ""
    if cancelled:
        stage = ("during finetuning" if row["finetune_last_epoch"] != ""
                 else f"during pretraining (last step {row['pretrain_last_step']})"
                 if row["pretrain_last_step"] != ""
                 else "before the first pretraining step")
        return "cancelled", f"cancelled {stage}, no test metric"
    if timed_out:
        return "timeout", "SLURM time limit, no test metric"
    if traceback:
        return "failed", "Python Traceback, no test metric"
    return "truncated", "no Testing line and no visible cause in the log"


# --- Duplicates --------------------------------------------------------------

def flag_duplicates(rows: List[Dict[str, object]]) -> None:
    """Flags, in ``note``, the ``complete`` logs that repeat a label.

    Why: ``nopre_5238166`` and ``nopre_5238247`` are two complete executions of
    the same configuration (the accidental duplicate that provided the noise
    floor, §3.3 and §3.5). Merging them or discarding one would distort that
    floor; both are kept and the group is flagged.

    The criterion is deliberately narrow: same ``label`` (file name prefix) AND
    status ``complete``. The parser cannot read the configuration in the log
    (``--test_size`` is not printed there), so it does not claim to detect de
    facto duplicates under different labels.
    """
    groups: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for r in rows:
        if r["status"] == "complete":
            groups[str(r["label"])].append(r)
    for label, rs in groups.items():
        if len(rs) > 1:
            jobs = ", ".join(str(r["job"]) for r in rs)
            for r in rs:
                extra = f"complete duplicate of label '{label}' (jobs {jobs})"
                r["note"] = f"{r['note']}; {extra}" if r["note"] else extra


def flag_simultaneous_cancellations(rows: List[Dict[str, object]]) -> None:
    """Flags logs cancelled in the same second, as a HYPOTHESIS.

    Why: two cancellations with an identical timestamp may come from a bulk
    ``scancel`` (e.g. ``scancel --me``) rather than from two independent
    failures. The log does not say: ``slurmstepd`` prints the time, not the
    command that caused it. The note is therefore worded as an unverified
    hypothesis, never as a fact.

    Strict criterion: same exact value of ``cancelled_at`` (to the second).
    Cancellations that are close but not simultaneous (a few minutes apart) are
    not grouped: that would be guessing.
    """
    groups: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for r in rows:
        if r["status"] == "cancelled" and r["cancelled_at"]:
            groups[str(r["cancelled_at"])].append(r)
    for at, rs in groups.items():
        if len(rs) > 1:
            jobs = ", ".join(str(r["job"]) for r in rs)
            for r in rs:
                extra = (f"UNVERIFIED HYPOTHESIS: cancelled in the same second ({at}) as "
                         f"jobs {jobs}, possible bulk scancel; the log does not confirm it")
                r["note"] = f"{r['note']}; {extra}" if r["note"] else extra


# --- Input / output ----------------------------------------------------------

def collect(log_dir: Path, expected_epochs: int = DEFAULT_EXPECTED_EPOCHS) -> List[Dict[str, object]]:
    """Parses all ``*.log`` files of a folder, sorted by (label, job).

    Why strictly ``*.log``: the folder may contain stray files (``.gitkeep``,
    AppleDouble ``._*`` left by a copy from macOS). Only ``<label>_<job>.log``
    names carry a job; ``timing.log`` has none and gets an empty ``job``,
    which is accurate.
    """
    paths = sorted(p for p in Path(log_dir).glob("*.log") if not p.name.startswith("._"))
    rows = [parse_log(p, expected_epochs) for p in paths]
    flag_duplicates(rows)
    flag_simultaneous_cancellations(rows)
    rows.sort(key=lambda r: (str(r["label"]), str(r["job"])))
    return rows


def write_csv(rows: Iterable[Dict[str, object]], out: Path) -> None:
    """Writes ``runs.csv`` (UTF-8, comma separator, one row per log)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDNAMES, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log_dir", type=Path, help="dossier de logs SLURM (copie hors /scratch)")
    ap.add_argument("--out", type=Path, default=Path("results/runs.csv"))
    ap.add_argument("--expected-epochs", type=int, default=DEFAULT_EXPECTED_EPOCHS)
    args = ap.parse_args(argv)

    rows = collect(args.log_dir, args.expected_epochs)
    write_csv(rows, args.out)
    print(f"{len(rows)} logs -> {args.out}")
    for r in rows:
        auprc = r["test_micro_auprc"] or "-"
        print(f"  {r['file']:<26} {r['status']:<10} micro AUPRC {auprc:<7} {r['note']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
