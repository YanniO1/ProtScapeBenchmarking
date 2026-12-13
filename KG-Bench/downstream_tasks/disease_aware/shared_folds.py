"""One fold per protein, shared by all 15 therapeutic-target tasks.

The release assigns folds independently per disease, so a protein can be a fold-0
test positive for one disease and a training positive for another. 278 of the 308
leave-one-disease-out test positives are a positive for some training disease, so
a model trained on the concatenated rows sees most of its test proteins during
training while the repo's per-disease baseline never does.

This script assigns each cohort protein a single fold used by every disease, so a
test protein is absent from training everywhere. Proteins are stratified by how
many diseases they are positive for and by how many cohorts they belong to, then
spread over the folds, which keeps the per-disease label balance as close as one
global assignment allows.

Outputs
  <cache_dir>/shared_folds.json          gene -> fold, plus per-disease counts
  <dataset>_shared_folds/                a dataset directory for the repo's own
                                         trainer: the label tables unchanged, and
                                         splits/*.npz with the folds replaced

Usage: python -m downstream_tasks.disease_aware.shared_folds [--seed 0] [--force]
"""

import argparse
import collections
import json
import shutil

import numpy as np

from ..data.partitions import load_task_partition, partition_path
from .settings import DISEASES, load_settings, task_name

N_FOLDS = 6


def load_cohorts(settings):
    """Per disease: the cohort in its saved order, its labels and its saved folds."""
    out = {}
    for d in DISEASES:
        genes, labels, classes, plan = load_task_partition(task_name(d), settings.label_csv(d))
        folds = np.full(len(genes), -1, dtype=np.int64)
        for k, idx in enumerate(plan.folds):
            folds[idx] = k
        out[d] = {"genes": genes, "labels": labels, "classes": classes, "folds": folds}
    return out


def assign_folds(cohorts, seed):
    """Give every protein one fold, stratified on positive count and cohort count."""
    n_pos = collections.Counter()
    n_in = collections.Counter()
    for c in cohorts.values():
        for g, y in zip(c["genes"], c["labels"][:, 0]):
            n_in[g] += 1
            if y > 0:
                n_pos[g] += 1

    rng = np.random.default_rng(seed)
    strata = collections.defaultdict(list)
    for g in sorted(n_in):
        # Bucket the cohort count so strata stay large enough to spread evenly.
        strata[(n_pos[g], min(n_in[g] // 4, 3))].append(g)

    fold = {}
    # Rotate the starting fold across strata so no fold collects the leftovers.
    start = 0
    for key in sorted(strata):
        genes = strata[key]
        rng.shuffle(genes)
        for i, g in enumerate(genes):
            fold[g] = (start + i) % N_FOLDS
        start = (start + len(genes)) % N_FOLDS
    return fold


def audit(cohorts, fold):
    """Per-disease fold sizes and positive counts, and the leakage check."""
    report = {}
    for d, c in cohorts.items():
        f = np.array([fold[g] for g in c["genes"]])
        y = c["labels"][:, 0]
        report[d] = {
            "n": int(len(f)),
            "n_pos": int((y > 0).sum()),
            "fold_sizes": [int((f == k).sum()) for k in range(N_FOLDS)],
            "fold_positives": [int(((f == k) & (y > 0)).sum()) for k in range(N_FOLDS)],
        }

    # How many of a disease's fold-0 positives are a positive for another disease
    # outside fold 0 -- zero by construction, and the number the release fails on.
    pos = {d: {g for g, y in zip(c["genes"], c["labels"][:, 0]) if y > 0} for d, c in cohorts.items()}
    leaked = 0
    total = 0
    for d in cohorts:
        test_pos = {g for g in pos[d] if fold[g] == 0}
        others = {g for e, s in pos.items() if e != d for g in s if fold[g] != 0}
        total += len(test_pos)
        leaked += len(test_pos & others)
    return report, {"fold0_positives": total, "also_positive_in_training_elsewhere": leaked}


def write_dataset(settings, cohorts, fold, dest, force):
    """A dataset directory the repo's trainer can read, with the folds replaced."""
    src = settings.tt_dataset_dir
    if dest.exists() and not force:
        raise SystemExit(f"[SKIP] {dest} exists; pass --force to rebuild")
    shutil.rmtree(dest, ignore_errors=True)
    (dest / "splits").mkdir(parents=True)
    for csv in sorted(src.glob("*.csv")):
        shutil.copy2(csv, dest / csv.name)

    for d, c in cohorts.items():
        f = np.array([fold[g] for g in c["genes"]])
        arrays = {
            "genes": np.array(c["genes"], dtype="U"),
            "labels": c["labels"],
            "class_names": np.array(list(c["classes"]), dtype="U"),
        }
        for k in range(N_FOLDS):
            arrays[f"fold_{k}"] = np.flatnonzero(f == k).astype(np.int64)
        out = dest / "splits" / partition_path(task_name(d), settings.label_csv(d)).name
        np.savez(out, **arrays)

    # Fail now rather than inside a training job if anything fails validation.
    for d in cohorts:
        load_task_partition(task_name(d), dest / settings.label_csv(d).name)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="Fold assignment seed.")
    parser.add_argument("--force", action="store_true", help="Rebuild existing outputs.")
    args = parser.parse_args()

    settings = load_settings()
    cohorts = load_cohorts(settings)
    fold = assign_folds(cohorts, args.seed)
    report, leak = audit(cohorts, fold)

    dest = settings.tt_dataset_dir.parent / f"{settings.tt_dataset_dir.name}_shared_folds"
    write_dataset(settings, cohorts, fold, dest, args.force)

    out = settings.cache_dir / "shared_folds.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"seed": args.seed, "n_folds": N_FOLDS, "folds": fold,
         "per_disease": report, "leakage": leak, "dataset_dir": str(dest)},
        indent=1, sort_keys=True))

    print(f"{len(fold)} proteins over {N_FOLDS} folds, sizes "
          f"{[sum(1 for v in fold.values() if v == k) for k in range(N_FOLDS)]}")
    print(f"fold-0 positives across diseases {leak['fold0_positives']}, "
          f"also a training positive elsewhere {leak['also_positive_in_training_elsewhere']}")
    worst = min(report.items(), key=lambda kv: min(kv[1]["fold_positives"]))
    print(f"fewest positives in any fold: {worst[0]} {worst[1]['fold_positives']}")
    print(f"[OK] {out}\n[OK] {dest}")


if __name__ == "__main__":
    main()
