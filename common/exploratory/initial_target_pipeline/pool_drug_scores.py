"""Recovered initial exploratory pipeline; superseded for scientific evaluation by P0-P11.
See README.md for provenance and limitations.
"""

import argparse
import bisect
import csv
import json
import math
import statistics

from pathlib import Path
from collections import defaultdict, Counter


# ============================================================
# 1. Configuration
# ============================================================

parser = argparse.ArgumentParser(
    description="Aggregate drug-disease scores into protein scores"
)

parser.add_argument(
    "--scores",
    type=Path,
    required=True
)

parser.add_argument(
    "--mapping",
    type=Path,
    required=True
)

parser.add_argument(
    "--output",
    type=Path,
    required=True
)

parser.add_argument(
    "--protocol",
    choices=["all", "exclude_known"],
    default="all",
    help="exclude_known is the historical name; excludes train/validation indications only"
)

args = parser.parse_args()


# ============================================================
# 2. Helper functions
# ============================================================

def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"Empty CSV file: {path}")

    return rows


def drug_key(row):
    return row["drug_source"], row["drug_id"]


def protein_key(row):
    return row["protein_source"], row["protein_id"]


def sigmoid(x):
    if x >= 0:
        return 1 / (1 + math.exp(-x))

    exp_x = math.exp(x)
    return exp_x / (1 + exp_x)


# ============================================================
# 3. Load and validate drug predictions
# ============================================================

score_rows = read_csv(args.scores)

diseases = {r["disease_id"] for r in score_rows}
relations = {r["relation"] for r in score_rows}
models = {r["model"] for r in score_rows}

if len(diseases) != 1:
    raise ValueError("Expected exactly one disease")

if relations != {"indication"}:
    raise ValueError("Expected indication predictions only")

if len(models) != 1:
    raise ValueError("Expected exactly one model")

disease_id = next(iter(diseases))
model_name = next(iter(models))

scores = {}

for row in score_rows:

    key = drug_key(row)

    if key in scores:
        raise ValueError(f"Duplicate drug prediction: {key}")

    logit = float(row["raw_logit"])
    score = float(row["sigmoid_score"])

    if not math.isfinite(logit):
        raise ValueError(f"Invalid logit: {key}")

    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"Invalid sigmoid score: {key}")

    if not math.isclose(
        sigmoid(logit),
        score,
        rel_tol=1e-5,
        abs_tol=1e-7
    ):
        raise ValueError(f"Inconsistent scores: {key}")

    scores[key] = {
        "drug_name": row["drug_name"],
        "logit": logit,
        "sigmoid": score,
        "status": row["indication_status"],
    }

status_counts = Counter(
    row["status"] for row in scores.values()
)

print("===== INPUT PREDICTIONS =====")
print("Model:", model_name)
print("Disease ID:", disease_id)
print("Unique drugs:", len(scores))
print("Indication statuses:", dict(status_counts))


# ============================================================
# 4. Eligibility filtering
# ============================================================

if args.protocol == "exclude_known":

    valid_statuses = {
        "train",
        "validation",
        "test",
        "unobserved",
    }

    unexpected = set(status_counts) - valid_statuses

    if unexpected:
        raise ValueError(
            "Cannot exclude known indications without "
            f"verified split statuses: {unexpected}"
        )

eligible_scores = {
    key: row
    for key, row in scores.items()
    if not (
        args.protocol == "exclude_known"
        and row["status"] in {"train", "validation"}
    )
}

if not eligible_scores:
    raise ValueError("No eligible drug predictions")

eligible_keys = set(eligible_scores)

print("\n===== ELIGIBILITY FILTER =====")
print("Protocol:", args.protocol)
print("Eligible drugs:", len(eligible_scores))
print("Excluded drugs:", len(scores) - len(eligible_scores))


# ============================================================
# 5. Load drug-protein mapping
# ============================================================

mapping_rows = read_csv(args.mapping)

protein_to_drugs = defaultdict(set)
protein_names = defaultdict(set)

for row in mapping_rows:

    if row["relation"] != "drug_protein" or row["display_relation"] != "target":
        raise ValueError("Expected target-only drug_protein mapping")

    p = protein_key(row)
    d = drug_key(row)

    protein_to_drugs[p].add(d)
    protein_names[p].add(row["protein_name"])

mapping_drugs = {
    drug
    for drugs in protein_to_drugs.values()
    for drug in drugs
}

unique_pairs = sum(
    len(drugs)
    for drugs in protein_to_drugs.values()
)

print("\n===== MAPPING =====")
print("Input records:", len(mapping_rows))
print("Unique drug-protein pairs:", unique_pairs)
print("Unique proteins:", len(protein_to_drugs))
print("Unique mapped drugs:", len(mapping_drugs))

print(
    "Mapped drugs with eligible scores:",
    len(mapping_drugs & eligible_keys)
)

print(
    "Mapped drugs without predictions:",
    len(mapping_drugs - set(scores))
)


# ============================================================
# 6. Background distribution
# ============================================================

background = sorted(
    row["logit"]
    for row in eligible_scores.values()
)


def empirical_cdf(value):

    rank = bisect.bisect_right(background, value)

    return rank / (len(background) + 1)


# ============================================================
# 7. Protein-level aggregation
# ============================================================

results = []

for protein in sorted(protein_to_drugs):

    all_drugs = protein_to_drugs[protein]

    scored_drugs = sorted(
        all_drugs & eligible_keys
    )

    degree_total = len(all_drugs)
    degree_scored = len(scored_drugs)

    result = {
        "protein_source": protein[0],
        "protein_id": protein[1],
        "protein_name": "|".join(
            sorted(protein_names[protein])
        ),
        "disease_id": disease_id,
        "model": model_name,
        "protocol": args.protocol,
        "degree_total": degree_total,
        "degree_scored": degree_scored,
        "coverage": degree_scored / degree_total,
        "max_logit": "",
        "mean_logit": "",
        "max_sigmoid": "",
        "mean_sigmoid": "",
        "top3_mean_sigmoid": "",
        "adjusted_max": "",
        "best_drug_source": "",
        "best_drug_id": "",
        "best_drug_name": "",
    }

    # Missing predictions remain missing, not zero.
    if degree_scored == 0:
        results.append(result)
        continue

    logits = [
        eligible_scores[d]["logit"]
        for d in scored_drugs
    ]

    sigmoid_scores = [
        eligible_scores[d]["sigmoid"]
        for d in scored_drugs
    ]

    best_drug = max(
        scored_drugs,
        key=lambda d: eligible_scores[d]["logit"]
    )

    max_logit = max(logits)

    top3 = sorted(
        sigmoid_scores,
        reverse=True
    )[:3]

    result.update({
        "max_logit": max_logit,
        "mean_logit": statistics.mean(logits),
        "max_sigmoid": max(sigmoid_scores),
        "mean_sigmoid": statistics.mean(sigmoid_scores),
        "top3_mean_sigmoid": statistics.mean(top3),
        "adjusted_max": (
            empirical_cdf(max_logit) ** degree_scored
        ),
        "best_drug_source": best_drug[0],
        "best_drug_id": best_drug[1],
        "best_drug_name": (
            eligible_scores[best_drug]["drug_name"]
        ),
    })

    results.append(result)


# ============================================================
# 8. Integrity checks
# ============================================================

covered = [
    row for row in results
    if row["degree_scored"] > 0
]

for row in covered:

    assert row["degree_scored"] <= row["degree_total"]

    assert 0 < row["coverage"] <= 1

    assert math.isclose(
        sigmoid(row["max_logit"]),
        row["max_sigmoid"],
        rel_tol=1e-5,
        abs_tol=1e-7
    )

    assert (
        row["mean_sigmoid"]
        <= row["top3_mean_sigmoid"] + 1e-12
    )

    assert (
        row["top3_mean_sigmoid"]
        <= row["max_sigmoid"] + 1e-12
    )

    assert 0 <= row["adjusted_max"] <= 1

    if row["degree_scored"] == 1:

        assert math.isclose(
            row["max_sigmoid"],
            row["mean_sigmoid"]
        )

        assert math.isclose(
            row["max_sigmoid"],
            row["top3_mean_sigmoid"]
        )

assert len(results) == len(protein_to_drugs)

assert sum(
    row["degree_total"] for row in results
) == unique_pairs


# ============================================================
# 9. Save protein predictions
# ============================================================

args.output.parent.mkdir(
    parents=True,
    exist_ok=True
)

with args.output.open("w", encoding="utf-8", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(results[0])
    )

    writer.writeheader()
    writer.writerows(results)


# ============================================================
# 10. Summary statistics
# ============================================================

summary = {
    "model": model_name,
    "disease_id": disease_id,
    "protocol": args.protocol,
    "score_file": str(args.scores),
    "mapping_file": str(args.mapping),
    "input_drugs": len(scores),
    "eligible_drugs": len(eligible_scores),
    "mapping_pairs": unique_pairs,
    "mapped_proteins": len(results),
    "covered_proteins": len(covered),
    "uncovered_proteins": len(results) - len(covered),
    "protein_coverage": len(covered) / len(results),
    "scored_drug_protein_pairs": sum(
        row["degree_scored"]
        for row in results
    ),
    "background_drugs": len(background),
    "adjusted_max_method": (
        "Smoothed empirical CDF raised to scored degree; "
        "experimental iid-null correction"
    ),
}

summary_path = args.output.with_suffix(".summary.json")

with summary_path.open("w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("\n===== FINAL SUMMARY =====")
print(json.dumps(summary, indent=2))


# ============================================================
# 11. Inspect top-ranked proteins
# ============================================================

for metric in [
    "max_sigmoid",
    "mean_sigmoid",
    "top3_mean_sigmoid",
    "adjusted_max",
]:

    print(f"\n===== TOP 10: {metric} =====")

    ranked = sorted(
        covered,
        key=lambda row: row[metric],
        reverse=True
    )

    for row in ranked[:10]:

        print(
            f"{row['protein_name']:20s} "
            f"score={row[metric]:.6f} "
            f"degree={row['degree_scored']:3d} "
            f"best_drug={row['best_drug_name']}"
        )

print("\nPredictions saved:", args.output)
print("Summary saved:", summary_path)

if model_name == "synthetic":
    print("\nWARNING: Synthetic predictions only.")

print("\n===== ALL INTEGRITY CHECKS PASSED =====")
