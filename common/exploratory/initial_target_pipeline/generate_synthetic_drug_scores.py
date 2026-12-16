"""Recovered initial exploratory pipeline; superseded for scientific evaluation by P0-P11.
See README.md for provenance and limitations.
"""

import csv
import math
import argparse
import random

from pathlib import Path


parser = argparse.ArgumentParser(description="Generate synthetic scores for pipeline validation only")
parser.add_argument("--mapping", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--strict-snapshot", action="store_true")
args = parser.parse_args()
MAPPING, OUT = args.mapping, args.out
OUT.mkdir(parents=True, exist_ok=True)

PARKINSON_ID = (
    "11764_11658_13625_8199_14604_11613_"
    "14233_11562_8200_14796_17279_5180_"
    "6966_828_10796_10360_11737_13167"
)

SEED = args.seed

rng = random.Random(SEED)


# ============================================================
# Load unique drug identifiers
# ============================================================

drugs = {}

with MAPPING.open(encoding="utf-8", newline="") as f:

    for row in csv.DictReader(f):

        key = (
            row["drug_source"],
            row["drug_id"]
        )

        drugs[key] = row["drug_name"]

if args.strict_snapshot:
    assert len(drugs) == 5690
if not drugs:
    raise ValueError("Empty mapping")


# ============================================================
# Generate synthetic scores
# ============================================================

rows = []

for drug in sorted(drugs):

    logit = rng.gauss(0, 1)

    sigmoid_score = 1 / (
        1 + math.exp(-logit)
    )

    rows.append({
        "drug_source": drug[0],
        "drug_id": drug[1],
        "drug_name": drugs[drug],
        "disease_id": PARKINSON_ID,
        "relation": "indication",
        "raw_logit": logit,
        "sigmoid_score": sigmoid_score,
        "indication_status": "unknown",
        "model": "synthetic",
        "synthetic_seed": SEED,
    })


# ============================================================
# Save standardized predictions
# ============================================================

output = OUT / "parkinson_drug_scores.csv"

with output.open("w", encoding="utf-8", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0])
    )

    writer.writeheader()
    writer.writerows(rows)


print("===== SYNTHETIC DRUG SCORES =====")

print("Disease: Parkinson disease")
print("Unique drugs:", len(rows))
print("Seed:", SEED)

print(
    "Minimum sigmoid score:",
    min(row["sigmoid_score"] for row in rows)
)

print(
    "Maximum sigmoid score:",
    max(row["sigmoid_score"] for row in rows)
)

print("\nFirst five predictions:")

for row in rows[:5]:

    print(
        row["drug_id"],
        row["drug_name"],
        round(row["raw_logit"], 4),
        round(row["sigmoid_score"], 4)
    )

print("\nSaved:", output)

print(
    "\nWARNING: Synthetic scores only. "
    "These are not TxGNN predictions."
)

print("\n===== COMPLETE =====")
