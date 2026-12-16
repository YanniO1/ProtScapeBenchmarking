"""Recovered initial exploratory pipeline; superseded for scientific evaluation by P0-P11.
See README.md for provenance and limitations.
"""

import csv
import argparse
import json
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations

parser = argparse.ArgumentParser(description="Exploratory same-orientation duplicate and cross-relation audit")
parser.add_argument("--kg", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
KG, OUT = args.kg, args.out
OUT.mkdir(parents=True, exist_ok=True)

RELATIONS = {
    "drug_protein",
    "indication",
    "contraindication",
    "off-label use",
}

DD_RELATIONS = {
    "indication",
    "contraindication",
    "off-label use",
}

PARKINSON_ID = (
    "11764_11658_13625_8199_14604_11613_"
    "14233_11562_8200_14796_17279_5180_"
    "6966_828_10796_10360_11737_13167"
)

first_orientation = {}
raw_counts = Counter()
retained_counts = Counter()
edge_counts = defaultdict(Counter)
edge_annotations = defaultdict(set)

print("Scanning raw PrimeKG...", flush=True)

with KG.open(encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):

        rel = row["relation"]

        if rel not in RELATIONS:
            continue

        raw_counts[rel] += 1

        # Reproduce the heterogeneous orientation
        # selection used in TxGNN preprocessing.
        first_orientation.setdefault(rel, row["x_type"])

        if row["x_type"] != first_orientation[rel]:
            continue

        retained_counts[rel] += 1

        x = (row["x_type"], row["x_id"])
        y = (row["y_type"], row["y_id"])

        key = (x, y)

        edge_counts[rel][key] += 1

        edge_annotations[(rel, key)].add(
            row["display_relation"]
        )

print("\n===== DUPLICATE EDGE AUDIT =====")

summary = {}

for rel in sorted(RELATIONS):

    counts = edge_counts[rel]

    duplicates = {
        key: n
        for key, n in counts.items()
        if n > 1
    }

    excess = sum(n - 1 for n in duplicates.values())

    summary[rel] = {
        "raw_records": raw_counts[rel],
        "canonical_orientation": first_orientation.get(rel),
        "retained_records": retained_counts[rel],
        "unique_edges": len(counts),
        "duplicate_edge_groups": len(duplicates),
        "excess_duplicate_records": excess,
        "maximum_multiplicity": max(
            counts.values(), default=0
        ),
    }

    print(f"\n{rel}")
    print(json.dumps(summary[rel], indent=2))

    print("Example duplicates:")

    for key, n in sorted(
        duplicates.items(),
        key=lambda item: item[1],
        reverse=True
    )[:5]:

        print(
            key,
            "copies =", n,
            "annotations =",
            sorted(edge_annotations[(rel, key)])
        )


def canonical_drug_disease_pair(edge):

    x, y = edge

    if x[0] == "drug" and y[0] == "disease":
        return x[1], y[1]

    if y[0] == "drug" and x[0] == "disease":
        return y[1], x[1]

    raise ValueError(f"Unexpected endpoints: {edge}")


dd_pairs = {
    rel: {
        canonical_drug_disease_pair(edge)
        for edge in edge_counts[rel]
    }
    for rel in DD_RELATIONS
}

print("\n===== CROSS-RELATION OVERLAP =====")

cross_relation_summary = []

for rel_a, rel_b in combinations(
    sorted(DD_RELATIONS), 2
):

    overlap = dd_pairs[rel_a] & dd_pairs[rel_b]

    parkinson_overlap = {
        (drug, disease)
        for drug, disease in overlap
        if disease == PARKINSON_ID
    }

    result = {
        "relation_a": rel_a,
        "relation_b": rel_b,
        "shared_pairs": len(overlap),
        "parkinson_shared_pairs": len(parkinson_overlap),
        "parkinson_drug_ids": sorted(
            drug for drug, _ in parkinson_overlap
        ),
    }

    cross_relation_summary.append(result)

    print(json.dumps(result, indent=2))

print("\n===== PARKINSON RELATION COUNTS =====")

parkinson_summary = {}

for rel in sorted(DD_RELATIONS):

    pairs = {
        (drug, disease)
        for drug, disease in dd_pairs[rel]
        if disease == PARKINSON_ID
    }

    parkinson_summary[rel] = len(pairs)

    print(f"{rel}: {len(pairs)} unique drugs")

with (OUT / "duplicate_edges.csv").open("w", encoding="utf-8", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "relation",
        "x_type",
        "x_id",
        "y_type",
        "y_id",
        "multiplicity",
        "display_relations",
    ])

    for rel in sorted(RELATIONS):

        for key, n in edge_counts[rel].items():

            if n <= 1:
                continue

            x, y = key

            writer.writerow([
                rel,
                x[0],
                x[1],
                y[0],
                y[1],
                n,
                ";".join(
                    sorted(edge_annotations[(rel, key)])
                ),
            ])

final_summary = {
    "duplicate_audit": summary,
    "cross_relation_overlap": cross_relation_summary,
    "parkinson_relation_counts": parkinson_summary,
}

with (OUT / "audit_summary.json").open("w", encoding="utf-8") as f:
    json.dump(final_summary, f, indent=2)

print("\n===== RESULTS SAVED =====")
print(OUT)

print("\n===== INVESTIGATION COMPLETE =====")
