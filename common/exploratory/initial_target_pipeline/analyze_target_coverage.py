"""Recovered initial exploratory pipeline; superseded for scientific evaluation by P0-P11.
See README.md for provenance and limitations.
"""

import csv
import json
import argparse
import statistics

from pathlib import Path
from collections import defaultdict, Counter


# ============================================================
# 1. Paths
# ============================================================

parser = argparse.ArgumentParser(description="Audit target coverage in extracted raw PrimeKG")
parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--strict-snapshot", action="store_true", help="Require the original graph record counts")
args = parser.parse_args()
DATA, OUT = args.input, args.out

OUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Helper functions
# ============================================================

def read_csv(filename):
    with (DATA / filename).open(
        encoding="utf-8", newline=""
    ) as f:
        return list(csv.DictReader(f))


def write_csv(filename, rows, fields):
    with (OUT / filename).open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {filename}: {len(rows)} rows")


def drug_key(row):
    return row["drug_source"], row["drug_id"]


def protein_key(row):
    return row["protein_source"], row["protein_id"]


def percentage(numerator, denominator):
    return (
        100 * numerator / denominator
        if denominator else 0.0
    )


def degree_summary(degrees):
    values = list(degrees.values())

    if not values:
        return {}

    return {
        "min": min(values),
        "median": statistics.median(values),
        "mean": statistics.mean(values),
        "max": max(values),
    }


# ============================================================
# 3. Load extracted datasets
# ============================================================

all_edges = read_csv("drug_protein.csv")

pd_drugs = read_csv("parkinson_drugs.csv")

pd_proteins = read_csv("parkinson_proteins.csv")

previous_candidates = read_csv(
    "known_indication_candidate_proteins.csv"
)

if args.strict_snapshot:
    assert len(all_edges) == 25653
    assert len(pd_drugs) == 72
    assert len(pd_proteins) == 104

target_edges = [
    row for row in all_edges
    if row["relation"] == "drug_protein"
    and row["display_relation"] == "target"
]

if args.strict_snapshot:
    assert len(target_edges) == 16380
if not target_edges or not pd_drugs or not pd_proteins:
    raise ValueError("Expected target edges and Parkinson drug/protein associations")

indicated_drugs = {
    drug_key(row)
    for row in pd_drugs
    if row["relation"] == "indication"
}

direct_pd_proteins = {
    protein_key(row)
    for row in pd_proteins
}

if args.strict_snapshot:
    assert len(indicated_drugs) == 27
if not indicated_drugs:
    raise ValueError("No Parkinson indication edges")


# ============================================================
# 4. Build identifier-based mappings
# ============================================================

def build_mapping(edges):

    drug_to_proteins = defaultdict(set)
    protein_to_drugs = defaultdict(set)

    for row in edges:

        d = drug_key(row)
        p = protein_key(row)

        drug_to_proteins[d].add(p)
        protein_to_drugs[p].add(d)

    return drug_to_proteins, protein_to_drugs


all_d2p, all_p2d = build_mapping(all_edges)

target_d2p, target_p2d = build_mapping(target_edges)

protein_names = defaultdict(set)
drug_names = defaultdict(set)

for row in all_edges:

    protein_names[protein_key(row)].add(
        row["protein_name"]
    )

    drug_names[drug_key(row)].add(
        row["drug_name"]
    )

for row in pd_proteins:

    protein_names[protein_key(row)].add(
        row["protein_name"]
    )

for row in pd_drugs:

    drug_names[drug_key(row)].add(
        row["drug_name"]
    )


def protein_name(key):
    return "|".join(sorted(protein_names[key]))


def drug_name(key):
    return "|".join(sorted(drug_names[key]))


# ============================================================
# 5. Global coverage
# ============================================================

print("\n===== GLOBAL COVERAGE =====")

global_summary = {}

for name, edges, d2p, p2d in [
    ("all_interactions", all_edges, all_d2p, all_p2d),
    ("target_only", target_edges, target_d2p, target_p2d),
]:

    degrees = {
        p: len(drugs)
        for p, drugs in p2d.items()
    }

    summary = {
        "association_records": len(edges),
        "unique_drug_protein_pairs": sum(
            len(proteins)
            for proteins in d2p.values()
        ),
        "unique_drugs": len(d2p),
        "unique_proteins": len(p2d),
        "protein_drug_degree": degree_summary(degrees),
    }

    global_summary[name] = summary

    print(f"\n{name}")
    print(json.dumps(summary, indent=2))


# ============================================================
# 6. Known Parkinson indication coverage
# ============================================================

pd_all_candidates = set()
pd_target_candidates = set()

for drug in indicated_drugs:

    pd_all_candidates.update(
        all_d2p.get(drug, set())
    )

    pd_target_candidates.update(
        target_d2p.get(drug, set())
    )

pd_all_covered = indicated_drugs & set(all_d2p)

pd_target_covered = indicated_drugs & set(target_d2p)

previous_candidate_keys = {
    protein_key(row)
    for row in previous_candidates
}

print("\n===== PARKINSON INDICATION COVERAGE =====")

print("Known indicated drugs:", len(indicated_drugs))

print(
    "Drugs with any protein interaction:",
    len(pd_all_covered)
)

print(
    "Drugs with target annotations:",
    len(pd_target_covered)
)

print(
    "Target annotation coverage (%):",
    round(
        percentage(
            len(pd_target_covered),
            len(indicated_drugs)
        ),
        2
    )
)

print(
    "Unique candidate proteins, all interactions:",
    len(pd_all_candidates)
)

print(
    "Unique candidate proteins, target only:",
    len(pd_target_candidates)
)

print(
    "Previous candidate extraction consistent:",
    pd_all_candidates == previous_candidate_keys
)

print("\n===== PER-DRUG TARGET COVERAGE =====")

drug_coverage_rows = []

for drug in sorted(indicated_drugs):

    all_count = len(all_d2p.get(drug, set()))

    target_count = len(
        target_d2p.get(drug, set())
    )

    print(
        f"{drug[1]:10s} "
        f"{drug_name(drug):25s} "
        f"all={all_count:3d} "
        f"target={target_count:3d}"
    )

    drug_coverage_rows.append({
        "drug_source": drug[0],
        "drug_id": drug[1],
        "drug_name": drug_name(drug),
        "all_interaction_proteins": all_count,
        "target_proteins": target_count,
    })


# ============================================================
# 7. Overlap with direct disease associations
# ============================================================

overlap_all = (
    direct_pd_proteins & pd_all_candidates
)

overlap_target = (
    direct_pd_proteins & pd_target_candidates
)

print("\n===== DIRECT DISEASE ASSOCIATION OVERLAP =====")

print(
    "Direct Parkinson-associated proteins:",
    len(direct_pd_proteins)
)

print(
    "Overlap with all-interaction candidates:",
    len(overlap_all)
)

print(
    "Overlap with target-only candidates:",
    len(overlap_target)
)

print(
    "Direct association coverage, target only (%):",
    round(
        percentage(
            len(overlap_target),
            len(direct_pd_proteins)
        ),
        2
    )
)

print("\nOverlapping target proteins:")

for protein in sorted(
    overlap_target,
    key=protein_name
):
    print(protein_name(protein), protein)


# ============================================================
# 8. Protein degree analysis
# ============================================================

degree_rows = []

for protein in sorted(all_p2d):

    all_drugs = all_p2d[protein]

    target_drugs = target_p2d.get(
        protein, set()
    )

    degree_rows.append({
        "protein_source": protein[0],
        "protein_id": protein[1],
        "protein_name": protein_name(protein),
        "degree_all": len(all_drugs),
        "degree_target": len(target_drugs),
        "degree_reduction": (
            len(all_drugs) - len(target_drugs)
        ),
        "known_pd_indicated_drugs_all": len(
            all_drugs & indicated_drugs
        ),
        "known_pd_indicated_drugs_target": len(
            target_drugs & indicated_drugs
        ),
    })

degree_rows.sort(
    key=lambda row: row["degree_target"],
    reverse=True
)

print("\n===== TOP 20 TARGET-ONLY PROTEINS =====")

for row in degree_rows[:20]:

    print(
        f"{row['protein_name']:20s} "
        f"all={row['degree_all']:4d} "
        f"target={row['degree_target']:4d}"
    )


# ============================================================
# 9. Parkinson candidate overlap table
# ============================================================

overlap_rows = []

protein_universe = (
    direct_pd_proteins | pd_all_candidates
)

for protein in sorted(protein_universe):

    overlap_rows.append({
        "protein_source": protein[0],
        "protein_id": protein[1],
        "protein_name": protein_name(protein),
        "direct_disease_association": int(
            protein in direct_pd_proteins
        ),
        "known_indication_all_interactions": int(
            protein in pd_all_candidates
        ),
        "known_indication_target_only": int(
            protein in pd_target_candidates
        ),
    })


# ============================================================
# 10. Save derived datasets
# ============================================================

print("\n===== SAVING RESULTS =====")

write_csv(
    "drug_protein_target_only.csv",
    target_edges,
    list(all_edges[0])
)

write_csv(
    "protein_target_degree.csv",
    degree_rows,
    list(degree_rows[0])
)

write_csv(
    "parkinson_drug_target_coverage.csv",
    drug_coverage_rows,
    list(drug_coverage_rows[0])
)

pd_target_edges = [
    row for row in target_edges
    if drug_key(row) in indicated_drugs
]

write_csv(
    "parkinson_indicated_drug_targets.csv",
    pd_target_edges,
    list(all_edges[0])
)

write_csv(
    "parkinson_target_overlap.csv",
    overlap_rows,
    list(overlap_rows[0])
)


# ============================================================
# 11. Reproducible summary
# ============================================================

summary = {
    "disease": {
        "name": "Parkinson disease",
        "mondo_root": "MONDO:0005180",
        "original_snapshot_raw_index": 28547,
        "original_snapshot_source": "MONDO_grouped",
    },
    "analysis_scope": (
        "Exploratory full-graph analysis; "
        "not a leakage-controlled predictive benchmark"
    ),
    "global_coverage": global_summary,
    "parkinson": {
        "known_indicated_drugs": len(indicated_drugs),
        "drugs_with_any_interaction": len(pd_all_covered),
        "drugs_with_target": len(pd_target_covered),
        "candidate_proteins_all": len(pd_all_candidates),
        "candidate_proteins_target": len(pd_target_candidates),
        "direct_disease_proteins": len(direct_pd_proteins),
        "overlap_all": len(overlap_all),
        "overlap_target": len(overlap_target),
        "previous_candidate_extraction_consistent": (
            pd_all_candidates == previous_candidate_keys
        ),
    },
}

with (OUT / "target_coverage_summary.json").open("w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("\n===== FINAL SUMMARY =====")
print(json.dumps(summary, indent=2))

print("\nOutput directory:", OUT)
print("\n===== INVESTIGATION COMPLETE =====")
