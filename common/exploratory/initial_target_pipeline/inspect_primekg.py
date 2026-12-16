"""Recovered initial exploratory pipeline; superseded for scientific evaluation by P0-P11.
See README.md for provenance and limitations.
"""
import csv
import argparse
import statistics
from pathlib import Path
from collections import Counter, defaultdict

parser = argparse.ArgumentParser(description="Inspect raw PrimeKG and extract Parkinson and drug-protein edges")
parser.add_argument("--kg", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
KG, OUT = args.kg, args.out

OUT.mkdir(parents=True, exist_ok=True)

relations = Counter()
relation_semantics = Counter()
nodes = defaultdict(set)

drug_protein = set()
parkinson_edges = set()
parkinson_drug = set()
parkinson_protein = set()

protein_names = defaultdict(set)
drug_names = defaultdict(set)

n_rows = 0

def is_parkinson(node):
    return (
        node[0] == "disease"
        and node[2].strip().lower() == "parkinson disease"
        and "5180" in node[1].split("_")
        and node[3] in {"MONDO", "MONDO_grouped"}
    )
print("===== SCANNING PRIMEKG =====")

with KG.open(encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):

        n_rows += 1

        rel = row["relation"]
        display = row["display_relation"]

        x = (
            row["x_type"],
            row["x_id"],
            row["x_name"],
            row["x_source"],
            row["x_index"]
        )

        y = (
            row["y_type"],
            row["y_id"],
            row["y_name"],
            row["y_source"],
            row["y_index"]
        )

        relations[rel] += 1

        relation_semantics[
            (rel, display, x[0], y[0])
        ] += 1

        for node in (x, y):
            nodes[node[0]].add(node[4])

            if node[0] == "drug":
                drug_names[(node[3], node[1])].add(node[2])

            elif node[0] == "gene/protein":
                protein_names[(node[3], node[1])].add(node[2])

        types = {x[0], y[0]}

        if types == {"drug", "gene/protein"}:

            drug, protein = (
                (x, y) if x[0] == "drug" else (y, x)
            )

            drug_protein.add((
                drug[1], drug[2], drug[3], drug[4],
                protein[1], protein[2], protein[3], protein[4],
                rel, display
            ))

        if is_parkinson(x) or is_parkinson(y):

            disease, other = (
                (x, y) if is_parkinson(x) else (y, x)
            )

            parkinson_edges.add((
                disease[1], disease[2], disease[4],
                other[0], other[1], other[2],
                other[3], other[4],
                rel, display
            ))

            if other[0] == "drug":
                parkinson_drug.add((
                    other[1], other[2], other[3],
                    other[4], rel, display
                ))

            elif other[0] == "gene/protein":
                parkinson_protein.add((
                    other[1], other[2], other[3],
                    other[4], rel, display
                ))

        if n_rows % 1000000 == 0:
            print(f"Processed {n_rows:,} rows", flush=True)

print("\n===== GRAPH SUMMARY =====")
print("Total rows:", n_rows)

for node_type, ids in sorted(nodes.items()):
    print(f"{node_type}: {len(ids):,}")

print("\n===== RELATION COUNTS =====")

for rel, count in relations.most_common():
    print(rel, count)

print("\n===== DRUG-PROTEIN RELATION SEMANTICS =====")

for key, count in sorted(relation_semantics.items()):
    if {key[2], key[3]} == {"drug", "gene/protein"}:
        print(key, count)

print("\n===== DRUG-PROTEIN COVERAGE =====")

drug_ids = {(r[2], r[0]) for r in drug_protein}
protein_ids = {(r[6], r[4]) for r in drug_protein}

print("Unique association records:", len(drug_protein))
print("Unique drugs:", len(drug_ids))
print("Unique proteins:", len(protein_ids))

protein_to_drugs = defaultdict(set)

for r in drug_protein:
    protein_to_drugs[(r[6], r[4])].add((r[2], r[0]))

degrees = [len(v) for v in protein_to_drugs.values()]

if degrees:
    print("Minimum drugs per protein:", min(degrees))
    print("Median drugs per protein:", statistics.median(degrees))
    print("Mean drugs per protein:", statistics.mean(degrees))
    print("Maximum drugs per protein:", max(degrees))

print("\n===== PARKINSON ROOT NODE =====")
print("Connected edge records:", len(parkinson_edges))

for item in sorted({r[:3] for r in parkinson_edges}):
    print("Disease ID, name, raw index:", item)

print("\n===== PARKINSON RELATION COUNTS =====")

for key, count in Counter(
    (r[3], r[8], r[9]) for r in parkinson_edges
).most_common():
    print(key, count)

print("\n===== PARKINSON DRUG ASSOCIATIONS =====")

for r in sorted(parkinson_drug):
    print(r)

print("\n===== PARKINSON PROTEIN ASSOCIATIONS =====")
print("Association records:", len(parkinson_protein))

for r in sorted(parkinson_protein)[:30]:
    print(r)

print("\n===== KNOWN INDICATION TARGET BASELINE =====")

indicated_drugs = {
    (r[2], r[0])
    for r in parkinson_drug
    if r[4] == "indication"
}

candidate_proteins = {
    (r[6], r[4], r[5])
    for r in drug_protein
    if (r[2], r[0]) in indicated_drugs
}

print("Known indicated drugs:", len(indicated_drugs))
print("Associated protein records:", len(candidate_proteins))

print("\n===== TOP 20 PROTEINS BY DRUG DEGREE =====")

for protein, drugs in sorted(
    protein_to_drugs.items(),
    key=lambda item: (-len(item[1]), item[0])
)[:20]:
    print(
        protein,
        sorted(protein_names[protein]),
        len(drugs)
    )

def save_csv(name, header, rows):
    path = OUT / name
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(sorted(rows))
    print(path, "rows:", len(rows))

print("\n===== SAVING EXTRACTED DATA =====")

save_csv(
    "drug_protein.csv",
    [
        "drug_id", "drug_name", "drug_source", "drug_raw_index",
        "protein_id", "protein_name", "protein_source",
        "protein_raw_index", "relation", "display_relation"
    ],
    drug_protein
)

save_csv(
    "parkinson_edges.csv",
    [
        "disease_id", "disease_name", "disease_raw_index",
        "neighbor_type", "neighbor_id", "neighbor_name",
        "neighbor_source", "neighbor_raw_index",
        "relation", "display_relation"
    ],
    parkinson_edges
)

save_csv(
    "parkinson_drugs.csv",
    [
        "drug_id", "drug_name", "drug_source",
        "drug_raw_index", "relation", "display_relation"
    ],
    parkinson_drug
)

save_csv(
    "parkinson_proteins.csv",
    [
        "protein_id", "protein_name", "protein_source",
        "protein_raw_index", "relation", "display_relation"
    ],
    parkinson_protein
)

save_csv(
    "known_indication_candidate_proteins.csv",
    ["protein_source", "protein_id", "protein_name"],
    candidate_proteins
)

save_csv(
    "relation_inventory.csv",
    ["relation", "display_relation", "x_type", "y_type", "count"],
    [(*key, count) for key, count in relation_semantics.items()]
)

print("\n===== INVESTIGATION COMPLETE =====")
