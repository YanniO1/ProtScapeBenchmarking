"""Recovered initial exploratory pipeline; superseded for scientific evaluation by P0-P11.
See README.md for provenance and limitations.
"""
import csv
import argparse
from pathlib import Path
from collections import Counter

parser = argparse.ArgumentParser(description="List candidate Parkinson disease nodes in raw PrimeKG")
parser.add_argument("--kg", type=Path, required=True)
KG = parser.parse_args().kg

candidates = Counter()
sources = Counter()

print("Scanning PrimeKG...", flush=True)

with KG.open(encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        for side in ("x", "y"):

            if row[f"{side}_type"] != "disease":
                continue

            node_id = row[f"{side}_id"]
            name = row[f"{side}_name"]
            source = row[f"{side}_source"]
            index = row[f"{side}_index"]

            sources[source] += 1

            if (
                "parkinson" in name.lower()
                or "5180" in node_id
            ):
                candidates[
                    (node_id, name, source, index)
                ] += 1

print("\n===== DISEASE SOURCES =====")

for source, count in sources.most_common():
    print(source, count)

print("\n===== PARKINSON CANDIDATES =====")

for node, count in candidates.most_common():
    print(
        f"ID={node[0]} | "
        f"Name={node[1]} | "
        f"Source={node[2]} | "
        f"Raw index={node[3]} | "
        f"Occurrences={count}"
    )

print("\nUnique candidates:", len(candidates))