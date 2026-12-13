"""Inspect ProtScape mappings.pkl + PrimeKG kg.csv schemas.

Memory-safe: streams the CSV row by row instead of loading it with pandas,
so it runs on a Kuma login node (1 core / 8 GB).

Usage:  python -I inspect_schema.py
"""

import csv
import os
import pickle
import sys
from collections import Counter
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[4])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

EMB_DIR = f"{_BASE}/Protscape_release_final/embeddings/s2gae_att_k1_fixed_do04_uni5e6"
MAP = os.path.join(EMB_DIR, "mappings.pkl")
KG = f"{_BASE}/primekg/kg.csv"

# Relations we care about for the drug-disease task.
WANTED = {"drug_protein", "disease_protein", "indication", "contraindication"}


def describe(obj, name="root", depth=0, maxdepth=2):
    pad = "  " * depth
    tname = type(obj).__name__
    if isinstance(obj, dict):
        print(f"{pad}{name}: dict, {len(obj)} entries")
        if depth < maxdepth:
            for i, (k, v) in enumerate(obj.items()):
                if i >= 6:
                    print(f"{pad}  ... and {len(obj) - 6} more keys")
                    break
                describe(v, repr(k), depth + 1, maxdepth)
    elif isinstance(obj, (list, tuple, set)):
        sample = list(obj)[:4]
        print(f"{pad}{name}: {tname}, len {len(obj)}, sample {sample!r}"[:200])
    else:
        print(f"{pad}{name}: {tname} = {repr(obj)[:100]}")


def inspect_mappings():
    print("=" * 72)
    print("MAPPINGS.PKL")
    print("=" * 72)
    if not os.path.exists(MAP):
        print(f"MISSING: {MAP}")
        return
    with open(MAP, "rb") as f:
        m = pickle.load(f)
    describe(m)

    # If it is a dict of dicts, show a few real keys from each sub-dict so we
    # can see the identifier format (Entrez? Ensembl? UniProt? symbol?).
    if isinstance(m, dict):
        print("\n--- identifier formats ---")
        for k, v in m.items():
            if isinstance(v, dict) and v:
                keys = list(v.keys())[:8]
                vals = [v[kk] for kk in keys[:3]]
                print(f"{k}: {len(v)} entries")
                print(f"    keys   -> {keys!r}"[:200])
                print(f"    values -> {vals!r}"[:200])
            elif isinstance(v, (list, tuple)) and v:
                print(f"{k}: {type(v).__name__} len {len(v)}, first -> {list(v)[:8]!r}"[:200])


def inspect_kg():
    print()
    print("=" * 72)
    print("PRIMEKG kg.csv")
    print("=" * 72)
    if not os.path.exists(KG):
        print(f"MISSING: {KG}  (download it first)")
        return

    size_gb = os.path.getsize(KG) / 1e9
    print(f"file size: {size_gb:.2f} GB")

    rel = Counter()
    xtype = Counter()
    samples = {}
    n = 0

    csv.field_size_limit(10**7)
    with open(KG, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        print(f"columns: {reader.fieldnames}")
        for row in reader:
            n += 1
            r = row.get("relation", "?")
            rel[r] += 1
            xtype[row.get("x_type", "?")] += 1
            if r in WANTED and len(samples.setdefault(r, [])) < 2:
                samples[r].append(row)

    print(f"\ntotal edges: {n:,}")

    print("\n--- node types (x_type) ---")
    for t, c in xtype.most_common():
        print(f"{c:>10,}  {t}")

    print("\n--- relations ---")
    for r, c in rel.most_common():
        mark = " <<<" if r in WANTED else ""
        print(f"{c:>10,}  {r}{mark}")

    print("\n--- sample rows for the relations we need ---")
    for r in sorted(samples):
        print(f"\n[{r}]")
        for row in samples[r]:
            for col in ("x_type", "x_id", "x_name", "x_source",
                        "y_type", "y_id", "y_name", "y_source"):
                if col in row:
                    print(f"    {col:>10} = {row[col]!r}")
            print("    ---")


if __name__ == "__main__":
    inspect_mappings()
    inspect_kg()
    print("\ndone.")
