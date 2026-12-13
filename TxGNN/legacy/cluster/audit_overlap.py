"""Measures how many test set edges ALSO appear in train or valid.

A sound split has zero overlap. The identifiers are read as strings (dtype=str)
and a possible trailing '.0' is removed, so that '10' and '10.0' denote the same
node: that is the trap which convert2str fixes on the test side in the
repository, and we want to know whether it is fixed on the train side.

Usage: python audit_overlap.py SPLIT_FOLDER [FOLDER ...]
"""

import sys

import pandas as pd

DD = {"contraindication", "indication", "off-label use",
      "rev_contraindication", "rev_indication", "rev_off-label use"}


def load(path):
    d = pd.read_csv(path, usecols=["x_id", "y_id", "relation"], dtype=str)
    for c in ("x_id", "y_id"):
        d[c] = d[c].str.replace(r"\.0$", "", regex=True)
    d["key"] = d["x_id"] + "|" + d["y_id"] + "|" + d["relation"]
    return d


def audit(folder):
    folder = folder.rstrip("/") + "/"
    train, valid, test = (load(folder + n + ".csv") for n in ("train", "valid", "test"))
    seen_keys = pd.Index(pd.concat([train["key"], valid["key"]], ignore_index=True))
    test["seen"] = test["key"].isin(seen_keys)

    print("=" * 78)
    print(folder)
    print(f"train {len(train):>10,}   valid {len(valid):>9,}   test {len(test):>10,}")
    n_seen = int(test["seen"].sum())
    print(f"test edges already present in train/valid: {n_seen:,} "
          f"out of {len(test):,}  ({100.0 * n_seen / len(test):.1f} %)")

    g = test.groupby("relation")["seen"].agg(n="size", vues="sum")
    g["part_%"] = (100.0 * g["vues"] / g["n"]).round(1)
    g["dd"] = ["yes" if r in DD else "" for r in g.index]
    print(g.sort_values("n", ascending=False).to_string())

    dd = test[test["relation"].isin(DD)]
    if len(dd):
        print(f"\nDRUG-DISEASE RELATIONS (the ones the AUPRC measures): "
              f"{int(dd['seen'].sum()):,} out of {len(dd):,} "
              f"({100.0 * dd['seen'].mean():.1f} %) of test are also in train/valid")


if __name__ == "__main__":
    for f in sys.argv[1:]:
        audit(f)
