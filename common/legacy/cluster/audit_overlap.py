"""Mesure combien d'aretes du jeu de test figurent AUSSI dans train ou valid.

Un decoupage sain a un recouvrement nul. On lit les identifiants comme des
chaines (dtype=str) et on retire un eventuel '.0' final, pour que '10' et
'10.0' designent le meme noeud : c'est le piege que convert2str corrige du
cote test dans le depot, et dont on veut savoir s'il est corrige du cote train.

Usage : python audit_overlap.py DOSSIER_DE_DECOUPAGE [DOSSIER ...]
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
    print(f"aretes de test deja presentes dans train/valid : {n_seen:,} "
          f"sur {len(test):,}  ({100.0 * n_seen / len(test):.1f} %)")

    g = test.groupby("relation")["seen"].agg(n="size", vues="sum")
    g["part_%"] = (100.0 * g["vues"] / g["n"]).round(1)
    g["dd"] = ["oui" if r in DD else "" for r in g.index]
    print(g.sort_values("n", ascending=False).to_string())

    dd = test[test["relation"].isin(DD)]
    if len(dd):
        print(f"\nRELATIONS MEDICAMENT-MALADIE (celles que l'AUPRC mesure) : "
              f"{int(dd['seen'].sum()):,} sur {len(dd):,} "
              f"({100.0 * dd['seen'].mean():.1f} %) du test sont aussi dans train/valid")


if __name__ == "__main__":
    for f in sys.argv[1:]:
        audit(f)
