"""Which disease-id space did CellAwareGNN work in?

The article reports 1,169 test diseases with 2.8 +/- 3.2 indications each.
PrimeKG stores disease nodes under two sources, MONDO (plain ids) and
MONDO_grouped (underscore-concatenated fused ids), and the choice changes the
number of disease nodes a lot: fusing ids merges many rare-disease variants
into one node. Their split sends 30% of each disease's edges to test with a
minimum of one, so every disease carrying at least one indication appears in
the test set. "1,169 test diseases" is therefore the count of diseases with at
least one indication edge, in whichever space they used.

This counts on the FULL indication list, not on our protein-covered subset:
their model needs no protein annotation, so restricting would compare the wrong
thing. Nothing here is trained.
"""

import pickle
import random
import statistics as st
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[4])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

COV = f"{_BASE}/coverage/coverage.pkl"
TARGET_DISEASES = 1169
TARGET_MEAN = 2.8
TARGET_SD = 3.2


def split_counts(by_dis, seed=1):
    """CellAwareGNN split: 30% of each disease's edges to test, at least one."""
    rng = random.Random(seed)
    test_per_dis = []
    for key, edges in sorted(by_dis.items()):
        n = len(edges)
        k = max(1, int(round(0.3 * n)))
        test_per_dis.append(k)
    return test_per_dis


def main():
    with open(COV, "rb") as f:
        cov = pickle.load(f)

    ind = [(d, tuple(k)) for d, k in cov["indications"]]
    print(f"indication edges in coverage.pkl: {len(ind):,}")
    print(f"(PrimeKG holds 9,388 after removing the duplicated reverse edges)")
    print()

    sources = sorted({k[0] for _, k in ind})
    print(f"disease-id sources present: {sources}")
    print()

    rows = []
    for space in sources + ["both"]:
        sel = [(d, k) for d, k in ind if space == "both" or k[0] == space]
        by_dis = {}
        for d, k in sel:
            by_dis.setdefault(k, []).append(d)
        if not by_dis:
            continue
        per_dis = [len(v) for v in by_dis.values()]
        test_k = split_counts(by_dis)
        rows.append((
            space,
            len(sel),                       # indication edges
            len(by_dis),                    # diseases with >=1 indication
            st.mean(per_dis),
            st.stdev(per_dis) if len(per_dis) > 1 else 0.0,
            sum(test_k),                    # test edges
            st.mean(test_k),
            st.stdev(test_k) if len(test_k) > 1 else 0.0,
        ))

    hdr = (f"{'espace':<16}{'arêtes':>9}{'maladies':>10}"
           f"{'ind/mal':>18}{'test':>8}{'test/mal':>18}")
    print(hdr)
    print("-" * len(hdr))
    for (sp, ne, nd, m, s, nt, tm, ts) in rows:
        print(f"{sp:<16}{ne:>9,}{nd:>10,}"
              f"{f'{m:.1f} ± {s:.1f}':>18}{nt:>8,}{f'{tm:.1f} ± {ts:.1f}':>18}")

    print()
    print(f"cible de l'article: {TARGET_DISEASES:,} maladies de test, "
          f"{TARGET_MEAN} ± {TARGET_SD} indications chacune")
    print()
    best = min(rows, key=lambda r: abs(r[2] - TARGET_DISEASES))
    for (sp, ne, nd, m, s, nt, tm, ts) in rows:
        gap = 100 * (nd - TARGET_DISEASES) / TARGET_DISEASES
        mark = "  <-- le plus proche" if sp == best[0] else ""
        print(f"{sp:<16} {nd:>6,} maladies, écart {gap:+6.1f}%{mark}")


if __name__ == "__main__":
    main()
