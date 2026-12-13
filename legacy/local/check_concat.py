"""Is a third of ProtScape's 1536 dims just the ProstT5 sequence embedding?

1536 = 512 + 1024, and the release ships a 1024-dim ProstT5 file. If ProtScape's
vectors are [learned 512 | ProstT5 1024], then comparing ProtScape against ESM-2
is partly comparing ProtScape against another sequence model's output, which
would weaken the whole contrast.

Test: for each candidate 1024-wide slice of the ProtScape gene matrix, measure
the cosine with that gene's ProstT5 vector, over the genes present in both.
A matched slice gives cosines near 1.0 for nearly every gene. The shuffled
control shows what chance looks like at this dimensionality.
"""

import pickle

import numpy as np

import baseline


def cos(A, B):
    a = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    b = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return (a * b).sum(axis=1)


def main():
    genes, X = baseline.build_gene_means()
    print(f"ProtScape: {X.shape[0]:,} genes x {X.shape[1]} dims")

    raw, col = baseline.read_seq_plk(baseline.PROSTT5_PLK)
    dim = len(next(iter(raw.values())))
    print(f"{col}: {len(raw):,} genes, dim {dim}")

    shared = [(i, g) for i, g in enumerate(genes) if g in raw]
    print(f"shared genes: {len(shared):,}")
    if not shared:
        raise SystemExit("no shared genes; the join is wrong")

    rs = np.random.RandomState(0)
    take = rs.choice(len(shared), size=min(300, len(shared)), replace=False)
    idx = [shared[t][0] for t in take]
    P = np.vstack([raw[shared[t][1]] for t in take]).astype(np.float32)
    S = X[idx]

    width = X.shape[1]
    starts = sorted({0, width - dim, max(0, (width - dim) // 2)})
    print()
    print(f"{'slice':>18}  {'mean':>8}  {'median':>8}  {'max':>8}  {'>0.99':>7}")
    print("-" * 58)
    for s in starts:
        if s + dim > width:
            continue
        c = cos(S[:, s:s + dim], P)
        print(f"{f'[{s}:{s + dim}]':>18}  {c.mean():8.4f}  "
              f"{np.median(c):8.4f}  {c.max():8.4f}  {(c > 0.99).sum():7d}")

    perm = rs.permutation(len(take))
    c = cos(S[:, 0:dim], P[perm])
    print(f"{'shuffled control':>18}  {c.mean():8.4f}  "
          f"{np.median(c):8.4f}  {c.max():8.4f}  {(c > 0.99).sum():7d}")

    print()
    print(f"n = {len(take)} genes per row. A matched slice shows mean and median "
          f"near 1.0\nand almost every gene above 0.99. Anything close to the "
          f"shuffled control\nmeans the dims are not a copy of ProstT5.")


if __name__ == "__main__":
    main()
