"""Small synthetic embeddings to test ``features/`` without the 6.9 GB file."""

import numpy as np

# A size-1 bag (G_ONE), a gene present in every context (G_ALL): bag size extremes.
N_CTX, DIM_IN, N_POOL = 5, 16, 30


def make(seed=0, col_offset=3.0, int_ids=False):
    """Returns ``(embeddings, names, cell_ids, n_genes)``.

    ``col_offset``: constant per-column offset added to the embeddings. It makes the
    column means non-zero, which is the realistic case (and the one where the old
    scale-then-centre order missed the target standard deviation.
    """
    rng = np.random.default_rng(seed)
    # int_ids : identifiants entiers non tries, comme cell_ids dans protein_embeddings.pt
    cell_ids = [int(x) for x in (140, 64, 29, 163, 95)[:N_CTX]] if int_ids else [f"CL_{i:04d}" for i in range(N_CTX)]
    pool = [f"G{i:02d}" for i in range(N_POOL)]
    offset = rng.normal(size=DIM_IN) * col_offset
    names, emb = {}, {}
    for ci, cid in enumerate(cell_ids):
        k = int(rng.integers(8, 20))
        chosen = list(rng.choice(pool, size=k, replace=False))
        chosen = [g for g in chosen if g != "G_ONE"]
        chosen.append("G_ALL")
        if ci == 0:
            chosen.append("G_ONE")  # present in this single context: size-1 bag
        names[cid] = chosen
        emb[cid] = (rng.normal(size=(len(chosen), DIM_IN)) + offset).astype(np.float32)
    n_genes = len({g for v in names.values() for g in v})
    return emb, names, cell_ids, n_genes
