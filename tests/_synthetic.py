"""Petits embeddings synthetiques pour tester ``features/`` sans le fichier de 6,9 Go."""

import numpy as np

# Un sac de taille 1 (G_ONE), un gene present dans tous les contextes (G_ALL) : bornes des sacs.
N_CTX, DIM_IN, N_POOL = 5, 16, 30


def make(seed=0, col_offset=3.0, int_ids=False):
    """Renvoie ``(embeddings, names, cell_ids, n_genes)``.

    ``col_offset`` : decalage constant par colonne ajoute aux embeddings. Il rend les
    moyennes par colonne non nulles, ce qui est le cas realiste (et celui ou l'ancien
    ordre echelle-puis-centrage ratait l'ecart-type cible).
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
            chosen.append("G_ONE")  # present dans ce seul contexte : sac de taille 1
        names[cid] = chosen
        emb[cid] = (rng.normal(size=(len(chosen), DIM_IN)) + offset).astype(np.float32)
    n_genes = len({g for v in names.values() for g in v})
    return emb, names, cell_ids, n_genes
