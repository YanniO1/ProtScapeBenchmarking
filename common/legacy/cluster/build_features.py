"""Construit les features ProtScape pour l'injection dans CellAwareGNN.

Lit protein_embeddings.pt (207 contextes -> tenseurs (n_genes, 1536)), inverse
l'index en sacs par gene, projette 1536 -> 100 par projection aleatoire fixe,
et ecrit tout ce dont les bras B, C et D ont besoin.

A lancer avec `python -I` depuis un repertoire exterieur a l'arborescence
telechargee : les chemins sont passes en arguments, rien n'est importe depuis
le dossier des donnees.

Sorties, dans --out :
  genes.txt      14782 symboles, dans l'ordre des lignes
  offsets.npy    int64 (14783,)  decoupage CSR des sacs
  instances.npy  float32 (N, 100) instances projetees, concatenees par gene
  ctx_index.npy  int32   (N,)     indice de contexte de chaque instance
  mean.npy       float32 (14782, 100) moyenne par gene -- bras C
  proj.npy       float32 (1536, 100) la matrice de projection, pour reproduire
"""
import argparse
import os

import numpy as np
import torch


XAVIER_STD_GENE = None  # calcule depuis --n_nodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True,
                    help="chemin de protein_embeddings.pt")
    ap.add_argument("--out", required=True, help="dossier de sortie")
    ap.add_argument("--dim", type=int, default=100,
                    help="dimension cible, doit valoir n_inp du modele")
    ap.add_argument("--n-nodes", type=int, default=27671,
                    help="nombre de noeuds gene/protein de PrimeKG, pour "
                         "retrouver l'ecart-type de Xavier")
    ap.add_argument("--seed", type=int, default=0,
                    help="graine de la projection -- fixe, partagee par tous "
                         "les bras et toutes les graines d'entrainement")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # ---- 1. lecture, sans charger les 6,9 Go en memoire vive
    blob = torch.load(args.emb, map_location="cpu",
                      weights_only=True, mmap=True)
    emb = blob["embeddings"]        # dict : cell_id -> (n_genes, 1536)
    names = blob["protein_names"]   # dict : cell_id -> liste de symboles
    cell_ids = list(blob["cell_ids"])
    n_ctx = len(cell_ids)
    print("contextes : %d" % n_ctx)

    # ---- 2. index inverse gene -> [(contexte, ligne), ...]
    bags = {}
    for ci, cid in enumerate(cell_ids):
        for row, gene in enumerate(names[cid]):
            bags.setdefault(gene, []).append((ci, row))
    genes = sorted(bags)
    n_genes = len(genes)
    sizes = np.array([len(bags[g]) for g in genes])
    print("genes : %d | sac median %d, max %d, taille 1 : %d"
          % (n_genes, int(np.median(sizes)), int(sizes.max()),
             int((sizes == 1).sum())))

    offsets = np.zeros(n_genes + 1, dtype=np.int64)
    np.cumsum(sizes, out=offsets[1:])
    n_inst = int(offsets[-1])

    # ---- 3. projection aleatoire fixe, normalisee pour preserver les normes
    dim_in = emb[cell_ids[0]].shape[1]
    proj = rng.standard_normal((dim_in, args.dim)).astype(np.float32)
    proj /= np.sqrt(args.dim)
    print("projection %d -> %d" % (dim_in, args.dim))

    # ---- 4. projection contexte par contexte, puis rangement par gene
    #        on projette une fois chaque contexte, on dispatche ensuite.
    proj_t = torch.from_numpy(proj)
    projected = {}
    for ci, cid in enumerate(cell_ids):
        projected[ci] = (emb[cid].float() @ proj_t).numpy()
        if ci % 50 == 0:
            print("  contexte %d/%d" % (ci, n_ctx), flush=True)

    instances = np.empty((n_inst, args.dim), dtype=np.float32)
    ctx_index = np.empty(n_inst, dtype=np.int32)
    for gi, g in enumerate(genes):
        start = offsets[gi]
        for k, (ci, row) in enumerate(bags[g]):
            instances[start + k] = projected[ci][row]
            ctx_index[start + k] = ci
    del projected

    # ---- 5. moyenne par gene : le bras C, et la reference d'echelle
    mean = np.empty((n_genes, args.dim), dtype=np.float32)
    for gi in range(n_genes):
        mean[gi] = instances[offsets[gi]:offsets[gi + 1]].mean(axis=0)

    # ---- 6. mise a l'echelle de Xavier.
    #        xavier_uniform_ sur (n_nodes, dim) : fan_in = dim,
    #        fan_out = n_nodes, borne = sqrt(6 / (fan_in + fan_out)),
    #        ecart-type = borne / sqrt(3).
    bound = np.sqrt(6.0 / (args.dim + args.n_nodes))
    target_std = bound / np.sqrt(3.0)
    scale = target_std / float(mean.std())
    print("ecart-type cible %.6f | facteur applique %.4f" % (target_std, scale))
    instances *= scale
    mean *= scale
    mean -= mean.mean(axis=0, keepdims=True)

    # ---- 7. ecriture
    with open(os.path.join(args.out, "genes.txt"), "w") as fh:
        fh.write("\n".join(genes) + "\n")
    np.save(os.path.join(args.out, "offsets.npy"), offsets)
    np.save(os.path.join(args.out, "instances.npy"), instances)
    np.save(os.path.join(args.out, "ctx_index.npy"), ctx_index)
    np.save(os.path.join(args.out, "mean.npy"), mean)
    np.save(os.path.join(args.out, "proj.npy"), proj)

    mo = os.path.join(args.out, "mean.npy")
    print("ecrit dans %s" % args.out)
    print("  instances %s  (%.0f Mo)"
          % (instances.shape, instances.nbytes / 1e6))
    print("  mean      %s  (%.0f Mo)  ecart-type %.6f"
          % (mean.shape, mean.nbytes / 1e6, mean.std()))
    print("  verification : %s" % mo)


if __name__ == "__main__":
    main()
