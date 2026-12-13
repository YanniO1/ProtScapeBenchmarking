#!/usr/bin/env python3
"""
Préparation des donnees CellAwareGNN, sans GPU.

Fait trois choses, dans cet ordre :
  1. telecharge kg.csv / node.csv / edges.csv depuis Harvard Dataverse
     (TxData le fait tout seul ; les fichiers deja presents sont conserves) ;
  2. construit kg_directed.csv puis le decoupage disease_stratified de la graine
     demandee — les deux etapes que le code annonce comme "takes several minutes" ;
  3. exporte test_edges_nodeid.csv, que train_pkg_u.py exige mais que rien,
     dans le depot publie, ne produit.

A lancer sur un noeud CPU : aucune de ces etapes n'utilise le GPU, et les
resultats sont mis en cache sur disque, si bien que le job GPU qui suit
affichera "Splits detected... Loading splits...." et commencera directement
par le pre-entrainement. C'est ce qui rend la mesure de cout interpretable.

Usage :
  python -I prep_cpu.py --repo $CAGNN_ROOT/CellAwareGNN \
                       --data_path $CAGNN_ROOT/kg1 --seed 1
"""
import argparse
import os
import random
import sys

import numpy as np
import torch
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[4])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

# Le depot est ajoute au chemin d'import explicitement, par argument : ce
# script reste en dehors du clone, et il n'y a donc rien a recopier apres un
# git pull.
_repo = None


def _load(repo):
    sys.path.insert(0, os.path.abspath(repo))
    from txgnn import TxData
    from txgnn.utils import export_test_set_by_nodeid
    return TxData, export_test_set_by_nodeid


def set_seed(seed):
    # identique a set_seed() de scripts/train_pkg.py : le decoupage en depend
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True,
                    help="racine du clone CellAwareGNN (le dossier qui contient txgnn/)")
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--test_size", type=float, default=0.3,
                    help="defaut de train_pkg.py ; change le nom du dossier de decoupage")
    args = ap.parse_args()

    TxData, export_test_set_by_nodeid = _load(args.repo)

    set_seed(args.seed)

    data = TxData(data_folder_path=args.data_path)
    data.prepare_split(split="disease_stratified", seed=args.seed,
                       no_kg=False, test_size=args.test_size)

    # Nom du dossier reproduit depuis TxData.prepare_split : le suffixe _frac
    # n'apparait que lorsque test_size differe de 0.05, ce qui est notre cas.
    folder = "disease_stratified_%d" % args.seed
    if args.test_size != 0.05:
        folder += "_frac%s" % args.test_size
    out_dir = os.path.join(args.data_path, folder)

    export_test_set_by_nodeid(data.df_test, out_dir, kg_name="KG1")

    print()
    print("Decoupage et arêtes de test ecrits dans :")
    print("  %s" % out_dir)
    print()
    print("A passer tel quel a --test_set_path_format d'un run PKG-U :")
    print("  %s" % os.path.join(args.data_path,
                                "disease_stratified_{seed}" +
                                ("_frac%s" % args.test_size if args.test_size != 0.05 else ""),
                                "test_edges_nodeid.csv"))


if __name__ == "__main__":
    main()
