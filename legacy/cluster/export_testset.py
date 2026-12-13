"""Exporte le jeu de test du bras temoin au format node_id.

export_test_set_by_nodeid existe dans txgnn/utils.py mais aucun script du
depot ne l'appelle. Le decoupage disease_stratified graine 1 test_size 0.3
existe deja sur disque : prepare_split le recharge, donc le jeu de test
exporte est exactement celui du run temoin.
"""

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from txgnn import TxData
from txgnn.utils import export_test_set_by_nodeid


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--test_size", type=float, default=0.3)
    args = p.parse_args()

    set_seed(args.seed)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    data = TxData(data_folder_path=args.data_path)
    data.prepare_split(split="disease_stratified", seed=args.seed,
                       no_kg=False, test_size=args.test_size)

    print("aretes de test :", len(data.df_test))
    print(data.df_test.relation.value_counts().to_string())

    edges, nodes = export_test_set_by_nodeid(data.df_test, args.out_dir, kg_name="PKG")

    print("aretes exportees :", len(edges),
          "| perte :", len(data.df_test) - len(edges))
    print("noeuds uniques   :", len(nodes))


if __name__ == "__main__":
    main()
