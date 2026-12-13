#!/usr/bin/env python3
"""
Preparation of the CellAwareGNN data, without GPU.

Does three things, in this order:
  1. downloads kg.csv / node.csv / edges.csv from Harvard Dataverse
     (TxData does it by itself; files already present are kept);
  2. builds kg_directed.csv then the disease_stratified split of the requested
     seed: the two steps the code announces as "takes several minutes";
  3. exports test_edges_nodeid.csv, which train_pkg_u.py requires but which
     nothing in the published repository produces.

Run on a CPU node: none of these steps uses the GPU, and the results are
cached on disk, so that the GPU job that follows prints
"Splits detected... Loading splits...." and starts directly with
pretraining. That is what makes the cost measurement interpretable.

Usage:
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

# The repository is added to the import path explicitly, by argument: this
# script stays outside the clone, so there is nothing to copy again after a
# git pull.
_repo = None


def _load(repo):
    sys.path.insert(0, os.path.abspath(repo))
    from txgnn import TxData
    from txgnn.utils import export_test_set_by_nodeid
    return TxData, export_test_set_by_nodeid


def set_seed(seed):
    # identical to set_seed() of scripts/train_pkg.py: the split depends on it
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
                    help="root of the CellAwareGNN clone (the folder containing txgnn/)")
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--test_size", type=float, default=0.3,
                    help="default of train_pkg.py; changes the name of the split folder")
    args = ap.parse_args()

    TxData, export_test_set_by_nodeid = _load(args.repo)

    set_seed(args.seed)

    data = TxData(data_folder_path=args.data_path)
    data.prepare_split(split="disease_stratified", seed=args.seed,
                       no_kg=False, test_size=args.test_size)

    # Folder name reproduced from TxData.prepare_split: the _frac suffix only
    # appears when test_size differs from 0.05, which is our case.
    folder = "disease_stratified_%d" % args.seed
    if args.test_size != 0.05:
        folder += "_frac%s" % args.test_size
    out_dir = os.path.join(args.data_path, folder)

    export_test_set_by_nodeid(data.df_test, out_dir, kg_name="KG1")

    print()
    print("Split and test edges written to:")
    print("  %s" % out_dir)
    print()
    print("A passer tel quel a --test_set_path_format d'un run PKG-U :")
    print("  %s" % os.path.join(args.data_path,
                                "disease_stratified_{seed}" +
                                ("_frac%s" % args.test_size if args.test_size != 0.05 else ""),
                                "test_edges_nodeid.csv"))


if __name__ == "__main__":
    main()
