"""Copy of scripts/train_pkg.py, except for one line: prepare_split goes through
'pregenerated_test' and re-imports the exported test set, instead of building it
with 'disease_stratified'.

--test_size stays at 0.3: prepare_split builds
frac = [1 - validation_size - test_size, validation_size, test_size], and
pregenerated_test_fold renormalises train/valid over the remainder. At 0.3 / 0.05
that gives 0.05 / 0.70 = 7.14 % of the remainder as validation, which is exactly
the proportion applied by disease_stratified_fold in the control run.
"""

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from txgnn import TxData, TxGNN, TxEval


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--test_set_path", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model_name", default="TxGNN")
    parser.add_argument("--test_size", type=float, default=0.3)
    parser.add_argument("--skip_disease_eval", action="store_true")
    args = parser.parse_args()

    split = 'pregenerated_test'

    for seed in args.seeds:
        set_seed(seed)
        print(f"Running: split={split}, seed={seed}, model={args.model_name}")

        name = '_'.join([args.model_name, str(seed), split])
        pretrain_path = os.path.join(args.output_path, name, 'pretrain')
        finetune_path = os.path.join(args.output_path, name, 'finetune')
        Path(pretrain_path).mkdir(parents=True, exist_ok=True)
        Path(finetune_path).mkdir(parents=True, exist_ok=True)

        data = TxData(data_folder_path=args.data_path)
        # THE ONLY LINE THAT DIFFERS FROM train_pkg.py
        data.prepare_split(split=split, seed=seed, no_kg=False,
                           test_size=args.test_size,
                           disease_eval_idx=args.test_set_path)

        print("test :", len(data.df_test),
              "| train :", len(data.df_train),
              "| valid :", len(data.df_valid))

        model = TxGNN(data=data, weight_bias_track=False,
                      proj_name='CellAwareGNN', exp_name=name,
                      device=args.device)

        proto = True if args.model_name != 'GNN' else False
        attention = True if args.model_name == 'TxAT' else False

        model.model_initialize(n_hid=100, n_inp=100, n_out=100,
                               proto=proto, proto_num=3, attention=attention,
                               sim_measure='all_nodes_profile',
                               agg_measure='rarity')

        if args.model_name == 'TxGNN':
            print("Starting pretraining...")
            model.pretrain(n_epoch=2, learning_rate=1e-3, batch_size=1024,
                           train_print_per_n=20, save_path=pretrain_path)

        model.save_model(pretrain_path)

        print("Starting finetuning...")
        model.finetune(n_epoch=args.epochs, learning_rate=5e-4,
                       train_print_per_n=5, valid_per_n=20)

        model.save_model(finetune_path)

        if args.skip_disease_eval:
            print("eval_disease_centric saute.")
            continue

        print('#' * 50)
        model.load_pretrained(finetune_path)
        evaluator = TxEval(model=model)
        evaluator.eval_disease_centric(
            disease_idxs='test_set', show_plot=False, verbose=True,
            save_result=True, return_raw=False,
            save_name=os.path.join(args.output_path, name, 'test_set'),
            eval_disease_idx_on_all_types=True)
        print("Finished evaluation.")


if __name__ == "__main__":
    main()
