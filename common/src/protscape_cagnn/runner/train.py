"""Single driver for one run (arm, seed), based on ``legacy/cluster/train_pkg_reimport.py``.

What is KEPT from ``train_pkg_reimport.py`` (every printed line that the
log parser reads: ``Running: ...``, ``test : ... | train : ... | valid : ...``,
``Starting pretraining...``, ``Starting finetuning...``): split path
``pregenerated_test``, hardcoded hyperparameters from §6.6, ``set_seed``.

What is ADDED, and why
-----------------------
* **Injection BEFORE pretraining** into
  ``G.nodes['gene/protein'].data['inp']``, for COVERED genes only: the
  other 12,828 nodes keep the Xavier drawn by ``model_initialize`` with the
  run's seed, identical to arm A's. The injection therefore happens AFTER
  ``model_initialize`` (which draws the Xavier) and consumes no random draw.
  The log prints a checksum of the uncovered rows: it must be
  identical between the 5 arms at equal seed.
* **Matching by uppercase symbol** (``injection/match.py``); the
  unmatched symbols are printed AND written to ``unmatched_symbols.txt``. By default the
  run FAILS if the number matched is not 14,782 (§2.3): a different PrimeKG or
  a degraded join would bias every contrast.
* **Arms D and E**: the attention is wired AFTER pretraining
  (``injection/attach.py``). During pretraining it stays at its
  random initialisation and receives no gradient (§7.3): see
  ``CellAwareGNN/docs/abmil-pretrain-gap.md``.
* **Split lock**: the 5 arms of the same seed share the split
  folder; without a lock, two array tasks would create it at the same time.
* **Refuses without ``CAGNN_EXCLUDE_REV=1``** (``runner/patches.py``).

NEVER modifies ``txgnn/TxGNN.py``.

Usage (via the SLURM array) ::

    python -u src/protscape_cagnn/runner/train.py --task-id $SLURM_ARRAY_TASK_ID \\
        --repo $CAGNN_ROOT/CellAwareGNN --data_path $CAGNN_ROOT/kg1 \\
        --output_path $CAGNN_ROOT/runs/arms --features $CAGNN_ROOT/features \\
        --test_set_path $CAGNN_ROOT/testset_pkg_seed1/test_edges_nodeid.csv
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import os
import random
import sys
from pathlib import Path

if __package__ in (None, ""):  # direct launch: make the package importable
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import numpy as np
import torch

from protscape_cagnn.features.io import load_feature_dir
from protscape_cagnn.injection.attach import attach_trainable_attention, make_abmil, write_static
from protscape_cagnn.injection.match import NTYPE, build_prime_index, load_node_table, match_symbols
from protscape_cagnn.injection.h1 import (attach_h1_injection, build_z, calibrated_p_weight, h1_gene_rms, rms)
from protscape_cagnn.injection.plan import make_plan
from protscape_cagnn.injection.variants import constant_vector, mix_xavier_and_mean
from protscape_cagnn.runner import patches
from protscape_cagnn.runner.arms import ARMS, N_TASKS, SEEDS, RunConfig, config_for, decode_task
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[5])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

#: Expected number of matchable ProtScape genes (§2.3): 14,782 out of 27,671 nodes.
EXPECTED_MATCHED = 14782


def set_seed(seed: int) -> None:
    """Identical to ``set_seed`` of ``scripts/train_pkg.py``: the split depends on it."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@contextlib.contextmanager
def split_lock(data_path: str, split: str, seed: int):
    """File lock around the creation of the split (first to arrive creates it, the others reload it)."""
    with open(os.path.join(data_path, f".split_{split}_{seed}.lock"), "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--task-id", type=int, help=f"$SLURM_ARRAY_TASK_ID, 0..{N_TASKS - 1}")
    g.add_argument("--arm", choices=sorted(ARMS), help="with --seed, for a manual run")
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--repo", required=True, help="root of the CellAwareGNN clone (contains txgnn/)")
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--output_path", required=True)
    ap.add_argument("--features", help="folder written by features/build.py (not needed for arm A)")
    ap.add_argument("--test_set_path", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--model_name", default="TxGNN")
    ap.add_argument("--disease_eval", action="store_true",
                    help="per-disease evaluation (disabled by default, as in the reimport run; "
                         "not supported for D and E: see CellAwareGNN/docs/abmil-pretrain-gap.md)")
    ap.add_argument("--allow_coverage_mismatch", action="store_true",
                    help=f"do not fail if the number of matched genes is not {EXPECTED_MATCHED}")
    args = ap.parse_args(argv)
    if args.task_id is not None:
        args.cfg = decode_task(args.task_id)
    else:
        if args.seed is None:
            ap.error("--arm requires --seed")
        args.cfg = config_for(args.arm, args.seed)
    if args.cfg.arm.needs_features and not args.features:
        ap.error("--features is required for arms B, C, D, E and G")
    if args.disease_eval and (args.cfg.arm.attention or args.cfg.arm.h1_route):
        ap.error("--disease_eval is not supported for arms D, E, J and K")
    return args


def inject_before_pretrain(model, cfg: RunConfig, args):
    """Returns ``(abmil, plan, base)`` for D/E (to be wired after pretraining), otherwise ``(None, plan, base)``."""
    G = model.G
    base = G.nodes[NTYPE].data["inp"].detach().clone()           # this seed's Xavier, identical to arm A's
    n_nodes, dim = base.shape
    keep = None
    print(f"Arm: {cfg.arm.key} | seed={cfg.seed} | {cfg.arm.name}", flush=True)
    if not cfg.arm.injects:
        print(f"[inject] arm A: no injection, {n_nodes} {NTYPE} nodes in Xavier", flush=True)
        return None, None, base

    if cfg.arm.source == "constant":
        # Arm F (exploratory): same vector for all gene/protein nodes, derived from A's Xavier (this seed).
        vec = constant_vector(base)
        write_static(G, base, torch.arange(n_nodes), vec.expand(n_nodes, dim).clone())
        print(f"[inject] arm F (exploratory): constant vector on {n_nodes} {NTYPE} nodes | "
              f"rms {float(vec.double().pow(2).mean().sqrt()):.6f} (A's Xavier standard deviation {float(base.double().std()):.6f}) | "
              f"vector checksum {float(vec.double().sum()):.10f}", flush=True)
        return None, None, base

    feats = load_feature_dir(args.features)
    if feats.mean.shape[1] != dim:
        raise SystemExit(f"feature dimension {feats.mean.shape[1]} != n_inp {dim}")
    prime_index = build_prime_index(model.df, load_node_table(args.data_path))  # names: node.csv, not model.df
    frows, nrows, rep = match_symbols(feats.genes, prime_index)
    print(rep.summary(), flush=True)
    out_dir = os.path.join(args.output_path, cfg.name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "unmatched_symbols.txt"), "w") as fh:
        fh.write("# no PrimeKG node\n" + "\n".join(rep.unmatched) + "\n")
        fh.write("# ambiguous on the ProtScape side\n" + "\n".join(rep.ambiguous_protscape) + "\n")
        fh.write("# ambiguous on the PrimeKG side\n" + "\n".join(f"{k}\t{v}" for k, v in rep.ambiguous_prime.items()) + "\n")
        fh.write("# shared node (several ProtScape symbols on the same node)\n"
                 + "\n".join(f"{k}\t{v}" for k, v in rep.shared_node.items()) + "\n")
    for label, items in (("with no PrimeKG node", rep.unmatched), ("ambiguous ProtScape", rep.ambiguous_protscape),
                         ("ambiguous PrimeKG", list(rep.ambiguous_prime)),
                         ("on a shared node", [g for v in rep.shared_node.values() for g in v])):
        if items:
            print(f"[match] symbols {label} ({len(items)}): {', '.join(items[:20])}{' ...' if len(items) > 20 else ''}", flush=True)
    if rep.n_matched != EXPECTED_MATCHED and not args.allow_coverage_mismatch:
        raise SystemExit(f"{rep.n_matched} genes matched, {EXPECTED_MATCHED} expected (§2.3). "
                         f"See unmatched_symbols.txt; --allow_coverage_mismatch to override.")

    plan = make_plan(cfg.arm, feats, frows, nrows, cfg.perm_seed)
    covered = torch.zeros(n_nodes, dtype=torch.bool)
    covered[torch.as_tensor(nrows)] = True
    unc = base[~covered]
    if cfg.arm.h1_route:
        # Arms J/K (exploratory): inp STAYS A's Xavier; ProtScape goes between the two layers (TxGNN/docs/arms-jk.md).
        z = build_z(n_nodes, plan.node_rows, plan.mean)
        cov_rows = torch.as_tensor(plan.node_rows, dtype=torch.long)
        target = h1_gene_rms(model.model.layer1, G, cov_rows)
        w, rms_before, factor = calibrated_p_weight(cfg.seed, z, target, cov_rows)
        inj = attach_h1_injection(model.model, z, w, torch.device(args.device))
        with torch.no_grad():
            rms_pz = rms(inj.P(z[cov_rows].to(inj.z.device)))
        print(f"[inject] arm {cfg.arm.key} (exploratory): inp UNCHANGED (A's Xavier) | {int(covered.sum())} covered genes, "
              f"{int((~covered).sum())} at z=0 | uncovered Xavier checksum {float(base[~covered].double().sum()):.10f} "
              f"(identical to A)", flush=True)
        print(f"[inject] P: rms(h1_gene) {target:.6f} | rms(P z) before calibration {rms_before:.6f}, after {rms_pz:.6f} "
              f"(factor {factor:.4f}) | z: rms {rms(z[cov_rows]):.6f} on the covered genes, {int((z.abs().sum(1) == 0).sum())} zero rows | "
              f"{sum(p.numel() for p in inj.parameters() if p.requires_grad)} trainable parameters (P) added", flush=True)
        return None, plan, base
    print(f"[inject] injected {int(covered.sum())} | Xavier kept {int((~covered).sum())} | "
          f"uncovered Xavier checksum {float(unc.double().sum()):.10f} "
          f"(identical between arms at equal seed)", flush=True)

    abmil = None
    if cfg.arm.source == "mean":
        write_static(G, base, plan.node_rows, torch.from_numpy(plan.mean))
    elif cfg.arm.source == "mean_plus_xavier":
        # Arm G (exploratory): (A's Xavier + ProtScape)/sqrt(2) on the covered genes; the rest = A's Xavier.
        rows = torch.as_tensor(plan.node_rows, dtype=torch.long)
        mixed = mix_xavier_and_mean(base[rows], torch.from_numpy(plan.mean))
        write_static(G, base, plan.node_rows, mixed)
        print(f"[inject] arm G (exploratory): (Xavier + ProtScape)/sqrt(2) | standard deviation of the covered genes "
              f"{float(mixed.double().std()):.6f} (A's Xavier on these nodes {float(base[rows].double().std()):.6f})", flush=True)
    else:
        # D and E: new attention; before pretraining it is at its random init, WITHOUT gradient
        abmil = make_abmil(cfg.abmil_seed, dim)
        dev = torch.device(args.device)
        abmil.to(dev).eval()
        with torch.no_grad():
            out = abmil(torch.from_numpy(plan.instances).to(dev), torch.from_numpy(plan.offsets).to(dev))
        write_static(G, base, plan.node_rows, out.cpu())
        abmil.train()
        del out
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
        print(f"[inject] new attention ({sum(p.numel() for p in abmil.parameters())} parameters) "
              f"applied during pretraining with its initialisation weights, without gradient", flush=True)
    return abmil, plan, base


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = args.cfg
    patches.require_exclude_rev()
    patches.check_patch_present(args.repo)
    sys.path.insert(0, os.path.abspath(args.repo))
    from txgnn import TxData, TxGNN, TxEval

    set_seed(cfg.seed)
    print(f"Running: split={cfg.split}, seed={cfg.seed}, model={args.model_name}", flush=True)
    name = "_".join([args.model_name, cfg.name, cfg.split])
    pretrain_path = os.path.join(args.output_path, name, "pretrain")
    finetune_path = os.path.join(args.output_path, name, "finetune")
    Path(pretrain_path).mkdir(parents=True, exist_ok=True)
    Path(finetune_path).mkdir(parents=True, exist_ok=True)

    with split_lock(args.data_path, cfg.split, cfg.seed):
        data = TxData(data_folder_path=args.data_path)
        data.prepare_split(split=cfg.split, seed=cfg.seed, no_kg=False, test_size=cfg.test_size,
                           disease_eval_idx=args.test_set_path)
    print("test :", len(data.df_test), "| train :", len(data.df_train), "| valid :", len(data.df_valid), flush=True)

    model = TxGNN(data=data, weight_bias_track=False, proj_name="CellAwareGNN", exp_name=name, device=args.device)
    proto = args.model_name != "GNN"
    attention = args.model_name == "TxAT"
    model.model_initialize(n_hid=100, n_inp=100, n_out=100, proto=proto, proto_num=3, attention=attention,
                           sim_measure="all_nodes_profile", agg_measure="rarity")

    abmil, plan, base = inject_before_pretrain(model, cfg, args)

    if args.model_name == "TxGNN":
        print("Starting pretraining...", flush=True)
        model.pretrain(n_epoch=2, learning_rate=1e-3, batch_size=1024, train_print_per_n=20, save_path=pretrain_path)
    model.save_model(pretrain_path)

    if cfg.arm.attention:
        dev = torch.device(args.device)
        attach_trainable_attention(model.model, abmil.to(dev), torch.from_numpy(plan.instances),
                                   torch.from_numpy(plan.offsets), torch.from_numpy(plan.node_rows),
                                   base, dev)
        print("[inject] attention wired at finetuning: recomputed at every pass, in TxGNN's optimizer", flush=True)

    print("Starting finetuning...", flush=True)
    model.finetune(n_epoch=cfg.epochs, learning_rate=5e-4, train_print_per_n=5, valid_per_n=20)
    model.save_model(finetune_path)

    if not args.disease_eval:
        print("eval_disease_centric skipped.", flush=True)
        return
    print("#" * 50)
    model.load_pretrained(finetune_path)
    TxEval(model=model).eval_disease_centric(
        disease_idxs="test_set", show_plot=False, verbose=True, save_result=True, return_raw=False,
        save_name=os.path.join(args.output_path, name, "test_set"), eval_disease_idx_on_all_types=True)
    print("Finished evaluation.")


if __name__ == "__main__":
    main()
