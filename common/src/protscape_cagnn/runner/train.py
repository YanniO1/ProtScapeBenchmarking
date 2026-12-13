"""Pilote unique d'un run (bras, graine), a partir de ``legacy/cluster/train_pkg_reimport.py``.

Ce qui est CONSERVE de ``train_pkg_reimport.py`` (chaque ligne imprimee que le
parseur de logs lit : ``Running: ...``, ``test : ... | train : ... | valid : ...``,
``Starting pretraining...``, ``Starting finetuning...``) : chemin de decoupage
``pregenerated_test``, hyperparametres codes en dur de §6.6, ``set_seed``.

Ce qui est AJOUTE, et pourquoi
------------------------------
* **Injection AVANT le pre-entrainement** dans
  ``G.nodes['gene/protein'].data['inp']``, pour les genes COUVERTS seulement : les
  12 828 autres noeuds gardent le Xavier tire par ``model_initialize`` avec la
  graine du run, identique a celui du bras A. L'injection se fait donc APRES
  ``model_initialize`` (qui tire le Xavier) et ne consomme aucun tirage aleatoire.
  Le log imprime une somme de controle des lignes non couvertes : elle doit etre
  identique entre les 5 bras a graine egale.
* **Appariement par symbole en majuscules** (``injection/match.py``) ; les symboles
  non apparies sont imprimes ET ecrits dans ``unmatched_symbols.txt``. Par defaut le
  run ECHOUE si le nombre d'apparies n'est pas 14 782 (§2.3) : un autre PrimeKG ou
  une jointure degradee fausserait tous les contrastes.
* **Bras D et E** : l'attention est branchee APRES le pre-entrainement
  (``injection/attach.py``). Pendant le pre-entrainement elle reste a son
  initialisation aleatoire et ne recoit aucun gradient (§7.3) : voir
  ``CellAwareGNN/docs/abmil-pretrain-gap.md``.
* **Verrou de decoupage** : les 5 bras d'une meme graine partagent le dossier de
  decoupage ; sans verrou, deux taches du tableau le creeraient en meme temps.
* **Refus sans ``CAGNN_EXCLUDE_REV=1``** (``runner/patches.py``).

Ne modifie JAMAIS ``txgnn/TxGNN.py``.

Usage (par le tableau SLURM) ::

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

if __package__ in (None, ""):  # lancement direct : rendre le paquet importable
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

#: Nombre de genes ProtScape appariables attendu (§2.3) : 14 782 sur 27 671 noeuds.
EXPECTED_MATCHED = 14782


def set_seed(seed: int) -> None:
    """Identique a ``set_seed`` de ``scripts/train_pkg.py`` : le decoupage en depend."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@contextlib.contextmanager
def split_lock(data_path: str, split: str, seed: int):
    """Verrou de fichier autour de la creation du decoupage (premier arrive cree, les autres relisent)."""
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
    g.add_argument("--arm", choices=sorted(ARMS), help="avec --seed, pour un run manuel")
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--repo", required=True, help="racine du clone CellAwareGNN (contient txgnn/)")
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--output_path", required=True)
    ap.add_argument("--features", help="dossier ecrit par features/build.py (inutile pour le bras A)")
    ap.add_argument("--test_set_path", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--model_name", default="TxGNN")
    ap.add_argument("--disease_eval", action="store_true",
                    help="evaluation par maladie (desactivee par defaut, comme dans le run reimport ; "
                         "non prise en charge pour D et E : voir CellAwareGNN/docs/abmil-pretrain-gap.md)")
    ap.add_argument("--allow_coverage_mismatch", action="store_true",
                    help=f"ne pas echouer si le nombre de genes apparies n'est pas {EXPECTED_MATCHED}")
    args = ap.parse_args(argv)
    if args.task_id is not None:
        args.cfg = decode_task(args.task_id)
    else:
        if args.seed is None:
            ap.error("--arm exige --seed")
        args.cfg = config_for(args.arm, args.seed)
    if args.cfg.arm.needs_features and not args.features:
        ap.error("--features est requis pour les bras B, C, D, E et G")
    if args.disease_eval and (args.cfg.arm.attention or args.cfg.arm.h1_route):
        ap.error("--disease_eval n'est pas pris en charge pour les bras D, E, J et K")
    return args


def inject_before_pretrain(model, cfg: RunConfig, args):
    """Retourne ``(abmil, plan, base)`` pour D/E (a brancher apres le pre-entrainement), sinon ``(None, plan, base)``."""
    G = model.G
    base = G.nodes[NTYPE].data["inp"].detach().clone()           # le Xavier de cette graine, identique au bras A
    n_nodes, dim = base.shape
    keep = None
    print(f"Arm: {cfg.arm.key} | seed={cfg.seed} | {cfg.arm.name}", flush=True)
    if not cfg.arm.injects:
        print(f"[inject] bras A : aucune injection, {n_nodes} noeuds {NTYPE} en Xavier", flush=True)
        return None, None, base

    if cfg.arm.source == "constant":
        # Bras F (exploratoire) : meme vecteur pour tous les noeuds gene/protein, derive du Xavier de A (cette graine).
        vec = constant_vector(base)
        write_static(G, base, torch.arange(n_nodes), vec.expand(n_nodes, dim).clone())
        print(f"[inject] bras F (exploratoire) : vecteur constant sur {n_nodes} noeuds {NTYPE} | "
              f"rms {float(vec.double().pow(2).mean().sqrt()):.6f} (ecart-type Xavier de A {float(base.double().std()):.6f}) | "
              f"somme de controle du vecteur {float(vec.double().sum()):.10f}", flush=True)
        return None, None, base

    feats = load_feature_dir(args.features)
    if feats.mean.shape[1] != dim:
        raise SystemExit(f"dimension des features {feats.mean.shape[1]} != n_inp {dim}")
    prime_index = build_prime_index(model.df, load_node_table(args.data_path))  # noms : node.csv, pas model.df
    frows, nrows, rep = match_symbols(feats.genes, prime_index)
    print(rep.summary(), flush=True)
    out_dir = os.path.join(args.output_path, cfg.name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "unmatched_symbols.txt"), "w") as fh:
        fh.write("# sans noeud PrimeKG\n" + "\n".join(rep.unmatched) + "\n")
        fh.write("# ambigus cote ProtScape\n" + "\n".join(rep.ambiguous_protscape) + "\n")
        fh.write("# ambigus cote PrimeKG\n" + "\n".join(f"{k}\t{v}" for k, v in rep.ambiguous_prime.items()) + "\n")
        fh.write("# noeud partage (plusieurs symboles ProtScape sur un meme noeud)\n"
                 + "\n".join(f"{k}\t{v}" for k, v in rep.shared_node.items()) + "\n")
    for label, items in (("sans noeud PrimeKG", rep.unmatched), ("ambigus ProtScape", rep.ambiguous_protscape),
                         ("ambigus PrimeKG", list(rep.ambiguous_prime)),
                         ("sur un noeud partage", [g for v in rep.shared_node.values() for g in v])):
        if items:
            print(f"[match] symboles {label} ({len(items)}) : {', '.join(items[:20])}{' ...' if len(items) > 20 else ''}", flush=True)
    if rep.n_matched != EXPECTED_MATCHED and not args.allow_coverage_mismatch:
        raise SystemExit(f"{rep.n_matched} genes apparies, {EXPECTED_MATCHED} attendus (§2.3). "
                         f"Voir unmatched_symbols.txt ; --allow_coverage_mismatch pour passer outre.")

    plan = make_plan(cfg.arm, feats, frows, nrows, cfg.perm_seed)
    covered = torch.zeros(n_nodes, dtype=torch.bool)
    covered[torch.as_tensor(nrows)] = True
    unc = base[~covered]
    if cfg.arm.h1_route:
        # Bras J/K (exploratoires) : inp RESTE le Xavier de A ; ProtScape entre les deux couches (TxGNN/docs/arms-jk.md).
        z = build_z(n_nodes, plan.node_rows, plan.mean)
        cov_rows = torch.as_tensor(plan.node_rows, dtype=torch.long)
        target = h1_gene_rms(model.model.layer1, G, cov_rows)
        w, rms_before, factor = calibrated_p_weight(cfg.seed, z, target, cov_rows)
        inj = attach_h1_injection(model.model, z, w, torch.device(args.device))
        with torch.no_grad():
            rms_pz = rms(inj.P(z[cov_rows].to(inj.z.device)))
        print(f"[inject] bras {cfg.arm.key} (exploratoire) : inp INCHANGE (Xavier de A) | {int(covered.sum())} genes couverts, "
              f"{int((~covered).sum())} a z=0 | somme de controle Xavier non couvert {float(base[~covered].double().sum()):.10f} "
              f"(identique a A)", flush=True)
        print(f"[inject] P : rms(h1_gene) {target:.6f} | rms(P z) avant calibration {rms_before:.6f}, apres {rms_pz:.6f} "
              f"(facteur {factor:.4f}) | z : rms {rms(z[cov_rows]):.6f} sur les couverts, {int((z.abs().sum(1) == 0).sum())} lignes nulles | "
              f"{sum(p.numel() for p in inj.parameters() if p.requires_grad)} parametres entrainables (P) ajoutes", flush=True)
        return None, plan, base
    print(f"[inject] injectes {int(covered.sum())} | Xavier conserve {int((~covered).sum())} | "
          f"somme de controle Xavier non couvert {float(unc.double().sum()):.10f} "
          f"(identique entre bras a graine egale)", flush=True)

    abmil = None
    if cfg.arm.source == "mean":
        write_static(G, base, plan.node_rows, torch.from_numpy(plan.mean))
    elif cfg.arm.source == "mean_plus_xavier":
        # Bras G (exploratoire) : (Xavier de A + ProtScape)/sqrt(2) sur les couverts ; le reste = Xavier de A.
        rows = torch.as_tensor(plan.node_rows, dtype=torch.long)
        mixed = mix_xavier_and_mean(base[rows], torch.from_numpy(plan.mean))
        write_static(G, base, plan.node_rows, mixed)
        print(f"[inject] bras G (exploratoire) : (Xavier + ProtScape)/sqrt(2) | ecart-type des couverts "
              f"{float(mixed.double().std()):.6f} (Xavier de A sur ces noeuds {float(base[rows].double().std()):.6f})", flush=True)
    else:
        # D et E : attention neuve ; avant le pre-entrainement elle est a son init aleatoire, SANS gradient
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
        print(f"[inject] attention neuve ({sum(p.numel() for p in abmil.parameters())} parametres) "
              f"appliquee en pre-entrainement avec ses poids d'initialisation, sans gradient", flush=True)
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
        print("[inject] attention branchee a l'affinage : recalculee a chaque passage, dans l'optimiseur de TxGNN", flush=True)

    print("Starting finetuning...", flush=True)
    model.finetune(n_epoch=cfg.epochs, learning_rate=5e-4, train_print_per_n=5, valid_per_n=20)
    model.save_model(finetune_path)

    if not args.disease_eval:
        print("eval_disease_centric saute.", flush=True)
        return
    print("#" * 50)
    model.load_pretrained(finetune_path)
    TxEval(model=model).eval_disease_centric(
        disease_idxs="test_set", show_plot=False, verbose=True, save_result=True, return_raw=False,
        save_name=os.path.join(args.output_path, name, "test_set"), eval_disease_idx_on_all_types=True)
    print("Finished evaluation.")


if __name__ == "__main__":
    main()
