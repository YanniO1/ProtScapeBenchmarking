"""Essai de fumee CPU du chemin complet d'un bras (B, C ou D) sur le VRAI modele : quelques pas, aucun job.

POURQUOI CE SCRIPT : les tests unitaires utilisent un faux modele ; le premier vrai passage de l'injection
et du branchement de l'attention sur le ``HeteroRGCN`` ne doit pas se faire pendant un run de 1 h 14.
Il charge le vrai ``kg1`` et le vrai ``TxGNN``, appelle ``train.main`` tel quel, mais :

* le DataLoader du pre-entrainement est limite a ``--pretrain-steps`` pas (1 epoque) ;
* ``finetune`` est force a 1 epoque (un pas plein-graphe + une validation) ;
* ``torch.optim.AdamW`` est enveloppe pour retrouver l'optimiseur du finetune.

Il ecrit un JSON de verifications (``--report``) que ``scripts/smoke_compare.py`` croise entre bras.
Rien ici ne s'execute en production : ``train.py`` reste inchange.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path
import os as _os
from pathlib import Path as _Path
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[2])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("CAGNN_EXCLUDE_REV", "1")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list("ABCDE"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pretrain-steps", type=int, default=3)
    ap.add_argument("--report", required=True)
    ap.add_argument("--output-path", required=True)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()

    import torch
    torch.set_num_threads(a.threads)
    import dgl
    from protscape_cagnn.runner import train
    from protscape_cagnn.injection.match import NTYPE

    rep = {"arm": a.arm, "seed": a.seed, "errors": []}
    state = {}

    # 1. pre-entrainement : a pas limites
    Loader = dgl.dataloading.DataLoader

    class Short(Loader):
        def __iter__(self):
            return itertools.islice(super().__iter__(), a.pretrain_steps)
    dgl.dataloading.DataLoader = Short

    # 2. optimiseurs construits pendant le finetune
    made = []
    RealAdamW = torch.optim.AdamW

    class SpyAdamW(RealAdamW):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            made.append(self)
    torch.optim.AdamW = SpyAdamW

    # 3. capture de l'etat apres injection
    real_inject = train.inject_before_pretrain

    def inject(model, cfg, args):
        abmil, plan, base = real_inject(model, cfg, args)
        G = model.G
        inp = G.nodes[NTYPE].data["inp"]
        rep["inp_rows"] = int(inp.shape[0])
        state.update(G=G, abmil=abmil, plan=plan, base=base.clone())
        if plan is not None:
            cov = torch.zeros(inp.shape[0], dtype=torch.bool)
            cov[torch.as_tensor(plan.node_rows)] = True
            state["cov"] = cov
            rep["n_covered"] = int(cov.sum())
            rep["n_uncovered"] = int((~cov).sum())
            rep["uncovered_checksum"] = f"{float(base[~cov].double().sum()):.10f}"
            rep["uncovered_equal_base_after_inject"] = bool(torch.equal(inp[~cov], base[~cov]))
            rep["covered_changed_after_inject"] = bool(not torch.equal(inp[cov], base[cov]))
            state["inp_after_inject"] = inp.clone()
        return abmil, plan, base
    train.inject_before_pretrain = inject

    # 4. TxGNN reel : pretrain/finetune a 1 epoque, avec verifications autour
    sys.path.insert(0, f"{_CAGNN_ROOT}/CellAwareGNN")
    from txgnn import TxGNN as TxCls  # ``txgnn.TxGNN`` est la classe, pas le module (reexport dans __init__)
    real_pre, real_fine = TxCls.pretrain, TxCls.finetune

    def pretrain(self, *args, **kw):
        kw["n_epoch"] = 1
        out = real_pre(self, *args, **kw)
        if "cov" in state:
            inp = state["G"].nodes[NTYPE].data["inp"]
            rep["inp_untouched_by_pretrain"] = bool(torch.equal(inp, state["inp_after_inject"]))
        return out

    def finetune(self, *args, **kw):
        kw["n_epoch"] = 1
        ab = state.get("abmil")
        before = {k: v.detach().clone() for k, v in ab.state_dict().items()} if ab is not None else None
        made.clear()
        out = real_fine(self, *args, **kw)
        opt = made[-1] if made else None
        if ab is not None and opt is not None:
            ids = {id(p) for g in opt.param_groups for p in g["params"]}
            rep["abmil_params_total"] = sum(p.numel() for p in ab.parameters())
            # ``attach`` enregistre l'attention sur model.model : on regarde les parametres de CE module
            inj = getattr(self.model, "injector", None)
            mine = list(inj.parameters()) if inj is not None else []
            rep["attention_registered_on_model"] = bool(mine) and sum(p.numel() for p in mine) == rep["abmil_params_total"]
            rep["attention_in_finetune_optimizer"] = bool(mine) and all(id(p) in ids for p in mine)
            # ``ab`` est le meme objet que ``model.injector.abmil`` : ses poids ont-ils bouge apres 1 pas ?
            rep["attention_weights_changed"] = any(not torch.equal(before[k], v) for k, v in ab.state_dict().items())
            inp = state["G"].nodes[NTYPE].data["inp"]
            rep["uncovered_equal_base_after_finetune"] = bool(torch.equal(inp[~state["cov"]], state["base"][~state["cov"]]))
            rep["covered_changed_by_finetune"] = bool(not torch.equal(inp[state["cov"]], state["inp_after_inject"][state["cov"]]))
        elif "cov" in state:
            inp = state["G"].nodes[NTYPE].data["inp"]
            rep["uncovered_equal_base_after_finetune"] = bool(torch.equal(inp[~state["cov"]], state["base"][~state["cov"]]))
        return out
    TxCls.pretrain, TxCls.finetune = pretrain, finetune

    argv = ["--arm", a.arm, "--seed", str(a.seed), "--repo", f"{_CAGNN_ROOT}/CellAwareGNN",
            "--data_path", f"{_CAGNN_ROOT}/kg1", "--output_path", a.output_path,
            "--features", f"{_CAGNN_ROOT}/features", "--device", "cpu",
            "--test_set_path", f"{_CAGNN_ROOT}/testset_pkg_seed1/test_edges_nodeid.csv"]
    try:
        train.main(argv)
        rep["completed"] = True
    except BaseException as e:  # noqa: BLE001 - on veut le rapport meme en cas d'echec
        import traceback
        rep["completed"] = False
        rep["errors"].append(traceback.format_exc())
    Path(a.report).write_text(json.dumps(rep, indent=2))
    print("[smoke] rapport :", a.report, "| termine :", rep["completed"], flush=True)
    sys.exit(0 if rep["completed"] else 1)


if __name__ == "__main__":
    main()
