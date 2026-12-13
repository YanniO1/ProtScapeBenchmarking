"""Essai de fumee GPU des bras J et K sur le VRAI modele (NON EXECUTE, NON TESTE : exige un GPU et plus de 8 Go).

Appelle ``train.main`` tel quel, mais : pre-entrainement limite a ``--pretrain-steps`` pas (1 epoque), affinage limite a
``--finetune-epochs`` epoques (la validation a lieu a l'epoque 0, puis le test final). Il ecrit un JSON de verifications
et NE TOUCHE PAS aux noms reels ``runs/`` ni ``logs/`` : tout va sous ``--out-dir`` (par defaut $CAGNN_ROOT/smoke_jk).

Verifie, sur le vrai ``HeteroRGCN`` : P dans l'optimiseur de chaque phase ; gradient de P non nul avant chaque pas ;
P modifie par chaque phase ; z inchange ; ``inp`` inchange (= Xavier de A) ; la copie ``best_model`` a son propre P ;
``model.pt`` sauve contient ``layer2.h1_inject.P.weight`` et ``z`` et ils egalent ceux de ``best_model``.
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
_CAGNN_ROOT = _os.environ.get('CAGNN_ROOT') or str(_Path(__file__).resolve().parents[3])
_BASE = _os.environ.get('CAGNN_BASE') or _os.path.dirname(_CAGNN_ROOT)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("CAGNN_EXCLUDE_REV", "1")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["J", "K"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pretrain-steps", type=int, default=5)
    ap.add_argument("--finetune-epochs", type=int, default=3)
    ap.add_argument("--out-dir", default=f"{_CAGNN_ROOT}/smoke_jk")
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    import dgl
    from protscape_cagnn.runner import train
    from protscape_cagnn.injection.match import NTYPE

    rep = {"arm": a.arm, "seed": a.seed, "pretrain_steps": a.pretrain_steps, "finetune_epochs": a.finetune_epochs, "errors": []}
    st = {"phase": "init", "grads": []}

    Loader = dgl.dataloading.DataLoader

    class Short(Loader):
        def __iter__(self):
            return itertools.islice(super().__iter__(), a.pretrain_steps)
    dgl.dataloading.DataLoader = Short

    made = []
    RealAdamW = torch.optim.AdamW

    class SpyAdamW(RealAdamW):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            made.append((st["phase"], self))

        def step(self, *args, **kw):
            P = st.get("P")
            if P is not None and P.weight.grad is not None:
                st["grads"].append((st["phase"], float(P.weight.grad.abs().max())))
            return super().step(*args, **kw)
    torch.optim.AdamW = SpyAdamW

    real_inject = train.inject_before_pretrain

    def inject(model, cfg, args):
        out = real_inject(model, cfg, args)
        inj = model.model.layer2.h1_inject
        st.update(P=inj.P, inj=inj, z0=inj.z.detach().clone().cpu(), P0=inj.P.weight.detach().clone().cpu(),
                  inp0=model.G.nodes[NTYPE].data["inp"].detach().clone())
        return out
    train.inject_before_pretrain = inject

    sys.path.insert(0, f"{_CAGNN_ROOT}/CellAwareGNN")
    from txgnn import TxGNN as Tx
    real_pre, real_fine = Tx.pretrain, Tx.finetune

    def pretrain(self, *args, **kw):
        st["phase"] = "pretrain"
        kw["n_epoch"] = 1
        out = real_pre(self, *args, **kw)
        P = self.model.layer2.h1_inject.P
        st["P_after_pre"] = P.weight.detach().clone().cpu()
        rep["optimizer_pretrain_has_P"] = any(any(p is P.weight for g in o.param_groups for p in g["params"]) for ph, o in made if ph == "pretrain")
        return out

    def finetune(self, *args, **kw):
        st["phase"] = "finetune"
        kw["n_epoch"] = a.finetune_epochs
        out = real_fine(self, *args, **kw)
        inj, best = self.model.layer2.h1_inject, self.best_model.layer2.h1_inject
        rep["optimizer_finetune_has_P"] = any(any(p is inj.P.weight for g in o.param_groups for p in g["params"]) for ph, o in made if ph == "finetune")
        rep["P_changed_in_pretrain"] = bool(not torch.equal(st["P0"], st["P_after_pre"]))
        rep["P_changed_in_finetune"] = bool(not torch.equal(st["P_after_pre"], inj.P.weight.detach().cpu()))
        rep["z_unchanged"] = bool(torch.equal(st["z0"], inj.z.detach().cpu()) and torch.equal(st["z0"], best.z.detach().cpu()))
        rep["inp_unchanged"] = bool(torch.equal(st["inp0"].cpu(), self.G.nodes[NTYPE].data["inp"].detach().cpu()))
        rep["best_model_has_its_own_P"] = best.P.weight is not inj.P.weight
        rep["best_P_equals_current_P"] = bool(torch.equal(best.P.weight.detach().cpu(), inj.P.weight.detach().cpu()))
        st["best_P"], st["best_z"] = best.P.weight.detach().cpu().clone(), best.z.detach().cpu().clone()
        return out
    Tx.pretrain, Tx.finetune = pretrain, finetune

    argv = ["--arm", a.arm, "--seed", str(a.seed), "--repo", f"{_CAGNN_ROOT}/CellAwareGNN",
            "--data_path", f"{_CAGNN_ROOT}/kg1", "--output_path", str(out_dir / "out"),
            "--features", f"{_CAGNN_ROOT}/features", "--device", "cuda:0",
            "--test_set_path", f"{_CAGNN_ROOT}/testset_pkg_seed1/test_edges_nodeid.csv"]
    try:
        train.main(argv)
        rep["completed"] = True
    except BaseException:  # noqa: BLE001 - le rapport doit exister meme en cas d'echec
        import traceback
        rep["completed"] = False
        rep["errors"].append(traceback.format_exc())
    rep["P_grad_max_before_each_step"] = st["grads"]
    rep["P_grad_nonzero_pretrain"] = any(g > 0 for ph, g in st["grads"] if ph == "pretrain")
    rep["P_grad_nonzero_finetune"] = any(g > 0 for ph, g in st["grads"] if ph == "finetune")
    if rep["completed"]:
        sd = torch.load(out_dir / "out" / f"TxGNN_{a.arm}_{a.seed}_pregenerated_test" / "finetune" / "model.pt", map_location="cpu", weights_only=True)
        rep["saved_has_P_and_z"] = "layer2.h1_inject.P.weight" in sd and "layer2.h1_inject.z" in sd
        rep["saved_equals_best_model"] = bool(rep["saved_has_P_and_z"] and torch.equal(sd["layer2.h1_inject.P.weight"], st["best_P"])
                                              and torch.equal(sd["layer2.h1_inject.z"], st["best_z"]))
    (out_dir / f"report_{a.arm}.json").write_text(json.dumps(rep, indent=2))
    print("[smoke_jk] rapport :", out_dir / f"report_{a.arm}.json", "| termine :", rep["completed"], flush=True)
    sys.exit(0 if rep["completed"] else 1)


if __name__ == "__main__":
    main()
