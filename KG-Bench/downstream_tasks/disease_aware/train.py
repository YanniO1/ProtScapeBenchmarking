"""Train and evaluate the disease-aware scorer on concatenated (protein, disease, label) rows.

Each task keeps its saved folds (or --shared-folds for one fold per protein across
all diseases): fold 0 is test, the --fold argument (1-5) is
validation, the other four folds train. One JSON per (mode, embedding,
held-out disease, seed, fold); existing JSONs are skipped.

  --mode seen   train on all diseases, test fold 0 of every disease
  --mode lodo   drop --heldout from training and validation entirely; test on
                its fold 0 (and, as an extra, on all of its rows)
  --embedding protscape  gated ABMIL over [context protein vec ; cell vec] bags,
                         ProtScape genetic disease vectors
  --embedding esm2       ESM2 (BOS) protein vectors, ESM2 genetic disease vectors

Usage: python -m downstream_tasks.disease_aware.train --mode seen --seed 0 --fold 1
"""

import argparse
import copy
import json
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

from ..data.partitions import load_task_partition
from .model import ABMILEncoder, PairScorer, VectorEncoder
from .settings import DISEASES, load_settings, task_name


# ------------------------------------------------------------------ data
def load_rows(settings, diseases, shared_folds=False):
    shared = None
    if shared_folds:
        path = settings.cache_dir / "shared_folds.json"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Run python -m downstream_tasks.disease_aware.shared_folds first."
            )
        shared = json.loads(path.read_text())["folds"]

    prot, dis, y, fold = [], [], [], []
    for d in diseases:
        genes, labels, _, plan = load_task_partition(task_name(d), settings.label_csv(d))
        f = np.full(len(genes), -1, dtype=np.int64)
        if shared is not None:
            # One fold per protein, so a test protein never trains under another disease.
            f[:] = [shared[g] for g in genes]
        else:
            for k, idx in enumerate(plan.folds):
                f[idx] = k
        prot += genes
        dis += [d] * len(genes)
        y.append(labels[:, 0])
        fold.append(f)
    return np.array(prot), np.array(dis), np.concatenate(y).astype(np.float32), np.concatenate(fold)


def bag_rows(ptr, prots):
    """Flat instance rows, bag index and offsets for the given proteins (same device as ptr)."""
    starts = ptr[prots]
    sizes = ptr[prots + 1] - starts
    batch = torch.repeat_interleave(torch.arange(len(prots), device=ptr.device), sizes)
    first = torch.cumsum(sizes, 0) - sizes
    rows = starts[batch] + torch.arange(int(sizes.sum()), device=ptr.device) - first[batch]
    bptr = torch.zeros(len(prots) + 1, dtype=torch.long, device=ptr.device)
    bptr[1:] = torch.cumsum(sizes, 0)
    return rows, batch, bptr


class Proteins:
    """Protein inputs, z-scored with statistics of the training proteins, on the device."""

    def __init__(self, settings, embedding, train_genes, device):
        self.embedding = embedding
        cache = settings.cache_dir
        if embedding == "protscape":
            b = torch.load(cache / "hc_bags.pt", weights_only=True)
            cells = torch.load(
                settings.inference_root / settings.inference_model / "cell_embeddings.pt",
                weights_only=True,
            )
            self.genes = b["genes"]
            lookup = torch.full((max(int(c) for c in cells["cell_ids"]) + 1,), -1, dtype=torch.long)
            lookup[torch.tensor([int(c) for c in cells["cell_ids"]])] = torch.arange(len(cells["cell_ids"]))
            cell_row = lookup[b["ctx"]]
            if (cell_row < 0).any():
                raise ValueError("Context ids missing from cell_embeddings.pt")
            X, C, ptr = b["X"].float(), cells["embeddings"].float(), b["ptr"]
            index = {g: i for i, g in enumerate(self.genes)}
            tr = torch.tensor(sorted(index[g] for g in train_genes))
            rows, _, _ = bag_rows(ptr, tr)
            # Instance-level statistics, as zscore_normalize_bags does on [protein ; cell].
            mx, sx = X[rows].mean(0), X[rows].std(0).clamp_min(1e-8)
            cr = C[cell_row[rows]]
            mc, sc = cr.mean(0), cr.std(0).clamp_min(1e-8)
            self.X = ((X - mx) / sx).to(device)
            self.C = ((C - mc) / sc).to(device)
            self.cell_row = cell_row.to(device)
            self.ptr = ptr.to(device)
            self.ctx = b["ctx"].to(device)
            self.dim = X.shape[1] + C.shape[1]
            self.cell_ids = [int(c) for c in cells["cell_ids"]]
            self.cell_names = [str(c) for c in cells["cell_names"]]
        else:
            e = torch.load(cache / "esm2.pt", weights_only=True)
            self.genes = e["genes"]
            X = e["X"].float()
            index = {g: i for i, g in enumerate(self.genes)}
            tr = torch.tensor(sorted(index[g] for g in train_genes))
            mx, sx = X[tr].mean(0), X[tr].std(0).clamp_min(1e-8)
            self.X = ((X - mx) / sx).to(device)
            self.dim = X.shape[1]
        self.index = {g: i for i, g in enumerate(self.genes)}

    def inputs(self, prots):
        if self.embedding == "protscape":
            rows, batch, bptr = bag_rows(self.ptr, prots)
            x = torch.cat([self.X[rows], self.C[self.cell_row[rows]]], dim=1)
            return (x, batch, bptr), rows
        return (self.X[prots],), None


# ------------------------------------------------------------------ metrics
def per_disease(y, p, dis):
    out = {}
    for d in sorted(set(dis)):
        m = dis == d
        n_pos = int(y[m].sum())
        rec = {"n": int(m.sum()), "n_pos": n_pos}
        if 0 < n_pos < m.sum():
            rec["auroc"] = float(roc_auc_score(y[m], p[m]))
            rec["auprc"] = float(average_precision_score(y[m], p[m]))
        out[d] = rec
    return out


def macro(metrics, key):
    vals = [m[key] for m in metrics.values() if key in m]
    return float(np.mean(vals)) if vals else float("nan")


# ------------------------------------------------------------------ model helpers
def encode(encoder, store, prots, chunk=256):
    return torch.cat([encoder(*store.inputs(prots[i:i + chunk])[0]) for i in range(0, len(prots), chunk)])


@torch.no_grad()
def predict(encoder, scorer, store, E, pi, di):
    encoder.eval()
    scorer.eval()
    uniq, inv = torch.unique(pi, return_inverse=True)
    z = encode(encoder, store, uniq)
    return torch.sigmoid(scorer(z[inv], E[di])).cpu().numpy()


@torch.no_grad()
def context_attention(encoder, store, chunk=256):
    """Mean attention per context relative to uniform (weight x bag size), heads averaged."""
    encoder.eval()
    n_cells = len(store.cell_ids)
    total = torch.zeros(n_cells, device=store.X.device)
    count = torch.zeros(n_cells, device=store.X.device)
    prots = torch.arange(len(store.genes), device=store.X.device)
    for i in range(0, len(prots), chunk):
        (x, batch, bptr), rows = store.inputs(prots[i:i + chunk])
        _, att = encoder(x, batch, bptr, return_attention=True)
        sizes = (bptr[1:] - bptr[:-1])[batch].float()
        rel = att.float().mean(dim=1) * sizes
        c = store.cell_row[rows]
        total.index_add_(0, c, rel)
        count.index_add_(0, c, torch.ones_like(rel))
    mean = (total / count.clamp_min(1)).cpu().tolist()
    return {
        str(cid): {"name": name, "rel_attention": round(m, 5), "n_instances": int(n)}
        for cid, name, m, n in zip(store.cell_ids, store.cell_names, mean, count.cpu().tolist())
    }


# ------------------------------------------------------------------ one fold
def run_fold(args, settings, rows, E, dmap, val_fold, out_path, device):
    t0 = time.time()
    P, Dn, Y, F = rows
    train_d = [d for d in args.diseases if d != args.heldout]
    test_d = [args.heldout] if args.mode == "lodo" else list(args.diseases)
    in_train_d = np.isin(Dn, train_d)
    tr = in_train_d & (F != 0) & (F != val_fold)
    va = in_train_d & (F == val_fold)
    te = np.isin(Dn, test_d) & (F == 0)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    store = Proteins(settings, args.embedding, set(P[tr]), device)
    pi = torch.tensor([store.index[g] for g in P], device=device)
    di = torch.tensor([dmap[d] for d in Dn], device=device)
    yt = torch.tensor(Y, device=device)

    if args.embedding == "protscape":
        encoder = ABMILEncoder(store.dim, args.att_hidden, args.heads, args.dropout)
    else:
        encoder = VectorEncoder(store.dim, args.dropout)
    scorer = PairScorer(encoder.out_dim, E.shape[1], args.e_proj, args.hidden, args.dropout)
    encoder.to(device)
    scorer.to(device)
    params = list(encoder.parameters()) + list(scorer.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    n_pos = float(Y[tr].sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((tr.sum() - n_pos) / max(n_pos, 1), device=device))

    tr_idx = torch.tensor(np.flatnonzero(tr), device=device)
    va_idx = torch.tensor(np.flatnonzero(va), device=device)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    best, best_state, best_epoch, bad, history = -np.inf, None, 0, 0, []
    for epoch in range(1, args.epochs + 1):
        encoder.train()
        scorer.train()
        order = tr_idx[torch.randperm(len(tr_idx), generator=gen).to(device)]
        total = 0.0
        for i in range(0, len(order), args.batch_size):
            b = order[i:i + args.batch_size]
            uniq, inv = torch.unique(pi[b], return_inverse=True)
            z = encoder(*store.inputs(uniq)[0])
            loss = loss_fn(scorer(z[inv], E[di[b]]), yt[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss) * len(b)
        p_val = predict(encoder, scorer, store, E, pi[va_idx], di[va_idx])
        val = per_disease(Y[va], p_val, Dn[va])
        score = macro(val, "auprc")
        history.append([epoch, round(total / len(order), 5), round(score, 5)])
        if np.isfinite(score) and score > best:
            best, best_epoch, bad = score, epoch, 0
            best_state = (copy.deepcopy(encoder.state_dict()), copy.deepcopy(scorer.state_dict()))
        else:
            bad += 1
            if bad >= args.patience:
                break
    encoder.load_state_dict(best_state[0])
    scorer.load_state_dict(best_state[1])

    def evaluate(mask):
        idx = torch.tensor(np.flatnonzero(mask), device=device)
        return per_disease(Y[mask], predict(encoder, scorer, store, E, pi[idx], di[idx]), Dn[mask])

    val = evaluate(va)
    test = evaluate(te)
    # Protein overlap across tasks: test positives already seen as positives in training rows.
    train_pos = set(P[tr & (Y > 0)])
    overlap, novel = {}, {}
    for d in test_d:
        m = te & (Dn == d)
        pos_d = set(P[m & (Y > 0)])
        other_train_pos = set(P[tr & (Y > 0) & (Dn != d)])
        other_any_pos = set(P[in_train_d & (Y > 0) & (Dn != d)])  # any fold of the training diseases
        overlap[d] = {
            "n_test_pos": len(pos_d),
            "test_pos_also_pos_in_train_rows": len(pos_d & other_train_pos),
            "test_pos_also_pos_for_a_training_disease_any_fold": len(pos_d & other_any_pos),
        }
        keep = m & ~np.isin(P, sorted(other_train_pos))
        if keep.any():
            novel.update(evaluate(keep))
    result = {
        "mode": args.mode, "embedding": args.embedding, "heldout": args.heldout,
        "seed": args.seed, "val_fold": val_fold, "diseases": list(args.diseases),
        "shared_folds": bool(args.shared_folds),
        "hyperparameters": {k: getattr(args, k) for k in (
            "lr", "weight_decay", "batch_size", "epochs", "patience", "dropout",
            "att_hidden", "heads", "e_proj", "hidden")},
        "n_rows": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
        "best_epoch": best_epoch, "epochs_run": len(history), "val_select_auprc": best,
        "val": val, "test": test,
        "test_macro": {"auroc": macro(test, "auroc"), "auprc": macro(test, "auprc")},
        "test_novel_proteins": novel,
        "overlap": overlap,
        "history": history,
    }
    if args.mode == "lodo":
        result["test_all_rows"] = evaluate(Dn == args.heldout)
    if args.embedding == "protscape" and args.mode == "seen":
        result["context_attention"] = context_attention(encoder, store)
    result["seconds"] = round(time.time() - t0, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result))
    tmp.rename(out_path)
    print(f"[OK] {out_path.name}: best epoch {best_epoch}/{len(history)}, val AUPRC {best:.3f}, "
          f"test AUROC {result['test_macro']['auroc']:.3f} AUPRC {result['test_macro']['auprc']:.3f} "
          f"({result['seconds']}s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["seen", "lodo"], required=True)
    parser.add_argument("--heldout", default=None, help="Disease id held out (lodo).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fold", type=int, nargs="*", default=[1, 2, 3, 4, 5], help="Validation fold(s).")
    parser.add_argument("--embedding", choices=["protscape", "esm2"], default="protscape")
    parser.add_argument("--diseases", nargs="*", default=list(DISEASES), help="Subset for smoke tests.")
    parser.add_argument("--tag", default="", help="Output subfolder prefix, e.g. smoke.")
    parser.add_argument(
        "--shared-folds", action="store_true",
        help="Use one fold per protein, shared by all diseases, instead of each task's "
             "saved folds, so a test protein is absent from training everywhere.",
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--att-hidden", type=int, default=256)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--e-proj", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=256)
    args = parser.parse_args()
    if args.mode == "lodo" and args.heldout not in args.diseases:
        parser.error("--mode lodo needs --heldout from --diseases")
    if args.mode == "seen":
        args.heldout = None
    if any(f not in range(1, 6) for f in args.fold):
        parser.error("--fold must be in 1..5 (fold 0 is test)")

    settings = load_settings()
    tag = args.tag or ("shared" if args.shared_folds else ".")
    base = settings.output_dir / tag / args.mode / args.embedding / (args.heldout or "all")
    todo = [f for f in args.fold if not (base / f"seed{args.seed}_fold{f}.json").exists()]
    if not todo:
        print(f"[SKIP] all requested folds done in {base}")
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}; folds to run {todo}", flush=True)
    dv = torch.load(settings.cache_dir / "disease_vectors.pt", weights_only=True)
    dmap = {d: i for i, d in enumerate(dv["diseases"])}
    E = dv[args.embedding].to(device)
    rows = load_rows(settings, args.diseases, args.shared_folds)
    for f in todo:
        run_fold(args, settings, rows, E, dmap, f, base / f"seed{args.seed}_fold{f}.json", device)


if __name__ == "__main__":
    main()
