"""Training and evaluation of one cross-validation seed, for the five variants.

PROTOCOL (identical for all variants; only the weighting/vectors change)
----------------------------------------------------------------------------
* Outer folds: ``folds.outer_folds`` (5 folds, grouped by target signature, stratified).
* Internal validation: ``folds.inner_split`` within the training set; it ALONE is used for early stopping.
* Loss: BCE with negative RESAMPLING at every epoch (all the positives + ``NEG_RATIO`` times as many freshly
  drawn negatives) and ``pos_weight = NEG_RATIO``: the gradient sees balanced classes without going over 3,000 bags per epoch.
* Adam, ``lr=1e-4`` and ``weight_decay=1e-4`` (values from the release folder name), 100 epochs maximum, patience 15,
  batches of 32 drugs. Nothing is tuned on the test folds: these constants are fixed here, before the results.
* Stopping criterion: BALANCED validation loss (mean of the positives' loss and the negatives' loss). Validation
  AUPRC is not used: with ~5 validation positives it is a step function, the loss is smooth.
* At equal seed, the four networks (real, mean, permuted, random) start from the SAME initial weights
  (same torch seed, same shapes) and see the SAME batches of negatives.
* Popularity baseline: logistic regression on ``log1p(number of indications for OTHER diseases)`` and ``log1p(number of
  covered targets)``, class-balanced, no embeddings. The number of indications EXCLUDES the target disease.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .inputs import VariantInputs, make_batch
from .model import BagClassifier

NEG_RATIO = 10
LR = 1e-4
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 100
PATIENCE = 15
BATCH = 32
EVAL_CHUNK = 64


@dataclass
class TrainConfig:
    lr: float = LR
    weight_decay: float = WEIGHT_DECAY
    max_epochs: int = MAX_EPOCHS
    patience: int = PATIENCE
    batch: int = BATCH
    neg_ratio: int = NEG_RATIO
    eval_chunk: int = EVAL_CHUNK


def predict(model, v: VariantInputs, table_t, idx: np.ndarray, device, chunk: int) -> np.ndarray:
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for a in range(0, len(idx), chunk):
            x, o = make_batch(v, idx[a:a + chunk], table_t, device)
            out.append(model(x, o).float().cpu().numpy())
    return np.concatenate(out) if out else np.empty(0)


def balanced_val_loss(logits: np.ndarray, y: np.ndarray) -> float:
    z = np.asarray(logits, dtype=np.float64)
    loss = np.logaddexp(0, -z) * y + np.logaddexp(0, z) * (1 - y)     # BCE stable
    return float(0.5 * (loss[y == 1].mean() + loss[y == 0].mean()))


def train_one(v: VariantInputs, uniform: bool, y: np.ndarray, fit_idx: np.ndarray, val_idx: np.ndarray, seed: int,
              device, cfg: TrainConfig = TrainConfig(), table_t=None):
    """Trains one head; returns ``(model at the best epoch, info)``."""
    import torch
    torch.manual_seed(seed)
    if table_t is None:
        table_t = torch.from_numpy(v.table).to(device)
    model = BagClassifier(v.table.shape[1], uniform=uniform).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng([seed, 1])          # same sequence of negatives for all variants
    pos, neg = fit_idx[y[fit_idx] == 1], fit_idx[y[fit_idx] == 0]
    if len(pos) == 0 or (y[val_idx] == 1).sum() == 0:
        raise ValueError("training or validation with no positive: folds incompatible with so few positives")
    pw = torch.tensor(float(cfg.neg_ratio), device=device)
    best, best_state, bad, hist = float("inf"), None, 0, []
    for ep in range(cfg.max_epochs):
        model.train()
        n_neg = min(cfg.neg_ratio * len(pos), len(neg))
        ids = np.concatenate([pos, rng.choice(neg, size=n_neg, replace=False)])
        rng.shuffle(ids)
        for a in range(0, len(ids), cfg.batch):
            b = ids[a:a + cfg.batch]
            x, o = make_batch(v, b, table_t, device)
            lab = torch.from_numpy(y[b].astype(np.float32)).to(device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x, o), lab, pos_weight=pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        vl = balanced_val_loss(predict(model, v, table_t, val_idx, device, cfg.eval_chunk), y[val_idx])
        hist.append(vl)
        if vl < best - 1e-6:
            best, bad, best_state = vl, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, table_t, {"best_val_loss": best, "epochs": len(hist), "best_epoch": int(np.argmin(hist)) + 1}


def popularity_scores(n_ind_other: np.ndarray, n_targets: np.ndarray, y: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    X = np.log1p(np.stack([n_ind_other, n_targets], axis=1).astype(np.float64))
    mu, sd = X[train_idx].mean(0), X[train_idx].std(0)
    sd[sd == 0] = 1.0
    clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit((X[train_idx] - mu) / sd, y[train_idx])
    return clf.decision_function((X - mu) / sd)
