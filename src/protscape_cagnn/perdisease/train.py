"""Entrainement et evaluation d'une graine de validation croisee, pour les cinq variantes.

PROTOCOLE (identique pour toutes les variantes ; seule la ponderation/les vecteurs changent)
--------------------------------------------------------------------------------------------
* Plis externes : ``folds.outer_folds`` (5 plis, groupes par signature de cibles, stratifies).
* Validation interne : ``folds.inner_split`` dans le jeu d'entrainement ; ELLE SEULE sert a l'arret precoce.
* Perte : BCE avec REECHANTILLONNAGE de negatifs a chaque epoque (tous les positifs + ``NEG_RATIO`` fois plus de negatifs
  tires a neuf) et ``pos_weight = NEG_RATIO`` : le gradient voit des classes equilibrees sans passer 3 000 sacs par epoque.
* Adam, ``lr=1e-4`` et ``weight_decay=1e-4`` (valeurs du nom du dossier de la release), 100 epoques maximum, patience 15,
  lots de 32 medicaments. Rien n'est regle sur les plis de test : ces constantes sont fixees ici, avant les resultats.
* Critere d'arret : perte de validation EQUILIBREE (moyenne de la perte des positifs et de celle des negatifs). On ne prend
  pas l'AUPRC de validation : avec ~5 positifs de validation elle est en escalier, la perte est lisse.
* A graine egale, les quatre reseaux (reel, moyenne, permute, aleatoire) partent des MEMES poids initiaux
  (meme graine torch, memes formes) et voient les MEMES lots de negatifs.
* Base de popularite : regression logistique sur ``log1p(nb d'indications pour d'AUTRES maladies)`` et ``log1p(nb de cibles
  couvertes)``, equilibree par classe, sans embeddings. Le nombre d'indications EXCLUT la maladie visee.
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
    """Entraine une tete ; renvoie ``(modele au meilleur epoch, infos)``."""
    import torch
    torch.manual_seed(seed)
    if table_t is None:
        table_t = torch.from_numpy(v.table).to(device)
    model = BagClassifier(v.table.shape[1], uniform=uniform).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng([seed, 1])          # meme suite de negatifs pour toutes les variantes
    pos, neg = fit_idx[y[fit_idx] == 1], fit_idx[y[fit_idx] == 0]
    if len(pos) == 0 or (y[val_idx] == 1).sum() == 0:
        raise ValueError("entrainement ou validation sans positif : plis incompatibles avec si peu de positifs")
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
