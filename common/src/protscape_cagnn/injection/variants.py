"""Features of the exploratory arms F ("constant") and G ("ProtScape + random").

STATUS: EXPLORATORY arms, decided AFTER seeing the results of seeds 1 to 3
(``docs/diagnostic-protscape.md``). They were not in the initial plan; their
result is not presented as a pre-registered comparison.

Pure functions (torch), testable without TxGNN.

ARM F: a CONSTANT vector for all ``gene/protein``
--------------------------------------------------
Question: does the model use the features for anything other than as identifiers?
If all genes have the same vector, nothing distinguishes them at the input any more.

The vector is the MEAN of A's Xavier vectors (same seed) over all
``gene/protein`` nodes, RESCALED (``rescale=True``) so that its mean
squared value per component equals the standard deviation of A's Xavier.
Why this rescaling: the raw mean of 27,610 independent draws has a standard
deviation of 1/sqrt(27,610) = 0.6 % of a single draw's; the inputs would be
near zero and the first layer would see a signal ~170 times smaller than in
every other arm. That would measure "crushed inputs", not "no identifiers".
``rescale=False`` gives the raw mean (not used by default, for anyone who wants
to compare it).

ARM G: (A's Xavier + ProtScape) / sqrt(2) on the covered genes
----------------------------------------------------------------
Question: does ProtScape help when the random identification is KEPT?

Choice of scale ``1/sqrt(2)``. ``X`` (A's Xavier) and ``M`` (``mean.npy``) already
each have the target standard deviation ``s`` (``M`` was rescaled for that).
For two zero-mean, INDEPENDENT variables, ``var(X+M) = 2 s^2``: dividing
by ``sqrt(2)`` gives back ``s^2``. The two contributions thus carry the same weight (50/50
in variance) and the first layer sees the same scale as in A, B and C.
Assumption this calculation rests on: ``X`` and ``M`` are uncorrelated;
this holds in practice because ``X`` is drawn at random independently of ``M``,
but the identity is exact only in expectation (the gap on a real set is bounded
by the test, at 1 %). Another weight ``alpha`` (``X + alpha M``) would change the scale
and would need re-normalising; not tried here.

The uncovered genes keep EXACTLY A's Xavier (same checksum).
"""

from __future__ import annotations

import math

import torch


def constant_vector(base: torch.Tensor, rescale: bool = True) -> torch.Tensor:
    """Vecteur unique ``(d,)`` : moyenne des lignes de ``base`` (Xavier de A), a l'echelle de ``base``."""
    v = base.detach().double().mean(0)
    if rescale:
        rms = v.pow(2).mean().sqrt()
        if float(rms) == 0.0:
            raise ValueError("moyenne identiquement nulle : mise a l'echelle impossible")
        v = v * (base.detach().double().std() / rms)
    return v.to(base.dtype)


def mix_xavier_and_mean(xavier_rows: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
    """``(X + M) / sqrt(2)`` for the covered genes; ``X`` = A's Xavier on these nodes, ``M`` = ProtScape."""
    if xavier_rows.shape != mean.shape:
        raise ValueError(f"formes differentes : {tuple(xavier_rows.shape)} et {tuple(mean.shape)}")
    return (xavier_rows.detach() + mean.detach().to(xavier_rows.dtype)) / math.sqrt(2.0)
