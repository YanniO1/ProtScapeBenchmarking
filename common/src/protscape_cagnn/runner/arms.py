"""Les bras (A a E, puis F et G exploratoires) et le decodage (bras, graine) <- ``$SLURM_ARRAY_TASK_ID``.

COMPOSITION DES BRAS : DECISION DU PROJET DU 2026-12-09
--------------------------------------------------------------
Elle remplace le tableau du §8 de ``00-contexte.md`` (note de passation du 2026-12-09, hors depot) :

=====  ===========================================  ==========================
Bras   Features du type ``gene/protein`` (genes      Attention
       couverts uniquement)
=====  ===========================================  ==========================
A      Xavier gele : le depot tel quel               -
B      ProtScape, MOYENNE PERMUTEE entre genes, gele -
C      ProtScape, MOYENNE sur les contextes, gele    -
D      ProtScape, SACS passes dans une attention     ABMIL 100 dim NEUVE,
       neuve                                         entrainee avec TxGNN
E      ProtScape, SACS PERMUTES entre genes, meme    meme ABMIL que D,
       attention que D : le controle de D            entrainee avec TxGNN
=====  ===========================================  ==========================

Pourquoi chaque comparaison voisine isole un facteur : A->B la distribution et
la couverture ; B->C le contenu biologique ; C->D l'attention contre la moyenne
(+ l'adaptation, voir ``CellAwareGNN/docs/abmil-pretrain-gap.md``) ; E->D le contenu biologique
DANS le regime attention. Les 12 828 noeuds non couverts gardent partout le meme
Xavier (meme graine d'initialisation que A).

Pourquoi D et E partagent la graine d'initialisation de l'attention : une
difference D-E ne doit pas venir d'un tirage different des poids.

BRAS J ET K (voie « entre les deux couches », exploratoires, decides apres A..G) : voir
``TxGNN/docs/arms-jk.md`` et ``injection/h1.py``. Indices ``35 + (graine - 1) * 2 + (0 pour J, 1 pour K)``,
soit 35 a 44 pour les graines 1 a 5. H et I restent reservees a la voie « graphe ».

BRAS EXPLORATOIRES F ET G (decides le 2026-12-09, APRES les resultats des graines 1 a 3)
------------------------------------------------------------------------------------------
Ils ne faisaient pas partie du plan initial : a lire comme exploratoires, pas comme des
comparaisons pre-enregistrees (``docs/diagnostic-protscape.md``). Details : ``injection/variants.py``.

=====  ===============================================================  ==========
Bras   Features du type ``gene/protein``                                 Attention
=====  ===============================================================  ==========
F      « constant » : le MEME vecteur pour les 27 610 noeuds             -
G      (Xavier de A + ProtScape moyenne) / sqrt(2), genes couverts       -
       uniquement ; les 12 828 autres gardent le Xavier de A
=====  ===============================================================  ==========

NUMEROTATION : A..E inchangee (``tache = indice_graine * 5 + indice_bras``, 0..24). F et G
prennent les indices SUIVANTS, sans toucher aux anciens :
``tache = 25 + (graine - 1) * 2 + (0 pour F, 1 pour G)``, soit 25..34 pour les graines 1 a 5.

ORDRE DES TACHES (A..E) : seed-major. ``tache = indice_graine * 5 + indice_bras``. Si le
tableau est interrompu, on dispose de graines COMPLETES (les 5 bras sur la meme
graine), donc de contrastes apparies, plutot que d'un bras sur 5 graines et rien
sur les autres.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

SEEDS: Tuple[int, ...] = (1, 2, 3, 4, 5)
#: Graine FIXE de la projection 1536 -> 100 : partagee par tous les bras et toutes les graines.
PROJECTION_SEED = 0


@dataclass(frozen=True)
class Arm:
    key: str
    name: str
    source: str       # 'xavier' | 'mean' | 'bags' | 'constant' (F) | 'mean_plus_xavier' (G) | 'h1_mean' (J, K)
    permuted: bool
    attention: bool   # ABMIL entraine avec TxGNN a l'affinage

    @property
    def injects(self) -> bool:
        return self.source != "xavier"

    @property
    def h1_route(self) -> bool:
        """J et K : ProtScape ajoute ENTRE les deux couches (``inp`` reste le Xavier de A)."""
        return self.source == "h1_mean"

    @property
    def needs_features(self) -> bool:
        """Le bras lit ``--features`` : tous sauf A (rien) et F (vecteur constant tire du Xavier de A)."""
        return self.source not in ("xavier", "constant")


ARMS = {a.key: a for a in (
    Arm("A", "Xavier gele (depot tel quel)", "xavier", False, False),
    Arm("B", "ProtScape moyenne permutee, gele", "mean", True, False),
    Arm("C", "ProtScape moyenne, gele", "mean", False, False),
    Arm("D", "ProtScape sacs + attention neuve 100 dim entrainee", "bags", False, True),
    Arm("E", "ProtScape sacs permutes + attention neuve (controle de D)", "bags", True, True),
    # exploratoires, decides apres les resultats (voir l'en-tete du module)
    Arm("F", "constant : meme vecteur pour tous les gene/protein (exploratoire)", "constant", False, False),
    Arm("G", "(Xavier de A + ProtScape moyenne)/sqrt(2), couverts (exploratoire)", "mean_plus_xavier", False, False),
    # voie « entre les deux couches » (decidee apres avoir vu A..G) : TxGNN/docs/arms-jk.md
    Arm("J", "ProtScape moyenne ajoutee a h1 des genes via P entrainable (exploratoire)", "h1_mean", False, False),
    Arm("K", "idem avec la moyenne PERMUTEE entre genes couverts (controle de J, exploratoire)", "h1_mean", True, False),
)}
ARM_ORDER = ("A", "B", "C", "D", "E")      # numerotation d'origine : ne pas modifier
EXTRA_ARM_ORDER = ("F", "G")               # taches 25 a 34
JK_ARM_ORDER = ("J", "K")                  # taches 35 a 44 ; H et I restent reservees a la voie « graphe »
EXPLORATORY = frozenset(EXTRA_ARM_ORDER + JK_ARM_ORDER)
N_BASE_TASKS = len(SEEDS) * len(ARM_ORDER)  # 25 : A..E
N_FG_END = N_BASE_TASKS + len(SEEDS) * len(EXTRA_ARM_ORDER)  # 35 : fin des taches F, G
N_TASKS = N_FG_END + len(SEEDS) * len(JK_ARM_ORDER)  # 45


@dataclass(frozen=True)
class RunConfig:
    arm: Arm
    seed: int
    split: str = "pregenerated_test"  # reference de comparaison : chemin d'import (§5)
    test_size: float = 0.3
    epochs: int = 500
    exclude_rev: bool = True          # CAGNN_EXCLUDE_REV=1 : tous les runs a venir (§3.4)

    @property
    def perm_seed(self) -> int:
        """Graine de la permutation (bras B et E) : la graine d'entrainement, donc un tirage par graine."""
        return self.seed

    @property
    def abmil_seed(self) -> int:
        """Graine d'init de l'attention (D et E) : la meme pour D et E a graine egale."""
        return self.seed

    @property
    def name(self) -> str:
        return f"{self.arm.key}_{self.seed}"


def decode_task(task_id: int) -> RunConfig:
    """``$SLURM_ARRAY_TASK_ID`` -> (bras, graine).

    0..24 : A..E, seed-major (``graine * 5 + bras``). 25..34 : F et G,
    ``25 + (graine - 1) * 2 + (0 pour F, 1 pour G)``. 35..44 : J et K,
    ``35 + (graine - 1) * 2 + (0 pour J, 1 pour K)``.
    """
    if not 0 <= task_id < N_TASKS:
        raise ValueError(f"task_id {task_id} hors de 0..{N_TASKS - 1}")
    if task_id < N_BASE_TASKS:
        seed = SEEDS[task_id // len(ARM_ORDER)]
        return RunConfig(arm=ARMS[ARM_ORDER[task_id % len(ARM_ORDER)]], seed=seed)
    if task_id < N_FG_END:
        k = task_id - N_BASE_TASKS
        return RunConfig(arm=ARMS[EXTRA_ARM_ORDER[k % len(EXTRA_ARM_ORDER)]], seed=SEEDS[k // len(EXTRA_ARM_ORDER)])
    k = task_id - N_FG_END
    return RunConfig(arm=ARMS[JK_ARM_ORDER[k % len(JK_ARM_ORDER)]], seed=SEEDS[k // len(JK_ARM_ORDER)])


def task_id_for(arm_key: str, seed: int) -> int:
    """Inverse de ``decode_task``."""
    if arm_key in ARM_ORDER:
        return SEEDS.index(seed) * len(ARM_ORDER) + ARM_ORDER.index(arm_key)
    if arm_key in EXTRA_ARM_ORDER:
        return N_BASE_TASKS + SEEDS.index(seed) * len(EXTRA_ARM_ORDER) + EXTRA_ARM_ORDER.index(arm_key)
    return N_FG_END + SEEDS.index(seed) * len(JK_ARM_ORDER) + JK_ARM_ORDER.index(arm_key)


def config_for(arm_key: str, seed: int) -> RunConfig:
    return RunConfig(arm=ARMS[arm_key], seed=seed)


# --- Plan reduit (decision du projet, 2026-12-09) -----------------------------------
#: Bras A a D seulement (E n'est pas lance), graines 1 a 3.
REDUCED_ARMS = ("A", "B", "C", "D")
REDUCED_SEEDS = (1, 2, 3)
#: A graine 1 est ECARTE : deja fait (``reimport_5243225``, 0,7976, meme protocole).
REDUCED_EXCLUDED = frozenset({("A", 1)})


def reduced_plan_tasks() -> list:
    """Indices de tableau (de la numerotation a 25 taches) du plan reduit : 11 taches.

    Pourquoi on garde la numerotation complete et non une numerotation 0..10 : un seul
    decodage (``decode_task``) pour tous les plans, donc un seul endroit ou se tromper.
    Le prix : l'argument ``--array`` n'est pas contigu.
    """
    out = []
    for seed in REDUCED_SEEDS:
        for arm in REDUCED_ARMS:
            if (arm, seed) not in REDUCED_EXCLUDED:
                out.append(SEEDS.index(seed) * len(ARM_ORDER) + ARM_ORDER.index(arm))
    return sorted(out)


#: Plan des bras exploratoires F et G, graines 1 a 3 (decision du 2026-12-09).
EXPLORATORY_SEEDS = (1, 2, 3)


def exploratory_plan_tasks() -> list:
    """Indices des bras F et G pour les graines 1 a 3 : 25..30 (contigus)."""
    return sorted(task_id_for(a, s) for s in EXPLORATORY_SEEDS for a in EXTRA_ARM_ORDER)


def jk_plan_tasks(seeds=SEEDS) -> list:
    """Indices de J et K : 35 a 44 pour les 5 graines (``--array=35-44``)."""
    return sorted(task_id_for(a, s) for s in seeds for a in JK_ARM_ORDER)


def slurm_array_spec(tasks) -> str:
    """``[1, 2, 3, 5, 6]`` -> ``'1-3,5-6'`` (syntaxe ``--array`` de SLURM, sans le plafond ``%N``)."""
    tasks = sorted(tasks)
    parts, start = [], tasks[0]
    for prev, cur in zip(tasks, tasks[1:] + [None]):
        if cur is None or cur != prev + 1:
            parts.append(f"{start}-{prev}" if prev > start else f"{start}")
            start = cur
    return ",".join(parts)
