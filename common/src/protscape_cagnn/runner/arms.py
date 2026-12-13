"""The arms (A to E, then exploratory F and G) and the decoding (arm, seed) <- ``$SLURM_ARRAY_TASK_ID``.

COMPOSITION OF THE ARMS: PROJECT DECISION OF 2026-12-09
--------------------------------------------------------------
It replaces the table of §8 of ``00-contexte.md`` (handoff note of 2026-12-09, outside the repository):

=====  ===========================================  ==========================
Arm    Features of the ``gene/protein`` type         Attention
       (covered genes only)
=====  ===========================================  ==========================
A      Frozen Xavier: the repository as is           -
B      ProtScape, PERMUTED MEAN between genes,        -
       frozen
C      ProtScape, MEAN over the contexts, frozen      -
D      ProtScape, BAGS passed through a NEW           NEW 100-dim ABMIL,
       attention                                      trained with TxGNN
E      ProtScape, BAGS PERMUTED between genes, same   same ABMIL as D,
       attention as D: the control of D               trained with TxGNN
=====  ===========================================  ==========================

Why each neighbouring comparison isolates a factor: A->B the distribution and
the coverage; B->C the biological content; C->D attention against the mean
(+ the adaptation, see ``CellAwareGNN/docs/abmil-pretrain-gap.md``); E->D the biological content
WITHIN the attention regime. The 12,828 uncovered nodes keep the same
Xavier everywhere (same init seed as A).

Why D and E share the attention's init seed: a
D-E difference should not come from a different draw of the weights.

ARMS J AND K (the "between the two layers" route, exploratory, decided after A..G): see
``TxGNN/docs/arms-jk.md`` and ``injection/h1.py``. Indices ``35 + (seed - 1) * 2 + (0 for J, 1 for K)``,
i.e. 35 to 44 for seeds 1 to 5. H and I stay reserved for the "graph" route.

EXPLORATORY ARMS F AND G (decided on 2026-12-09, AFTER the results of seeds 1 to 3)
------------------------------------------------------------------------------------------
They were not part of the initial plan: read as exploratory, not as
pre-registered comparisons (``docs/diagnostic-protscape.md``). Details: ``injection/variants.py``.

=====  ===============================================================  ==========
Arm    Features of the ``gene/protein`` type                             Attention
=====  ===============================================================  ==========
F      "constant": the SAME vector for all 27,610 nodes                  -
G      (A's Xavier + ProtScape mean) / sqrt(2), covered genes             -
       only; the other 12,828 keep A's Xavier
=====  ===============================================================  ==========

NUMBERING: A..E unchanged (``task = seed_index * 5 + arm_index``, 0..24). F and G
take the FOLLOWING indices, without touching the old ones:
``task = 25 + (seed - 1) * 2 + (0 for F, 1 for G)``, i.e. 25..34 for seeds 1 to 5.

TASK ORDER (A..E): seed-major. ``task = seed_index * 5 + arm_index``. If the
array is interrupted, COMPLETE seeds are available (the 5 arms on the same
seed), hence paired contrasts, rather than one arm over 5 seeds and nothing
on the others.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

SEEDS: Tuple[int, ...] = (1, 2, 3, 4, 5)
#: FIXED seed of the 1536 -> 100 projection: shared by all arms and all seeds.
PROJECTION_SEED = 0


@dataclass(frozen=True)
class Arm:
    key: str
    name: str
    source: str       # 'xavier' | 'mean' | 'bags' | 'constant' (F) | 'mean_plus_xavier' (G) | 'h1_mean' (J, K)
    permuted: bool
    attention: bool   # ABMIL trained with TxGNN at finetuning

    @property
    def injects(self) -> bool:
        return self.source != "xavier"

    @property
    def h1_route(self) -> bool:
        """J and K: ProtScape added BETWEEN the two layers (``inp`` stays A's Xavier)."""
        return self.source == "h1_mean"

    @property
    def needs_features(self) -> bool:
        """The arm reads ``--features``: all except A (nothing) and F (constant vector drawn from A's Xavier)."""
        return self.source not in ("xavier", "constant")


ARMS = {a.key: a for a in (
    Arm("A", "Frozen Xavier (repository as is)", "xavier", False, False),
    Arm("B", "ProtScape permuted mean, frozen", "mean", True, False),
    Arm("C", "ProtScape mean, frozen", "mean", False, False),
    Arm("D", "ProtScape bags + new trained 100-dim attention", "bags", False, True),
    Arm("E", "ProtScape permuted bags + new attention (control of D)", "bags", True, True),
    # exploratory, decided after the results (see the module header)
    Arm("F", "constant: same vector for all gene/protein (exploratory)", "constant", False, False),
    Arm("G", "(A's Xavier + ProtScape mean)/sqrt(2), covered (exploratory)", "mean_plus_xavier", False, False),
    # "between the two layers" route (decided after seeing A..G): TxGNN/docs/arms-jk.md
    Arm("J", "ProtScape mean added to h1 of the genes via trainable P (exploratory)", "h1_mean", False, False),
    Arm("K", "same but with the mean PERMUTED between covered genes (control of J, exploratory)", "h1_mean", True, False),
)}
ARM_ORDER = ("A", "B", "C", "D", "E")      # original numbering: do not modify
EXTRA_ARM_ORDER = ("F", "G")               # tasks 25 to 34
JK_ARM_ORDER = ("J", "K")                  # tasks 35 to 44; H and I stay reserved for the "graph" route
EXPLORATORY = frozenset(EXTRA_ARM_ORDER + JK_ARM_ORDER)
N_BASE_TASKS = len(SEEDS) * len(ARM_ORDER)  # 25: A..E
N_FG_END = N_BASE_TASKS + len(SEEDS) * len(EXTRA_ARM_ORDER)  # 35: end of tasks F, G
N_TASKS = N_FG_END + len(SEEDS) * len(JK_ARM_ORDER)  # 45


@dataclass(frozen=True)
class RunConfig:
    arm: Arm
    seed: int
    split: str = "pregenerated_test"  # comparison reference: import path (§5)
    test_size: float = 0.3
    epochs: int = 500
    exclude_rev: bool = True          # CAGNN_EXCLUDE_REV=1: every future run (§3.4)

    @property
    def perm_seed(self) -> int:
        """Seed of the permutation (arms B and E): the training seed, hence one draw per seed."""
        return self.seed

    @property
    def abmil_seed(self) -> int:
        """Attention init seed (D and E): the same for D and E at equal seed."""
        return self.seed

    @property
    def name(self) -> str:
        return f"{self.arm.key}_{self.seed}"


def decode_task(task_id: int) -> RunConfig:
    """``$SLURM_ARRAY_TASK_ID`` -> (arm, seed).

    0..24: A..E, seed-major (``seed * 5 + arm``). 25..34: F and G,
    ``25 + (seed - 1) * 2 + (0 for F, 1 for G)``. 35..44: J and K,
    ``35 + (seed - 1) * 2 + (0 for J, 1 for K)``.
    """
    if not 0 <= task_id < N_TASKS:
        raise ValueError(f"task_id {task_id} outside 0..{N_TASKS - 1}")
    if task_id < N_BASE_TASKS:
        seed = SEEDS[task_id // len(ARM_ORDER)]
        return RunConfig(arm=ARMS[ARM_ORDER[task_id % len(ARM_ORDER)]], seed=seed)
    if task_id < N_FG_END:
        k = task_id - N_BASE_TASKS
        return RunConfig(arm=ARMS[EXTRA_ARM_ORDER[k % len(EXTRA_ARM_ORDER)]], seed=SEEDS[k // len(EXTRA_ARM_ORDER)])
    k = task_id - N_FG_END
    return RunConfig(arm=ARMS[JK_ARM_ORDER[k % len(JK_ARM_ORDER)]], seed=SEEDS[k // len(JK_ARM_ORDER)])


def task_id_for(arm_key: str, seed: int) -> int:
    """Inverse of ``decode_task``."""
    if arm_key in ARM_ORDER:
        return SEEDS.index(seed) * len(ARM_ORDER) + ARM_ORDER.index(arm_key)
    if arm_key in EXTRA_ARM_ORDER:
        return N_BASE_TASKS + SEEDS.index(seed) * len(EXTRA_ARM_ORDER) + EXTRA_ARM_ORDER.index(arm_key)
    return N_FG_END + SEEDS.index(seed) * len(JK_ARM_ORDER) + JK_ARM_ORDER.index(arm_key)


def config_for(arm_key: str, seed: int) -> RunConfig:
    return RunConfig(arm=ARMS[arm_key], seed=seed)


# --- Reduced plan (project decision, 2026-12-09) -----------------------------------
#: Arms A to D only (E is not launched), seeds 1 to 3.
REDUCED_ARMS = ("A", "B", "C", "D")
REDUCED_SEEDS = (1, 2, 3)
#: A seed 1 is SKIPPED: already done (``reimport_5243225``, 0.7976, same protocol).
REDUCED_EXCLUDED = frozenset({("A", 1)})


def reduced_plan_tasks() -> list:
    """Array indices (from the 25-task numbering) of the reduced plan: 11 tasks.

    Why the full numbering is kept rather than a 0..10 numbering: a single
    decoding (``decode_task``) for all plans, hence a single place to get it wrong.
    The price: the ``--array`` argument is not contiguous.
    """
    out = []
    for seed in REDUCED_SEEDS:
        for arm in REDUCED_ARMS:
            if (arm, seed) not in REDUCED_EXCLUDED:
                out.append(SEEDS.index(seed) * len(ARM_ORDER) + ARM_ORDER.index(arm))
    return sorted(out)


#: Plan of the exploratory arms F and G, seeds 1 to 3 (decision of 2026-12-09).
EXPLORATORY_SEEDS = (1, 2, 3)


def exploratory_plan_tasks() -> list:
    """Indices of arms F and G for seeds 1 to 3: 25..30 (contiguous)."""
    return sorted(task_id_for(a, s) for s in EXPLORATORY_SEEDS for a in EXTRA_ARM_ORDER)


def jk_plan_tasks(seeds=SEEDS) -> list:
    """Indices of J and K: 35 to 44 for the 5 seeds (``--array=35-44``)."""
    return sorted(task_id_for(a, s) for s in seeds for a in JK_ARM_ORDER)


def slurm_array_spec(tasks) -> str:
    """``[1, 2, 3, 5, 6]`` -> ``'1-3,5-6'`` (SLURM's ``--array`` syntax, without the ``%N`` cap)."""
    tasks = sorted(tasks)
    parts, start = [], tasks[0]
    for prev, cur in zip(tasks, tasks[1:] + [None]):
        if cur is None or cur != prev + 1:
            parts.append(f"{start}-{prev}" if prev > start else f"{start}")
            start = cur
    return ",".join(parts)
