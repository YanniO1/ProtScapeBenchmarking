"""Extraction des métriques des logs SLURM vers ``results/runs.csv``.

POURQUOI CE MODULE EXISTE
-------------------------
Le script d'entraînement amont n'écrit ni le ``Testing Micro AUPRC``, ni les
AUPRC par relation, ni les pertes par époque : tout cela n'existe que dans le
log SLURM (docs/00-contexte.md §6.5). Or ``/scratch`` est purgeable. Le log
*est* le résultat ; ce module le convertit en un CSV durable et versionnable.

CE QUE LE PARSEUR REFUSE DE SUPPOSER
------------------------------------
* **Un log n'est pas un résultat.** Plusieurs logs du dossier sont des runs
  annulés en plein pré-entraînement. Chaque ligne du CSV porte donc un
  ``status`` (voir :func:`classify`) et seuls les logs ``complete`` ont des
  métriques de test. Aucune métrique n'est inventée ni extrapolée pour un log
  interrompu.
* **Le nom du fichier n'est pas la configuration.** Le job et l'étiquette
  viennent du nom (``base_5236879.log``) parce que le log ne les imprime pas ;
  tout le reste (split, correctif ``CAGNN_EXCLUDE_REV``, tailles de découpage)
  est lu *dans* le log quand il y figure, et laissé vide sinon. Un champ vide
  veut dire « le log ne le dit pas », pas « faux ».
* **« Testing » ne suffit pas pour dire « complet ».** ``timing.log`` contient
  une ligne ``Testing Micro AUPRC`` (0,5195) alors que son affinage s'est
  arrêté à l'époque 0 : c'est une mesure de coût, pas un résultat. Le statut
  ``short_run`` l'écarte de toute comparaison.
* **Les micro et macro ne sont pas ce qu'on croit** (§4.7) : la macro est la
  moyenne non pondérée des six relations médicament–maladie. Ce module ne fait
  que recopier les chiffres imprimés ; il n'en recalcule aucun. Les six AUPRC
  par relation sont conservées pour que ce contrôle reste possible.

Les chiffres sont recopiés tels qu'imprimés, sans arrondi (le log donne 4
décimales pour les lignes ``Testing`` et ~16 pour les relations).

Usage ::

    python -m protscape_cagnn.eval.log_parser results/logs --out results/runs.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

# --- Motifs -----------------------------------------------------------------

# timing.log est horodaté ("14:57:03 Testing ...") ; les autres logs ne le sont
# pas. On retire le préfixe pour qu'un seul jeu de motifs serve aux deux.
_TS = re.compile(r"^\d{2}:\d{2}:\d{2} ")

_TESTING = re.compile(
    r"Testing Loss (?P<loss>[\d.]+)\s+"
    r"Testing Micro AUROC (?P<micro_auroc>[\d.]+)\s+"
    r"Testing Micro AUPRC (?P<micro_auprc>[\d.]+)\s+"
    r"Testing Macro AUROC (?P<macro_auroc>[\d.]+)\s+"
    r"Testing Macro AUPRC (?P<macro_auprc>[\d.]+)"
)
_VALID = re.compile(
    r"Epoch: (?P<epoch>\d+) LR: (?P<lr>[\d.]+) Validation Loss [\d.]+,\s+"
    r"Validation Micro AUROC [\d.]+ Validation Micro AUPRC (?P<micro_auprc>[\d.]+) "
    r"Validation Macro AUROC [\d.]+ Validation Macro AUPRC [\d.]+ "
    r"\(Best Macro AUROC (?P<best>[\d.]+)\)"
)
_PRETRAIN = re.compile(r"Epoch: (?P<epoch>\d+) Step: (?P<step>\d+) LR:")
_REL_LINE = re.compile(r"^\('(?P<src>[^']+)', '(?P<rel>[^']+)', '(?P<dst>[^']+)'\): (?P<v>[\d.eE+-]+)\s*$")
_RUNNING = re.compile(r"^Running: split=(?P<split>\S+), seed=(?P<seed>\d+), model=(?P<model>\S+)")
_ARM = re.compile(r"^Arm: (?P<arm>[A-GJK]) \| seed=(?P<seed>\d+)")
_PATCH = re.compile(r"\[patch\] exclusion des aretes inverses : (?P<state>ACTIVE|inactive)")
_SIZES = re.compile(r"^test : (?P<test>\d+) \| train : (?P<train>\d+) \| valid : (?P<valid>\d+)")
_CANCEL = re.compile(r"slurmstepd: error: \*\*\* JOB (?P<job>\d+) ON \S+ CANCELLED AT (?P<at>\S+)")
_TIMEOUT = re.compile(r"DUE TO TIME LIMIT")
_TRACEBACK = re.compile(r"^Traceback \(most recent call last\)")
_DISEASE_REL = re.compile(r"^Evaluating relation: (?P<rel>.+?)\s*$")
_DISEASE_AUPRC = re.compile(r"^AUPRC mean: (?P<v>[\d.]+) \(calculated on (?P<n>\d+)/(?P<N>\d+) folds\)")
_FILENAME = re.compile(r"^(?P<label>.+)_(?P<job>\d+)\.log$")

# Les six relations thérapeutiques, dans l'ordre d'impression du dépôt. Les
# colonnes du CSV sont fixes pour que deux runs soient comparables ligne à ligne.
RELATIONS = [
    ("drug", "contraindication", "disease"),
    ("drug", "indication", "disease"),
    ("drug", "off-label use", "disease"),
    ("disease", "rev_contraindication", "drug"),
    ("disease", "rev_indication", "drug"),
    ("disease", "rev_off-label use", "drug"),
]

#: Époque de validation à partir de laquelle un affinage de 500 époques est
#: considéré comme terminé (validation toutes les 20 époques : 0, 20, ..., 480).
DEFAULT_EXPECTED_EPOCHS = 500
_VALID_EVERY = 20


def _rel_key(rel: tuple) -> str:
    return f"{rel[0]}|{rel[1]}|{rel[2]}"


def _col(prefix: str, rel: tuple) -> str:
    return f"{prefix}__{rel[0]}_{rel[1].replace(' ', '-')}_{rel[2]}"


def _fieldnames() -> List[str]:
    cols = [
        "file", "label", "job", "status", "note",
        "arm", "split", "seed", "model", "patch_exclude_rev",
        "n_test", "n_train", "n_valid",
        "pretrain_last_step", "finetune_last_epoch", "finetune_best_macro_auroc_val",
        "test_loss", "test_micro_auroc", "test_micro_auprc",
        "test_macro_auroc", "test_macro_auprc",
    ]
    cols += [_col("test_auprc", r) for r in RELATIONS]
    cols += [_col("test_auroc", r) for r in RELATIONS]
    cols += [
        "disease_auprc_contraindication", "disease_auprc_indication",
        "disease_auprc_off-label-use", "disease_n_folds_contraindication",
        "disease_n_folds_indication", "disease_n_folds_off-label-use",
        "cancelled_at",
    ]
    return cols


FIELDNAMES = _fieldnames()


# --- Lecture d'un log -------------------------------------------------------

def parse_log(path: Path, expected_epochs: int = DEFAULT_EXPECTED_EPOCHS) -> Dict[str, object]:
    """Lit un log SLURM et renvoie une ligne de ``runs.csv`` (dict).

    Pourquoi on lit ligne à ligne et sans charger le fichier : les logs
    contiennent des barres de progression ``tqdm`` de plusieurs centaines
    d'octets par ligne (400 Ko au total pour ~3 000 lignes) ; un motif ancré en
    début de ligne les ignore sans les analyser.

    Pourquoi on garde la *dernière* occurrence de chaque motif de validation :
    ``Best Macro AUROC`` est monotone (c'est un maximum courant), donc la
    dernière valeur est celle du modèle conservé pour le test (§3.4).
    """
    path = Path(path)
    row: Dict[str, object] = {k: "" for k in FIELDNAMES}
    row["file"] = path.name
    m = _FILENAME.match(path.name)
    row["label"] = m.group("label") if m else path.stem
    row["job"] = m.group("job") if m else ""

    in_test_block = False       # on est après la ligne "Testing Loss"
    in_auprc_block = False
    in_auroc_block = False
    disease_rel: Optional[str] = None
    cancelled = timed_out = traceback = False

    with path.open("r", errors="replace") as fh:
        for raw in fh:
            line = _TS.sub("", raw.rstrip("\n"))

            if (mm := _RUNNING.match(line)):
                # Un seul "Running:" par log ; on garde le premier. Dans
                # reimport_*.log il y en a un seul aussi (l'étape 1 n'en
                # imprime pas, c'est l'export).
                if not row["split"]:
                    row["split"], row["seed"], row["model"] = (
                        mm.group("split"), mm.group("seed"), mm.group("model"))
                continue
            if (mm := _ARM.match(line)):
                # Ligne imprimee par runner/train.py : le nom du fichier SLURM (tableau)
                # ne porte que l'indice de tache, pas le bras.
                row["arm"] = mm.group("arm")
                continue
            if (mm := _PATCH.search(line)):
                row["patch_exclude_rev"] = "1" if mm.group("state") == "ACTIVE" else "0"
                continue
            if (mm := _SIZES.match(line)):
                row["n_test"], row["n_train"], row["n_valid"] = (
                    mm.group("test"), mm.group("train"), mm.group("valid"))
                continue
            if (mm := _PRETRAIN.match(line)):
                row["pretrain_last_step"] = mm.group("step")
                continue
            if (mm := _VALID.match(line)):
                row["finetune_last_epoch"] = mm.group("epoch")
                row["finetune_best_macro_auroc_val"] = mm.group("best")
                continue
            if (mm := _TESTING.search(line)):
                for k in ("loss", "micro_auroc", "micro_auprc", "macro_auroc", "macro_auprc"):
                    row[f"test_{k}"] = mm.group(k)
                in_test_block = True
                continue

            if in_test_block:
                if line.startswith("----- AUROC Performance"):
                    in_auroc_block, in_auprc_block = True, False
                    continue
                if line.startswith("----- AUPRC Performance"):
                    in_auroc_block, in_auprc_block = False, True
                    continue
                if (mm := _REL_LINE.match(line)) and (in_auprc_block or in_auroc_block):
                    rel = (mm.group("src"), mm.group("rel"), mm.group("dst"))
                    if rel in RELATIONS:
                        prefix = "test_auprc" if in_auprc_block else "test_auroc"
                        row[_col(prefix, rel)] = mm.group("v")
                    continue
                if line.startswith("-----------"):
                    in_auroc_block = in_auprc_block = False

            # Évaluation par maladie (régime 2, §3.6). Seule la première
            # ligne "AUPRC mean" après "Evaluating relation" est l'AUPRC ;
            # les lignes "AP@k" suivantes sont d'autres métriques.
            if (mm := _DISEASE_REL.match(line)):
                disease_rel = mm.group("rel").replace(" ", "-")
                continue
            if disease_rel and (mm := _DISEASE_AUPRC.match(line)):
                row[f"disease_auprc_{disease_rel}"] = mm.group("v")
                row[f"disease_n_folds_{disease_rel}"] = f"{mm.group('n')}/{mm.group('N')}"
                disease_rel = None
                continue

            # La limite de temps SLURM s'imprime aussi sous la forme
            # "CANCELLED AT ... DUE TO TIME LIMIT" : on teste donc le timeout
            # AVANT l'annulation, sinon un timeout serait classe en annulation.
            if _TIMEOUT.search(line):
                timed_out = True
            elif (mm := _CANCEL.search(line)):
                cancelled = True
                row["cancelled_at"] = mm.group("at")
            elif _TRACEBACK.match(line):
                traceback = True

    row["status"], row["note"] = classify(row, cancelled, timed_out, traceback, expected_epochs)
    return row


def classify(row: Dict[str, object], cancelled: bool, timed_out: bool,
             traceback: bool, expected_epochs: int = DEFAULT_EXPECTED_EPOCHS):
    """Attribue un statut au log et dit pourquoi.

    Statuts :

    ``complete``   ligne ``Testing`` présente ET affinage arrivé à la dernière
                   validation attendue. Seuls ces logs sont des résultats.
    ``short_run``  ligne ``Testing`` présente mais affinage arrêté bien avant
                   ``expected_epochs`` (cas de ``timing.log``). Mesure de coût.
    ``cancelled``  ``scancel`` ou équivalent (message ``slurmstepd``), sans test.
    ``timeout``    limite de temps SLURM atteinte, sans test.
    ``failed``     ``Traceback`` Python, sans test.
    ``truncated``  aucun de ces signes, mais pas de ``Testing`` : log coupé
                   sans cause visible. On ne devine pas la cause.

    Pourquoi la fin de l'affinage est testée *en plus* de la ligne ``Testing`` :
    voir l'avertissement sur ``timing.log`` en tête de module.
    """
    has_test = bool(row["test_micro_auprc"])
    if has_test:
        last = row["finetune_last_epoch"]
        if last == "" or int(last) < expected_epochs - _VALID_EVERY:
            return "short_run", (
                f"ligne Testing presente mais affinage arrete a l'epoque {last or '?'} "
                f"sur {expected_epochs} : mesure de cout, pas un resultat")
        return "complete", ""
    if cancelled:
        stage = ("pendant l'affinage" if row["finetune_last_epoch"] != ""
                 else f"pendant le pre-entrainement (dernier pas {row['pretrain_last_step']})"
                 if row["pretrain_last_step"] != ""
                 else "avant le premier pas de pre-entrainement")
        return "cancelled", f"annule {stage}, aucune metrique de test"
    if timed_out:
        return "timeout", "limite de temps SLURM, aucune metrique de test"
    if traceback:
        return "failed", "Traceback Python, aucune metrique de test"
    return "truncated", "pas de ligne Testing ni de cause visible dans le log"


# --- Doublons ---------------------------------------------------------------

def flag_duplicates(rows: List[Dict[str, object]]) -> None:
    """Annote, dans ``note``, les logs ``complete`` qui répètent une étiquette.

    Pourquoi : ``nopre_5238166`` et ``nopre_5238247`` sont deux exécutions
    complètes de la même configuration (le doublon accidentel qui a fourni le
    plancher de bruit, §3.3 et §3.5). Les fusionner ou en écarter une fausserait
    ce plancher ; on les garde toutes deux et on signale le groupe.

    Le critère est volontairement étroit : même ``label`` (préfixe du nom de
    fichier) ET statut ``complete``. Le parseur ne sait pas lire la
    configuration dans le log (``--test_size`` n'y est pas imprimé), donc il ne
    prétend pas détecter des doublons « de fait » sous des étiquettes
    différentes.
    """
    groups: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for r in rows:
        if r["status"] == "complete":
            groups[str(r["label"])].append(r)
    for label, rs in groups.items():
        if len(rs) > 1:
            jobs = ", ".join(str(r["job"]) for r in rs)
            for r in rs:
                extra = f"doublon complet de l'etiquette '{label}' (jobs {jobs})"
                r["note"] = f"{r['note']}; {extra}" if r["note"] else extra


def flag_simultaneous_cancellations(rows: List[Dict[str, object]]) -> None:
    """Signale les logs annules a la meme seconde, comme HYPOTHESE.

    Pourquoi : deux annulations a l'horodatage identique peuvent venir d'un
    ``scancel`` en bloc (par ex. ``scancel --me``) plutot que de deux echecs
    independants. Le log ne le dit pas : ``slurmstepd`` imprime l'heure, pas la
    commande qui l'a causee. La note est donc formulee comme une hypothese non
    verifiee, jamais comme un fait.

    Critere strict : meme valeur exacte de ``cancelled_at`` (a la seconde). Des
    annulations proches mais pas simultanees (quelques minutes d'ecart) ne sont
    pas rapprochees : ce serait deviner.
    """
    groups: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for r in rows:
        if r["status"] == "cancelled" and r["cancelled_at"]:
            groups[str(r["cancelled_at"])].append(r)
    for at, rs in groups.items():
        if len(rs) > 1:
            jobs = ", ".join(str(r["job"]) for r in rs)
            for r in rs:
                extra = (f"HYPOTHESE NON VERIFIEE : annule a la meme seconde ({at}) que "
                         f"les jobs {jobs}, possible scancel en bloc ; le log ne le confirme pas")
                r["note"] = f"{r['note']}; {extra}" if r["note"] else extra


# --- Entrée / sortie --------------------------------------------------------

def collect(log_dir: Path, expected_epochs: int = DEFAULT_EXPECTED_EPOCHS) -> List[Dict[str, object]]:
    """Parse tous les ``*.log`` d'un dossier, triés par (étiquette, job).

    Pourquoi ``*.log`` strict : le dossier peut contenir des fichiers parasites
    (``.gitkeep``, ``._*`` d'AppleDouble laissés par une copie depuis macOS).
    Seuls les noms ``<etiquette>_<job>.log`` portent un job ; ``timing.log``
    n'en porte pas et reçoit un ``job`` vide, ce qui est exact.
    """
    paths = sorted(p for p in Path(log_dir).glob("*.log") if not p.name.startswith("._"))
    rows = [parse_log(p, expected_epochs) for p in paths]
    flag_duplicates(rows)
    flag_simultaneous_cancellations(rows)
    rows.sort(key=lambda r: (str(r["label"]), str(r["job"])))
    return rows


def write_csv(rows: Iterable[Dict[str, object]], out: Path) -> None:
    """Écrit ``runs.csv`` (UTF-8, séparateur virgule, une ligne par log)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDNAMES, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log_dir", type=Path, help="dossier de logs SLURM (copie hors /scratch)")
    ap.add_argument("--out", type=Path, default=Path("results/runs.csv"))
    ap.add_argument("--expected-epochs", type=int, default=DEFAULT_EXPECTED_EPOCHS)
    args = ap.parse_args(argv)

    rows = collect(args.log_dir, args.expected_epochs)
    write_csv(rows, args.out)
    print(f"{len(rows)} logs -> {args.out}")
    for r in rows:
        auprc = r["test_micro_auprc"] or "-"
        print(f"  {r['file']:<26} {r['status']:<10} micro AUPRC {auprc:<7} {r['note']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
