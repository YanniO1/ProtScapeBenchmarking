"""Gather run JSONs into the final per-disease table and the top-attended contexts.

Per arm and seed, a disease's test score is the mean over its five fold models
(the repo's convention); the table reports mean +/- std of that over seeds.

Arms
  baseline       repo per-disease ABMIL (abmil8_hc_cell), seen diseases
  da_seen        disease-aware ProtScape + ABMIL, trained on all 15
  da_lodo        same, disease held out of training and validation
  esm_seen/lodo  ESM2 control with the same pipeline

Usage: python -m downstream_tasks.disease_aware.gather [--tag smoke]
"""

import argparse
import csv
import io
import json
import zipfile
from collections import defaultdict

import numpy as np

from .settings import DISEASE_NAMES, DISEASES, load_settings

ARMS = [
    ("baseline", "Per-disease ABMIL (repo)"),
    ("da_seen", "Disease-aware, seen"),
    ("da_lodo", "Disease-aware, unseen (LODO)"),
    ("esm_seen", "ESM2 control, seen"),
    ("esm_lodo", "ESM2 control, unseen (LODO)"),
]


def fmt(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return "–"
    return f"{np.mean(vals):.3f} ± {np.std(vals):.3f}" if len(vals) > 1 else f"{vals[0]:.3f}"


def context_names(zip_path):
    try:
        with zipfile.ZipFile(zip_path) as z:
            text = z.read("networks_bulk/celltype_class_mapping.csv").decode()
    except (FileNotFoundError, KeyError):
        return {}
    names = {}
    for r in csv.DictReader(io.StringIO(text)):
        name = r["canonical_name"]
        if r["has_condition"] == "True":
            name += " [" + r["edgelist"][len(r["base_cl_id"]):].strip("_") + "]"
        names[r["edgelist"]] = f"{name} ({r['cell_type_class']})"
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="")
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args()
    settings = load_settings()
    root = settings.output_dir / (args.tag or ".")

    # scores[arm][disease][seed] -> list over folds of (auroc, auprc)
    scores = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    novel = defaultdict(lambda: defaultdict(list))
    overlap, attention, n_runs = {}, defaultdict(list), defaultdict(int)

    for path in sorted((root / "baseline").rglob("seed*.json")):
        r = json.loads(path.read_text())
        scores["baseline"][r["disease"]][r["seed"]].append((r["test"]["auroc"], r["test"]["auprc"]))
        n_runs["baseline"] += 1
    for emb, prefix in (("protscape", "da"), ("esm2", "esm")):
        for mode in ("seen", "lodo"):
            arm = f"{prefix}_{mode}"
            for path in sorted((root / mode / emb).rglob("seed*_fold*.json")):
                r = json.loads(path.read_text())
                n_runs[arm] += 1
                for d, m in r["test"].items():
                    scores[arm][d][r["seed"]].append((m.get("auroc"), m.get("auprc")))
                for d, m in r.get("test_novel_proteins", {}).items():
                    if mode == "lodo":
                        novel[(arm, d)][r["seed"]].append((m.get("auroc"), m.get("auprc")))
                if mode == "lodo":
                    overlap[(arm, r["heldout"])] = r["overlap"][r["heldout"]]
                if "context_attention" in r:
                    for cid, a in r["context_attention"].items():
                        attention[(cid, a["name"])].append(a["rel_attention"])

    def seed_means(per_seed, k):
        return [np.nanmean([f[k] if f[k] is not None else np.nan for f in folds])
                for folds in per_seed.values() if folds]

    rows, lines = [], []
    head = "| Disease | " + " | ".join(f"{label} AUROC | {label} AUPRC" for _, label in ARMS) + \
           " | LODO test pos | …also pos for a training disease | LODO AUROC, novel proteins |"
    lines += [head, "|" + "---|" * (head.count("|") - 1)]
    for d in DISEASES:
        cells, row = [], {"disease": d, "name": DISEASE_NAMES[d]}
        for arm, _ in ARMS:
            for i, k in enumerate(("auroc", "auprc")):
                v = seed_means(scores[arm][d], i)
                cells.append(fmt(v))
                row[f"{arm}_{k}_mean"] = float(np.mean(v)) if v else ""
                row[f"{arm}_{k}_std"] = float(np.std(v)) if v else ""
                row[f"{arm}_n_seeds"] = len(v)
        ov = overlap.get(("da_lodo", d), {})
        nov = seed_means(novel[("da_lodo", d)], 0)
        cells += [str(ov.get("n_test_pos", "–")),
                  str(ov.get("test_pos_also_pos_for_a_training_disease_any_fold", "–")), fmt(nov)]
        row.update(ov)
        row["da_lodo_novel_auroc_mean"] = float(np.mean(nov)) if nov else ""
        rows.append(row)
        lines.append(f"| {DISEASE_NAMES[d]} | " + " | ".join(cells) + " |")
    macro = []
    for arm, _ in ARMS:
        for i in range(2):
            per_d = [np.mean(seed_means(scores[arm][d], i)) for d in DISEASES if seed_means(scores[arm][d], i)]
            macro.append(f"{np.mean(per_d):.3f} ({len(per_d)})" if per_d else "–")
    lines.append("| **Mean over diseases (n)** | " + " | ".join(macro) + " | | | |")

    names = context_names(settings.networks_bulk_zip)
    top = sorted(((np.mean(v), np.std(v), len(v), cid, n) for (cid, n), v in attention.items()), reverse=True)
    lines += ["", f"Top {args.top} contexts by attention relative to uniform (1.0 = uniform), "
              "disease-aware seen runs, mean ± std over seeds x folds:", "",
              "| Rank | Context | Relative attention |", "|---|---|---|"]
    for i, (m, s, n, cid, name) in enumerate(top[: args.top], 1):
        lines.append(f"| {i} | {names.get(name, name)} | {m:.2f} ± {s:.2f} |")
    lines += ["", "Runs gathered: " + ", ".join(f"{k}={v}" for k, v in n_runs.items())]

    out = root / "summary"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.md").write_text("\n".join(lines) + "\n")
    with (out / "results.csv").open("w", newline="") as handle:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("disease", "name"), k))
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    with (out / "context_attention.csv").open("w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["cell_id", "context", "name", "rel_attention_mean", "rel_attention_std", "n_runs"])
        for m, s, n, cid, name in top:
            w.writerow([cid, name, names.get(name, name), round(m, 4), round(s, 4), n])
    print("\n".join(lines))
    print(f"[OK] {out}")


if __name__ == "__main__":
    main()
