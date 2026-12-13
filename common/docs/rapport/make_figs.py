#!/usr/bin/env python
"""Figures of the report (docs/rapport/rapport-final-2026-12-13.html). Every number is parsed from a results file,
not typed. Run with the protscape env: python -I make_figs.py OUTDIR"""
import csv, glob, importlib.util, os, re, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("CAGNN_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
REPO = os.path.join(ROOT, "protscape-cagnn")
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
PM = f"{ROOT}/diagnostic/paper_metric"
POOL = f"{ROOT}/why/pool"
D4 = f"{ROOT}/why/drug4"

# one palette, colour-blind safe, and a role for each colour
C_OURS, C_REF, C_CTRL, C_THEIR, C_GREY = "#1b6ca8", "#444444", "#c0752a", "#7a4e9c", "#9a9a9a"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "figure.dpi": 150, "savefig.bbox": "tight"})
NUM = {}

# ---------------------------------------------------------------- parse the graph route
summ = pd.read_csv(f"{PM}/summary.csv")
rev = summ[summ.direction == "rev"].set_index("arm")
txt = open(f"{PM}/paired_intervals.txt").read()
per_seed_mean = {}
for m in re.finditer(r"^\s{2}([A-K])\s+[\d ]+\s+([\d.]+)\s+(.*)$", txt, re.M):
    per_seed_mean[m.group(1)] = [float(x) for x in re.findall(r"\d:([\d.]+)", m.group(3))]
contr = {}
for m in re.finditer(r"^\s{2}([A-K]) - ([A-K])\s+\(seeds[^\n]*\n"
                     r"\s+over diseases\s+([+-][\d.]+)\s+\[([+-][\d.]+), ([+-][\d.]+)\][^\n]*\n"
                     r"\s+over seeds\s+([+-][\d.]+)\s+\[([+-][\d.]+), ([+-][\d.]+)\][^\n]*\n"
                     r"\s+per seed\s+([^\n]*)", txt, re.M):
    a, b = m.group(1), m.group(2)
    contr[(a, b)] = dict(d=float(m.group(3)), dlo=float(m.group(4)), dhi=float(m.group(5)),
                         s=float(m.group(6)), slo=float(m.group(7)), shi=float(m.group(8)),
                         per=[float(x) for x in re.findall(r":([+-][\d.]+)", m.group(9))])
assert ("D", "E") in contr and ("C", "A") in contr, "paired_intervals.txt not parsed"
NUM["contrasts"] = {f"{a}-{b}": v for (a, b), v in contr.items()}
NUM["arms"] = {a: [float(rev.loc[a, "auprc_mean"]), float(rev.loc[a, "auprc_sd"])] for a in rev.index if a != "RANDOM"}
NUM["random"] = float(summ[summ.arm == "RANDOM"].auprc_mean.iloc[0])

# ---------------------------------------------------------------- Fig 3: arms
fig, ax = plt.subplots(figsize=(7.2, 3.6))
order = ["A", "B", "C", "D", "E", "F", "G", "J", "K"]
for i, a in enumerate(order):
    col = C_REF if a == "A" else C_CTRL if a in ("B", "E", "F", "K") else C_OURS
    m, sd = NUM["arms"][a]
    ax.bar(i, m, color=col, alpha=.85, width=.62)
    ax.errorbar(i, m, yerr=sd, color="k", capsize=3, lw=1)
    ax.scatter([i] * len(per_seed_mean[a]), per_seed_mean[a], s=9, color="white", edgecolor="k", zorder=3, lw=.6)
    ax.text(i, .7857, f"{m:.4f}", ha="center", fontsize=8, color="white" if col != C_CTRL else "black")
ax.axhline(.7990, color=C_THEIR, ls="--", lw=1.2)
ax.text(-.45, .8135, "tirets : 0,7990 publié\n(tableau de CellAwareGNN)", color=C_THEIR, ha="left", va="top", fontsize=8)
ax.set_xticks(range(len(order))); ax.set_xticklabels(order)
ax.set_ylim(.785, .816); ax.set_ylabel("AUPRC (sens maladie → médicament)")
ax.set_title("Voie graphe : un point par graine, barre = moyenne ± écart-type (1 165 maladies)", fontsize=10)
fig.savefig(f"{OUT}/fig_arms.png"); plt.close(fig)

# ---------------------------------------------------------------- Fig 4: forest over seeds
def forest(pairs, labels, path, title, xlim=None):
    fig, ax = plt.subplots(figsize=(7.2, .42 * len(pairs) + 1.1))
    for i, (p, lab) in enumerate(zip(pairs, labels)):
        c = contr[p]
        holds = c["slo"] > 0 or c["shi"] < 0
        ax.errorbar(c["s"], i, xerr=[[c["s"] - c["slo"]], [c["shi"] - c["s"]]], fmt="o",
                    color=C_OURS if holds else C_GREY, capsize=3, ms=5)
        ax.text(1.0, i, f"{c['s']:+.4f}  [{c['slo']:+.4f}, {c['shi']:+.4f}]", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8)
    ax.axvline(0, color="k", lw=.8)
    ax.set_yticks(range(len(pairs))); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.set_xlabel("écart d'AUPRC, intervalle de Student sur les 5 graines")
    if xlim: ax.set_xlim(*xlim)
    ax.set_title(title, fontsize=10)
    fig.savefig(path); plt.close(fig)

forest([("C", "A"), ("C", "B"), ("B", "A"), ("D", "C"), ("D", "E"), ("J", "K"), ("J", "A"), ("G", "A"), ("F", "A")],
       ["C − A  ProtScape moyenné contre Xavier", "C − B  contenu, non distribution", "B − A  distribution seule",
        "D − C  attention contre moyenne", "D − E  sacs contre sacs permutés", "J − K  projection apprise contre témoin",
        "J − A", "G − A", "F − A  témoin nul"],
       f"{OUT}/fig_forest.png", "Contrastes appariés : bleu = intervalle écartant zéro, gris = non établi", (-.012, .025))

# ---------------------------------------------------------------- Fig 6: per-seed D-E and D-C
fig, ax = plt.subplots(figsize=(6.4, 3.0))
w = .36
for j, (p, lab, col) in enumerate([(("D", "C"), "D − C (attention contre moyenne)", C_GREY),
                                    (("D", "E"), "D − E (sacs contre sacs permutés)", C_OURS)]):
    ax.bar(np.arange(5) + (j - .5) * w, contr[p]["per"], w, label=lab, color=col)
ax.axhline(0, color="k", lw=.8)
ax.set_xticks(range(5)); ax.set_xticklabels([f"graine {s}" for s in range(1, 6)])
ax.set_ylabel("écart d'AUPRC"); ax.legend(fontsize=8, frameon=False)
ax.set_title("Le signe de D − E ne change pas d'une graine à l'autre ; celui de D − C change", fontsize=10)
fig.savefig(f"{OUT}/fig_cell_perseed.png"); plt.close(fig)

# ---------------------------------------------------------------- Fig 1: light route drug level
spec = importlib.util.spec_from_file_location("cmp4", f"{REPO}/cmp4.py")
c4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(c4)
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{D4}/*.csv"))]).drop_duplicates(["arm", "disease"])
wd = d.pivot(index="disease", columns="arm", values="auprc").dropna()
assert len(wd) == 258, len(wd)
NUM["drug4_n"] = len(wd)
NUM["drug4"] = {a: list(map(float, c4.ci(wd[a]))) for a in wd.columns}
def pdiff(a, b):
    x = np.asarray(wd[a] - wd[b]); m, lo, hi = c4.ci(x)
    return dict(m=float(m), lo=float(lo), hi=float(hi), up=int((x > 0).sum()))
NUM["drug4_pairs"] = {k: pdiff(*k.split("-")) for k in ["psseq-scram", "psseq-seqm", "psseq-seq", "seqm-seq", "ps-seqm", "ridge-psseq"]}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.7), gridspec_kw=dict(width_ratios=[1.35, 1]))
arms = [("seqm", "ESM-2\nseul", C_REF), ("ps", "ProtScape\nseul", C_OURS), ("scram", "permuté\n+ ESM-2", C_CTRL), ("psseq", "ProtScape\n+ ESM-2", C_OURS), ("ridge", "ridge\n(sans attention)", C_THEIR)]
for i, (a, lab, col) in enumerate(arms):
    m, lo, hi = NUM["drug4"][a]
    a1.bar(i, m, color=col, alpha=.85, width=.62); a1.errorbar(i, m, yerr=[[m - lo], [hi - m]], color="k", capsize=3, lw=1)
    a1.text(i, .835, f"{m:.3f}", ha="center", fontsize=8)
a1.set_xticks(range(len(arms))); a1.set_xticklabels([x[1] for x in arms], fontsize=8)
a1.set_ylim(.83, .945); a1.set_ylabel("AUPRC moyen sur 258 maladies"); a1.set_title("Niveau de chaque bras (IC 95 %)", fontsize=9)
pp = [("psseq-scram", "ProtScape + ESM-2\n− permuté"), ("psseq-seqm", "ProtScape + ESM-2\n− ESM-2 seul"),
      ("ps-seqm", "ProtScape seul\n− ESM-2 seul"), ("ridge-psseq", "ridge − ABMIL")]
for i, (k, lab) in enumerate(pp):
    r = NUM["drug4_pairs"][k]; sig = r["lo"] > 0 or r["hi"] < 0
    a2.errorbar(r["m"], i, xerr=[[r["m"] - r["lo"]], [r["hi"] - r["m"]]], fmt="o", color=C_OURS if sig else C_GREY, capsize=3)
    a2.text(1.0, i, f"{r['m']:+.4f}", transform=a2.get_yaxis_transform(), fontsize=8, va="center")
a2.axvline(0, color="k", lw=.8); a2.set_yticks(range(len(pp))); a2.set_yticklabels([x[1] for x in pp], fontsize=8)
a2.invert_yaxis(); a2.set_xlabel("écart d'AUPRC apparié sur la maladie"); a2.set_title("Contrastes (IC 95 %)", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_drug4.png"); plt.close(fig)

# ---------------------------------------------------------------- Fig 2: pooling
def pool_means(path):
    t = pd.read_csv(path); return float(t.auprc_all.mean()), float(t.auprc_clean.mean()), float(t.prevalence_all.mean())
pop = pool_means(f"{POOL}/pooled_popularity_max.csv"); rnd = pool_means(f"{POOL}/pooled_random_max.csv")
NUM["pool_base"] = dict(popularity=pop, random=rnd)
ps = {"A": [], "C": []}
for a in "AC":
    for s in range(1, 6):
        ps[a].append(pool_means(f"{POOL}/pooled_scores_{a}_{s}_max.csv") if os.path.exists(f"{POOL}/pooled_scores_{a}_{s}_max.csv") else None)
# pooled_scores_*_max.csv exist only for seed 1 (A); recompute the others from the summary file
if any(v is None for a in ps for v in ps[a]):
    ps = {"A": [], "C": []}
    for l in open(f"{POOL}/summary_AC.txt"):
        h, a, s, x, y = l.split()
        if h == "max": ps[a].append((float(x), float(y), pop[2]))
NUM["pool"] = {a: dict(all=[v[0] for v in ps[a]], clean=[v[1] for v in ps[a]]) for a in ps}
fig, ax = plt.subplots(figsize=(7.0, 3.4))
cols = [("prévalence\n(hasard)", pop[2], pop[2], C_GREY), ("popularité\ndes médicaments", pop[0], pop[1], C_GREY),
        ("scores de médicaments\ntirés au hasard", rnd[0], rnd[1], C_GREY),
        ("TxGNN (bras A)\n5 graines", np.mean(NUM["pool"]["A"]["all"]), np.mean(NUM["pool"]["A"]["clean"]), C_REF),
        ("ProtScape dans TxGNN\n(bras C), 5 graines", np.mean(NUM["pool"]["C"]["all"]), np.mean(NUM["pool"]["C"]["clean"]), C_OURS)]
for i, (lab, a_, c_, col) in enumerate(cols):
    ax.bar(i - .2, a_, .38, color=col, alpha=.55, label="toutes les protéines" if i == 0 else None)
    ax.bar(i + .2, c_, .38, color=col, label="« propre » (sans circularité)" if i == 0 else None)
for i, a in ((3, "A"), (4, "C")):
    ax.scatter([i - .2] * 5, NUM["pool"][a]["all"], s=8, color="white", edgecolor="k", lw=.6, zorder=3)
    ax.scatter([i + .2] * 5, NUM["pool"][a]["clean"], s=8, color="white", edgecolor="k", lw=.6, zorder=3)
ax.set_xticks(range(len(cols))); ax.set_xticklabels([c[0] for c in cols], fontsize=7.5)
ax.set_ylabel("AUPRC moyen sur 15 maladies"); ax.legend(fontsize=8, frameon=False, loc="upper left")
ax.set_title("TxGNN regroupé au niveau protéine, contre les références sans modèle", fontsize=10)
fig.savefig(f"{OUT}/fig_pooling.png"); plt.close(fig)

# ---------------------------------------------------------------- Fig 5: our gains read as increments
inc = [("leur couche cellulaire\n(TxGNN-U → CellAwareGNN)", .0108, C_THEIR), ("leur mise à jour du graphe\n(TxGNN → TxGNN-U)", .0166, C_THEIR),
       ("leur total", .0274, C_THEIR)]
ours = [("notre graphe : C − A\n(ProtScape moyenné)", contr[("C", "A")]["s"], contr[("C", "A")]["slo"], contr[("C", "A")]["shi"]),
        ("notre voie légère :\nProtScape + ESM-2 − permuté", NUM["drug4_pairs"]["psseq-scram"]["m"], NUM["drug4_pairs"]["psseq-scram"]["lo"], NUM["drug4_pairs"]["psseq-scram"]["hi"]),
        ("notre voie légère :\nProtScape + ESM-2 − ESM-2 seul", NUM["drug4_pairs"]["psseq-seqm"]["m"], NUM["drug4_pairs"]["psseq-seqm"]["lo"], NUM["drug4_pairs"]["psseq-seqm"]["hi"])]
fig, ax = plt.subplots(figsize=(7.4, 3.5))
y = 0; ticks = []; labs = []
for lab, v, col in inc:
    ax.barh(y, v, color=col, alpha=.8); ax.text(v + .0004, y, f"+{v:.4f}", va="center", fontsize=8); ticks.append(y); labs.append(lab); y += 1
y += .5
for lab, m, lo, hi in ours:
    ax.barh(y, m, color=C_OURS, alpha=.85); ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], color="k", capsize=3, lw=1)
    ax.text(max(hi, m) + .0006, y, f"{m:+.4f}", va="center", fontsize=8); ticks.append(y); labs.append(lab); y += 1
ax.axvspan(0, .0086, color=C_THEIR, alpha=.08)
ax.text(.0088, 4.1 - 0.0, "← bande : demi-largeur de leur IC 95 % (0,0086)", ha="left", va="center", fontsize=7, color=C_THEIR)
ax.set_yticks(ticks); ax.set_yticklabels(labs, fontsize=8); ax.invert_yaxis()
ax.set_xlabel("gain d'AUPRC")
ax.set_title("Nos gains lus comme des incréments, à côté de ceux de CellAwareGNN", fontsize=10)
fig.savefig(f"{OUT}/fig_increments.png"); plt.close(fig)

json.dump(NUM, open(f"{OUT}/numbers.json", "w"), indent=1)
print("ok", sorted(os.listdir(OUT)))
print(json.dumps({k: NUM[k] for k in ("drug4_pairs", "pool_base")}, indent=1))
print("pool A all/clean", np.mean(NUM["pool"]["A"]["all"]), np.mean(NUM["pool"]["A"]["clean"]))
