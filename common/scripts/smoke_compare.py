"""Croise les rapports de ``smoke_cpu.py`` (B, C, D) : verifie les criteres demandes avant soumission."""
import json
import sys

reps = {}
for p in sys.argv[1:]:
    r = json.load(open(p))
    reps[r["arm"]] = r
ok = True


def check(label, cond):
    global ok
    ok &= bool(cond)
    print(("OK   " if cond else "ECHEC"), label)


for k, r in sorted(reps.items()):
    check(f"{k} : termine sans erreur", r.get("completed"))
    check(f"{k} : G.nodes['gene/protein'].data['inp'].shape[0] == 27610", r.get("inp_rows") == 27610)
    check(f"{k} : 12828 non couverts, Xavier intact apres injection / pretrain / finetune",
          r.get("n_uncovered") == 12828 and r.get("uncovered_equal_base_after_inject")
          and r.get("inp_untouched_by_pretrain", True) and r.get("uncovered_equal_base_after_finetune", False))
sums = {k: r.get("uncovered_checksum") for k, r in reps.items()}
check(f"somme de controle des non couverts identique entre bras {sums}", len(set(sums.values())) == 1 and None not in sums.values())
d = reps.get("D", {})
check("D : attention enregistree sur model.model", d.get("attention_registered_on_model"))
check("D : attention dans l'optimiseur du finetune", d.get("attention_in_finetune_optimizer"))
check("D : poids de l'attention modifies par le pas de finetune (le gradient arrive)", d.get("attention_weights_changed"))
check("D : features des genes couverts recalculees pendant le finetune", d.get("covered_changed_by_finetune"))
print("\nRESULTAT :", "TOUT OK" if ok else "AU MOINS UN ECHEC")
sys.exit(0 if ok else 1)
