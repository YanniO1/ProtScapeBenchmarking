"""Offline integration checks for the recovered prototype (standard library only)."""
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

S = Path(__file__).resolve().parent
PD = ("11764_11658_13625_8199_14604_11613_14233_11562_8200_"
      "14796_17279_5180_6966_828_10796_10360_11737_13167")

def run(script, *args, fail=False):
    result = subprocess.run([sys.executable, str(S / script), *map(str,args)],
                            capture_output=True, text=True)
    if fail:
        assert result.returncode != 0, result.stdout
    elif result.returncode:
        raise AssertionError(result.stdout + result.stderr)
    return result

def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    with tempfile.TemporaryDirectory() as tmp:
        w = Path(tmp)
        # All drugs and proteins are invented; only the grouped disease identifier
        # is retained to exercise the historical Parkinson filter.
        d1 = ("drug", "1", "D1", "MockDrug", "1")
        d2 = ("drug", "2", "D2", "MockDrug", "2")
        p1 = ("gene/protein", "11", "P1", "MockGene", "3")
        p2 = ("gene/protein", "12", "P2", "MockGene", "4")
        p3 = ("gene/protein", "13", "P3", "MockGene", "5")
        pd = ("disease", PD, "Parkinson disease", "MONDO_grouped", "6")
        def edge(rel, display, x, y):
            result = {"relation": rel, "display_relation": display}
            for side, node in (("x", x), ("y", y)):
                result.update({f"{side}_{k}": v for k,v in zip(
                    ("type", "id", "name", "source", "index"), node)})
            return result
        rows = [
            edge("drug_protein","target",d1,p1),
            edge("drug_protein","target",d1,p1),  # exact duplicate
            edge("drug_protein","target",p1,d1),  # reverse edge
            edge("drug_protein","target",d2,p1),
            edge("drug_protein","target",d1,p2),
            edge("drug_protein","enzyme",d2,p3),  # not a target
            edge("indication","indication",d1,pd),
            edge("off-label use","off-label use",d1,pd),
            edge("disease_protein","associated with",pd,p1),
        ]
        kg = w / "kg.csv"
        write(kg, rows)
        z = w / "release.zip"
        with zipfile.ZipFile(z, "w") as f:
            f.writestr("data/downstream_tasks/fixture.npz", b"not an actual NPZ")
        run("inspect_zenodo.py","--archive",z,"--out",w/"inventory")
        assert "fixture.npz" in (w/"inventory/zenodo_archive_inventory.tsv").read_text()
        assert PD in run("inspect_parkinson.py","--kg",kg).stdout
        run("inspect_primekg.py","--kg",kg,"--out",w/"extracted")
        run("audit_primekg_duplicates.py","--kg",kg,"--out",w/"audit")
        audit = json.loads((w/"audit/audit_summary.json").read_text())
        assert audit["duplicate_audit"]["drug_protein"]["excess_duplicate_records"] == 1
        assert any(r["parkinson_shared_pairs"] == 1 for r in audit["cross_relation_overlap"])
        run("analyze_target_coverage.py","--input",w/"extracted","--out",w/"targets")
        mapping = w/"targets/drug_protein_target_only.csv"
        assert len(read(mapping)) == 3
        stats = json.loads((w/"targets/target_coverage_summary.json").read_text())
        assert stats["global_coverage"]["target_only"]["unique_proteins"] == 2
        assert stats["parkinson"]["overlap_target"] == 1
        run("analyze_pooling_bias.py","--degrees",w/"targets/protein_target_degree.csv","--replicates","5")
        run("generate_synthetic_drug_scores.py","--mapping",mapping,"--out",w/"synthetic")
        scores = w/"synthetic/parkinson_drug_scores.csv"
        orig = scores.read_bytes()
        run("generate_synthetic_drug_scores.py","--mapping",mapping,"--out",w/"synthetic")
        assert scores.read_bytes() == orig
        out = w/"synthetic/pool.csv"
        args = ("--scores",scores,"--mapping",mapping,"--output",out)
        assert "ALL INTEGRITY CHECKS PASSED" in run("pool_drug_scores.py",*args).stdout
        result = {r["protein_name"]: r for r in read(out)}
        assert set(result) == {"P1","P2"}
        assert int(result["P1"]["degree_scored"]) == 2
        s = [float(r["sigmoid_score"]) for r in read(scores)]
        assert math.isclose(float(result["P1"]["max_sigmoid"]), max(s))
        assert math.isclose(float(result["P1"]["mean_sigmoid"]), sum(s)/2)
        assert math.isclose(float(result["P1"]["adjusted_max"]), (2/3)**2)
        assert math.isclose(float(result["P2"]["max_sigmoid"]),float(result["P2"]["mean_sigmoid"]))
        assert "Cannot exclude known indications" in run("pool_drug_scores.py",*args,"--protocol","exclude_known",fail=True).stderr
        # Exercise missing-score handling and verified training-indication exclusion.
        # These are mock statuses for testing, never actual predictions.
        mock = read(scores)
        for r in mock:
            r["indication_status"] = "train" if r["drug_id"] == "1" else "unobserved"
        write(scores,mock)
        run("pool_drug_scores.py",*args,"--protocol","exclude_known")
        result = {r["protein_name"]:r for r in read(out)}
        assert result["P2"]["degree_scored"] == "0" and result["P2"]["max_sigmoid"] == ""
        assert result["P1"]["degree_scored"] == "1"
        # Refuse accidental pooling of non-target edges.
        bad = read(mapping)
        bad[0]["display_relation"] = "enzyme"
        write(mapping,bad)
        assert "Expected target-only" in run("pool_drug_scores.py",*args,fail=True).stderr
    print("PASS: offline archive, extraction, duplicate audit, target coverage, synthetic generation, aggregation and rejection checks")

if __name__ == "__main__":
    main()
