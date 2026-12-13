"""Download external inputs once, on a node with internet; jobs then read them offline.

- Open Targets tables (same release as the labels): diseases (text), targets
  (Ensembl -> symbol), associationByDatatypeIndirect (genetic evidence).
  Local folder names match downstream_tasks/data_processing/download_opentargets.sh.
  Fetched over rsync (EBI's HTTPS server disallows crawling).
- The frozen biomedical text encoder (SapBERT by default).

Usage: python -m downstream_tasks.disease_aware.prep_external
"""

import argparse
import subprocess

from .settings import load_settings

OT_TABLES = {  # remote table -> local folder name used by the repo's downloader
    "diseases": "disease",
    "targets": "target",
    "associationByDatatypeIndirect": "association_by_datatype_indirect",
}


def download_ot(release: str, root) -> None:
    # EBI's HTTPS robots.txt disallows crawling, so use Open Targets' documented rsync endpoint.
    base = f"rsync.ebi.ac.uk::pub/databases/opentargets/platform/{release}/output/etl/parquet"
    for remote, local in OT_TABLES.items():
        dest = root / release / local
        dest.mkdir(parents=True, exist_ok=True)
        print(f"[OT] {remote} -> {dest}", flush=True)
        subprocess.run(
            ["rsync", "-rpltz", "--timeout=300", "--include=*.parquet", "--exclude=*",
             f"{base}/{remote}/", f"{dest}/"],
            check=True,
        )
        print(f"     {len(list(dest.glob('*.parquet')))} parquet parts", flush=True)


def download_text_model(name: str, dest) -> None:
    from huggingface_hub import snapshot_download

    print(f"[HF] {name} -> {dest}", flush=True)
    snapshot_download(
        repo_id=name, local_dir=str(dest),
        allow_patterns=["*.json", "*.txt", "*.safetensors", "*.bin"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-ot", action="store_true")
    parser.add_argument("--skip-text-model", action="store_true")
    args = parser.parse_args()
    settings = load_settings()
    if settings.ot_release != "24.03":
        raise SystemExit("prep_external only knows the 24.03 table layout (the labels' release).")
    if not args.skip_ot:
        download_ot(settings.ot_release, settings.ot_root)
    if not args.skip_text_model:
        download_text_model(settings.text_model, settings.text_model_dir)
    print("[OK] external inputs cached under", settings.external_dir)


if __name__ == "__main__":
    main()
