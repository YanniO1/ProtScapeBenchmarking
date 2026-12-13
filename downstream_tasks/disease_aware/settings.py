"""Resolve paths from configs/disease_aware.yaml with environment-variable overrides."""

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from ..config import THERAPEUTIC_TARGET_IDS

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = Path(os.environ.get("DA_CONFIG", REPO_ROOT / "configs" / "disease_aware.yaml"))

DISEASES = tuple(THERAPEUTIC_TARGET_IDS)
DISEASE_NAMES = {
    "EFO_0003767": "Inflammatory bowel disease",
    "EFO_0000685": "Rheumatoid arthritis",
    "EFO_0000305": "Breast carcinoma",
    "EFO_1001207": "Systolic heart failure",
    "EFO_0000571": "Lung adenocarcinoma",
    "EFO_0000676": "Psoriasis",
    "EFO_0001361": "Pulmonary arterial hypertension",
    "MONDO_0005148": "Type 2 diabetes",
    "MONDO_0007915": "Systemic lupus erythematosus",
    "EFO_0000274": "Atopic eczema",
    "MONDO_0004979": "Asthma",
    "EFO_0000341": "COPD",
    "EFO_1001249": "NASH",
    "EFO_0003884": "Chronic kidney disease",
    "MONDO_0005180": "Parkinson disease",
}


def _path(raw: str) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


@dataclass(frozen=True)
class Settings:
    inference_root: Path
    inference_model: str
    tt_dataset_dir: Path
    esm2_embeddings: Path
    networks_bulk_zip: Path
    external_dir: Path
    cache_dir: Path
    output_dir: Path
    ot_release: str
    text_model: str

    @property
    def protein_embeddings(self) -> Path:
        return self.inference_root / self.inference_model / "protein_embeddings.pt"

    @property
    def ot_root(self) -> Path:
        return self.external_dir / "opentargets"

    @property
    def text_model_dir(self) -> Path:
        return self.external_dir / "hf" / self.text_model.replace("/", "__")

    def label_csv(self, disease: str) -> Path:
        return self.tt_dataset_dir / f"therapeutic_target_{disease}.csv"


def load_settings() -> Settings:
    """Read the YAML and apply DA_<KEY> environment overrides."""
    with CONFIG_FILE.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    for key in list(raw):
        env = os.environ.get(f"DA_{key.upper()}")
        if env:
            raw[key] = env
    return Settings(
        inference_root=_path(raw["inference_root"]),
        inference_model=str(raw["inference_model"]),
        tt_dataset_dir=_path(raw["tt_dataset_dir"]),
        esm2_embeddings=_path(raw["esm2_embeddings"]),
        networks_bulk_zip=_path(raw["networks_bulk_zip"]),
        external_dir=_path(raw["external_dir"]),
        cache_dir=_path(raw["cache_dir"]),
        output_dir=_path(raw["output_dir"]),
        ot_release=str(raw["ot_release"]),
        text_model=str(raw["text_model"]),
    )


def task_name(disease: str) -> str:
    return f"therapeutic_target_{disease.lower()}"
