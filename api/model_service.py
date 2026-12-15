"""Load versioned model artefacts from Hugging Face Hub or a local models/ folder."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import pandas as pd
import joblib
from huggingface_hub import hf_hub_download


class ModelService:
    def __init__(self):
        self.local_dir = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parents[1] / "models"))
        self.repo_id = os.getenv("HF_MODEL_REPO_ID", "").strip()
        self.revision = os.getenv("HF_MODEL_REVISION", "main")
        self.token = os.getenv("HF_TOKEN") or None

    def _artifact_path(self, filename: str) -> Path:
        local_path = self.local_dir / filename
        if not self.repo_id:
            if local_path.exists():
                return local_path
            raise FileNotFoundError(
                f"Model artefact {filename} is not available locally and HF_MODEL_REPO_ID is not configured."
            )
        downloaded = hf_hub_download(
            repo_id=self.repo_id,
            filename=filename,
            repo_type="model",
            revision=self.revision,
            token=self.token,
        )
        return Path(downloaded)

    @lru_cache(maxsize=4)
    def _load(self, species: str, variant: str):
        filename = f"{species}_{variant}.joblib"
        path = self._artifact_path(filename)
        return joblib.load(path)

    def predict(self, species, variant, heart_girth_cm, rump_height_cm=None, withers_height_cm=None):
        bundle = self._load(species, variant)
        values = {
            "Heart_Girth_cm_model": float(heart_girth_cm),
            "Height_Rump_cm_model": float(rump_height_cm) if rump_height_cm is not None else None,
            "Height_Withers_cm_model": float(withers_height_cm) if withers_height_cm is not None else None,
        }
        row = {feature: values[feature] for feature in bundle["features"]}
        frame = pd.DataFrame([row])
        estimate = float(bundle["pipeline"].predict(frame)[0])
        return {
            "species": species,
            "model_variant": variant,
            "estimated_weight_kg": estimate,
            "model_name": bundle.get("model_name", variant),
            "model_source": self.repo_id or "local-model-directory",
        }

    def status(self):
        return {
            "repository": self.repo_id or None,
            "revision": self.revision,
            "local_model_directory_exists": self.local_dir.exists(),
        }
