"""Application settings, overridable via environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    model_path: Path = ROOT / "models" / "symptom_model.joblib"
    db_path: Path = ROOT / "healthtrack.db"
    # Train a model on startup if no artifact exists (keeps artifacts out of git).
    auto_train: bool = True
    # Show at most this many conditions.
    top_k: int = 3
    # Conditions below this probability are hidden as noise.
    min_confidence: float = 0.05
    # If the best condition is below this, warn the user the result is uncertain.
    low_confidence: float = 0.40
    max_symptoms: int = 20

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model_path=Path(os.getenv("HEALTHTRACK_MODEL_PATH", cls.model_path)),
            db_path=Path(os.getenv("HEALTHTRACK_DB_PATH", cls.db_path)),
            auto_train=os.getenv("HEALTHTRACK_AUTO_TRAIN", "1") == "1",
        )
