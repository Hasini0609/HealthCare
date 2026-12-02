"""Request/response models and input validation.

Validation rules (enforced server-side regardless of what the browser does):
  * at least one non-blank symptom
  * at most MAX_SYMPTOMS symptoms
  * each symptom at most MAX_SYMPTOM_LENGTH chars, letters/spaces/basic punctuation only
  * whitespace/case normalised and duplicates removed
"""

from __future__ import annotations

import re
from enum import Enum

from pydantic import BaseModel, Field, field_validator

MAX_SYMPTOMS = 20
MAX_SYMPTOM_LENGTH = 60
_ALLOWED = re.compile(r"^[a-z][a-z \-'/]*$")


class SymptomInput(BaseModel):
    symptoms: list[str] = Field(..., description="Symptoms described by the user")

    @field_validator("symptoms", mode="before")
    @classmethod
    def _split_and_clean(cls, value: object) -> list[str]:
        if value is None:
            value = []
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            raise ValueError("symptoms must be a list of strings")

        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            if not isinstance(item, str):
                raise ValueError("each symptom must be a string")
            # Allow comma-separated entries from the free-text box.
            for part in item.split(","):
                s = " ".join(part.strip().lower().split())
                if not s or s in seen:
                    continue
                if len(s) > MAX_SYMPTOM_LENGTH:
                    raise ValueError(f"'{s[:20]}...' is too long (max {MAX_SYMPTOM_LENGTH} characters)")
                if not _ALLOWED.match(s):
                    raise ValueError(f"'{s}' contains invalid characters (use letters and spaces only)")
                seen.add(s)
                cleaned.append(s)

        if not cleaned:
            raise ValueError("Please enter at least one symptom")
        if len(cleaned) > MAX_SYMPTOMS:
            raise ValueError(f"Please enter at most {MAX_SYMPTOMS} symptoms")
        return cleaned


class PredictionStatus(str, Enum):
    OK = "ok"
    LOW_CONFIDENCE = "low_confidence"
    NO_PREDICTION = "no_prediction"


class ConditionPrediction(BaseModel):
    condition: str
    confidence: float = Field(..., ge=0.0, le=1.0)

    @property
    def percent(self) -> int:
        return round(self.confidence * 100)


class PredictionResult(BaseModel):
    status: PredictionStatus
    predictions: list[ConditionPrediction] = []
    recognized_symptoms: list[str] = []
    unrecognized_symptoms: list[str] = []
    message: str
    model_version: str | None = None


class SavedResult(BaseModel):
    id: int
    created_at: str
    label: str | None = None
    result: PredictionResult
