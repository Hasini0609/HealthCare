"""Inference service: wraps the trained model and decides what to show the user.

Responsibilities
  * load the model bundle (training one on first run if allowed)
  * map user input onto the model's vocabulary
  * turn raw probabilities into a user-facing PredictionResult, including the
    graceful "no prediction" and "low confidence" outcomes
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib

from app.config import Settings
from app.schemas import ConditionPrediction, PredictionResult, PredictionStatus
from ml.vocab import normalize_symptom

logger = logging.getLogger(__name__)


class ModelUnavailableError(RuntimeError):
    """The model artifact could not be loaded or trained."""


class PredictionError(RuntimeError):
    """The model raised while predicting."""


MSG_OK = "Here are the conditions most consistent with your symptoms."
MSG_LOW = (
    "Your symptoms don't strongly match any single condition in our model. "
    "The suggestions below are uncertain - please consult a healthcare provider."
)
MSG_NONE_RECOGNIZED = (
    "We couldn't recognise any of the symptoms you entered, so no prediction can be made. "
    "Try choosing symptoms from the suggestion list."
)
MSG_NO_MATCH = (
    "We couldn't make a prediction from these symptoms. Please consult a healthcare provider."
)


class SymptomPredictor:
    def __init__(self, bundle, settings: Settings) -> None:
        self._bundle = bundle
        self._settings = settings
        self._known = set(bundle.symptoms)

    # ---------- construction ----------
    @classmethod
    def load(cls, settings: Settings) -> "SymptomPredictor":
        path: Path = settings.model_path
        if not path.exists():
            if not settings.auto_train:
                raise ModelUnavailableError(f"Model artifact not found at {path}")
            logger.info("No model at %s - training a new one", path)
            try:
                from ml.train import train_and_save

                train_and_save(model_path=path, metrics_path=path.with_name("metrics.json"))
            except Exception as exc:  # pragma: no cover - defensive
                raise ModelUnavailableError(f"Training failed: {exc}") from exc
        try:
            # NOTE: joblib uses pickle; only ever load artifacts this project produced.
            bundle = joblib.load(path)
        except Exception as exc:
            raise ModelUnavailableError(f"Could not load model from {path}: {exc}") from exc
        logger.info("Loaded model %s v%s", bundle.model_name, bundle.version)
        return cls(bundle, settings)

    # ---------- public API ----------
    @property
    def symptoms(self) -> list[str]:
        return self._bundle.symptoms

    @property
    def version(self) -> str:
        return f"{self._bundle.model_name}-v{self._bundle.version}"

    def predict(self, symptoms: list[str]) -> PredictionResult:
        recognized, unrecognized = self._split_known(symptoms)
        if not recognized:
            return self._result(PredictionStatus.NO_PREDICTION, [], recognized, unrecognized, MSG_NONE_RECOGNIZED)

        try:
            X = self._bundle.encoder.transform([recognized])
            probabilities = self._bundle.model.predict_proba(X)[0]
        except Exception as exc:
            logger.exception("Model prediction failed")
            raise PredictionError("The model failed to produce a prediction") from exc

        ranked = sorted(zip(self._bundle.classes, probabilities), key=lambda p: p[1], reverse=True)
        predictions = [
            ConditionPrediction(condition=c, confidence=round(float(p), 4))
            for c, p in ranked[: self._settings.top_k]
            if p >= self._settings.min_confidence
        ]

        if not predictions:
            return self._result(PredictionStatus.NO_PREDICTION, [], recognized, unrecognized, MSG_NO_MATCH)
        if predictions[0].confidence < self._settings.low_confidence:
            return self._result(PredictionStatus.LOW_CONFIDENCE, predictions, recognized, unrecognized, MSG_LOW)
        return self._result(PredictionStatus.OK, predictions, recognized, unrecognized, MSG_OK)

    # ---------- helpers ----------
    def _split_known(self, symptoms: list[str]) -> tuple[list[str], list[str]]:
        recognized: list[str] = []
        unrecognized: list[str] = []
        for raw in symptoms:
            canonical = normalize_symptom(raw)
            if canonical and canonical in self._known:
                if canonical not in recognized:
                    recognized.append(canonical)
            else:
                unrecognized.append(raw)
        return recognized, unrecognized

    def _result(self, status, predictions, recognized, unrecognized, message) -> PredictionResult:
        return PredictionResult(
            status=status,
            predictions=predictions,
            recognized_symptoms=recognized,
            unrecognized_symptoms=unrecognized,
            message=message,
            model_version=self.version,
        )
