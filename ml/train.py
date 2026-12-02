"""Train, evaluate and persist the symptom -> condition classifier.

Pipeline
--------
1. Load the mock CSV (``symptoms`` is a ';'-separated list, ``condition`` the label).
2. Encode symptoms as a multi-hot vector over the fixed vocabulary
   (``MultiLabelBinarizer`` with ``classes=SYMPTOMS`` so column order is stable).
3. Stratified 80/20 train/test split.
4. Compare candidate models with 5-fold cross-validation on the training split.
5. Refit the best candidate on the full training split, evaluate on the held-out
   test split (accuracy, top-3 accuracy, macro F1, per-class report).
6. Save the model bundle (joblib) and metrics (JSON).

Run:  python -m ml.train
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, top_k_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MultiLabelBinarizer

from ml.vocab import SYMPTOMS

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "mock_symptoms.csv"
MODEL_PATH = ROOT / "models" / "symptom_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
SEED = 42
MODEL_VERSION = "1.0.0"


def candidate_models() -> dict[str, ClassifierMixin]:
    return {
        "logistic_regression": LogisticRegression(max_iter=2000, C=1.0, random_state=SEED),
        "multinomial_nb": MultinomialNB(alpha=0.5),
    }


@dataclass
class ModelBundle:
    """Everything needed at inference time, saved as one artifact."""

    model: ClassifierMixin
    encoder: MultiLabelBinarizer
    model_name: str
    version: str
    trained_at: str

    @property
    def classes(self) -> list[str]:
        return list(self.model.classes_)

    @property
    def symptoms(self) -> list[str]:
        return list(self.encoder.classes_)


def load_dataset(path: Path = DATA_PATH) -> tuple[list[list[str]], list[str]]:
    df = pd.read_csv(path)
    if not {"symptoms", "condition"}.issubset(df.columns):
        raise ValueError(f"{path} must have 'symptoms' and 'condition' columns")
    df = df.dropna(subset=["symptoms", "condition"])
    X = [[s for s in row.split(";") if s] for row in df["symptoms"]]
    y = df["condition"].tolist()
    return X, y


def build_encoder() -> MultiLabelBinarizer:
    encoder = MultiLabelBinarizer(classes=SYMPTOMS)
    encoder.fit([SYMPTOMS])
    return encoder


def train(data_path: Path = DATA_PATH) -> tuple[ModelBundle, dict[str, Any]]:
    X_raw, y = load_dataset(data_path)
    encoder = build_encoder()
    X = encoder.transform(X_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores: dict[str, float] = {}
    for name, model in candidate_models().items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        cv_scores[name] = float(np.mean(scores))

    best_name = max(cv_scores, key=cv_scores.get)
    best_model = candidate_models()[best_name].fit(X_train, y_train)

    y_pred = best_model.predict(X_test)
    proba = best_model.predict_proba(X_test)
    metrics: dict[str, Any] = {
        "model": best_name,
        "version": MODEL_VERSION,
        "n_samples": len(y),
        "n_train": len(y_train),
        "n_test": len(y_test),
        "n_symptoms": len(SYMPTOMS),
        "n_conditions": len(best_model.classes_),
        "cv_accuracy": {k: round(v, 4) for k, v in cv_scores.items()},
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_top3_accuracy": round(
            float(top_k_accuracy_score(y_test, proba, k=3, labels=best_model.classes_)), 4
        ),
        "test_macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "per_class": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
    }

    bundle = ModelBundle(
        model=best_model,
        encoder=encoder,
        model_name=best_name,
        version=MODEL_VERSION,
        trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    return bundle, metrics


def save(bundle: ModelBundle, metrics: dict[str, Any],
         model_path: Path = MODEL_PATH, metrics_path: Path = METRICS_PATH) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def train_and_save(data_path: Path = DATA_PATH, model_path: Path = MODEL_PATH,
                   metrics_path: Path = METRICS_PATH) -> dict[str, Any]:
    bundle, metrics = train(data_path)
    save(bundle, metrics, model_path, metrics_path)
    return metrics


def main() -> None:
    metrics = train_and_save()
    print(f"Cross-validation accuracy: {metrics['cv_accuracy']}")
    print(f"Selected model:            {metrics['model']}")
    print(f"Test accuracy:             {metrics['test_accuracy']:.3f}")
    print(f"Test top-3 accuracy:       {metrics['test_top3_accuracy']:.3f}")
    print(f"Test macro F1:             {metrics['test_macro_f1']:.3f}")
    print(f"Saved model -> {MODEL_PATH}\nSaved metrics -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
