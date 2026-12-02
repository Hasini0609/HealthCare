"""Shared fixtures. A model is trained once per test session into a temp dir,
so tests never depend on (or overwrite) the developer's local artifact."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.predictor import SymptomPredictor
from ml.train import train_and_save


@pytest.fixture(scope="session")
def trained_model(tmp_path_factory) -> tuple[Path, dict]:
    model_dir = tmp_path_factory.mktemp("model")
    model_path = model_dir / "model.joblib"
    metrics = train_and_save(model_path=model_path, metrics_path=model_dir / "metrics.json")
    return model_path, metrics


@pytest.fixture
def settings(trained_model, tmp_path) -> Settings:
    model_path, _ = trained_model
    return Settings(model_path=model_path, db_path=tmp_path / "test.db", auto_train=False)


@pytest.fixture
def predictor(settings) -> SymptomPredictor:
    return SymptomPredictor.load(settings)


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


@pytest.fixture
def client_without_model(tmp_path):
    s = Settings(model_path=tmp_path / "missing.joblib", db_path=tmp_path / "t.db", auto_train=False)
    with TestClient(create_app(s)) as c:
        yield c
