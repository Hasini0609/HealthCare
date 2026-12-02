import pytest

from app.config import Settings
from app.predictor import ModelUnavailableError, PredictionError, SymptomPredictor
from app.schemas import PredictionStatus


def test_clear_flu_case(predictor):
    result = predictor.predict(["high fever", "body aches", "chills", "cough"])
    assert result.status is PredictionStatus.OK
    assert result.predictions[0].condition == "Influenza (Flu)"
    assert result.predictions[0].confidence >= 0.8


def test_clear_uti_case(predictor):
    result = predictor.predict(["burning urination", "frequent urination"])
    assert result.predictions[0].condition == "Urinary Tract Infection"


def test_predictions_sorted_bounded_and_valid(predictor, settings):
    result = predictor.predict(["fatigue", "headache"])
    confs = [p.confidence for p in result.predictions]
    assert confs == sorted(confs, reverse=True)
    assert len(confs) <= settings.top_k
    assert all(settings.min_confidence <= c <= 1 for c in confs)
    assert sum(confs) <= 1.0001


def test_aliases_are_recognised(predictor):
    result = predictor.predict(["stuffy nose", "tired"])
    assert result.recognized_symptoms == ["nasal congestion", "fatigue"]


def test_unknown_symptoms_reported_but_ignored(predictor):
    result = predictor.predict(["sneezing", "itchy eyes", "purple toes"])
    assert result.unrecognized_symptoms == ["purple toes"]
    assert result.predictions[0].condition == "Seasonal Allergies"


def test_no_recognised_symptoms_gives_no_prediction(predictor):
    result = predictor.predict(["purple toes", "glowing ears"])
    assert result.status is PredictionStatus.NO_PREDICTION
    assert result.predictions == []
    assert "couldn't recognise" in result.message


def test_vague_symptom_is_low_confidence(predictor):
    result = predictor.predict(["fatigue"])
    assert result.status is PredictionStatus.LOW_CONFIDENCE
    assert result.predictions  # still shows tentative suggestions


def test_nothing_above_min_confidence_gives_no_prediction(trained_model, tmp_path):
    s = Settings(model_path=trained_model[0], db_path=tmp_path / "x.db", auto_train=False, min_confidence=0.999)
    result = SymptomPredictor.load(s).predict(["fatigue"])
    assert result.status is PredictionStatus.NO_PREDICTION
    assert result.predictions == []


def test_model_failure_raises_prediction_error(predictor, monkeypatch):
    def boom(_):
        raise RuntimeError("corrupt weights")
    monkeypatch.setattr(predictor._bundle.model, "predict_proba", boom)
    with pytest.raises(PredictionError):
        predictor.predict(["fever"])


def test_missing_model_without_auto_train_raises(tmp_path):
    s = Settings(model_path=tmp_path / "nope.joblib", auto_train=False)
    with pytest.raises(ModelUnavailableError):
        SymptomPredictor.load(s)


def test_corrupt_model_file_raises(tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"not a model")
    with pytest.raises(ModelUnavailableError):
        SymptomPredictor.load(Settings(model_path=bad, auto_train=False))


def test_auto_train_creates_missing_model(tmp_path):
    path = tmp_path / "auto" / "model.joblib"
    p = SymptomPredictor.load(Settings(model_path=path, auto_train=True))
    assert path.exists() and (path.parent / "metrics.json").exists()
    assert p.predict(["sneezing"]).predictions
