import pytest
from pydantic import ValidationError

from app.schemas import MAX_SYMPTOMS, SymptomInput


def test_cleans_dedupes_and_lowercases():
    data = SymptomInput(symptoms=["  Fever ", "fever", "Sore  Throat"])
    assert data.symptoms == ["fever", "sore throat"]


def test_splits_comma_separated_free_text():
    assert SymptomInput(symptoms=["cough, headache", ""]).symptoms == ["cough", "headache"]


def test_accepts_single_string():
    assert SymptomInput(symptoms="cough").symptoms == ["cough"]


@pytest.mark.parametrize("value", [[], [""], ["   ", ","], None])
def test_requires_at_least_one_symptom(value):
    with pytest.raises(ValidationError, match="at least one symptom"):
        SymptomInput(symptoms=value)


def test_rejects_too_many_symptoms():
    with pytest.raises(ValidationError, match="at most"):
        SymptomInput(symptoms=[f"symptom {chr(97 + i % 26)}{chr(97 + i // 26)}" for i in range(MAX_SYMPTOMS + 1)])


def test_rejects_overly_long_symptom():
    with pytest.raises(ValidationError, match="too long"):
        SymptomInput(symptoms=["a" * 61])


@pytest.mark.parametrize("bad", ["<script>", "fever; drop table", "123", "café ☕"])
def test_rejects_invalid_characters(bad):
    with pytest.raises(ValidationError, match="invalid characters"):
        SymptomInput(symptoms=[bad])


def test_rejects_non_string_items():
    with pytest.raises(ValidationError):
        SymptomInput(symptoms=[123])
