import pytest

from ml.generate_data import generate_rows
from ml.train import load_dataset
from ml.vocab import CONDITIONS, SYMPTOMS, normalize_symptom


class TestVocab:
    def test_canonical_symptom_passes_through(self):
        assert normalize_symptom("fever") == "fever"

    def test_case_and_whitespace_normalised(self):
        assert normalize_symptom("  Sore   THROAT ") == "sore throat"

    def test_alias_maps_to_canonical(self):
        assert normalize_symptom("stuffy nose") == "nasal congestion"
        assert normalize_symptom("tired") == "fatigue"

    @pytest.mark.parametrize("raw", ["", "   ", "not a symptom"])
    def test_unknown_returns_none(self, raw):
        assert normalize_symptom(raw) is None

    def test_all_aliases_point_to_known_symptoms(self):
        from ml.vocab import ALIASES
        assert set(ALIASES.values()) <= set(SYMPTOMS)


class TestDataGeneration:
    def test_is_reproducible_with_same_seed(self):
        assert generate_rows(10, seed=1) == generate_rows(10, seed=1)

    def test_different_seed_differs(self):
        assert generate_rows(10, seed=1) != generate_rows(10, seed=2)

    def test_rows_are_balanced_and_use_known_vocab(self):
        rows = generate_rows(20, seed=0)
        assert len(rows) == 20 * len(CONDITIONS)
        for r in rows:
            assert r["condition"] in CONDITIONS
            syms = r["symptoms"].split(";")
            assert syms and set(syms) <= set(SYMPTOMS)


class TestTraining:
    def test_metrics_meet_quality_floor(self, trained_model):
        _, metrics = trained_model
        # Guard against regressions in data generation or model choice.
        assert metrics["test_accuracy"] >= 0.85
        assert metrics["test_top3_accuracy"] >= 0.95
        assert metrics["n_conditions"] == len(CONDITIONS)
        assert set(metrics["cv_accuracy"]) == {"logistic_regression", "multinomial_nb"}

    def test_load_dataset_rejects_bad_columns(self, tmp_path):
        bad = tmp_path / "bad.csv"
        bad.write_text("a,b\n1,2\n")
        with pytest.raises(ValueError):
            load_dataset(bad)
