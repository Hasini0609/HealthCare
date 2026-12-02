from app.schemas import ConditionPrediction, PredictionResult, PredictionStatus
from app.storage import MAX_LABEL_LENGTH, ResultStore


def _result(condition="Common Cold"):
    return PredictionResult(
        status=PredictionStatus.OK,
        predictions=[ConditionPrediction(condition=condition, confidence=0.9)],
        recognized_symptoms=["sneezing"],
        message="ok",
        model_version="test",
    )


def test_save_and_get_round_trip(tmp_path):
    store = ResultStore(tmp_path / "db.sqlite3")
    rid = store.save(_result(), label="Morning")
    saved = store.get(rid)
    assert saved.label == "Morning"
    assert saved.result == _result()


def test_list_is_newest_first(tmp_path):
    store = ResultStore(tmp_path / "db.sqlite3")
    a = store.save(_result("A"))
    b = store.save(_result("B"))
    assert [s.id for s in store.list()] == [b, a]


def test_blank_label_stored_as_none_and_long_label_truncated(tmp_path):
    store = ResultStore(tmp_path / "db.sqlite3")
    assert store.get(store.save(_result(), label="   ")).label is None
    assert len(store.get(store.save(_result(), label="x" * 500)).label) == MAX_LABEL_LENGTH


def test_sql_injection_in_label_is_stored_literally(tmp_path):
    store = ResultStore(tmp_path / "db.sqlite3")
    label = "x'); DROP TABLE saved_results; --"
    rid = store.save(_result(), label=label)
    assert store.get(rid).label == label
    assert len(store.list()) == 1


def test_get_missing_and_delete(tmp_path):
    store = ResultStore(tmp_path / "db.sqlite3")
    assert store.get(42) is None
    rid = store.save(_result())
    assert store.delete(rid) is True
    assert store.delete(rid) is False
