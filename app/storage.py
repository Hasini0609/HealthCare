"""SQLite persistence for saved prediction results.

All queries are parameterised (no string formatting of user data into SQL).
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from app.schemas import PredictionResult, SavedResult

_SCHEMA = """
CREATE TABLE IF NOT EXISTS saved_results (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT    NOT NULL,
    label       TEXT,
    result_json TEXT    NOT NULL
);
"""

MAX_LABEL_LENGTH = 80


class ResultStore:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def save(self, result: PredictionResult, label: str | None = None) -> int:
        label = (label or "").strip()[:MAX_LABEL_LENGTH] or None
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO saved_results (created_at, label, result_json) VALUES (?, ?, ?)",
                (created_at, label, result.model_dump_json()),
            )
            return int(cur.lastrowid)

    def get(self, result_id: int) -> SavedResult | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM saved_results WHERE id = ?", (result_id,)).fetchone()
        return self._to_model(row) if row else None

    def list(self, limit: int = 50) -> list[SavedResult]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM saved_results ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._to_model(r) for r in rows]

    def delete(self, result_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM saved_results WHERE id = ?", (result_id,))
            return cur.rowcount > 0

    @staticmethod
    def _to_model(row: sqlite3.Row) -> SavedResult:
        return SavedResult(
            id=row["id"],
            created_at=row["created_at"],
            label=row["label"],
            result=PredictionResult.model_validate_json(row["result_json"]),
        )
