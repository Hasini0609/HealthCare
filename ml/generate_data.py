"""Generate a reproducible mock dataset of (symptoms -> condition) rows.

Each synthetic "patient" for a condition gets:
  * a random subset (1..all) of the condition's core symptoms
  * each occasional symptom with probability OCCASIONAL_P
  * 0-2 unrelated symptoms, each added with probability NOISE_P
    (simulates comorbidities and imprecise self-reporting)

Patients reporting only one or two shared symptoms (e.g. just "fatigue") are
genuinely ambiguous, which keeps the task realistic rather than trivially separable.

Run:  python -m ml.generate_data
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from ml.vocab import CONDITION_PROFILES, SYMPTOMS

DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "data" / "mock_symptoms.csv"
ROWS_PER_CONDITION = 150
OCCASIONAL_P = 0.35
NOISE_P = 0.4
SEED = 42


def generate_rows(rows_per_condition: int = ROWS_PER_CONDITION, seed: int = SEED) -> list[dict[str, str]]:
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    for condition, profile in CONDITION_PROFILES.items():
        core, occasional = profile["core"], profile["occasional"]
        related = set(core) | set(occasional)
        unrelated = [s for s in SYMPTOMS if s not in related]
        for _ in range(rows_per_condition):
            k = rng.randint(1, len(core))
            symptoms = set(rng.sample(core, k))
            symptoms.update(s for s in occasional if rng.random() < OCCASIONAL_P)
            for _ in range(2):
                if unrelated and rng.random() < NOISE_P:
                    symptoms.add(rng.choice(unrelated))
            rows.append({"symptoms": ";".join(sorted(symptoms)), "condition": condition})
    rng.shuffle(rows)
    return rows


def write_csv(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["symptoms", "condition"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows-per-condition", type=int, default=ROWS_PER_CONDITION)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    rows = generate_rows(args.rows_per_condition, args.seed)
    write_csv(rows, args.output)
    print(f"Wrote {len(rows)} rows ({len(CONDITION_PROFILES)} conditions, {len(SYMPTOMS)} symptoms) -> {args.output}")


if __name__ == "__main__":
    main()
