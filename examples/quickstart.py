"""Minimal, offline quickstart for durable provider-independent learning.

Run:
    python examples/quickstart.py --database ./selfmemo-learning.db
"""
from __future__ import annotations

import argparse
from pathlib import Path

from selfmemo import LearningEngine, SQLiteLearningStore


def run(database: str | Path) -> str:
    """Record one explicit correction and prove it survives a store restart."""
    with SQLiteLearningStore(database) as store:
        learning = LearningEngine(store)
        experience = learning.observe(
            task="write reliable Python tests",
            input_text="Add tests for the parser.",
            output_text="The initial test covers only the valid-input path.",
            provider="local-example",
            model="provider-independent",
        )
        learning.feedback(
            experience.id,
            score=-1.0,
            correction=(
                "For parser changes, cover malformed input and at least one "
                "boundary case in addition to the valid-input path."
            ),
            notes="Explicit example correction; not a verified factual claim.",
        )

    with SQLiteLearningStore(database) as store:
        rules = LearningEngine(store).recall("write reliable Python tests")

    if not rules:
        raise RuntimeError("the persisted learning rule could not be retrieved")
    return rules[0].guidance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database", default="./selfmemo-learning.db",
        help="SQLite learning database path (default: ./selfmemo-learning.db)",
    )
    args = parser.parse_args()
    print(run(args.database))


if __name__ == "__main__":
    main()
