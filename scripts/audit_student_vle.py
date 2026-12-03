"""Count all studentVle rows and exact-row duplicate groups in chunks.

Run from repository root:
    python scripts/audit_student_vle.py data/raw/studentVle.csv
"""
from __future__ import annotations

import argparse
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd


def audit(path: Path, chunksize: int = 250_000) -> dict:
    if chunksize <= 0:
        raise ValueError("chunksize must be greater than 0")

    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    total_rows = 0

    with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as temp:
        db_path = Path(temp.name)

    connection = None

    try:
        # Explicitly manage the connection.
        connection = sqlite3.connect(str(db_path))

        connection.execute(
            """
            CREATE TABLE row_hashes (
                row_hash TEXT PRIMARY KEY,
                occurrences INTEGER NOT NULL
            )
            """
        )

        for chunk in pd.read_csv(
            path,
            chunksize=chunksize,
            na_values=["?"],
            dtype="string",
        ):
            total_rows += len(chunk)

            hashes = (
                pd.util.hash_pandas_object(chunk, index=False)
                .astype("uint64")
            )

            counts = hashes.astype(str).value_counts()

            connection.executemany(
                """
                INSERT INTO row_hashes(row_hash, occurrences)
                VALUES (?, ?)
                ON CONFLICT(row_hash)
                DO UPDATE SET
                    occurrences = occurrences + excluded.occurrences
                """,
                [
                    (row_hash, int(count))
                    for row_hash, count in counts.items()
                ],
            )

            # Commit each chunk to limit pending transactions.
            connection.commit()

        duplicate_groups, duplicate_rows, max_repeats = connection.execute(
            """
            SELECT
                COALESCE(
                    SUM(CASE WHEN occurrences > 1 THEN 1 ELSE 0 END), 0
                ),
                COALESCE(
                    SUM(CASE WHEN occurrences > 1 THEN occurrences - 1 ELSE 0 END), 0
                ),
                COALESCE(MAX(occurrences), 0)
            FROM row_hashes
            """
        ).fetchone()

        return {
            "total_rows": int(total_rows),
            "duplicate_groups": int(duplicate_groups),
            "duplicate_rows": int(duplicate_rows),
            "max_repeats": int(max_repeats),
        }

    finally:
        # IMPORTANT: SQLite's context manager does not automatically close
        # the connection. Close it explicitly before deleting the file.
        if connection is not None:
            connection.close()

        if db_path.exists():
            db_path.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "csv_path",
        nargs="?",
        default="data/raw/studentVle.csv",
        type=Path,
    )
    parser.add_argument("--chunksize", type=int, default=250_000)

    args = parser.parse_args()

    result = audit(args.csv_path, args.chunksize)

    print("studentVle full-file audit")
    for key, value in result.items():
        print(f"{key}: {value:,}")