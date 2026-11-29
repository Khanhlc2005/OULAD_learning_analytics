"""Aggregate benchmark_runs.csv into benchmark_summary.csv."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = [
    "model",
    "stage",
    "run_id",
    "run",
    "time_seconds",
    "ram_before_mb",
    "peak_ram_mb",
    "ram_delta_mb",
    "cpu_percent",
    "throughput",
    "n_items",
]
METRICS = [
    "time_seconds",
    "ram_before_mb",
    "peak_ram_mb",
    "ram_delta_mb",
    "cpu_percent",
    "throughput",
]


def aggregate_benchmark(
    results: pd.DataFrame,
    group_columns: tuple[str, ...] | list[str] = ("model", "stage"),
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Aggregate repetitions with median/min/max; reject incomplete schemas."""
    if not isinstance(results, pd.DataFrame):
        raise TypeError("results phải là pandas DataFrame.")

    missing = [column for column in REQUIRED_COLUMNS if column not in results.columns]
    if missing:
        raise ValueError(
            "Thiếu cột benchmark bắt buộc: "
            f"{missing}. Schema thời gian chuẩn là 'time_seconds'."
        )
    if not group_columns:
        raise ValueError("group_columns không được rỗng.")

    missing_groups = [column for column in group_columns if column not in results.columns]
    if missing_groups:
        raise ValueError(f"Thiếu cột phân nhóm: {missing_groups}")

    if results.empty:
        raise ValueError("Không có dữ liệu benchmark để tổng hợp.")

    frame = results.copy()
    for column in METRICS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if frame["time_seconds"].isna().any() or (frame["time_seconds"] < 0).any():
        raise ValueError("time_seconds chứa giá trị thiếu hoặc âm.")

    summary = (
        frame.groupby(list(group_columns), dropna=False)[METRICS]
        .agg(["median", "min", "max"])
        .reset_index()
    )
    summary.columns = [
        "_".join(str(part) for part in col if str(part))
        if isinstance(col, tuple)
        else str(col)
        for col in summary.columns
    ]

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(path, index=False)

    return summary
