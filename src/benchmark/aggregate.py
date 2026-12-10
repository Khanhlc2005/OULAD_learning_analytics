"""Aggregate raw benchmark runs and combine normalized team summaries."""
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
SUMMARY_COLUMNS = [
    "model", "config", "branch", "stage", "runs", "rows", "calls",
    "wall_median_s", "wall_min_s", "wall_max_s",
    "cpu_median_percent", "cpu_min_percent", "cpu_max_percent",
    "peak_rss_median_mb", "peak_rss_min_mb", "peak_rss_max_mb",
    "throughput_median_rows_s", "throughput_min_rows_s", "throughput_max_rows_s",
]

METRICS = [
    "time_seconds",
    "ram_before_mb",
    "peak_ram_mb",
    "ram_delta_mb",
    "cpu_percent",
    "throughput",
    "calls",
]



def combine_benchmark_summaries(
    summaries: list[pd.DataFrame] | tuple[pd.DataFrame, ...],
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Combine already-aggregated LR/K-Means/PCA and RF/XGBoost summary tables.

    Both team summary files use the same 19-column contract. This function
    validates the contract and concatenates rows without re-aggregating
    medians/minima/maxima from already-aggregated values.
    """
    if not summaries:
        raise ValueError("Cần ít nhất một bảng benchmark summary.")

    validated = []
    for index, frame in enumerate(summaries):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"summaries[{index}] phải là pandas DataFrame.")
        missing = [column for column in SUMMARY_COLUMNS if column not in frame.columns]
        if missing:
            raise ValueError(
                f"Summary {index} thiếu cột chuẩn: {missing}"
            )
        current = frame.loc[:, SUMMARY_COLUMNS].copy()
        if current.empty:
            raise ValueError(f"Summary {index} rỗng.")
        for column in SUMMARY_COLUMNS[4:]:
            current[column] = pd.to_numeric(current[column], errors="coerce")
        if current[["model", "config", "branch", "stage"]].isna().any().any():
            raise ValueError(f"Summary {index} thiếu model/config/branch/stage.")
        if current[["runs", "rows", "calls"]].isna().any().any():
            raise ValueError(f"Summary {index} có runs/rows/calls không hợp lệ.")
        if (current["runs"] < 1).any() or (current["calls"] < 1).any():
            raise ValueError(f"Summary {index} phải có runs/calls >= 1.")
        validated.append(current)

    combined = pd.concat(validated, ignore_index=True)
    key_columns = ["model", "config", "branch", "stage"]
    if combined.duplicated(key_columns).any():
        duplicates = combined.loc[
            combined.duplicated(key_columns, keep=False), key_columns
        ].to_dict("records")
        raise ValueError(f"Trùng model/config/branch/stage: {duplicates}")

    combined = combined.sort_values(key_columns, kind="stable").reset_index(drop=True)
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(path, index=False)
    return combined


def aggregate_benchmark(
    results: pd.DataFrame,
    group_columns: tuple[str, ...] | list[str] = ("model", "stage"),
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Aggregate repetitions with median/min/max; reject incomplete schemas."""
    if not isinstance(results, pd.DataFrame):
        raise TypeError("results phải là pandas DataFrame.")

    if set(SUMMARY_COLUMNS).issubset(results.columns):
        summary = results.loc[:, SUMMARY_COLUMNS].copy()
        if summary.empty:
            raise ValueError("Không có dữ liệu benchmark summary.")
        if output_path is not None:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            summary.to_csv(path, index=False)
        return summary

    missing = [column for column in REQUIRED_COLUMNS if column not in results.columns]
    if missing:
        raise ValueError(
            "Thiếu cột benchmark bắt buộc. Chấp nhận schema raw "
            f"(time_seconds) hoặc summary ({SUMMARY_COLUMNS[0]}..). Thiếu: {missing}"
        )
    if not group_columns:
        raise ValueError("group_columns không được rỗng.")

    missing_groups = [column for column in group_columns if column not in results.columns]
    if missing_groups:
        raise ValueError(f"Thiếu cột phân nhóm: {missing_groups}")

    if results.empty:
        raise ValueError("Không có dữ liệu benchmark để tổng hợp.")

    frame = results.copy()
    # Backward compatibility for historical CSV files recorded before calls was added.
    if "calls" not in frame.columns:
        frame["calls"] = 1
    for column in METRICS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if frame["time_seconds"].isna().any() or (frame["time_seconds"] < 0).any():
        raise ValueError("time_seconds chứa giá trị thiếu hoặc âm.")
    if frame["calls"].isna().any() or (frame["calls"] < 1).any():
        raise ValueError("calls phải là số nguyên dương.")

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
