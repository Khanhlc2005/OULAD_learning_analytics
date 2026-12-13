import pandas as pd
import pytest

from src.benchmark.measure import append_benchmark_runs, measure_function
from src.benchmark.aggregate import aggregate_benchmark, combine_benchmark_summaries


def test_measure_and_aggregate_share_time_schema(tmp_path):
    rows = measure_function(
        lambda: sum(range(1000)),
        model="SmokeTestModel",
        stage="train",
        repeats=3,
        n_items=1000,
        calls=4,
        run_id="test-run",
    )
    assert len(rows) == 3
    assert all("time_seconds" in row for row in rows)
    assert all(row["calls"] == 4 for row in rows)
    assert all(row["throughput"] > 0 for row in rows)
    assert all(row["ram_before_mb"] >= 0 for row in rows)
    assert all(row["ram_delta_mb"] >= 0 for row in rows)

    raw_path = tmp_path / "benchmark_runs.csv"
    append_benchmark_runs(rows, raw_path)
    loaded = pd.read_csv(raw_path)
    summary = aggregate_benchmark(loaded)

    assert len(summary) == 1
    assert summary.loc[0, "model"] == "SmokeTestModel"
    assert summary.loc[0, "stage"] == "train"
    assert summary.loc[0, "time_seconds_median"] >= 0


def test_aggregate_rejects_missing_time_column():
    bad = pd.DataFrame(
        {
            "model": ["LR"],
            "stage": ["train"],
            "run_id": ["r1"],
            "run": [1],
            "ram_before_mb": [10],
            "peak_ram_mb": [11],
            "ram_delta_mb": [1],
            "cpu_percent": [5],
            "throughput": [10],
            "n_items": [10],
        }
    )
    with pytest.raises(ValueError, match="time_seconds"):
        aggregate_benchmark(bad)


def test_measure_rejects_invalid_calls():
    with pytest.raises(ValueError, match="calls"):
        measure_function(
            lambda: None, model="SmokeTestModel", stage="train",
            repeats=3, calls=0,
        )


def test_combine_team_summary_schema(tmp_path):
    columns = [
        "model", "config", "branch", "stage", "runs", "rows", "calls",
        "wall_median_s", "wall_min_s", "wall_max_s",
        "cpu_median_percent", "cpu_min_percent", "cpu_max_percent",
        "peak_rss_median_mb", "peak_rss_min_mb", "peak_rss_max_mb",
        "throughput_median_rows_s", "throughput_min_rows_s", "throughput_max_rows_s",
    ]
    lr = pd.DataFrame([[
        "logistic_regression", "C=0.1", "linear", "fit", 3, 19264, 1,
        0.13, 0.12, 0.14, 99.0, 95.0, 105.0, 296.0, 267.0, 298.0,
        146000.0, 140000.0, 150000.0,
    ]], columns=columns)
    rf = pd.DataFrame([[
        "random_forest", "rf_leaf5_200", "raw", "fit", 3, 19264, 1,
        4.06, 4.05, 4.10, 101.0, 101.0, 102.0, 273.0, 259.0, 279.0,
        4700.0, 4600.0, 4800.0,
    ]], columns=columns)

    output = tmp_path / "benchmark_summary.csv"
    combined = combine_benchmark_summaries([lr, rf], output)
    assert len(combined) == 2
    assert list(combined.columns) == columns
    assert output.exists()
    assert len(pd.read_csv(output)) == 2

    # The same normalized schema is accepted by aggregate_benchmark.
    passed_through = aggregate_benchmark(combined)
    assert len(passed_through) == 2
    assert "wall_median_s" in passed_through.columns
