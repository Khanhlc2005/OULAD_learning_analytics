import pandas as pd
import pytest

from src.benchmark.measure import append_benchmark_runs, measure_function
from src.benchmark.aggregate import aggregate_benchmark


def test_measure_and_aggregate_share_time_schema(tmp_path):
    rows = measure_function(
        lambda: sum(range(1000)),
        model="SmokeTestModel",
        stage="train",
        repeats=3,
        n_items=1000,
        run_id="test-run",
    )
    assert len(rows) == 3
    assert all("time_seconds" in row for row in rows)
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
