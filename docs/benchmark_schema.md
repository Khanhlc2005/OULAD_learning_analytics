
# Benchmark CSV Contract

## Raw runs: `results/benchmark_runs_v2.csv`

One row represents one repetition of one model stage.

| Column | Type | Meaning |
|---|---|---|
| model | string | Model name |
| stage | string | `train` or `inference` |
| run_id | string | UUID shared by repetitions in one benchmark call |
| run | integer | Repetition number, starting at 1 |
| time_seconds | float | Elapsed wall-clock seconds |
| ram_before_mb | float | Process-tree RSS before the measured call |
| peak_ram_mb | float | Maximum sampled process-tree RSS during the call |
| ram_delta_mb | float | `max(0, peak_ram_mb - ram_before_mb)` |
| cpu_percent | float | Process-tree CPU seconds / wall-clock seconds * 100 |
| throughput | float or NA | `n_items / time_seconds` |
| n_items | integer or NA | Number of records processed |

The current benchmark contains three repetitions for each model and stage.

Use `measure_function(..., model=..., stage=...)`, then append with `append_benchmark_runs`.

## Aggregated results: `results/benchmark_summary_v2.csv`

`aggregate_benchmark` groups by `model` and `stage` and creates median/min/max columns for:
- `time_seconds`
- `ram_before_mb`
- `peak_ram_mb`
- `ram_delta_mb`
- `cpu_percent`
- `throughput`

The function raises `ValueError` when required columns are missing. It never silently drops the time metric.

## Model metrics: `results/model_metrics.csv`

The model metrics file contains:
`model, split, threshold, precision, recall, f1, roc_auc, pr_auc, tn, fp, fn, tp`.

The dashboard reads this precomputed file and `benchmark_summary_v2.csv`. It does not read `feature_28d` or `split.csv`.

## Important

- `benchmark_summary_test.csv` is synthetic test data, not experimental evidence.
- Do not use synthetic values as real benchmark results.
- Only append real measurements produced by actual training/inference calls.
- `benchmark_runs.csv`, `benchmark_summary.csv`, and the v3 files are not the canonical benchmark outputs for this project.
