# Apply fixes to the local Windows clone

These are replacement files for branch `feature/tu`. They do not upload anything to GitHub automatically.

1. Back up the local clone or ensure `git status` is understood.
2. Extract this ZIP at the repository root `C:\OULAD_learning_analytics`, preserving folders.
3. The ZIP contains replacements for:
   - `src/benchmark/measure.py`
   - `src/benchmark/aggregate.py`
   - `src/checks/leakage_checks.py`
   - `src/dashboard/app.py`
   - `docs/data_dictionary.md`
4. It also adds `docs/benchmark_schema.md`, `tests/test_leakage_checks.py`, and a synthetic fixture under `tests/fixtures/`.
5. Move the old tracked `results/benchmark_summary_test.csv` out of `results/` (the fixture is already included in the ZIP). After extraction, run:
   `git rm results/benchmark_summary_test.csv`
   only if that file is still tracked and exists.
6. Install/confirm dependencies in the active `oulad` environment:
   `pip install pandas psutil scikit-learn plotly dash pytest`
7. Run tests from repository root:
   `python -m pytest tests/test_leakage_checks.py -q`
8. Do not create `results/benchmark_runs.csv` or `results/benchmark_summary.csv` with made-up numbers. Those files must come from actual model runs.
9. Inspect `git status --short` and `git diff` before staging/committing.

Assessment check contract:
- `check_assessment_rules()` expects the joined assessment rows that the feature builder actually uses, after excluding `assessment_type == "Exam"` and `is_banked == 1`.
- The raw source files naturally contain those records. Passing unfiltered raw tables to this check should fail.
- The current branch does not contain the feature-building ETL code, so this check cannot prove Trường's pipeline applies the filter. Integrate it at the feature-building boundary and ask the ETL owner to confirm.

Benchmark contract:
- Every call to `measure_function` must supply `model=` and `stage=`.
- `stage` is `train` or `inference`.
- Append raw repetitions with `append_benchmark_runs`.
- Aggregate with `aggregate_benchmark` into `results/benchmark_summary.csv`.
