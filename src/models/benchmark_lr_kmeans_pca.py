"""Benchmark LR, K-Means K=3 và PCA 11 thành phần, mỗi stage ít nhất ba lượt."""

import platform
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import sklearn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from src.models.baseline_rf_xgb_real import FEATURES, load_data
from src.models.lr_temporal import verify_lock
from src.models.rf_xgb_stage5 import _measure
from src.models.train_lr import build_model
from src.preprocessing.pipeline import load_preprocessor

CALLS = 500  # lặp suy luận để đủ dài so với độ phân giải CPU time (10 ms)
PCA_FIT_CALLS = 200  # fit PCA chỉ vài ms nên cũng phải lặp


def machine_info():
    """Cấu hình máy chạy benchmark."""
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                   if line.startswith("model name"))
    return {"cpu": cpu, "logical_cores": psutil.cpu_count(),
            "ram_gib": round(psutil.virtual_memory().total / 1024**3, 2), "os": platform.platform(),
            "python": platform.python_version(), "sklearn": sklearn.__version__,
            "numpy": np.__version__, "pandas": pd.__version__}


def run_benchmark(root=".", repeats=3):
    """Fit trên train, suy luận trên dev; ghi hai file runs và summary."""
    root = Path(root)
    lock, lock_hash = verify_lock(root)
    if repeats < 3:
        raise ValueError("Benchmark cần ít nhất ba lượt")
    pre = load_preprocessor("linear", str(root / "models/preprocessor.joblib"))
    numeric = list(pre.get_numeric_feature_names_out())
    keep = [list(pre.get_feature_names_out()).index(n) for n in numeric]
    rows = []

    def record(model, config, branch, repeat, stage, n_rows, fn, calls=1):
        """Đo một stage; hết RAM thì ghi OOM vào cột config và để trống số đo."""
        value, wall, cpu, rss = None, np.nan, np.nan, np.nan
        try:
            def repeated():
                for _ in range(calls):
                    result = fn()
                return result

            value, wall, cpu, rss = _measure(repeated)
        except MemoryError:
            config = f"{config} OOM"
        rows.append({"model": model, "repeat": repeat, "stage": stage, "rows": n_rows * calls,
                     "wall_seconds": wall, "cpu_percent": cpu, "peak_rss_mb": rss, "calls": calls,
                     "throughput_rows_per_second": n_rows * calls / wall,
                     "lock_sha256": lock_hash if model == "logistic_regression" else "",
                     "config": config, "branch": branch})
        return value

    # giới hạn một luồng BLAS/OpenMP, giống benchmark RF/XGBoost
    with threadpool_limits(limits=1):
        for repeat in range(1, repeats + 1):
            lr = ("logistic_regression", f"C={lock['C']:g}", "linear", repeat)
            data = record(*lr, "read_validate", len(pd.read_csv(root / "data/processed/feature_28d.csv")),
                          lambda: load_data(root / "data/processed"))
            train, dev = data[data.split == "train"], data[data.split == "dev"]
            y_train = train.label_withdrawn.astype(int)
            x_train, x_dev = record(*lr, "transform", len(train) + len(dev),
                                    lambda: (pre.transform(train[FEATURES]), pre.transform(dev[FEATURES])))
            model = record(*lr, "fit", len(train), lambda: build_model(lock["C"]).fit(x_train, y_train))
            record(*lr, "infer", len(dev), lambda: model.predict_proba(x_dev), CALLS)

            num_train, num_dev = x_train[:, keep], x_dev[:, keep]
            km_info = ("kmeans", "K=3", "numeric", repeat)
            km = record(*km_info, "fit", len(train),
                        lambda: KMeans(n_clusters=3, n_init=10, random_state=42).fit(num_train))
            record(*km_info, "predict", len(dev), lambda: km.predict(num_dev), CALLS)

            pca_info = ("pca", "n_components=11", "numeric", repeat)
            pca = record(*pca_info, "fit", len(train),
                         lambda: PCA(n_components=11, random_state=42).fit(num_train), PCA_FIT_CALLS)
            record(*pca_info, "transform", len(dev), lambda: pca.transform(num_dev), CALLS)

    runs = pd.DataFrame(rows)
    summary = runs.groupby(["model", "config", "branch", "stage"], as_index=False).agg(
        runs=("repeat", "nunique"), rows=("rows", "first"), calls=("calls", "first"),
        wall_median_s=("wall_seconds", "median"), wall_min_s=("wall_seconds", "min"),
        wall_max_s=("wall_seconds", "max"),
        cpu_median_percent=("cpu_percent", "median"),
        cpu_min_percent=("cpu_percent", "min"), cpu_max_percent=("cpu_percent", "max"),
        peak_rss_median_mb=("peak_rss_mb", "median"),
        peak_rss_min_mb=("peak_rss_mb", "min"), peak_rss_max_mb=("peak_rss_mb", "max"),
        throughput_median_rows_s=("throughput_rows_per_second", "median"),
        throughput_min_rows_s=("throughput_rows_per_second", "min"),
        throughput_max_rows_s=("throughput_rows_per_second", "max"),
    )
    runs.to_csv(root / "results/lr_kmeans_pca_benchmark_runs.csv", index=False)
    summary.to_csv(root / "results/lr_kmeans_pca_benchmark_summary.csv", index=False)
    return runs, summary


if __name__ == "__main__":
    print(machine_info())
    _, summary = run_benchmark(Path(__file__).resolve().parents[2])
    print(summary.to_string(index=False))
