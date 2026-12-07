from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

KEY = "id_student"
# id_student, code_presentation là khóa nên bỏ, giũ code_module vì đã fit, nhãn và split phải bị bỏ.
DROP_COLUMNS = ["id_student", "code_presentation", "label_withdrawn", "split"]
TARGET = "label_withdrawn"


C_GRID = [0.01, 0.1, 1, 10]


def build_model(C: float = 1.0) -> LogisticRegression:
    """Khởi tạo LogisticRegression"""
    return LogisticRegression(C=C, penalty="l2", class_weight="balanced", max_iter=1000, random_state=42)


def load_split_data(feature_path, split_path) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    features = pd.read_csv(feature_path).drop(columns=["split"], errors="ignore")
    split = pd.read_csv(split_path)[[KEY, "split"]]
    merged = features.merge(split, on=KEY, how="inner")  # ghép inner join theo id_student
    data = {}
    for name in ("train", "dev", "test"):
        part = merged[merged["split"] == name]
        data[name] = (part.drop(columns=DROP_COLUMNS), part[TARGET].astype(int))
    return data


def load_preprocessor(path="models/preprocessor.joblib"):
    """Chạy processor nhánh linear fit trên train."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy bộ tiền xử lý tại {path}")
    return joblib.load(path)


EXCLUDED_OUTPUT = ("cnt_scaled__clicks_pre_start",)  # bỏ ngày âm


def transform(pre, X):
    """Điền thiếu bằng giá trị đã lưu từ train, mã hóa + chuẩn hóa, bỏ clicks_pre_start."""
    ct = pre["preprocessor_linear"]
    keep = [i for i, n in enumerate(ct.get_feature_names_out()) if n not in EXCLUDED_OUTPUT]
    return ct.transform(X.fillna(pre["impute_values"]))[:, keep]


def fit_and_score(model, X_train, y_train, X_eval) -> np.ndarray:
    model.fit(X_train, y_train)
    return model.predict_proba(X_eval)[:, 1]


def tune_c(Xt_train, y_train, Xt_dev, y_dev) -> pd.DataFrame:
    """Thử lưới C (phạt L2) trên dev, ngưỡng 0.5."""
    from src.models.evaluate import metrics_positive

    rows = []
    for C in C_GRID:
        score = fit_and_score(build_model(C), Xt_train, y_train, Xt_dev)
        rows.append({"C": C, **metrics_positive(y_dev, score, 0.5)})
    return pd.DataFrame(rows)


def main(root=".") -> dict:
    from src.models.evaluate import append_metrics_row, metrics_positive

    root = Path(root)
    data = load_split_data(root / "data/processed/feature_28d.csv", root / "data/processed/split.csv")
    pre = load_preprocessor(root / "models/preprocessor.joblib")
    X_train, y_train = data["train"]
    X_dev, y_dev = data["dev"]
    Xt_train, Xt_dev = transform(pre, X_train), transform(pre, X_dev)
    score = fit_and_score(build_model(C=1.0), Xt_train, y_train, Xt_dev)
    m = metrics_positive(y_dev, score, 0.5)
    append_metrics_row(root / "results/model_metrics.csv", "logistic_regression_C1", "dev", m)
    return m


def tune_threshold(y_dev, score) -> pd.DataFrame:
    """Thử ngưỡng 0.1 -> 0.9 trên dev."""
    from src.models.evaluate import metrics_positive

    rows = [metrics_positive(y_dev, score, t) for t in np.round(np.arange(0.1, 0.9001, 0.05), 2)]
    return pd.DataFrame(rows)


def plot_threshold(table, path):
    """Vẽ F1 / Precision / Recall theo ngưỡng."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for col in ("f1", "precision", "recall"):
        ax.plot(table["threshold"], table[col], "o-", label=col)
    best = table.loc[table["f1"].idxmax(), "threshold"]
    ax.axvline(best, ls="--", c="gray")
    ax.set(title="LR (dev): metric theo ngưỡng", xlabel="Ngưỡng", ylabel="Giá trị")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    return fig


def tune_main(root="."):
    """Tune C và ngưỡng trên dev"""
    from src.models.evaluate import append_metrics_row

    root = Path(root)
    data = load_split_data(root / "data/processed/feature_28d.csv", root / "data/processed/split.csv")
    pre = load_preprocessor(root / "models/preprocessor.joblib")
    X_train, y_train = data["train"]
    X_dev, y_dev = data["dev"]
    Xt_train, Xt_dev = transform(pre, X_train), transform(pre, X_dev)

    # Tune C
    c_table = tune_c(Xt_train, y_train, Xt_dev, y_dev)
    best_c = float(c_table.loc[c_table["f1"].idxmax(), "C"])  # chọn C theo F1 dev

    # Chọn ngưỡng
    score = fit_and_score(build_model(best_c), Xt_train, y_train, Xt_dev)
    t_table = tune_threshold(y_dev, score)
    best = t_table.loc[t_table["f1"].idxmax()]  # chọn ngưỡng theo F1 dev
    fig = plot_threshold(t_table, root / "results/lr_threshold_dev.png")

    m = best.to_dict()
    for k in ("tn", "fp", "fn", "tp"):
        m[k] = int(m[k])
    append_metrics_row(root / "results/model_metrics.csv", f"logistic_regression_tuned_C{best_c:g}", "dev", m)
    return c_table, best_c, t_table, m, fig


def window_sensitivity(root=".", data_dir="data/processed/window") -> pd.DataFrame:
    """Độ nhạy cửa sổ 14/28/56 ngày, chỉ trên dev; mỗi cửa sổ fit preprocessor trên train riêng.
    split_s khác split.csv nên chỉ dùng để giải thích việc chọn 28 ngày."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.preprocessing.pipeline import OULADPreprocessor

    root = Path(root)
    data_dir = root / data_dir
    rows = []
    for w in (14, 28, 56):
        data = load_split_data(data_dir / f"feature_{w}d_s.csv", data_dir / "split_s.csv")
        X_train, y_train = data["train"]
        X_dev, y_dev = data["dev"]
        pre = OULADPreprocessor(model_type="linear").fit(X_train)
        Xt_train, Xt_dev = pre.transform(X_train), pre.transform(X_dev)
        c_table = tune_c(Xt_train, y_train, Xt_dev, y_dev)
        best_c = float(c_table.loc[c_table["f1"].idxmax(), "C"])
        score = fit_and_score(build_model(best_c), Xt_train, y_train, Xt_dev)
        t_table = tune_threshold(y_dev, score)
        best = t_table.loc[t_table["f1"].idxmax()].to_dict()
        rows.append({"window_days": w, "C": best_c, "n_train": len(y_train), "n_dev": len(y_dev),
                     "n_features": Xt_train.shape[1], "dev_positive_rate": y_dev.mean(), **best})
    table = pd.DataFrame(rows).astype({k: int for k in ("tn", "fp", "fn", "tp")})
    table.to_csv(root / "results/lr_window_sensitivity_dev.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    for col in ("f1", "pr_auc", "roc_auc"):
        ax.plot(table["window_days"], table[col], "o-", label=col)
    ax.set(title="LR (dev): metric theo cửa sổ", xlabel="Số ngày", ylabel="Giá trị")
    ax.set_xticks(table["window_days"])
    ax.legend()
    fig.tight_layout()
    fig.savefig(root / "results/lr_window_sensitivity_dev.png", dpi=120)
    return table


if __name__ == "__main__":
    print(main())
