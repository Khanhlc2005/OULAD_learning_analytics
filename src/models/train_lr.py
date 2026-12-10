from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.preprocessing.pipeline import load_preprocessor as load_shared_preprocessor, load_column_specs

KEY = "id_student"
TARGET = "label_withdrawn"


C_GRID = [0.01, 0.1, 1, 10]


def build_model(C: float = 1.0) -> LogisticRegression:
    """Khởi tạo LogisticRegression"""
    return LogisticRegression(C=C, penalty="l2", class_weight="balanced", max_iter=1000, random_state=42)


def load_split_data(feature_path, split_path) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Load feature rows and attach the one-row-per-student split manifest."""
    features = pd.read_csv(feature_path)
    manifest = pd.read_csv(split_path)

    required_features = {
        "id_student", "code_module", "code_presentation", TARGET
    }
    missing = required_features - set(features.columns)
    if missing:
        raise ValueError(f"Feature table thiếu cột: {sorted(missing)}")
    if features.duplicated(["id_student", "code_module", "code_presentation"]).any():
        raise ValueError("Feature table có khóa lượt đăng ký trùng")
    if features[TARGET].isna().any() or not set(features[TARGET].unique()).issubset({0, 1}):
        raise ValueError("label_withdrawn phải không thiếu và chỉ gồm 0/1")
    if not {KEY, "split"}.issubset(manifest.columns):
        raise ValueError("split.csv cần có id_student và split")
    if manifest[KEY].isna().any() or manifest[KEY].duplicated().any():
        raise ValueError("Split manifest có id_student thiếu hoặc trùng")
    if manifest["split"].isna().any() or set(manifest["split"]) != {"train", "dev", "test"}:
        raise ValueError("Split manifest phải có train, dev, test")

    if "split" in features.columns:
        check = features[["id_student", "split"]].drop_duplicates().merge(
            manifest[[KEY, "split"]],
            on=KEY,
            how="outer",
            suffixes=("_feature", "_manifest"),
            indicator=True,
            validate="many_to_one",
        )
        if (
            not check["_merge"].eq("both").all()
            or not check["split_feature"].eq(check["split_manifest"]).all()
        ):
            raise ValueError("Cột split trong feature_28d.csv không khớp split.csv")

    feature_specs = load_column_specs()["raw_spec"]["columns"]
    feature_columns = [
        column for column, meta in feature_specs.items()
        if meta.get("role") in ("feature", "context")
    ]
    missing_feature_columns = set(feature_columns) - set(features.columns)
    if missing_feature_columns:
        raise ValueError(
            f"Feature table thiếu cột theo config/columns.yaml: {sorted(missing_feature_columns)}"
        )

    merged = features.drop(columns=["split"], errors="ignore").merge(
        manifest[[KEY, "split"]],
        on=KEY,
        how="left",
        validate="many_to_one",
    )
    if merged["split"].isna().any():
        raise ValueError("Có lượt đăng ký chưa được gán split")

    data = {}
    for name in ("train", "dev", "test"):
        part = merged.loc[merged["split"] == name]
        data[name] = (
            part.loc[:, feature_columns].copy(),
            part[TARGET].astype(int).copy(),
        )
    return data


def load_preprocessor(path="models/preprocessor.joblib", model_type="linear"):
    """Load the shared OULADPreprocessor wrapper for the requested model branch."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy bộ tiền xử lý tại {path}")
    return load_shared_preprocessor(model_type=model_type, model_path=str(path))


def transform(pre, X):
    """Apply the shared fitted preprocessing pipeline."""
    return pre.transform(X)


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
    append_metrics_row(root / "results/lr_dev_metrics_current.csv", "logistic_regression_C1", "dev", m)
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
    append_metrics_row(root / "results/lr_dev_tuned_metrics_current.csv", f"logistic_regression_tuned_C{best_c:g}", "dev", m)
    return c_table, best_c, t_table, m, fig


if __name__ == "__main__":
    print(main())
