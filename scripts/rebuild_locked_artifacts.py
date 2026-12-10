"""Rebuild locked preprocessing/PCA artifacts without overwriting on mismatch.

Run from the repository root:
    python scripts/rebuild_locked_artifacts.py

The script uses the existing feature_28d.csv and split.csv only. It does not
rerun ETL, train classifiers, select thresholds, or evaluate the test set.
Canonical model artifacts are replaced only when the candidate SHA-256 values
exactly match the hashes already recorded in the model locks.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing.pipeline import fit_and_save_pipeline  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    results = ROOT / "results"
    processed = ROOT / "data" / "processed"
    models = ROOT / "models"
    feature_path = processed / "feature_28d.csv"
    split_path = processed / "split.csv"
    lr_lock_path = results / "lr_model_lock_current.json"
    rf_lock_path = results / "rf_xgb_model_lock.json"
    run_manifest_path = results / "rf_xgb_run_manifest.json"

    required = [feature_path, split_path, lr_lock_path, rf_lock_path, run_manifest_path]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Thiếu file đầu vào: {missing}")

    lr_lock = json.loads(lr_lock_path.read_text(encoding="utf-8"))
    rf_lock = json.loads(rf_lock_path.read_text(encoding="utf-8"))
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    raw_features = lr_lock["raw_features"]
    if raw_features != rf_lock["raw_features"]:
        raise ValueError("Danh sách raw_features trong hai lock không giống nhau.")

    expected_feature = lr_lock["input_sha256"]["feature_28d.csv"]
    expected_split = lr_lock["input_sha256"]["split.csv"]
    if sha256(feature_path) != expected_feature:
        raise ValueError("feature_28d.csv không khớp SHA-256 trong lock; dừng, không sửa file.")
    if sha256(split_path) != expected_split:
        raise ValueError("split.csv không khớp SHA-256 trong lock; dừng, không sửa file.")

    expected_preprocessor = lr_lock["input_sha256"]["preprocessor.joblib"]
    if expected_preprocessor != rf_lock["input_sha256"]["preprocessor.joblib"]:
        raise ValueError("Hai lock yêu cầu hash preprocessor khác nhau.")
    expected_pca = rf_lock["input_sha256"]["pca.joblib"]

    feature_df = pd.read_csv(feature_path)
    split_df = pd.read_csv(split_path)
    if not set(raw_features).issubset(feature_df.columns):
        raise ValueError("feature_28d.csv thiếu raw_features theo lock.")
    if split_df["id_student"].isna().any() or split_df["id_student"].duplicated().any():
        raise ValueError("split.csv có id_student thiếu hoặc trùng.")
    if "split" not in feature_df.columns:
        raise ValueError("feature_28d.csv thiếu cột split.")
    split_check = feature_df[["id_student", "split"]].drop_duplicates().merge(
        split_df[["id_student", "split"]],
        on="id_student",
        how="outer",
        suffixes=("_feature", "_manifest"),
        indicator=True,
        validate="many_to_one",
    )
    if (
        not split_check["_merge"].eq("both").all()
        or not split_check["split_feature"].eq(split_check["split_manifest"]).all()
    ):
        raise ValueError("split trong feature_28d.csv không khớp split.csv.")

    train = feature_df.loc[feature_df["split"] == "train", raw_features].copy()
    expected_train_rows = int(run_manifest["n_train"])
    if len(train) != expected_train_rows:
        raise ValueError(
            f"Số dòng Train {len(train)} khác số dòng kỳ vọng {expected_train_rows}."
        )

    models.mkdir(parents=True, exist_ok=True)
    candidate_pre = models / "preprocessor.candidate.joblib"
    candidate_pca = models / "pca.candidate.joblib"

    print("Python:", sys.version.split()[0])
    print("pandas:", pd.__version__)
    print("scikit-learn:", sklearn.__version__)
    print("joblib:", joblib.__version__)
    print("Train rows:", len(train))
    print("Raw feature columns:", len(raw_features))

    bundle = fit_and_save_pipeline(train, output_path=str(candidate_pre))
    linear = bundle["linear"]
    tree = bundle["tree"]
    linear_names = list(linear.get_feature_names_out())
    tree_names = list(tree.get_feature_names_out())
    if len(linear_names) != 49 or len(tree_names) != 49:
        raise ValueError(
            f"Preprocessor candidate không có 49 feature: linear={len(linear_names)}, tree={len(tree_names)}."
        )

    numeric_train = linear.transform_numeric(train)
    numeric_names = list(linear.get_numeric_feature_names_out())
    if numeric_train.shape[1] != 22 or len(numeric_names) != 22:
        raise ValueError("Nhánh numeric cho PCA phải có đúng 22 cột.")

    probe = PCA(random_state=42).fit(numeric_train)
    cumulative = np.cumsum(probe.explained_variance_ratio_)
    n_components = int(np.searchsorted(cumulative, 0.95) + 1)
    pca = PCA(n_components=n_components, random_state=42).fit(numeric_train)
    joblib.dump({"pca": pca, "columns": numeric_names}, candidate_pca)

    actual_pre = sha256(candidate_pre)
    actual_pca = sha256(candidate_pca)
    print("Preprocessor candidate SHA-256:", actual_pre)
    print("Preprocessor expected SHA-256: ", expected_preprocessor)
    print("PCA candidate SHA-256:         ", actual_pca)
    print("PCA expected SHA-256:          ", expected_pca)

    if actual_pre != expected_preprocessor or actual_pca != expected_pca:
        print(
            "\nKHÔNG thay thế artifact gốc: candidate hash chưa khớp lock. "
            "Hai file candidate được giữ riêng để kiểm tra."
        )
        return 2

    # Do not overwrite a pre-existing dataset snapshot with unverified content.
    dataset = ROOT / "dataset"
    if dataset.exists():
        for filename, expected in (
            ("feature_28d.csv", expected_feature),
            ("split.csv", expected_split),
        ):
            existing = dataset / filename
            if existing.exists() and sha256(existing) != expected:
                raise FileExistsError(
                    f"{existing} đã tồn tại nhưng hash khác lock; hãy sao lưu/đối chiếu trước."
                )

    os.replace(candidate_pre, models / "preprocessor.joblib")
    os.replace(candidate_pca, models / "pca.joblib")

    dataset.mkdir(parents=True, exist_ok=True)
    for source, target in (
        (feature_path, dataset / "feature_28d.csv"),
        (split_path, dataset / "split.csv"),
        (models / "preprocessor.joblib", dataset / "preprocessor.joblib"),
        (models / "pca.joblib", dataset / "pca.joblib"),
    ):
        shutil.copy2(source, target)

    print("\nĐã khôi phục artifact đúng hash lock và chuẩn bị thư mục dataset/.")
    print("Không có ETL, huấn luyện mô hình hoặc đánh giá Test nào được chạy.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
