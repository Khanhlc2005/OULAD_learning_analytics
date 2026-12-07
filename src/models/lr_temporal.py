"""Kiểm tra theo thời gian cho LR: train 2013, test 2014, chạy đúng một lần."""

import json
from pathlib import Path

import pandas as pd

from src.models.baseline_rf_xgb_real import FEATURES, load_data
from src.models.evaluate import metrics_positive
from src.models.rf_xgb_stage4 import sha256_file
from src.models.train_lr import build_model
from src.preprocessing.pipeline import OULADPreprocessor

INPUTS = {
    "feature_28d.csv": "data/processed/feature_28d.csv",
    "split.csv": "data/processed/split.csv",
    "preprocessor.joblib": "models/preprocessor.joblib",
}


def verify_lock(root):
    """Xác minh khóa LR và hash dữ liệu; trả về (khóa, hash của file khóa)."""
    path = root / "results/lr_model_lock_current.json"
    lock = json.loads(path.read_text(encoding="utf-8"))
    if lock.get("model") != "logistic_regression" or lock.get("raw_features") != FEATURES:
        raise ValueError("Khóa LR không hợp lệ")
    for name, file in INPUTS.items():
        if sha256_file(root / file) != lock["input_sha256"].get(name):
            raise ValueError(f"Dữ liệu/artifact {name} đã đổi sau khi khóa LR")
    lock_hash = sha256_file(path)
    test = pd.read_csv(root / "results/lr_test_metrics_current.csv")  # phải có test chính trước
    if not test.lock_sha256.eq(lock_hash).all():
        raise ValueError("Khóa LR không khớp kết quả test chính")
    return lock, lock_hash


def run_temporal_once(root="."):
    """Fit trên train 2013, đánh giá trên test 2014 với C và ngưỡng đã khóa."""
    root = Path(root)
    lock, lock_hash = verify_lock(root)
    output = root / "results/lr_temporal_2013_to_2014.csv"
    if output.exists():
        raise FileExistsError("Kiểm tra thời gian đã chạy; không chạy lại")
    data = load_data(root / "data/processed")
    years = data.code_presentation.str[:4]
    train = data.loc[(data.split == "train") & (years == "2013")]
    test = data.loc[(data.split == "test") & (years == "2014")]
    if train.empty or test.empty or (set(train.id_student) & set(test.id_student)):
        raise ValueError("Tập 2013/2014 rỗng hoặc có sinh viên trùng")
    y_train = train.label_withdrawn.astype(int).to_numpy()
    y_test = test.label_withdrawn.astype(int).to_numpy()
    # fit lại preprocessor chỉ trên 2013, vì artifact chung đã thấy dữ liệu 2014
    pre = OULADPreprocessor(model_type="linear").fit(train[FEATURES])
    x_train, x_test = pre.transform(train[FEATURES]), pre.transform(test[FEATURES])
    model = build_model(C=lock["C"]).fit(x_train, y_train)
    score = model.predict_proba(x_test)[:, 1]
    result = pd.DataFrame([{"model": "logistic_regression", "config": f"C={lock['C']:g}", "branch": "linear",
                            "train_period": "2013", "eval_period": "2014", "eval_split": "test",
                            "lock_sha256": lock_hash, "n_train": len(train), "n_eval": len(test),
                            "n_features": x_train.shape[1], "eval_positive_rate": float(y_test.mean()),
                            **metrics_positive(y_test, score, lock["threshold"])}])
    with output.open("x", encoding="utf-8", newline="") as stream:
        result.to_csv(stream, index=False)
    return result


if __name__ == "__main__":
    print(run_temporal_once(Path(__file__).resolve().parents[2]).T.to_string())
