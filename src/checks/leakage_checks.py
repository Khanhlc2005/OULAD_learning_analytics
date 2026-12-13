"""Leakage checks for the OULAD day-28 withdrawal prediction task."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

FORBIDDEN_FEATURES = {
    "id_student",
    "code_presentation",
    "final_result",
    "date_unregistration",
    "label_withdrawn",
    "split",
}


def check_forbidden_columns(feature_columns) -> bool:
    """Reject target, post-outcome fields, split metadata and every label_* field."""
    columns = list(feature_columns)
    if not columns:
        print("FAIL - Danh sách feature rỗng")
        return False

    found = []
    for column in columns:
        name = str(column).strip().lower()
        if name in FORBIDDEN_FEATURES or name.startswith("label_"):
            found.append(column)

    if found:
        print("FAIL - Phát hiện cột bị cấm:", sorted(map(str, found)))
        return False

    print("PASS - Không phát hiện cột bị cấm")
    return True


def check_student_overlap(train: pd.DataFrame, dev: pd.DataFrame, test: pd.DataFrame) -> bool:
    """Ensure the same student does not occur in more than one split."""
    frames = {"train": train, "dev": dev, "test": test}
    for name, frame in frames.items():
        if frame.empty:
            print(f"FAIL - Tập {name} rỗng")
            return False
        if "id_student" not in frame.columns:
            raise ValueError(f"{name} thiếu cột id_student.")
        if frame["id_student"].isna().any():
            print(f"FAIL - Tập {name} có id_student bị thiếu")
            return False

    ids = {name: set(frame["id_student"]) for name, frame in frames.items()}
    overlaps = {
        "train-dev": ids["train"] & ids["dev"],
        "train-test": ids["train"] & ids["test"],
        "dev-test": ids["dev"] & ids["test"],
    }
    failed = {name: len(values) for name, values in overlaps.items() if values}
    if failed:
        print("FAIL - Sinh viên trùng giữa các tập:", failed)
        return False

    print("PASS - Không có sinh viên trùng giữa train/dev/test")
    return True


def check_temporal_cutoff(
    df: pd.DataFrame,
    date_col: str = "date",
    min_day: int = 0,
    max_day: int = 27,
) -> bool:
    """Ensure every event used for day-28 prediction falls in days 0..27."""
    if date_col not in df.columns:
        print(f"FAIL - Không tìm thấy cột {date_col}")
        return False

    if df.empty:
        print("FAIL - Bảng sự kiện rỗng")
        return False

    dates = pd.to_numeric(df[date_col], errors="coerce")
    invalid_count = int(dates.isna().sum())
    outside_count = int(((dates < min_day) | (dates > max_day)).sum())

    if invalid_count or outside_count:
        print(
            f"FAIL - Ngày thiếu/không hợp lệ: {invalid_count}; "
            f"ngoài khoảng {min_day}-{max_day}: {outside_count}"
        )
        return False

    print(f"PASS - Tất cả dữ liệu nằm trong ngày {min_day}-{max_day}")
    return True


def check_assessment_rules(
    assessment_rows: pd.DataFrame,
    cutoff_day: int = 28,
) -> bool:
    """Check joined assessment rows that actually enter feature aggregation.

    Required rules mirror main's ``build_assessment_features``:
    non-Exam, non-banked, assessment due date < cutoff, and
    date_submitted < cutoff. Negative submission days are not excluded by
    main's ETL. Missing scores are filled with 0 before aggregation.
    """
    required = {"assessment_type", "is_banked", "date", "date_submitted"}
    missing = required - set(assessment_rows.columns)
    if missing:
        raise ValueError(f"assessment_rows thiếu cột: {sorted(missing)}")
    if assessment_rows.empty:
        print("FAIL - Bảng assessment sau join/lọc rỗng")
        return False

    types = assessment_rows["assessment_type"].astype("string").str.strip().str.lower()
    banked = pd.to_numeric(assessment_rows["is_banked"], errors="coerce")
    due = pd.to_numeric(assessment_rows["date"], errors="coerce")
    submitted = pd.to_numeric(assessment_rows["date_submitted"], errors="coerce")

    exam_count = int(types.eq("exam").sum())
    banked_count = int(banked.ne(0).sum())
    invalid_banked = int(banked.isna().sum())
    invalid_due = int((due.isna() | (due >= cutoff_day)).sum())
    # Match main ETL exactly: only date_submitted < cutoff is required.
    # Missing values compare false and are therefore not retained.
    invalid_submission = int(
        (submitted.isna() | (submitted >= cutoff_day)).sum()
    )

    passed = all(
        count == 0
        for count in (
            exam_count,
            banked_count,
            invalid_banked,
            invalid_due,
            invalid_submission,
        )
    )
    if passed:
        print(
            "PASS - Assessment hợp lệ: không Exam/banked; "
            f"date < {cutoff_day}; date_submitted < {cutoff_day}"
        )
    else:
        print(
            "FAIL - Assessment không hợp lệ:",
            {
                "Exam": exam_count,
                "is_banked!=0": banked_count,
                "is_banked thiếu/không hợp lệ": invalid_banked,
                "date thiếu hoặc >= cutoff": invalid_due,
                "date_submitted thiếu hoặc >= cutoff": invalid_submission,
            },
        )
    return passed


def check_preprocessor_fit_only_on_train(
    preprocessor,
    X_train,
    X_dev,
    X_test,
) -> dict:
    """Create a fresh clone, fit it ONLY on X_train, then transform all splits.

    This is a safe execution helper, not a forensic detector for an arbitrary
    pre-fitted object. Use the returned fitted_preprocessor downstream.
    """
    if len(X_train) == 0:
        raise ValueError("X_train rỗng.")
    fitted = clone(preprocessor)
    fitted.fit(X_train)
    transformed_train = fitted.transform(X_train)
    transformed_dev = fitted.transform(X_dev)
    transformed_test = fitted.transform(X_test)

    expected_rows = (len(X_train), len(X_dev), len(X_test))
    actual_rows = (
        int(transformed_train.shape[0]),
        int(transformed_dev.shape[0]),
        int(transformed_test.shape[0]),
    )
    passed = actual_rows == expected_rows

    return {
        "passed": bool(passed),
        "fit_samples": int(len(X_train)),
        "train_transform_samples": actual_rows[0],
        "dev_transform_samples": actual_rows[1],
        "test_transform_samples": actual_rows[2],
        "fitted_preprocessor": fitted,
        "X_train_transformed": transformed_train,
        "X_dev_transformed": transformed_dev,
        "X_test_transformed": transformed_test,
        "message": (
            "Preprocessor clone fit trên X_train; dev/test chỉ transform."
            if passed else
            f"Số dòng transform không khớp: expected={expected_rows}, actual={actual_rows}."
        ),
    }


def check_shuffled_label_auc(
    estimator,
    X_train,
    y_train,
    X_eval,
    y_eval,
    tolerance: float = 0.10,
    random_state: int = 42,
) -> dict:
    """Train on shuffled training labels and expect evaluation ROC-AUC near 0.5."""
    if not 0 < tolerance < 0.5:
        raise ValueError("tolerance phải nằm trong khoảng (0, 0.5).")

    y_train_array = np.asarray(y_train)
    y_eval_array = np.asarray(y_eval)
    if len(np.unique(y_train_array)) != 2 or len(np.unique(y_eval_array)) != 2:
        raise ValueError("y_train và y_eval phải có đủ hai lớp.")

    rng = np.random.default_rng(random_state)
    shuffled_y = rng.permutation(y_train_array)
    model = clone(estimator)
    model.fit(X_train, shuffled_y)

    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_eval)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X_eval)
    else:
        raise TypeError("Estimator cần predict_proba hoặc decision_function.")

    auc = float(roc_auc_score(y_eval_array, scores))
    passed = abs(auc - 0.5) <= tolerance
    return {
        "passed": passed,
        "auc": auc,
        "expected_range": [0.5 - tolerance, 0.5 + tolerance],
        "message": (
            "AUC nhãn xáo trộn gần 0.5."
            if passed
            else "AUC nhãn xáo trộn lệch khỏi 0.5; cần rà soát leakage hoặc độ biến động."
        ),
    }


def run_all_leakage_checks(
    *,
    feature_columns,
    train: pd.DataFrame,
    dev: pd.DataFrame,
    test: pd.DataFrame,
    activity_df: pd.DataFrame | None = None,
    assessment_rows: pd.DataFrame | None = None,
    preprocessor_result: dict | None = None,
    shuffled_auc_result: dict | None = None,
    report_path: str | Path = "results/leakage_report.md",
) -> pd.DataFrame:
    """Run available checks and write results/leakage_report.md.

    Missing optional inputs are reported as SKIP, never silently marked PASS.
    """
    records = []

    def add(name: str, passed: bool | None, detail: str) -> None:
        status = "PASS" if passed is True else "FAIL" if passed is False else "SKIP"
        records.append({"check": name, "status": status, "detail": detail})

    add(
        "Forbidden feature columns",
        check_forbidden_columns(feature_columns),
        "Cấm id_student, code_presentation, final_result, date_unregistration, label_withdrawn, split và mọi label_*.",
    )
    add(
        "Student split overlap",
        check_student_overlap(train, dev, test),
        "Một id_student không được xuất hiện ở nhiều split.",
    )

    if activity_df is None:
        add("Temporal cutoff 0-27", None, "Chưa truyền activity_df.")
    else:
        add(
            "Temporal cutoff 0-27",
            check_temporal_cutoff(activity_df),
            "Mọi event dùng tạo feature phải nằm trong ngày 0..27.",
        )

    if assessment_rows is None:
        add("Assessment rules", None, "Chưa truyền bảng assessment đã join và lọc.")
    else:
        add(
            "Assessment rules",
            check_assessment_rules(assessment_rows),
            "Khớp ETL main: không Exam/banked; hạn nộp < cutoff; date_submitted < cutoff (không thêm điều kiện >= 0).",
        )

    if preprocessor_result is None:
        add("Fit preprocessor on train only", None, "Chưa chạy check_preprocessor_fit_only_on_train.")
    else:
        add(
            "Fit preprocessor on train only",
            bool(preprocessor_result.get("passed")),
            preprocessor_result.get("message", "Không có mô tả."),
        )

    if shuffled_auc_result is None:
        add("Shuffled-label ROC-AUC", None, "Chưa chạy check_shuffled_label_auc.")
    else:
        auc = shuffled_auc_result.get("auc")
        add(
            "Shuffled-label ROC-AUC",
            bool(shuffled_auc_result.get("passed")),
            f"AUC={auc}; {shuffled_auc_result.get('message', '')}",
        )

    report = pd.DataFrame(records)
    output = Path(report_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Leakage Check Report",
        "",
        "Báo cáo được tạo tự động từ `run_all_leakage_checks`.",
        "",
        "| Check | Status | Detail |",
        "|---|---|---|",
    ]
    for row in records:
        detail = str(row["detail"]).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {row['check']} | **{row['status']}** | {detail} |")

    counts = report["status"].value_counts().to_dict()
    lines += [
        "",
        "## Summary",
        "",
        f"- PASS: {counts.get('PASS', 0)}",
        f"- FAIL: {counts.get('FAIL', 0)}",
        f"- SKIP: {counts.get('SKIP', 0)}",
        "",
        "SKIP có nghĩa là chưa cung cấp dữ liệu để chạy kiểm tra, không phải PASS.",
        "Báo cáo này không thay thế việc rà soát mã ETL tạo `feature_28d`.",
    ]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Đã ghi báo cáo: {output}")
    return report


def check_shuffled_label_auc_multiple_seeds(
    estimator,
    X_train,
    y_train,
    X_eval,
    y_eval,
    seeds=range(10),
    tolerance: float = 0.10,
) -> dict:
    """Repeat shuffled-label validation over multiple seeds.

    The pass/fail decision is based on the mean AUC across seeds; individual
    AUCs are returned so unusually variable runs remain visible.
    Prefer Dev as X_eval/y_eval when this is used as a leakage diagnostic.
    """
    seed_values = [int(seed) for seed in seeds]
    if not seed_values:
        raise ValueError("Phải cung cấp ít nhất một seed.")
    if len(set(seed_values)) != len(seed_values):
        raise ValueError("Danh sách seed không được trùng.")

    results = [
        check_shuffled_label_auc(
            estimator, X_train, y_train, X_eval, y_eval,
            tolerance=tolerance, random_state=seed,
        )
        for seed in seed_values
    ]
    aucs = [item["auc"] for item in results]
    mean_auc = float(np.mean(aucs))
    std_auc = float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0
    passed = abs(mean_auc - 0.5) <= tolerance
    return {
        "passed": passed,
        "seeds": seed_values,
        "aucs": aucs,
        "mean_auc": mean_auc,
        "std_auc": std_auc,
        "expected_range": [0.5 - tolerance, 0.5 + tolerance],
        "message": (
            "Mean AUC nhãn xáo trộn gần 0.5 qua nhiều seed."
            if passed else
            "Mean AUC nhãn xáo trộn lệch khỏi 0.5; cần rà soát leakage/độ biến động."
        ),
    }
