import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from src.checks.leakage_checks import (
    check_assessment_rules,
    check_forbidden_columns,
    check_preprocessor_fit_only_on_train,
    check_shuffled_label_auc,
    check_shuffled_label_auc_multiple_seeds,
    check_student_overlap,
    check_temporal_cutoff,
)


def test_forbidden_columns():
    assert check_forbidden_columns(["total_clicks", "gender"])
    assert not check_forbidden_columns(["total_clicks", "label_other"])
    assert not check_forbidden_columns(["split"])
    assert not check_forbidden_columns(["id_student"])
    assert not check_forbidden_columns(["code_presentation"])
    assert not check_forbidden_columns([])


def test_student_overlap():
    train = pd.DataFrame({"id_student": [1, 2]})
    dev = pd.DataFrame({"id_student": [3]})
    test = pd.DataFrame({"id_student": [4]})
    assert check_student_overlap(train, dev, test)
    test.loc[0, "id_student"] = 2
    assert not check_student_overlap(train, dev, test)

    test.loc[0, "id_student"] = None
    assert not check_student_overlap(train, dev, test)


def test_temporal_cutoff():
    assert check_temporal_cutoff(pd.DataFrame({"date": [0, 5, 27]}))
    assert not check_temporal_cutoff(pd.DataFrame({"date": [-1, 28]}))


def test_assessment_rules():
    valid = pd.DataFrame({
        "assessment_type": ["TMA", "CMA"],
        "is_banked": [0, 0],
        "date": [7, 21],
        "date_submitted": [6, 27],
    })
    invalid = pd.DataFrame({
        "assessment_type": ["Exam", "TMA"],
        "is_banked": [0, 1],
        "date": [7, 7],
        "date_submitted": [6, 6],
    })
    assert check_assessment_rules(valid)
    assert not check_assessment_rules(invalid)

    # Main ETL filters only date_submitted < cutoff_day; negative days remain.
    negative_submission = valid.copy()
    negative_submission.loc[0, "date_submitted"] = -1
    assert check_assessment_rules(negative_submission)

    late_submission = valid.copy()
    late_submission.loc[0, "date_submitted"] = 28
    assert not check_assessment_rules(late_submission)

    late_due = valid.copy()
    late_due.loc[0, "date"] = 28
    assert not check_assessment_rules(late_due)

    assert not check_assessment_rules(valid.iloc[0:0])


def test_preprocessor_fit_only_train():
    result = check_preprocessor_fit_only_on_train(
        SimpleImputer(),
        pd.DataFrame({"x": [1.0, 3.0]}),
        pd.DataFrame({"x": [5.0]}),
        pd.DataFrame({"x": [7.0]}),
    )
    assert result["passed"] is True
    assert result["fit_samples"] == 2
    assert result["dev_transform_samples"] == 1
    assert result["test_transform_samples"] == 1


def test_shuffled_label_auc_is_near_random():
    # Deterministic synthetic smoke test of the checker, not a project result.
    X_train = pd.DataFrame({"x": range(200), "z": [i % 7 for i in range(200)]})
    y_train = pd.Series(([0, 1] * 100))
    X_eval = pd.DataFrame({"x": range(200, 400), "z": [i % 7 for i in range(200, 400)]})
    y_eval = pd.Series(([0, 1] * 100))
    result = check_shuffled_label_auc(
        LogisticRegression(max_iter=500),
        X_train, y_train, X_eval, y_eval,
        tolerance=0.10,
        random_state=11,
    )
    assert result["passed"] is True
    assert 0.40 <= result["auc"] <= 0.60


def test_shuffled_label_auc_multiple_seeds_reports_all_runs():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(7)
    X_train = pd.DataFrame(rng.normal(size=(400, 5)))
    y_train = np.tile([0, 1], 200)
    X_eval = pd.DataFrame(rng.normal(size=(200, 5)))
    y_eval = np.tile([0, 1], 100)
    result = check_shuffled_label_auc_multiple_seeds(
        LogisticRegression(max_iter=500), X_train, y_train, X_eval, y_eval,
        seeds=range(10), tolerance=0.15,
    )
    assert len(result["aucs"]) == 10
    assert result["passed"] is True
    assert 0.35 <= result["mean_auc"] <= 0.65
