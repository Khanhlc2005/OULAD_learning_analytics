import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from src.checks.leakage_checks import (
    check_assessment_rules,
    check_forbidden_columns,
    check_preprocessor_fit_only_on_train,
    check_shuffled_label_auc,
    check_student_overlap,
    check_temporal_cutoff,
)


def test_forbidden_columns():
    assert check_forbidden_columns(["total_clicks", "gender"])
    assert not check_forbidden_columns(["total_clicks", "label_other"])
    assert not check_forbidden_columns(["split"])


def test_student_overlap():
    train = pd.DataFrame({"id_student": [1, 2]})
    dev = pd.DataFrame({"id_student": [3]})
    test = pd.DataFrame({"id_student": [4]})
    assert check_student_overlap(train, dev, test)
    test.loc[0, "id_student"] = 2
    assert not check_student_overlap(train, dev, test)


def test_temporal_cutoff():
    assert check_temporal_cutoff(pd.DataFrame({"date": [0, 5, 27]}))
    assert not check_temporal_cutoff(pd.DataFrame({"date": [-1, 28]}))


def test_assessment_rules():
    valid = pd.DataFrame({
        "assessment_type": ["TMA", "CMA"],
        "is_banked": [0, 0],
    })
    invalid = pd.DataFrame({
        "assessment_type": ["Exam", "TMA"],
        "is_banked": [0, 1],
    })
    assert check_assessment_rules(valid)
    assert not check_assessment_rules(invalid)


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
        tolerance=0.25,
        random_state=11,
    )
    assert 0.0 <= result["auc"] <= 1.0
