import numpy as np
import pandas as pd

from src.etl.features_assessment import build_assessment_features
from src.etl.features_vle import build_vle_features


KEYS = ["id_student", "code_module", "code_presentation"]


def test_vle_features_use_only_day_window_and_keep_inactive_students():
    cohort = pd.DataFrame({
        "id_student": [1, 2],
        "code_module": ["AAA", "AAA"],
        "code_presentation": ["2013J", "2013J"],
    })
    student_vle = pd.DataFrame({
        "code_module": ["AAA"] * 4,
        "code_presentation": ["2013J"] * 4,
        "id_student": [1, 1, 1, 1],
        "id_site": [10, 11, 12, 13],
        "date": [-1, 0, 27, 28],
        "sum_click": [100, 2, 3, 200],
    })
    vle_meta = pd.DataFrame({
        "id_site": [10, 11, 12, 13],
        "activity_type": ["resource", "resource", "forum", "quiz"],
    })

    result = build_vle_features(cohort, student_vle, vle_meta, cutoff_day=28)
    first = result.set_index("id_student").loc[1]
    inactive = result.set_index("id_student").loc[2]

    assert first["total_clicks"] == 5
    assert first["active_days"] == 2
    assert first["clicks_w1"] == 2
    assert first["clicks_w4"] == 3
    assert first["first_active_day"] == 0
    assert first["last_active_day"] == 27
    assert first["no_activity_flag"] == 0

    assert inactive["total_clicks"] == 0
    assert inactive["first_active_day"] == 28
    assert inactive["last_active_day"] == -1
    assert inactive["days_since_last_active"] == 28
    assert inactive["longest_gap_days"] == 28
    assert inactive["no_activity_flag"] == 1


def test_vle_features_include_partial_last_week_for_non_multiple_cutoff():
    cohort = pd.DataFrame({
        "id_student": [1],
        "code_module": ["AAA"],
        "code_presentation": ["2013J"],
    })
    student_vle = pd.DataFrame({
        "code_module": ["AAA"],
        "code_presentation": ["2013J"],
        "id_student": [1],
        "id_site": [10],
        "date": [9],
        "sum_click": [7],
    })
    vle_meta = pd.DataFrame({"id_site": [10], "activity_type": ["resource"]})

    result = build_vle_features(cohort, student_vle, vle_meta, cutoff_day=10)
    assert result.loc[0, "clicks_w2"] == 7


def test_assessment_features_match_day28_rules_and_missing_score_policy():
    cohort = pd.DataFrame({
        "id_student": [1, 2],
        "code_module": ["AAA", "AAA"],
        "code_presentation": ["2013J", "2013J"],
        "label_withdrawn": [0, 1],
    })
    assessments = pd.DataFrame({
        "code_module": ["AAA", "AAA", "AAA", "AAA"],
        "code_presentation": ["2013J"] * 4,
        "id_assessment": [10, 11, 12, 13],
        "assessment_type": ["TMA", "CMA", "Exam", "TMA"],
        "date": [7, 21, 14, 35],
        "weight": [50.0, 50.0, 100.0, 50.0],
    })
    student_assessment = pd.DataFrame({
        "id_assessment": [10, 11, 10, 10, 12, 13],
        "id_student": [1, 1, 1, 1, 1, 1],
        "date_submitted": [6, 7, -1, 8, 7, 7],
        "is_banked": [0, 0, 0, 1, 0, 0],
        "score": [80.0, np.nan, 100.0, 90.0, 95.0, 70.0],
    })

    result = build_assessment_features(
        cohort, assessments, student_assessment, cutoff_day=28
    ).set_index("id_student")

    assert result.loc[1, "n_assess_due"] == 2
    # Main ETL uses date_submitted < cutoff_day without a >= 0 condition:
    # the row submitted at -1 is retained. Missing score is filled with 0.
    assert result.loc[1, "n_assess_submitted"] == 3
    assert result.loc[1, "assess_submit_rate"] == 1.0
    assert result.loc[1, "avg_score"] == 60.0
    assert result.loc[1, "weighted_score"] == 90.0
    assert result.loc[1, "no_assess_flag"] == 0

    assert result.loc[2, "n_assess_submitted"] == 0
    assert result.loc[2, "avg_score"] == 0.0
    assert result.loc[2, "weighted_score"] == 0.0
    assert result.loc[2, "no_assess_flag"] == 1
