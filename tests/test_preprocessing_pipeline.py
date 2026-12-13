import numpy as np
import pandas as pd
import pytest

from src.preprocessing.pipeline import OULADPreprocessor, load_column_specs


def _training_frame():
    raw_spec = load_column_specs()["raw_spec"]
    columns = [
        name for name, meta in raw_spec["columns"].items()
        if meta.get("role") in ("feature", "context")
    ]
    # Cover every category present in the OULAD train cohort so the
    # main OneHotEncoder (categories learned from Train) yields 49 columns.
    nominal = {
        "code_module": ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"],
        "gender": ["F", "M"],
        "region": [
            "East Anglian Region", "East Midlands Region", "Ireland",
            "London Region", "North Region", "North Western Region",
            "Scotland", "South East Region", "South Region",
            "South West Region", "Wales", "West Midlands Region",
            "Yorkshire Region",
        ],
        "disability": ["N", "Y"],
    }
    n = max(len(values) for values in nominal.values())
    def cycle(values):
        return [values[i % len(values)] for i in range(n)]

    rows = []
    for i in range(n):
        rows.append({
            "code_module": cycle(nominal["code_module"])[i],
            "gender": cycle(nominal["gender"])[i],
            "region": cycle(nominal["region"])[i],
            "disability": cycle(nominal["disability"])[i],
            "highest_education": cycle([
                "No Formal quals", "Lower Than A Level",
                "A Level or Equivalent", "HE Qualification",
                "Post Graduate Qualification"
            ])[i],
            "imd_band": cycle([
                "0-10%", "10-20", "20-30%", "30-40%", "40-50%",
                "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"
            ])[i],
            "age_band": cycle(["0-35", "35-55", "55<="])[i],
            "num_of_prev_attempts": i % 3,
            "studied_credits": [60, 90, 120][i % 3],
            "date_registration": np.nan if i == 2 else -20 + i,
            "imd_missing": int(i == 2),
            "date_registration_missing": int(i == 2),
            "total_clicks": i * 10,
            "active_days": i + 1,
            "clicks_per_active_day": float(i + 1),
            "clicks_w1": i + 1,
            "clicks_w2": i + 2,
            "clicks_w3": i + 3,
            "clicks_w4": i + 4,
            "click_trend": i / 10,
            "n_distinct_sites": i + 1,
            "n_distinct_activity_types": i % 4 + 1,
            "first_active_day": i % 5,
            "last_active_day": 27 - (i % 5),
            "days_since_last_active": i % 6,
            "longest_gap_days": 27 - (i % 6),
            "no_activity_flag": 0,
            "n_assess_due": i % 5,
            "n_assess_submitted": i % 4,
            "assess_submit_rate": (i % 4) / max(i % 5, 1),
            "avg_score": float(50 + i),
            "weighted_score": float(i) / 10,
            "no_assess_flag": 0,
        })
    return pd.DataFrame(rows, columns=columns)


def test_current_preprocessor_outputs_49_features_and_fits_train_only():
    X_train = _training_frame()
    X_dev = X_train.iloc[[0]].copy()
    X_dev.loc[:, "studied_credits"] = 9999

    linear = OULADPreprocessor("linear").fit(X_train)
    tree = OULADPreprocessor("tree").fit(X_train)

    assert len(linear.get_feature_names_out()) == 49
    assert len(tree.get_feature_names_out()) == 49
    assert "cnt_scaled__total_clicks" in linear.get_feature_names_out()
    assert "cnt_scaled__active_days" in linear.get_feature_names_out()
    assert "cnt_scaled__clicks_per_active_day" in linear.get_feature_names_out()

    # The median is learned only from X_train, never from the extreme dev value.
    assert linear.impute_values_["studied_credits"] == float(X_train["studied_credits"].median())
    assert linear.transform(X_dev).shape == (1, 49)
    assert tree.transform(X_dev).shape == (1, 49)
    assert np.isfinite(linear.transform(X_dev)).all()
    assert np.isfinite(tree.transform(X_dev)).all()
    assert linear.transform_numeric(X_dev).shape[1] == 22

    with pytest.raises(ValueError, match="cột không được phép"):
        OULADPreprocessor("linear").fit(
            X_train.assign(label_withdrawn=[i % 2 for i in range(len(X_train))])
        )

    with pytest.raises(ValueError, match="thiếu feature columns"):
        OULADPreprocessor("linear").fit(X_train.drop(columns=["total_clicks"]))
