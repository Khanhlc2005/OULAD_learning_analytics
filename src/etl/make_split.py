"""
Module: make_split.py
Mo ta: Chia tap train/dev/test theo id_student (70/15/15),
chong ro ri du lieu.
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split

from config.config import RANDOM_STATE, SPLIT_RATIOS


def make_split(
    df: pd.DataFrame,
    ratios: tuple = SPLIT_RATIOS,
    seed: int = RANDOM_STATE,
    output_path=None,
) -> pd.DataFrame:
    """Chia tap train/dev/test theo id_student."""

    if len(ratios) != 3 or not abs(sum(ratios) - 1.0) < 1e-8:
        raise ValueError("ratios phai gom 3 gia tri co tong bang 1.")

    if not 0 < ratios[1] + ratios[2] < 1:
        raise ValueError("Ty le dev + test phai nam trong khoang (0, 1).")

    required_cols = {"id_student", "label_withdrawn"}
    missing_cols = required_cols - set(df.columns)

    if missing_cols:
        raise ValueError(f"Thieu cot bat buoc: {missing_cols}")

    student_labels = (
        df.groupby("id_student")["label_withdrawn"]
        .max()
        .reset_index()
    )

    if student_labels["label_withdrawn"].isna().any():
        raise ValueError("label_withdrawn co gia tri thieu.")

    val_test_total = ratios[1] + ratios[2]
    test_share_of_val = ratios[2] / val_test_total

    train_ids, temp_ids = train_test_split(
        student_labels["id_student"].to_numpy(),
        test_size=val_test_total,
        random_state=seed,
        stratify=student_labels["label_withdrawn"],
    )

    # Lay nhan theo dung thu tu cua temp_ids
    student_label_map = student_labels.set_index("id_student")[
        "label_withdrawn"
    ]
    temp_labels = student_label_map.loc[temp_ids].to_numpy()

    dev_ids, test_ids = train_test_split(
        temp_ids,
        test_size=test_share_of_val,
        random_state=seed,
        stratify=temp_labels,
    )

    split_records = (
        [{"id_student": s_id, "split": "train"} for s_id in train_ids]
        + [{"id_student": s_id, "split": "dev"} for s_id in dev_ids]
        + [{"id_student": s_id, "split": "test"} for s_id in test_ids]
    )

    split_df = pd.DataFrame(split_records)

    if output_path is not None:
        out_dir = os.path.dirname(str(output_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        split_df.to_csv(output_path, index=False)

    return split_df
