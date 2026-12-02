"""Create presentation charts from the saved RF/XGBoost grid-search CSVs."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ABLATION = pd.read_csv(HERE / "ablation_dev.csv")
TEST = pd.read_csv(HERE / "test_metrics.csv")
COLORS = {"random_forest": "#4C78A8", "xgboost": "#F58518"}
NAMES = {"random_forest": "Random Forest", "xgboost": "XGBoost"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white", "savefig.facecolor": "white"})

assert len(ABLATION) == 6 and set(ABLATION.branch) == {
    "full_original", "demographic_only", "behavior_only"
}
assert len(TEST) == 2 and set(TEST.model) == set(NAMES)

def finish(fig, filename):
    fig.savefig(HERE / filename, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(HERE / filename)

# 1. Ablation on dev (PR-AUC only).
branches = ["full_original", "demographic_only", "behavior_only"]
labels = ["Đầy đủ\n49 feature", "Nhân khẩu học\n28 feature", "Hành vi\n27 feature"]
x = np.arange(3)
width = 0.34
fig, ax = plt.subplots(figsize=(11.5, 5.4))
for i, family in enumerate(NAMES):
    group = ABLATION.set_index(["model", "branch"])
    values = [group.loc[(family, branch), "pr_auc"] for branch in branches]
    bars = ax.bar(x + (i - 0.5) * width, values, width, label=NAMES[family], color=COLORS[family])
    ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=10)
ax.set_xticks(x, labels)
ax.set_ylim(0, 0.45)
ax.set_ylabel("PR-AUC trên dev")
ax.set_title("Ablation: giá trị của từng nhóm đặc trưng", fontweight="bold", fontsize=16, pad=15)
ax.grid(axis="y", alpha=0.22)
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=2, loc="upper right")
fig.text(0.5, -0.01, "Cùng train/dev; cả ba nhóm đều giữ code_module. Đây là kết quả dev, không phải test.",
         ha="center", fontsize=9, color="#475569")
fig.tight_layout()
finish(fig, "ablation_pr_auc_dev.png")

# 2. Comparable test metrics (same range 0-1).
metrics = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"),
           ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]
x = np.arange(len(metrics))
fig, ax = plt.subplots(figsize=(12, 5.4))
test_by_model = TEST.set_index("model")
for i, family in enumerate(NAMES):
    values = [test_by_model.loc[family, field] for field, _ in metrics]
    bars = ax.bar(x + (i - 0.5) * width, values, width, label=NAMES[family], color=COLORS[family])
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
ax.set_xticks(x, [label for _, label in metrics])
ax.set_ylim(0, 0.82)
ax.set_ylabel("Giá trị metric")
ax.set_title("So sánh hiệu năng trên test", fontweight="bold", fontsize=16, pad=15)
ax.grid(axis="y", alpha=0.22)
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=2, loc="upper left")
fig.text(0.5, -0.01, "RF: ngưỡng 0,46 · XGBoost: ngưỡng 0,55 · Test bổ sung trên split đã được dùng trước đó.",
         ha="center", fontsize=9, color="#475569")
fig.tight_layout()
finish(fig, "test_metrics_comparison.png")

# 3. Confusion counts: direct comparison of TN, FP, FN and TP.
outcomes = [("tn", "TN\nĐúng: không rút"), ("fp", "FP\nCảnh báo nhầm"),
            ("fn", "FN\nBỏ sót"), ("tp", "TP\nPhát hiện đúng")]
x = np.arange(4)
fig, ax = plt.subplots(figsize=(12, 5.6))
for i, family in enumerate(NAMES):
    values = [int(test_by_model.loc[family, field]) for field, _ in outcomes]
    bars = ax.bar(x + (i - 0.5) * width, values, width, label=NAMES[family], color=COLORS[family])
    ax.bar_label(bars, padding=4, fontsize=10)
ax.set_xticks(x, [label for _, label in outcomes])
ax.set_ylim(0, 3000)
ax.set_ylabel("Số lượt đăng ký")
ax.set_title("Ma trận nhầm lẫn: 4 loại kết quả trên test", fontweight="bold", fontsize=16, pad=15)
ax.grid(axis="y", alpha=0.22)
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=2, loc="upper right")
fig.text(0.5, -0.01, "Cùng 4.158 lượt test: 791 rút lui (TP+FN), 3.367 không rút lui (TN+FP).",
         ha="center", fontsize=9, color="#475569")
fig.tight_layout()
finish(fig, "test_confusion_counts.png")
