import numpy as np
import matplotlib.pyplot as plt

models = ["Random Forest", "XGBoost"]
colors = ["#2878B5", "#F28E2B"]

metrics = {
    "Precision": [0.3559, 0.3242],
    "Recall":    [0.5057, 0.5992],
    "F1":        [0.4178, 0.4208],
    "ROC-AUC":   [0.6960, 0.7060],
    "PR-AUC":    [0.3705, 0.3766],
}

tp = [400, 474]   # Phát hiện đúng sinh viên rút lui
fp = [724, 988]   # Cảnh báo nhầm
fn = [391, 317]   # Bỏ sót

fig, axes = plt.subplots(
    1, 2, figsize=(15, 5.5),
    gridspec_kw={"width_ratios": [1.5, 1]}
)

# Phần 1: So sánh các metric
ax = axes[0]
x = np.arange(len(metrics))
width = 0.35

for i, (model, color) in enumerate(zip(models, colors)):
    values = [scores[i] for scores in metrics.values()]
    bars = ax.bar(
        x + (i - 0.5) * width,
        values,
        width,
        label=model,
        color=color
    )
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)

ax.set_xticks(x, metrics.keys())
ax.set_ylim(0, 0.82)
ax.set_ylabel("Giá trị metric")
ax.set_title("Hiệu năng trên tập test", fontsize=14, weight="bold")
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)
ax.legend(frameon=False)

# Phần 2: Số ca thực tế
ax = axes[1]
categories = ["Phát hiện đúng\n(TP)", "Cảnh báo nhầm\n(FP)", "Bỏ sót\n(FN)"]
counts = np.array([tp, fp, fn]).T  # Mỗi hàng: một mô hình; mỗi cột: TP, FP, FN
x2 = np.arange(len(categories))

for i, (model, color) in enumerate(zip(models, colors)):
    bars = ax.bar(
        x2 + (i - 0.5) * width,
        counts[i],
        width,
        label=model,
        color=color
    )
    ax.bar_label(bars, padding=3, fontsize=9)

ax.set_xticks(x2, categories)
ax.set_ylim(0, 1100)
ax.set_ylabel("Số sinh viên")
ax.set_title("Kết quả dự đoán thực tế", fontsize=14, weight="bold")
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

fig.suptitle(
    "Random Forest và XGBoost: đánh đổi giữa phát hiện và cảnh báo nhầm",
    fontsize=17,
    weight="bold",
    y=1.03
)

fig.text(
    0.5, -0.03,
    "Cùng tập test: 4.158 lượt đăng ký | 791 ca rút lui | "
    "Ngưỡng RF = 0,46; XGBoost = 0,49",
    ha="center",
    fontsize=11
)

plt.tight_layout()
plt.savefig("rf_xgboost_test_presentation.png", dpi=220, bbox_inches="tight")
plt.show()