import pandas as pd
import matplotlib.pyplot as plt

data = pd.DataFrame({
    "model": ["Random Forest"] * 3 + ["XGBoost"] * 3,
    "branch": ["Đầy đủ", "Chỉ nhân khẩu học", "Chỉ hành vi"] * 2,
    "pr_auc": [0.3680, 0.2790, 0.3438, 0.3736, 0.2953, 0.3552],
    "f1":     [0.3966, 0.3378, 0.3684, 0.4045, 0.3639, 0.3936],
})

order = ["Đầy đủ", "Chỉ nhân khẩu học", "Chỉ hành vi"]
colors = {"Random Forest": "#4472C4", "XGBoost": "#ED7D31"}

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)

for ax, metric, title in zip(
    axes,
    ["pr_auc", "f1"],
    ["PR-AUC theo bộ đặc trưng", "F1 theo bộ đặc trưng"]
):
    pivot = data.pivot(index="branch", columns="model", values=metric).loc[order]
    pivot.plot.bar(
        ax=ax,
        color=[colors[model] for model in pivot.columns],
        width=0.72
    )
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel(metric.upper().replace("_", "-"))
    ax.set_ylim(0, 0.48)
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Mô hình")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=9)

plt.tight_layout()
plt.show()