from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Kết quả dev của phiên bản grid search; F1 ở ngưỡng 0,5.
result_path = Path(__file__).resolve().parent / "results/rf_xgb_grid_search/dev_options.csv"
data = pd.read_csv(result_path)
data = data[["model", "branch", "n_features", "pr_auc", "f1"]].copy()
data["model"] = data["model"].map({"random_forest": "Random Forest", "xgboost": "XGBoost"})
data["branch"] = data["branch"].map({"raw": "Gốc (49 features)", "pca": "PCA (38 features)"})
if len(data) != 4 or data[["model", "branch"]].isna().any().any():
    raise ValueError("Bảng dev phải có đúng hai mô hình và hai nhánh raw/PCA")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
branches = ["Gốc (49 features)", "PCA (38 features)"]
for ax, metric, title, ylabel in zip(
    axes,
    ["pr_auc", "f1"],
    ["PR-AUC trên dev", "F1 trên dev (ngưỡng 0,5)"],
    ["PR-AUC", "F1"],
):
    pivot = data.pivot(index="model", columns="branch", values=metric)
    pivot = pivot.loc[["Random Forest", "XGBoost"], branches]
    pivot.plot.bar(ax=ax, color=["#4472C4", "#ED7D31"], width=0.65)
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(title="Bộ đặc trưng")
    ax.set_ylim(0, 0.46)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.4f", padding=3, fontsize=9)
plt.tight_layout()
plt.show()
