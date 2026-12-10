"""Plot the two locked grid-search test confusion matrices side by side."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
test = pd.read_csv(here / "test_metrics.csv").set_index("model")
models = [("random_forest", "Random Forest"), ("xgboost", "XGBoost")]
assert set(test.index) == {name for name, _ in models}

matrices = []
for name, _ in models:
    row = test.loc[name]
    matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]], dtype=int)
    assert matrix.sum() == int(row.n_test) == 4158
    assert matrix[1].sum() == 791
    matrices.append(matrix)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, axes = plt.subplots(2, 1, figsize=(7.5, 11), constrained_layout=True)
vmax = max(matrix.max() for matrix in matrices)
cell_names = np.array([["TN", "FP"], ["FN", "TP"]])

for ax, (name, label), matrix in zip(axes, models, matrices):
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
    # ax.set_title(f"{label}  ·  ngưỡng {test.loc[name, 'threshold']:.2f}",
    #              fontsize=14, fontweight="bold", pad=14)
    ax.set_title(f"{label}",
                fontsize=14, fontweight="bold", pad=14)
    ax.set_xticks([0, 1], ["Không rút lui", "Rút lui"])
    ax.set_yticks([0, 1], ["Không rút lui", "Rút lui"])
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.tick_params(length=0)
    for i in range(2):
        for j in range(2):
            value = int(matrix[i, j])
            color = "white" if value > vmax * 0.55 else "#15243B"
            ax.text(j, i, f"{cell_names[i, j]}\n{value:,}".replace(",", "."),
                    ha="center", va="center", fontsize=16, fontweight="bold", color=color)
    for edge in np.arange(-0.5, 2, 1):
        ax.axhline(edge, color="white", lw=2)
        ax.axvline(edge, color="white", lw=2)

# fig.colorbar(image, ax=axes, shrink=0.72, pad=0.02, label="Số lượt đăng ký")
# fig.suptitle("Ma trận nhầm lẫn trên tập test (4.158 lượt đăng ký)",
            #  fontsize=17, fontweight="bold")
output = here / "test_confusion_matrices_vertical.png"
fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(output)
