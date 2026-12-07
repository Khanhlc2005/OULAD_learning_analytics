import csv
from collections import Counter

purposes = {
    "train": "Huấn luyện; chọn tham số bằng 5-fold CV",
    "dev": "So sánh gốc/PCA; chọn ngưỡng",
    "test": "Đánh giá cuối",
}

counts = Counter()
with open("data/processed/feature_28d.csv", newline="", encoding="utf-8") as file:
    for row in csv.DictReader(file):
        counts[row["split"]] += 1

rows = [
    {"Tập": split, "Số sample": counts[split], "Mục đích": purpose}
    for split, purpose in purposes.items()
]

print(f'{"Tập":<8} {"Số sample":>10}  Mục đích')
print("-" * 65)
for row in rows:
    print(f'{row["Tập"]:<8} {row["Số sample"]:>10,}  {row["Mục đích"]}')

with open("split_summary.csv", "w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=["Tập", "Số sample", "Mục đích"])
    writer.writeheader()
    writer.writerows(rows)