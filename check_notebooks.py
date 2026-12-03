
import json
from pathlib import Path

files = [
    "notebooks/02_leakage_checks.ipynb",
    "notebooks/03_leakage_real_data.ipynb"
]

for filename in files:
    path = Path(filename)
    data = json.loads(path.read_text(encoding="utf-8"))

    cells = data["cells"]

    print("\n=====", filename, "=====")
    print("So cells:", len(cells))
    print("Code cells:", sum(c["cell_type"] == "code" for c in cells))
    print("Markdown cells:", sum(c["cell_type"] == "markdown" for c in cells))
    print("Outputs:", sum(len(c.get("outputs", [])) for c in cells))
    print(
        "Execution count:",
        sum(c.get("execution_count") is not None for c in cells)
    )
