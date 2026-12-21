"""Write the single Wine CSV from scikit-learn's bundled UCI data."""
import csv
from pathlib import Path
from sklearn.datasets import load_wine

PATH = Path(__file__).resolve().parent / "data" / "wine.csv"
FEATURES = [
    "alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium",
    "total_phenols", "flavanoids", "nonflavanoid_phenols", "proanthocyanins",
    "color_intensity", "hue", "od280_od315", "proline",
]


def main():
    dataset = load_wine()
    with PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["row_id", *FEATURES, "cultivar"])
        for i, (row, label) in enumerate(zip(dataset.data, dataset.target)):
            writer.writerow([i, *(format(x, ".12g") for x in row), int(label)])
    print(f"Wrote {len(dataset.target)} rows to {PATH}")


if __name__ == "__main__":
    main()
