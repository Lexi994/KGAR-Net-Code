import argparse
import csv
from pathlib import Path


def count_images(root: Path) -> int:
    if not root.exists():
        return 0
    suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sum(1 for p in root.rglob("*") if p.suffix.lower() in suffixes)


def count_csv_rows(root: Path) -> int:
    if not root.exists():
        return 0
    total = 0
    for csv_path in root.glob("*.csv"):
        if csv_path.name in {"split_summary.csv", "dropped_classes.csv"}:
            continue
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)
            total += sum(1 for _ in reader)
    return total


def data_status(path: Path, image_count: int, csv_rows: int) -> str:
    if not path.exists():
        return "MISSING"
    if image_count > 0 or csv_rows > 0:
        return "OK"
    return "EMPTY"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    args = parser.parse_args()

    root = Path(args.data_root)
    raw = root / "raw"
    processed = root / "processed"

    targets = [
        raw / "PlantDoc-Dataset",
        raw / "plant-pathology-2021-fgvc8",
        raw / "plant-pathology-2020-fgvc7",
        raw / "plantvillage",
        raw / "FieldPlant",
        processed / "plantdoc",
        processed / "plant_pathology_2021",
        processed / "plant_pathology_2020",
        processed / "plantvillage",
        processed / "fieldplant",
    ]

    print(f"Data root: {root}")
    for path in targets:
        image_count = count_images(path)
        csv_rows = count_csv_rows(path)
        print(f"{path}: {data_status(path, image_count, csv_rows)}, images={image_count}, csv_rows={csv_rows}")


if __name__ == "__main__":
    main()
