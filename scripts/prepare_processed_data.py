#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path


IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_DATA_ROOT = Path("data")
KNOWLEDGE_COLUMNS = [
    "class_name",
    "crop",
    "disease",
    "pathogen_type",
    "symptom_terms",
    "color_terms",
    "lesion_shape",
    "distribution",
    "confusable_classes",
]


def stable_suffix(value: str) -> str:
    return hashlib.md5(value.encode("utf-8")).hexdigest()[:8]


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def image_files(path: Path) -> list[Path]:
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMG_SUFFIXES)


def split_items(items: list[Path], seed: int, train_ratio: float, val_ratio: float) -> dict[str, list[Path]]:
    items = list(items)
    rng = random.Random(seed)
    rng.shuffle(items)
    n = len(items)
    if n < 3:
        raise ValueError(f"Need at least 3 images per class for train/val/test split, got {n}.")

    n_val = max(1, round(n * val_ratio))
    n_test = max(1, n - round(n * train_ratio) - n_val)
    if n_val + n_test >= n:
        n_val = 1
        n_test = 1
    n_train = n - n_val - n_test

    return {
        "train": items[:n_train],
        "val": items[n_train : n_train + n_val],
        "test": items[n_train + n_val :],
    }


def write_link(src: Path, dst: Path, link_mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    if link_mode == "copy":
        shutil.copy2(src, dst)
    else:
        os.symlink(src.resolve(), dst)


def emit_imagefolder(
    class_to_images: dict[str, list[Path]],
    output_dir: Path,
    dataset_name: str,
    link_mode: str,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    summary_rows: list[dict[str, str | int]],
    dropped_rows: list[dict[str, str | int]],
) -> list[str]:
    reset_dir(output_dir)
    class_names = []
    for class_name in sorted(class_to_images):
        image_count = len(class_to_images[class_name])
        if image_count < 3:
            dropped_rows.append(
                {
                    "dataset": dataset_name,
                    "class_name": class_name,
                    "count": image_count,
                    "reason": "fewer_than_3_images_for_train_val_test",
                }
            )
            continue
        class_names.append(class_name)
    for class_index, class_name in enumerate(class_names):
        split_map = split_items(
            class_to_images[class_name],
            seed=seed + class_index,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
        )
        for split, paths in split_map.items():
            for src in paths:
                dst = output_dir / split / class_name / src.name
                if dst.exists() or dst.is_symlink():
                    dst = dst.with_name(f"{dst.stem}_{stable_suffix(str(src))}{dst.suffix}")
                write_link(src, dst, link_mode)
            summary_rows.append(
                {
                    "dataset": dataset_name,
                    "split": split,
                    "class_name": class_name,
                    "count": len(paths),
                }
            )
    return class_names


def collect_plantdoc(raw_root: Path) -> dict[str, list[Path]]:
    class_to_images: dict[str, list[Path]] = defaultdict(list)
    for split in ["train", "test"]:
        split_root = raw_root / split
        if not split_root.exists():
            continue
        for class_dir in sorted(p for p in split_root.iterdir() if p.is_dir()):
            class_to_images[class_dir.name].extend(image_files(class_dir))
    return dict(class_to_images)


def collect_plantvillage(raw_root: Path) -> dict[str, list[Path]]:
    color_root = raw_root / "plantvillage dataset" / "color"
    return {
        class_dir.name: image_files(class_dir)
        for class_dir in sorted(p for p in color_root.iterdir() if p.is_dir())
    }


def resolve_2020_image(images_dir: Path, image_id: str) -> Path:
    raw = Path(image_id)
    candidates = [images_dir / image_id]
    if raw.suffix.lower() not in IMG_SUFFIXES:
        candidates.extend(images_dir / f"{image_id}{suffix}" for suffix in [".jpg", ".png", ".jpeg"])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find image for {image_id} under {images_dir}")


def collect_plant_pathology_2020(raw_root: Path) -> dict[str, list[Path]]:
    train_csv = raw_root / "train.csv"
    images_dir = raw_root / "images"
    label_cols = ["healthy", "multiple_diseases", "rust", "scab"]
    class_to_images: dict[str, list[Path]] = defaultdict(list)
    with train_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            active = [col for col in label_cols if str(row.get(col, "0")) == "1"]
            if len(active) != 1:
                raise ValueError(f"Expected one active label in 2020 row: {row}")
            class_to_images[active[0]].append(resolve_2020_image(images_dir, row["image_id"]))
    return dict(class_to_images)


def split_rows_by_group(
    rows: list[dict[str, str]],
    group_key: str,
    seed: int,
    train_ratio: float,
    val_ratio: float,
) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row[group_key]].append(row)

    out = {"train": [], "val": [], "test": []}
    for idx, key in enumerate(sorted(grouped)):
        items = list(grouped[key])
        rng = random.Random(seed + idx)
        rng.shuffle(items)
        n = len(items)
        if n < 3:
            out["train"].extend(items)
            continue
        n_val = max(1, round(n * val_ratio))
        n_test = max(1, n - round(n * train_ratio) - n_val)
        if n_val + n_test >= n:
            n_val = 1
            n_test = 1
        n_train = n - n_val - n_test
        out["train"].extend(items[:n_train])
        out["val"].extend(items[n_train : n_train + n_val])
        out["test"].extend(items[n_train + n_val :])
    return out


def prepare_plant_pathology_2021(
    raw_root: Path,
    output_dir: Path,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    summary_rows: list[dict[str, str | int]],
) -> list[str]:
    reset_dir(output_dir)
    with (raw_root / "train.csv").open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    labels = sorted({label for row in rows for label in row["labels"].split()})
    expanded_rows: list[dict[str, str]] = []
    for row in rows:
        active = set(row["labels"].split())
        expanded = {"image": row["image"], "_group": " ".join(sorted(active))}
        for label in labels:
            expanded[label] = "1" if label in active else "0"
        expanded_rows.append(expanded)

    split_rows = split_rows_by_group(
        expanded_rows,
        group_key="_group",
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )
    fieldnames = ["image", *labels]
    for split, split_items_ in split_rows.items():
        with (output_dir / f"{split}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in split_items_:
                writer.writerow({k: row[k] for k in fieldnames})
        for label in labels:
            summary_rows.append(
                {
                    "dataset": "plant_pathology_2021",
                    "split": split,
                    "class_name": label,
                    "count": sum(1 for row in split_items_ if row[label] == "1"),
                }
            )

    (output_dir / "image_root.txt").write_text(str((raw_root / "train_images").resolve()) + "\n", encoding="utf-8")
    (output_dir / "label_columns.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    return labels


def normalize_text(value: str) -> str:
    return (
        value.replace("___", " ")
        .replace("__", " ")
        .replace("_", " ")
        .replace(",", " ")
        .replace("(", " ")
        .replace(")", " ")
        .replace("-", " ")
        .strip()
        .lower()
    )


def parse_class_name(class_name: str) -> tuple[str, str]:
    if "___" in class_name:
        crop, disease = class_name.split("___", 1)
        return normalize_text(crop), normalize_text(disease)

    fgvc_apple = {"complex", "frog_eye_leaf_spot", "healthy", "multiple_diseases", "powdery_mildew", "rust", "scab"}
    if class_name in fgvc_apple:
        return "apple", normalize_text(class_name)

    normalized = normalize_text(class_name)
    crop_aliases = [
        ("bell pepper", ["bell pepper", "bell pepper"]),
        ("corn", ["corn"]),
        ("tomato", ["tomato"]),
        ("potato", ["potato"]),
        ("apple", ["apple"]),
        ("grape", ["grape"]),
        ("soybean", ["soyabean", "soybean"]),
        ("squash", ["squash"]),
        ("strawberry", ["strawberry"]),
        ("cherry", ["cherry"]),
        ("blueberry", ["blueberry"]),
        ("raspberry", ["raspberry"]),
        ("peach", ["peach"]),
    ]
    crop = "unknown"
    disease = normalized
    for canonical, aliases in crop_aliases:
        for alias in aliases:
            if normalized.startswith(alias):
                crop = canonical
                disease = normalized[len(alias) :].strip()
                break
        if crop != "unknown":
            break
    disease = " ".join(part for part in disease.split() if part != "leaf").strip()
    if not disease:
        disease = "healthy"
    return crop, disease


def pathogen_type(disease: str) -> str:
    if disease == "healthy":
        return "healthy"
    if "bacterial" in disease or "haunglongbing" in disease or "citrus greening" in disease:
        return "bacterial"
    if "virus" in disease:
        return "viral"
    if "mite" in disease:
        return "pest"
    if "late blight" in disease:
        return "oomycete"
    if "complex" in disease or "multiple" in disease:
        return "mixed"
    fungal_terms = [
        "scab",
        "rust",
        "rot",
        "blight",
        "mold",
        "mildew",
        "septoria",
        "spot",
        "scorch",
        "esca",
        "measles",
    ]
    if any(term in disease for term in fungal_terms):
        return "fungal"
    return "unknown"


def disease_profile(disease: str) -> tuple[str, str, str, str]:
    if disease == "healthy":
        return "normal leaf", "green", "none", "whole leaf"
    if "rust" in disease:
        return "rust pustules;chlorosis;spots", "orange;yellow;brown", "round spots;pustules", "scattered"
    if "scab" in disease:
        return "scab lesions;spots;necrosis", "brown;olive;dark", "round spots;scabby lesions", "scattered"
    if "rot" in disease:
        return "leaf spots;necrosis;concentric rings", "brown;black;yellow", "round spots;concentric rings", "scattered"
    if "late blight" in disease:
        return "water-soaked lesions;necrosis", "dark brown;gray;yellow", "irregular lesions", "leaf edge;scattered"
    if "early blight" in disease:
        return "necrotic spots;concentric rings;chlorosis", "brown;yellow", "round lesions;concentric rings", "lower leaves;scattered"
    if "mold" in disease:
        return "mold;yellow spots;chlorosis", "yellow;gray;green", "moldy patches", "lower leaf surface;scattered"
    if "mildew" in disease:
        return "powdery growth;chlorosis", "white;yellow;green", "powdery patches", "leaf surface;scattered"
    if "virus" in disease:
        return "mosaic;mottling;curling;chlorosis", "yellow;green", "irregular mottling", "whole leaf"
    if "mite" in disease:
        return "stippling;webbing;chlorosis", "yellow;brown", "tiny spots", "scattered"
    if "spot" in disease or "scorch" in disease:
        return "leaf spots;necrosis;chlorosis", "brown;yellow;gray", "round spots;irregular lesions", "scattered"
    if "complex" in disease or "multiple" in disease:
        return "mixed symptoms;spots;necrosis", "brown;yellow;dark", "mixed lesions", "scattered"
    return "spots;discoloration", "brown;yellow;green", "irregular lesions", "scattered"


def build_knowledge_rows(class_names: list[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    parsed: dict[str, tuple[str, str]] = {}
    for class_name in sorted(set(class_names)):
        crop, disease = parse_class_name(class_name)
        parsed[class_name] = (crop, disease)

    for class_name in sorted(parsed):
        crop, disease = parsed[class_name]
        symptoms, colors, lesion_shape, distribution = disease_profile(disease)
        confusable = [
            other
            for other, (other_crop, other_disease) in parsed.items()
            if other != class_name
            and other_crop == crop
            and disease != "healthy"
            and other_disease != "healthy"
        ][:8]
        rows.append(
            {
                "class_name": class_name,
                "crop": crop,
                "disease": disease,
                "pathogen_type": pathogen_type(disease),
                "symptom_terms": symptoms,
                "color_terms": colors,
                "lesion_shape": lesion_shape,
                "distribution": distribution,
                "confusable_classes": ";".join(confusable),
            }
        )

    rows.append(
        {
            "class_name": "Unknown___class",
            "crop": "unknown",
            "disease": "unknown",
            "pathogen_type": "unknown",
            "symptom_terms": "unknown",
            "color_terms": "unknown",
            "lesion_shape": "unknown",
            "distribution": "unknown",
            "confusable_classes": "",
        }
    )
    return rows


def write_summary(processed_root: Path, summary_rows: list[dict[str, str | int]]) -> None:
    with (processed_root / "split_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "split", "class_name", "count"])
        writer.writeheader()
        writer.writerows(summary_rows)

    totals: dict[tuple[str, str], int] = defaultdict(int)
    for row in summary_rows:
        totals[(str(row["dataset"]), str(row["split"]))] += int(row["count"])

    lines = ["# Processed Dataset Summary", ""]
    for dataset, split in sorted(totals):
        lines.append(f"- {dataset}/{split}: {totals[(dataset, split)]}")
    (processed_root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_dropped_classes(processed_root: Path, dropped_rows: list[dict[str, str | int]]) -> None:
    with (processed_root / "dropped_classes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "class_name", "count", "reason"])
        writer.writeheader()
        writer.writerows(dropped_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare processed splits and aligned KGAR knowledge table.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--knowledge-csv", type=Path, default=Path("knowledge/disease_knowledge_template.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--link-mode", choices=["symlink", "copy"], default="symlink")
    args = parser.parse_args()

    data_root = args.data_root
    raw_root = data_root / "raw"
    processed_root = data_root / "processed"
    processed_root.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, str | int]] = []
    dropped_rows: list[dict[str, str | int]] = []
    all_class_names: list[str] = []

    plantdoc_classes = emit_imagefolder(
        collect_plantdoc(raw_root / "PlantDoc-Dataset"),
        processed_root / "plantdoc",
        "plantdoc",
        args.link_mode,
        args.seed,
        args.train_ratio,
        args.val_ratio,
        summary_rows,
        dropped_rows,
    )
    all_class_names.extend(plantdoc_classes)

    plantvillage_classes = emit_imagefolder(
        collect_plantvillage(raw_root / "plantvillage"),
        processed_root / "plantvillage",
        "plantvillage",
        args.link_mode,
        args.seed + 1000,
        args.train_ratio,
        args.val_ratio,
        summary_rows,
        dropped_rows,
    )
    all_class_names.extend(plantvillage_classes)

    plant2020_classes = emit_imagefolder(
        collect_plant_pathology_2020(raw_root / "plant-pathology-2020-fgvc7"),
        processed_root / "plant_pathology_2020",
        "plant_pathology_2020",
        args.link_mode,
        args.seed + 2000,
        args.train_ratio,
        args.val_ratio,
        summary_rows,
        dropped_rows,
    )
    all_class_names.extend(plant2020_classes)

    plant2021_labels = prepare_plant_pathology_2021(
        raw_root / "plant-pathology-2021-fgvc8",
        processed_root / "plant_pathology_2021",
        args.seed + 3000,
        args.train_ratio,
        args.val_ratio,
        summary_rows,
    )
    all_class_names.extend(plant2021_labels)

    knowledge_rows = build_knowledge_rows(all_class_names)
    args.knowledge_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.knowledge_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=KNOWLEDGE_COLUMNS)
        writer.writeheader()
        writer.writerows(knowledge_rows)

    write_summary(processed_root, summary_rows)
    write_dropped_classes(processed_root, dropped_rows)
    print(f"Prepared processed data under: {processed_root}")
    print(f"Aligned knowledge table: {args.knowledge_csv}")
    print(f"Knowledge rows: {len(knowledge_rows)} including Unknown___class")


if __name__ == "__main__":
    main()
