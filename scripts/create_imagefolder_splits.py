import argparse
import random
import shutil
from pathlib import Path


IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_class_images(input_dir: Path):
    class_to_images = {}
    for cls_dir in sorted([p for p in input_dir.iterdir() if p.is_dir()]):
        images = [p for p in cls_dir.rglob("*") if p.suffix.lower() in IMG_SUFFIXES]
        if images:
            class_to_images[cls_dir.name] = images
    return class_to_images


def copy_split(items, out_dir: Path, cls_name: str):
    target = out_dir / cls_name
    target.mkdir(parents=True, exist_ok=True)
    for src in items:
        dst = target / src.name
        if dst.exists():
            stem = dst.stem
            suffix = dst.suffix
            dst = target / f"{stem}_{abs(hash(str(src))) % 100000}{suffix}"
        shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True, help="ImageFolder-like input directory with class subfolders.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    random.seed(args.seed)

    class_to_images = collect_class_images(input_dir)
    if not class_to_images:
        raise RuntimeError(f"No class folders with images found under {input_dir}")

    for split in ["train", "val", "test"]:
        (output_dir / split).mkdir(parents=True, exist_ok=True)

    for cls_name, images in class_to_images.items():
        images = list(images)
        random.shuffle(images)
        n = len(images)
        n_train = int(n * args.train_ratio)
        n_val = int(n * args.val_ratio)
        train_items = images[:n_train]
        val_items = images[n_train:n_train + n_val]
        test_items = images[n_train + n_val:]

        copy_split(train_items, output_dir / "train", cls_name)
        copy_split(val_items, output_dir / "val", cls_name)
        copy_split(test_items, output_dir / "test", cls_name)
        print(cls_name, len(train_items), len(val_items), len(test_items))

    print(f"Saved splits to {output_dir}")


if __name__ == "__main__":
    main()

