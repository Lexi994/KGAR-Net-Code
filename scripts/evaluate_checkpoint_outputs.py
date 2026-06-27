from __future__ import annotations

import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from models import BaselineClassifier, KGARNet  # noqa: E402
from train import build_loaders, evaluate, save_confusion  # noqa: E402
from utils import load_knowledge_table, save_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Re-evaluate saved KGAR-Net checkpoints and export logits/probabilities.")
    parser.add_argument("--run-dir", required=True, help="Run directory containing args.json and best.pt.")
    parser.add_argument("--split", choices=["test", "val"], default="test")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--image-root", help="Optional override for multi-label image root if args.json path moved.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers used for re-evaluation.")
    return parser.parse_args()


def load_run_args(run_dir: Path, image_root_override: str | None) -> Namespace:
    args_path = run_dir / "args.json"
    with args_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if image_root_override:
        data["image_root"] = image_root_override
    if data.get("knowledge_csv"):
        knowledge_path = Path(data["knowledge_csv"])
        if not knowledge_path.is_absolute():
            candidate = ROOT / knowledge_path
            if candidate.exists():
                data["knowledge_csv"] = str(candidate)
    return Namespace(**data)


def build_model(run_args: Namespace, class_names: list[str], device: torch.device):
    checkpoint = torch.load(Path(run_args.output_dir) / "best.pt", map_location=device)
    if run_args.model == "baseline":
        model = BaselineClassifier(
            num_classes=len(class_names),
            backbone=run_args.backbone,
            pretrained=False,
        )
    elif run_args.model == "kgar":
        knowledge = load_knowledge_table(run_args.knowledge_csv, class_names)
        model = KGARNet(
            num_classes=len(class_names),
            knowledge_attr=knowledge.attribute_matrix,
            backbone=run_args.backbone,
            embedding_dim=run_args.embedding_dim,
            pretrained=False,
        )
    else:
        raise ValueError(f"Unsupported model kind: {run_args.model}")
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model


def main() -> None:
    cli_args = parse_args()
    run_dir = Path(cli_args.run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")

    out_path = run_dir / f"{cli_args.split}_outputs.npz"
    if out_path.exists() and not cli_args.overwrite:
        print(f"SKIP existing outputs: {out_path}")
        return

    run_args = load_run_args(run_dir, cli_args.image_root)
    run_args.output_dir = str(run_dir)
    run_args.num_workers = cli_args.num_workers
    _, val_loader, test_loader, class_names, multilabel = build_loaders(run_args)
    loader = test_loader if cli_args.split == "test" else val_loader
    if loader is None:
        raise ValueError(f"Requested split {cli_args.split} is not available for {run_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(run_args, class_names, device)
    metrics = evaluate(model, loader, device, multilabel, class_names)

    save_json(
        {k: v for k, v in metrics.items() if k not in {"y_true", "y_pred", "logits", "probabilities"}},
        run_dir / f"{cli_args.split}_metrics.json",
    )
    save_json({"y_true": metrics["y_true"], "y_pred": metrics["y_pred"]}, run_dir / f"{cli_args.split}_predictions.json")
    np.savez_compressed(
        out_path,
        y_true=np.asarray(metrics["y_true"]),
        y_pred=np.asarray(metrics["y_pred"]),
        logits=metrics["logits"],
        probabilities=metrics["probabilities"],
    )
    if not multilabel and cli_args.split == "test":
        save_confusion(metrics["y_true"], metrics["y_pred"], class_names, run_dir)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
