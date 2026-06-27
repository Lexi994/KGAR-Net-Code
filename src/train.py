from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from datasets import build_transforms, make_imagefolder, make_multilabel_csv
from losses import confusable_relation_loss
from models import BaselineClassifier, KGARNet
from utils import (
    ensure_dir,
    load_knowledge_table,
    multilabel_metrics,
    save_json,
    set_seed,
    single_label_metrics,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train baseline or KGAR-Net.")
    parser.add_argument("--model", choices=["baseline", "kgar"], default="baseline")
    parser.add_argument("--dataset-type", choices=["imagefolder", "multilabel_csv"], required=True)
    parser.add_argument("--train-dir")
    parser.add_argument("--val-dir")
    parser.add_argument("--test-dir")
    parser.add_argument("--train-csv")
    parser.add_argument("--val-csv")
    parser.add_argument("--test-csv")
    parser.add_argument("--image-root")
    parser.add_argument("--image-col")
    parser.add_argument("--label-cols", nargs="*")
    parser.add_argument("--knowledge-csv")
    parser.add_argument("--backbone", default="resnet50")
    parser.add_argument("--embedding-dim", type=int, default=512)
    parser.add_argument("--pretrained", action="store_true", default=True)
    parser.add_argument("--no-pretrained", action="store_false", dest="pretrained")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lambda-attr", type=float, default=0.2)
    parser.add_argument("--lambda-rel", type=float, default=0.1)
    parser.add_argument("--lr-scheduler", choices=["cosine", "plateau", "none"], default="cosine")
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", action="store_false", dest="amp")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def _loader(dataset, args, train: bool):
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=train,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def build_loaders(args):
    if args.dataset_type == "imagefolder":
        train_set = make_imagefolder(args.train_dir, args.image_size, train=True)
        val_set = make_imagefolder(args.val_dir, args.image_size, train=False)
        test_set = make_imagefolder(args.test_dir, args.image_size, train=False) if args.test_dir else None
        class_names = train_set.classes
        if val_set.classes != class_names:
            raise ValueError("Validation classes do not match training classes.")
        if test_set is not None and test_set.classes != class_names:
            raise ValueError("Test classes do not match training classes.")
        return (
            _loader(train_set, args, train=True),
            _loader(val_set, args, train=False),
            _loader(test_set, args, train=False) if test_set else None,
            class_names,
            False,
        )

    if args.dataset_type == "multilabel_csv":
        if not args.image_root:
            raise ValueError("--image-root is required for multilabel_csv.")
        train_set = make_multilabel_csv(
            args.train_csv,
            args.image_root,
            args.label_cols,
            args.image_col,
            args.image_size,
            train=True,
        )
        label_cols = train_set.label_cols
        val_set = make_multilabel_csv(
            args.val_csv,
            args.image_root,
            label_cols,
            args.image_col,
            args.image_size,
            train=False,
        )
        test_set = None
        if args.test_csv:
            test_set = make_multilabel_csv(
                args.test_csv,
                args.image_root,
                label_cols,
                args.image_col,
                args.image_size,
                train=False,
            )
        return (
            _loader(train_set, args, train=True),
            _loader(val_set, args, train=False),
            _loader(test_set, args, train=False) if test_set else None,
            label_cols,
            True,
        )

    raise ValueError(f"Unsupported dataset type: {args.dataset_type}")


def make_attr_targets(targets, knowledge_attr, multilabel: bool):
    if multilabel:
        return (targets.float() @ knowledge_attr > 0).float()
    return knowledge_attr[targets.long()]


def compute_loss(outputs, targets, multilabel, knowledge_attr, edge_index, args):
    logits = outputs["logits"]
    if multilabel:
        targets_for_cls = targets.float()
        cls_loss = F.binary_cross_entropy_with_logits(logits, targets_for_cls)
    else:
        targets_for_cls = targets.long()
        cls_loss = F.cross_entropy(logits, targets_for_cls, label_smoothing=args.label_smoothing)

    loss_dict = {"cls_loss": cls_loss}
    total_loss = cls_loss

    if "attr_logits" in outputs and knowledge_attr is not None:
        attr_targets = make_attr_targets(targets, knowledge_attr, multilabel)
        attr_loss = F.binary_cross_entropy_with_logits(outputs["attr_logits"], attr_targets)
        rel_loss = confusable_relation_loss(outputs["prototypes"], edge_index)
        total_loss = total_loss + args.lambda_attr * attr_loss + args.lambda_rel * rel_loss
        loss_dict["attr_loss"] = attr_loss
        loss_dict["rel_loss"] = rel_loss

    loss_dict["loss"] = total_loss
    return total_loss, loss_dict


@torch.no_grad()
def evaluate(model, loader, device, multilabel, class_names):
    model.eval()
    losses = []
    y_true = []
    y_pred = []
    y_logits = []
    y_prob = []

    for images, targets in tqdm(loader, desc="eval", leave=False):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outputs = model(images)
        logits = outputs["logits"]

        if multilabel:
            loss = F.binary_cross_entropy_with_logits(logits, targets.float())
            prob = torch.sigmoid(logits)
            pred = (prob >= 0.5).long()
            y_true.append(targets.detach().cpu().numpy().astype(int))
            y_pred.append(pred.detach().cpu().numpy().astype(int))
            y_prob.append(prob.detach().cpu().numpy())
        else:
            loss = F.cross_entropy(logits, targets.long())
            prob = torch.softmax(logits, dim=1)
            pred = logits.argmax(dim=1)
            y_true.append(targets.detach().cpu().numpy())
            y_pred.append(pred.detach().cpu().numpy())
            y_prob.append(prob.detach().cpu().numpy())
        y_logits.append(logits.detach().cpu().numpy())
        losses.append(float(loss.detach().cpu()))

    y_true = np.concatenate(y_true, axis=0)
    y_pred = np.concatenate(y_pred, axis=0)
    y_logits = np.concatenate(y_logits, axis=0)
    y_prob = np.concatenate(y_prob, axis=0)
    metrics = multilabel_metrics(y_true, y_pred) if multilabel else single_label_metrics(y_true, y_pred, class_names)
    metrics["loss"] = float(np.mean(losses)) if losses else 0.0
    metrics["y_true"] = y_true.tolist()
    metrics["y_pred"] = y_pred.tolist()
    metrics["logits"] = y_logits
    metrics["probabilities"] = y_prob
    return metrics


def save_confusion(y_true, y_pred, class_names, output_dir: Path):
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig_size = max(6, min(18, len(class_names) * 0.55))
    plt.figure(figsize=(fig_size, fig_size))
    plt.imshow(matrix, interpolation="nearest", cmap="Blues")
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.xticks(range(len(class_names)), class_names, rotation=90, fontsize=7)
    plt.yticks(range(len(class_names)), class_names, fontsize=7)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=240)
    plt.close()


def main():
    args = parse_args()
    set_seed(args.seed)
    output_dir = ensure_dir(args.output_dir)
    save_json(vars(args), output_dir / "args.json")

    train_loader, val_loader, test_loader, class_names, multilabel = build_loaders(args)
    num_classes = len(class_names)
    (output_dir / "class_names.txt").write_text("\n".join(class_names), encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    knowledge_attr = None
    edge_index = torch.empty((2, 0), dtype=torch.long, device=device)

    if args.model == "kgar":
        if not args.knowledge_csv:
            raise ValueError("--knowledge-csv is required when --model kgar.")
        knowledge = load_knowledge_table(args.knowledge_csv, class_names)
        knowledge_attr = knowledge.attribute_matrix.to(device)
        edge_index = knowledge.edge_index.to(device)
        save_json(
            {
                "matched_count": knowledge.matched_count,
                "num_classes": num_classes,
                "num_attributes": len(knowledge.vocab),
                "num_confusable_edges": int(knowledge.edge_index.size(1)),
                "missing_classes": knowledge.missing_classes,
                "vocab": knowledge.vocab,
            },
            output_dir / "knowledge_summary.json",
        )
        (output_dir / "knowledge_vocab.txt").write_text("\n".join(knowledge.vocab), encoding="utf-8")
        model = KGARNet(
            num_classes=num_classes,
            knowledge_attr=knowledge.attribute_matrix,
            backbone=args.backbone,
            embedding_dim=args.embedding_dim,
            pretrained=args.pretrained,
        )
    else:
        model = BaselineClassifier(num_classes=num_classes, backbone=args.backbone, pretrained=args.pretrained)

    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    # Scheduler with warmup
    warmup_steps = args.warmup_epochs * len(train_loader)
    total_steps = args.epochs * len(train_loader)

    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        if args.lr_scheduler == "cosine":
            return 0.5 * (1.0 + np.cos(np.pi * progress))
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history_path = output_dir / "history.csv"
    best_score = -1.0
    best_path = output_dir / "best.pt"
    last_path = output_dir / "last.pt"
    global_step = 0

    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "train_loss", "val_loss", "val_macro_f1", "val_accuracy", "lr"],
        )
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            model.train()
            train_losses = []
            pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
            for images, targets in pbar:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                    outputs = model(images)
                    loss, loss_dict = compute_loss(
                        outputs,
                        targets,
                        multilabel=multilabel,
                        knowledge_attr=knowledge_attr,
                        edge_index=edge_index,
                        args=args,
                    )

                scaler.scale(loss).backward()
                if args.max_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                global_step += 1
                train_losses.append(float(loss.detach().cpu()))
                pbar.set_postfix(loss=f"{np.mean(train_losses):.4f}")

            val_metrics = evaluate(model, val_loader, device, multilabel, class_names)
            macro_f1 = float(val_metrics.get("macro_f1", 0.0))
            accuracy = float(val_metrics.get("accuracy", 0.0))
            current_lr = optimizer.param_groups[0]["lr"]
            row = {
                "epoch": epoch,
                "train_loss": float(np.mean(train_losses)),
                "val_loss": float(val_metrics["loss"]),
                "val_macro_f1": macro_f1,
                "val_accuracy": accuracy,
                "lr": current_lr,
            }
            writer.writerow(row)
            f.flush()
            tqdm.write(
                f"epoch {epoch:3d} | lr {current_lr:.2e} | "
                f"train_loss {row['train_loss']:.4f} | "
                f"val_loss {row['val_loss']:.4f} | "
                f"val_acc {accuracy:.4f} | val_mF1 {macro_f1:.4f}"
            )

            if macro_f1 > best_score:
                best_score = macro_f1
                best_score = macro_f1
                torch.save(
                    {
                        "model": model.state_dict(),
                        "class_names": class_names,
                        "args": vars(args),
                        "val_metrics": {
                            k: v
                            for k, v in val_metrics.items()
                            if k not in {"y_true", "y_pred", "logits", "probabilities"}
                        },
                    },
                    best_path,
                )

    if best_path.exists():
        checkpoint = torch.load(best_path, map_location=device)
        model.load_state_dict(checkpoint["model"])

    # Save last checkpoint
    torch.save(
        {
            "model": model.state_dict(),
            "class_names": class_names,
            "args": vars(args),
        },
        last_path,
    )

    final_loader = test_loader if test_loader is not None else val_loader
    final_split = "test" if test_loader is not None else "val"
    final_metrics = evaluate(model, final_loader, device, multilabel, class_names)
    save_json(
        {k: v for k, v in final_metrics.items() if k not in {"y_true", "y_pred", "logits", "probabilities"}},
        output_dir / f"{final_split}_metrics.json",
    )
    save_json(
        {"y_true": final_metrics["y_true"], "y_pred": final_metrics["y_pred"]},
        output_dir / f"{final_split}_predictions.json",
    )
    np.savez_compressed(
        output_dir / f"{final_split}_outputs.npz",
        y_true=np.asarray(final_metrics["y_true"]),
        y_pred=np.asarray(final_metrics["y_pred"]),
        logits=final_metrics["logits"],
        probabilities=final_metrics["probabilities"],
    )

    if not multilabel:
        save_confusion(final_metrics["y_true"], final_metrics["y_pred"], class_names, output_dir)

    # Print final results
    print(f"\n{'='*60}")
    print(f"Experiment: {args.output_dir}")
    print(f"Model: {args.model} | Backbone: {args.backbone}")
    if not multilabel:
        print(f"Test Accuracy : {final_metrics.get('accuracy', 'N/A'):.4f}")
        print(f"Test Macro F1 : {final_metrics.get('macro_f1', 'N/A'):.4f}")
        print(f"Test Weighted F1: {final_metrics.get('weighted_f1', 'N/A'):.4f}")
    else:
        print(f"Test Micro F1  : {final_metrics.get('micro_f1', 'N/A'):.4f}")
        print(f"Test Macro F1  : {final_metrics.get('macro_f1', 'N/A'):.4f}")
        print(f"Test Samples F1: {final_metrics.get('samples_f1', 'N/A'):.4f}")
    print(f"{'='*60}\n")

    print(f"Finished. Best validation macro-F1: {best_score:.4f}")
    print(f"Artifacts saved to: {output_dir}")


if __name__ == "__main__":
    main()
