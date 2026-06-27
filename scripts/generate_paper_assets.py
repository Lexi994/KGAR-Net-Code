from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
RUNS = ROOT / "runs"
OUT = ROOT / "outputs" / "figures"
TABLE_OUT = ROOT / "outputs" / "generated"
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from datasets import build_transforms  # noqa: E402
from models import BaselineClassifier, KGARNet  # noqa: E402
from utils import load_knowledge_table  # noqa: E402


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def ensure_dirs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    TABLE_OUT.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def pct(x: float) -> float:
    return float(x) * 100.0


def savefig(name: str) -> None:
    for ext in ("pdf", "png"):
        plt.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close()


def collect_metrics() -> pd.DataFrame:
    rows = []
    for metrics_path in sorted(RUNS.glob("*/test_metrics.json")):
        run = metrics_path.parent.name
        if "_partial_" in run:
            continue
        metrics = load_json(metrics_path)
        args_path = metrics_path.parent / "args.json"
        args = load_json(args_path) if args_path.exists() else {}
        if "accuracy" in metrics:
            rows.append(
                {
                    "run": run,
                    "model": args.get("model", ""),
                    "backbone": args.get("backbone", ""),
                    "dataset": infer_dataset(run),
                    "accuracy": pct(metrics["accuracy"]),
                    "macro_f1": pct(metrics["macro_f1"]),
                    "weighted_f1": pct(metrics.get("weighted_f1", 0.0)),
                    "micro_f1": np.nan,
                    "samples_f1": np.nan,
                    "loss": metrics.get("loss", np.nan),
                }
            )
        else:
            rows.append(
                {
                    "run": run,
                    "model": args.get("model", ""),
                    "backbone": args.get("backbone", ""),
                    "dataset": infer_dataset(run),
                    "accuracy": np.nan,
                    "macro_f1": pct(metrics["macro_f1"]),
                    "weighted_f1": np.nan,
                    "micro_f1": pct(metrics["micro_f1"]),
                    "samples_f1": pct(metrics["samples_f1"]),
                    "loss": metrics.get("loss", np.nan),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(TABLE_OUT / "metrics_summary.csv", index=False)
    return df


def infer_dataset(run: str) -> str:
    if run.startswith("plantdoc_"):
        return "PlantDoc"
    if run.startswith("plantvillage_"):
        return "PlantVillage"
    if run.startswith("fgvc7_"):
        return "FGVC7"
    if run.startswith("fgvc8_"):
        return "FGVC8"
    return "Unknown"


def make_main_results(df: pd.DataFrame) -> None:
    labels = ["MobileNetV3", "EfficientNet-B0", "ResNet-50", "Swin-T"]
    run_pairs = [
        ("plantdoc_mobilenet_v3_small_baseline", "plantdoc_mobilenet_v3_small_kgar"),
        ("plantdoc_efficientnet_b0_baseline", "plantdoc_efficientnet_b0_kgar"),
        ("plantdoc_resnet50_baseline", "plantdoc_resnet50_kgar_rel05"),
        ("plantdoc_swin_t_baseline", "plantdoc_swin_t_kgar"),
    ]
    by_run = df.set_index("run")
    base = [by_run.loc[b, "accuracy"] for b, _ in run_pairs]
    kgar = [by_run.loc[k, "accuracy"] for _, k in run_pairs]
    delta = [k - b for b, k in zip(base, kgar)]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.bar(x - width / 2, base, width, label="Baseline", color="#6f7f8f")
    ax.bar(x + width / 2, kgar, width, label="KGAR-Net", color="#2f7f73")
    for i, d in enumerate(delta):
        ax.text(x[i], max(base[i], kgar[i]) + 0.55, f"{d:+.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("PlantDoc accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(55, 74)
    ax.grid(axis="y", color="#d8d8d8", linewidth=0.6, alpha=0.7)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.set_title("Backbone-wise comparison on PlantDoc")
    savefig("fig_main_plantdoc_backbones")


def make_ablation(df: pd.DataFrame) -> None:
    order = [
        ("Baseline", "plantdoc_resnet50_baseline"),
        ("Cls only", "plantdoc_resnet50_kgar_clsonly"),
        ("w/o rel", "plantdoc_resnet50_kgar_norel"),
        ("w/o attr", "plantdoc_resnet50_kgar_noattr"),
        ("Default", "plantdoc_resnet50_kgar"),
        ("Attr 0.5", "plantdoc_resnet50_kgar_attr05"),
        ("Rel 0.5", "plantdoc_resnet50_kgar_rel05"),
    ]
    by_run = df.set_index("run")
    acc = [by_run.loc[r, "accuracy"] for _, r in order]
    mf1 = [by_run.loc[r, "macro_f1"] for _, r in order]
    x = np.arange(len(order))
    width = 0.38
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.bar(x - width / 2, acc, width, label="Accuracy", color="#3a6ea5")
    ax.bar(x + width / 2, mf1, width, label="Macro-F1", color="#d9822b")
    ax.axhline(by_run.loc["plantdoc_resnet50_baseline", "accuracy"], color="#3a6ea5", ls="--", lw=1)
    ax.axhline(by_run.loc["plantdoc_resnet50_baseline", "macro_f1"], color="#d9822b", ls="--", lw=1)
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([n for n, _ in order], rotation=25, ha="right")
    ax.set_ylim(63, 72.5)
    ax.grid(axis="y", color="#d8d8d8", linewidth=0.6, alpha=0.7)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.set_title("Loss-weight ablation on PlantDoc with ResNet-50")
    savefig("fig_ablation_loss_weights")


def read_history(run: str) -> pd.DataFrame:
    return pd.read_csv(RUNS / run / "history.csv")


def make_training_curves() -> None:
    runs = {
        "PlantDoc baseline": "plantdoc_resnet50_baseline",
        "PlantDoc KGAR rel 0.5": "plantdoc_resnet50_kgar_rel05",
        "FGVC8 baseline": "fgvc8_resnet50_baseline",
        "FGVC8 KGAR": "fgvc8_resnet50_kgar",
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=False)
    for label, run in list(runs.items())[:2]:
        h = read_history(run)
        axes[0].plot(h["epoch"], h["val_macro_f1"] * 100, label=label, lw=1.8)
    axes[0].set_title("PlantDoc validation Macro-F1")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Macro-F1 (%)")
    axes[0].grid(color="#d8d8d8", linewidth=0.6, alpha=0.7)
    axes[0].legend(frameon=False)

    for label, run in list(runs.items())[2:]:
        h = read_history(run)
        axes[1].plot(h["epoch"], h["val_macro_f1"] * 100, label=label, lw=1.8)
    axes[1].set_title("FGVC8 validation Macro-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(color="#d8d8d8", linewidth=0.6, alpha=0.7)
    axes[1].legend(frameon=False)
    savefig("fig_training_curves")


def make_fgvc7_per_class() -> None:
    base = load_json(RUNS / "fgvc7_resnet50_baseline" / "test_metrics.json")["report"]
    kgar = load_json(RUNS / "fgvc7_resnet50_kgar" / "test_metrics.json")["report"]
    classes = ["healthy", "multiple_diseases", "rust", "scab"]
    base_vals = [pct(base[c]["f1-score"]) for c in classes]
    kgar_vals = [pct(kgar[c]["f1-score"]) for c in classes]
    x = np.arange(len(classes))
    width = 0.36
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    ax.bar(x - width / 2, base_vals, width, label="Baseline", color="#6f7f8f")
    ax.bar(x + width / 2, kgar_vals, width, label="KGAR-Net", color="#2f7f73")
    for i, (b, k) in enumerate(zip(base_vals, kgar_vals)):
        ax.text(x[i], max(b, k) + 1.2, f"{k-b:+.1f}", ha="center", fontsize=8)
    ax.set_ylabel("F1-score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(["healthy", "multiple", "rust", "scab"])
    ax.set_ylim(45, 102)
    ax.grid(axis="y", color="#d8d8d8", linewidth=0.6, alpha=0.7)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.set_title("FGVC7 per-class F1 improvement")
    savefig("fig_fgvc7_per_class_f1")


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact McNemar test for paired binary correctness outcomes."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Exact binomial tail under p=0.5. For the current test sizes, math.comb is fine.
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def bootstrap_metric_delta(y_true, y_base, y_kgar, metric_fn, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_base = np.asarray(y_base)
    y_kgar = np.asarray(y_kgar)
    n = len(y_true)
    deltas = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas[i] = metric_fn(y_true[idx], y_kgar[idx]) - metric_fn(y_true[idx], y_base[idx])
    return np.percentile(deltas, [2.5, 50, 97.5])


def make_statistical_reliability() -> None:
    comparisons = [
        ("PlantDoc ResNet-50", "plantdoc_resnet50_baseline", "plantdoc_resnet50_kgar_rel05", "single"),
        ("PlantDoc MobileNetV3", "plantdoc_mobilenet_v3_small_baseline", "plantdoc_mobilenet_v3_small_kgar", "single"),
        ("PlantDoc EfficientNet-B0", "plantdoc_efficientnet_b0_baseline", "plantdoc_efficientnet_b0_kgar", "single"),
        ("PlantDoc Swin-T", "plantdoc_swin_t_baseline", "plantdoc_swin_t_kgar", "single"),
        ("FGVC7 ResNet-50", "fgvc7_resnet50_baseline", "fgvc7_resnet50_kgar", "single"),
        ("FGVC8 ResNet-50", "fgvc8_resnet50_baseline", "fgvc8_resnet50_kgar", "multi"),
    ]
    rows = []
    labels = []
    acc_delta = []
    acc_low = []
    acc_high = []

    for name, base_run, kgar_run, task in comparisons:
        base = load_json(RUNS / base_run / "test_predictions.json")
        kgar = load_json(RUNS / kgar_run / "test_predictions.json")
        y_true = np.asarray(base["y_true"])
        y_base = np.asarray(base["y_pred"])
        y_kgar = np.asarray(kgar["y_pred"])

        if task == "single":
            acc_fn = accuracy_score
            mf1_fn = lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0)
            acc_ci = bootstrap_metric_delta(y_true, y_base, y_kgar, acc_fn)
            mf1_ci = bootstrap_metric_delta(y_true, y_base, y_kgar, mf1_fn)
            acc_obs = (acc_fn(y_true, y_kgar) - acc_fn(y_true, y_base)) * 100
            mf1_obs = (mf1_fn(y_true, y_kgar) - mf1_fn(y_true, y_base)) * 100
            base_correct = y_base == y_true
            kgar_correct = y_kgar == y_true
            b = int(np.sum(base_correct & ~kgar_correct))
            c = int(np.sum(~base_correct & kgar_correct))
            p = exact_mcnemar_p(b, c)
            rows.append(
                {
                    "comparison": name,
                    "task": task,
                    "delta_accuracy_pct": acc_obs,
                    "delta_accuracy_ci95_low_pct": acc_ci[0] * 100,
                    "delta_accuracy_ci95_high_pct": acc_ci[2] * 100,
                    "delta_macro_f1_pct": mf1_obs,
                    "delta_macro_f1_ci95_low_pct": mf1_ci[0] * 100,
                    "delta_macro_f1_ci95_high_pct": mf1_ci[2] * 100,
                    "mcnemar_b_base_only": b,
                    "mcnemar_c_kgar_only": c,
                    "mcnemar_p": p,
                }
            )
            labels.append(name.replace("PlantDoc ", "PD\n").replace("FGVC7 ", "FGVC7\n"))
            acc_delta.append(acc_obs)
            acc_low.append(acc_obs - acc_ci[0] * 100)
            acc_high.append(acc_ci[2] * 100 - acc_obs)
        else:
            micro_fn = lambda yt, yp: f1_score(yt, yp, average="micro", zero_division=0)
            macro_fn = lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0)
            micro_ci = bootstrap_metric_delta(y_true, y_base, y_kgar, micro_fn)
            macro_ci = bootstrap_metric_delta(y_true, y_base, y_kgar, macro_fn)
            micro_obs = (micro_fn(y_true, y_kgar) - micro_fn(y_true, y_base)) * 100
            macro_obs = (macro_fn(y_true, y_kgar) - macro_fn(y_true, y_base)) * 100
            rows.append(
                {
                    "comparison": name,
                    "task": task,
                    "delta_accuracy_pct": np.nan,
                    "delta_accuracy_ci95_low_pct": np.nan,
                    "delta_accuracy_ci95_high_pct": np.nan,
                    "delta_macro_f1_pct": macro_obs,
                    "delta_macro_f1_ci95_low_pct": macro_ci[0] * 100,
                    "delta_macro_f1_ci95_high_pct": macro_ci[2] * 100,
                    "delta_micro_f1_pct": micro_obs,
                    "delta_micro_f1_ci95_low_pct": micro_ci[0] * 100,
                    "delta_micro_f1_ci95_high_pct": micro_ci[2] * 100,
                    "mcnemar_b_base_only": "",
                    "mcnemar_c_kgar_only": "",
                    "mcnemar_p": "",
                }
            )

    stats_df = pd.DataFrame(rows)
    stats_df.to_csv(TABLE_OUT / "statistical_tests.csv", index=False)
    write_statistical_rows(stats_df)

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    colors = ["#2f7f73" if d >= 0 else "#b65f5f" for d in acc_delta]
    ax.bar(x, acc_delta, color=colors)
    ax.errorbar(x, acc_delta, yerr=np.vstack([acc_low, acc_high]), fmt="none", ecolor="#333333", capsize=3, lw=1)
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_ylabel("Accuracy delta (percentage points)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis="y", color="#d8d8d8", linewidth=0.6, alpha=0.7)
    ax.set_title("Paired bootstrap 95% CI from the available single-seed predictions")
    savefig("fig_statistical_reliability")


def write_statistical_rows(stats_df: pd.DataFrame) -> None:
    rows = []
    for _, row in stats_df[stats_df["task"] == "single"].iterrows():
        rows.append(
            f"{row['comparison']} & "
            f"{row['delta_accuracy_pct']:.2f} [{row['delta_accuracy_ci95_low_pct']:.2f}, {row['delta_accuracy_ci95_high_pct']:.2f}] & "
            f"{row['delta_macro_f1_pct']:.2f} [{row['delta_macro_f1_ci95_low_pct']:.2f}, {row['delta_macro_f1_ci95_high_pct']:.2f}] & "
            f"{row['mcnemar_p']:.3f} \\\\"
        )
    (TABLE_OUT / "statistical_rows.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def make_confusion_delta() -> None:
    classes = (RUNS / "plantdoc_resnet50_baseline" / "class_names.txt").read_text(encoding="utf-8").splitlines()
    base_pred = load_json(RUNS / "plantdoc_resnet50_baseline" / "test_predictions.json")
    kgar_pred = load_json(RUNS / "plantdoc_resnet50_kgar_rel05" / "test_predictions.json")
    y_true = np.asarray(base_pred["y_true"])
    base = confusion_matrix(y_true, np.asarray(base_pred["y_pred"]), labels=np.arange(len(classes)))
    kgar = confusion_matrix(y_true, np.asarray(kgar_pred["y_pred"]), labels=np.arange(len(classes)))
    base_off = base.astype(float)
    kgar_off = kgar.astype(float)
    np.fill_diagonal(base_off, 0)
    np.fill_diagonal(kgar_off, 0)
    delta = base_off - kgar_off
    off_sum = base_off + kgar_off
    idx = np.argsort(off_sum.sum(axis=1))[-12:]
    delta_small = delta[np.ix_(idx, idx)]
    labels = [short_label(classes[i]) for i in idx]
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    vmax = max(1, np.max(np.abs(delta_small)))
    im = ax.imshow(delta_small, cmap="RdBu", vmin=-vmax, vmax=vmax)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=60, ha="right")
    ax.set_yticklabels(labels)
    ax.set_title("Change in PlantDoc off-diagonal confusion (Baseline - KGAR)")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Reduced confusion if positive")
    savefig("fig_confusion_delta")


def short_label(label: str) -> str:
    label = label.replace(" leaf", "").replace("Leaf", "").replace("Tomato ", "T. ")
    label = label.replace("Potato ", "P. ").replace("Corn ", "C. ").replace("Apple ", "A. ")
    return label[:18]


def open_image(path: Path, size=(300, 230)) -> Image.Image:
    img = Image.open(path).convert("RGB")
    img = ImageOps.exif_transpose(img)
    img.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, "white")
    x = (size[0] - img.width) // 2
    y = (size[1] - img.height) // 2
    canvas.paste(img, (x, y))
    return canvas


def first_image(class_dir: Path) -> Path:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for p in sorted(class_dir.iterdir()):
        if p.suffix.lower() in exts and p.exists():
            return p
    raise FileNotFoundError(f"No image found in {class_dir}")


def selected_image(root: Path, class_name: str, filename: str) -> Path:
    path = root / class_name / filename
    if path.exists():
        return path
    return first_image(root / class_name)


def make_motivation_examples() -> None:
    root = REPO_ROOT / "datasets" / "processed" / "plantdoc" / "test"
    panels = [
        ("Apple scab", selected_image(root, "Apple Scab Leaf", "AppleScab.JPG.jpg")),
        ("Apple rust", selected_image(root, "Apple rust leaf", "CAR1.jpg")),
        (
            "Potato early blight",
            selected_image(
                root,
                "Potato leaf early blight",
                "1024_x_576_-_alternaria_early_infection_symptoms_spreading.jpg",
            ),
        ),
        (
            "Potato late blight",
            selected_image(
                root,
                "Potato leaf late blight",
                "Late_blight_on_potato_leaf_3-58bcf5055f9b58af5c27bf74.jpg",
            ),
        ),
        ("Tomato early blight", selected_image(root, "Tomato Early blight leaf", "126689-004-D622CD2F.jpg")),
        ("Tomato late blight", selected_image(root, "Tomato leaf late blight", "dsc_8148cs.jpg")),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.8))
    for ax, (title, path) in zip(axes.ravel(), panels):
        ax.imshow(open_image(path))
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle("Visual motivation: field images contain confusable symptoms", y=0.99)
    savefig("fig_motivation_examples")


def draw_box(ax, xy, wh, text, fc, ec="#3d4a52", fontsize=8):
    from matplotlib.patches import FancyBboxPatch

    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.025",
        linewidth=1.1,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize)


def arrow(ax, start, end, color="#3d4a52"):
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", lw=1.2, color=color))


def make_framework_diagrams() -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.axis("off")
    draw_box(ax, (0.03, 0.65), (0.18, 0.18), "Leaf image", "#e8f1fb")
    draw_box(ax, (0.28, 0.65), (0.22, 0.18), "Visual encoder\n(CNN/Transformer)", "#e8f1fb")
    draw_box(ax, (0.58, 0.65), (0.18, 0.18), "Visual\nembedding", "#e8f1fb")
    draw_box(ax, (0.03, 0.18), (0.20, 0.18), "Disease\nknowledge table", "#ecf7ee")
    draw_box(ax, (0.30, 0.18), (0.20, 0.18), "Attribute and\nrelation encoder", "#ecf7ee")
    draw_box(ax, (0.58, 0.18), (0.18, 0.18), "Disease\nprototypes", "#ecf7ee")
    draw_box(ax, (0.80, 0.42), (0.17, 0.22), "Visual-knowledge\nmatching", "#fff4e0")
    draw_box(ax, (0.80, 0.09), (0.17, 0.14), "Attribute and\nrelation losses", "#fff4e0")
    draw_box(ax, (0.80, 0.77), (0.17, 0.13), "Prediction", "#f4e8fb")
    arrow(ax, (0.21, 0.74), (0.28, 0.74))
    arrow(ax, (0.50, 0.74), (0.58, 0.74))
    arrow(ax, (0.23, 0.27), (0.30, 0.27))
    arrow(ax, (0.50, 0.27), (0.58, 0.27))
    arrow(ax, (0.76, 0.74), (0.80, 0.57))
    arrow(ax, (0.76, 0.27), (0.80, 0.49))
    arrow(ax, (0.88, 0.64), (0.88, 0.77))
    arrow(ax, (0.88, 0.42), (0.88, 0.23))
    ax.text(0.50, 0.02, "KGAR-Net aligns image features with structured disease prototypes.", ha="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    savefig("fig_framework")

    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    ax.axis("off")
    draw_box(ax, (0.03, 0.62), (0.18, 0.16), "class name", "#f2f2f2")
    draw_box(ax, (0.03, 0.40), (0.18, 0.16), "crop", "#ecf7ee")
    draw_box(ax, (0.03, 0.18), (0.18, 0.16), "pathogen", "#ecf7ee")
    for i, text in enumerate(["symptoms", "color", "lesion shape", "distribution"]):
        draw_box(ax, (0.33, 0.69 - i * 0.18), (0.20, 0.12), text, "#e8f1fb")
    draw_box(ax, (0.66, 0.48), (0.20, 0.16), "disease node", "#fff4e0")
    draw_box(ax, (0.66, 0.18), (0.20, 0.16), "confusable\ndisease nodes", "#f4e8fb")
    for y in [0.70, 0.48, 0.26]:
        arrow(ax, (0.21, y), (0.33, y))
    for y in [0.75, 0.57, 0.39, 0.21]:
        arrow(ax, (0.53, y), (0.66, 0.56))
    arrow(ax, (0.76, 0.48), (0.76, 0.34))
    ax.text(0.5, 0.05, "Table fields become typed attributes and confusable-class relations.", ha="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    savefig("fig_knowledge_construction")

    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.axis("off")
    draw_box(ax, (0.04, 0.60), (0.18, 0.16), "visual feature\nf", "#e8f1fb")
    draw_box(ax, (0.04, 0.24), (0.18, 0.16), "prototype\nk_j", "#ecf7ee")
    draw_box(ax, (0.32, 0.42), (0.20, 0.20), "[f, k_j,\nf*k_j, |f-k_j|]", "#fff4e0")
    draw_box(ax, (0.61, 0.42), (0.15, 0.20), "fusion MLP", "#fff4e0")
    draw_box(ax, (0.84, 0.56), (0.12, 0.14), "class\nscore", "#f4e8fb")
    draw_box(ax, (0.84, 0.24), (0.12, 0.14), "attribute\nlogits", "#f4e8fb")
    arrow(ax, (0.22, 0.68), (0.32, 0.55))
    arrow(ax, (0.22, 0.32), (0.32, 0.49))
    arrow(ax, (0.52, 0.52), (0.61, 0.52))
    arrow(ax, (0.76, 0.52), (0.84, 0.63))
    arrow(ax, (0.22, 0.68), (0.84, 0.31))
    ax.text(0.50, 0.07, "Classification, attribute reasoning, and relation consistency are optimized jointly.", ha="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    savefig("fig_fusion_losses")


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self.h1 = target_layer.register_forward_hook(self._forward_hook)
        self.h2 = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inputs, output):
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None):
        self.model.zero_grad(set_to_none=True)
        out = self.model(x)["logits"]
        if class_idx is None:
            class_idx = int(out.argmax(dim=1).item())
        score = out[:, class_idx].sum()
        score.backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx

    def close(self):
        self.h1.remove()
        self.h2.remove()


def denorm_tensor(t: torch.Tensor) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    img = (t.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
    return img


def overlay_cam(img: np.ndarray, cam: np.ndarray) -> np.ndarray:
    cmap = plt.get_cmap("jet")(cam)[..., :3]
    return np.clip(0.58 * img + 0.42 * cmap, 0, 1)


def load_model(run: str, model_kind: str, class_names: list[str], device: torch.device):
    args = load_json(RUNS / run / "args.json")
    backbone = args.get("backbone", "resnet50")
    if model_kind == "baseline":
        model = BaselineClassifier(len(class_names), backbone=backbone, pretrained=False)
    else:
        knowledge = load_knowledge_table(str(ROOT / "knowledge" / "disease_knowledge_template.csv"), class_names)
        model = KGARNet(
            num_classes=len(class_names),
            knowledge_attr=knowledge.attribute_matrix,
            backbone=backbone,
            embedding_dim=args.get("embedding_dim", 512),
            pretrained=False,
        )
    ckpt = torch.load(RUNS / run / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model


def make_gradcam() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = (RUNS / "plantdoc_resnet50_baseline" / "class_names.txt").read_text(encoding="utf-8").splitlines()
    base = load_model("plantdoc_resnet50_baseline", "baseline", class_names, device)
    kgar = load_model("plantdoc_resnet50_kgar_rel05", "kgar", class_names, device)
    base_cam = GradCAM(base, base.backbone.layer4[-1])
    kgar_cam = GradCAM(kgar, kgar.backbone.layer4[-1])
    transform = build_transforms(224, train=False)
    root = REPO_ROOT / "datasets" / "processed" / "plantdoc" / "test"
    samples = [
        ("Apple scab", selected_image(root, "Apple Scab Leaf", "AppleScab.JPG.jpg")),
        (
            "Potato late blight",
            selected_image(
                root,
                "Potato leaf late blight",
                "Late_blight_on_potato_leaf_3-58bcf5055f9b58af5c27bf74.jpg",
            ),
        ),
        (
            "Tomato Septoria",
            selected_image(root, "Tomato Septoria leaf spot", "tomato-plant-is-infected-with-septoria-leaf-spot-1.jpg"),
        ),
    ]

    fig, axes = plt.subplots(len(samples), 3, figsize=(7.2, 6.2))
    for row, (label, path) in enumerate(samples):
        image = Image.open(path).convert("RGB").resize((224, 224), Image.Resampling.LANCZOS)
        x = transform(image).unsqueeze(0).to(device)
        img = denorm_tensor(x[0])
        cam_b, _ = base_cam(x.clone())
        cam_k, _ = kgar_cam(x.clone())
        axes[row, 0].imshow(img)
        axes[row, 0].set_title(label)
        axes[row, 1].imshow(overlay_cam(img, cam_b))
        axes[row, 1].set_title("Baseline")
        axes[row, 2].imshow(overlay_cam(img, cam_k))
        axes[row, 2].set_title("KGAR-Net")
        for col in range(3):
            axes[row, col].axis("off")
    base_cam.close()
    kgar_cam.close()
    fig.suptitle("Grad-CAM comparison on PlantDoc test images", y=0.995)
    savefig("fig_gradcam_comparison")


def write_latex_tables(df: pd.DataFrame) -> None:
    by = df.set_index("run")
    lines = []
    pairs = [
        ("ResNet-50", "plantdoc_resnet50_baseline", "plantdoc_resnet50_kgar_rel05"),
        ("MobileNetV3", "plantdoc_mobilenet_v3_small_baseline", "plantdoc_mobilenet_v3_small_kgar"),
        ("EfficientNet-B0", "plantdoc_efficientnet_b0_baseline", "plantdoc_efficientnet_b0_kgar"),
        ("Swin-T", "plantdoc_swin_t_baseline", "plantdoc_swin_t_kgar"),
    ]
    for backbone, b, k in pairs:
        method = "KGAR-Net (rel tuned)" if backbone == "ResNet-50" else "KGAR-Net"
        lines.append(f"Baseline & {backbone} & No & {by.loc[b,'accuracy']:.2f} & {by.loc[b,'macro_f1']:.2f} \\\\")
        lines.append(f"{method} & {backbone} & Yes & {by.loc[k,'accuracy']:.2f} & {by.loc[k,'macro_f1']:.2f} \\\\")
    (TABLE_OUT / "plantdoc_main_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    ablation = [
        ("Baseline", "--", "--", "plantdoc_resnet50_baseline"),
        ("KGAR cls only", "0", "0", "plantdoc_resnet50_kgar_clsonly"),
        ("KGAR w/o rel", "0.2", "0", "plantdoc_resnet50_kgar_norel"),
        ("KGAR w/o attr", "0", "0.1", "plantdoc_resnet50_kgar_noattr"),
        ("KGAR full default", "0.2", "0.1", "plantdoc_resnet50_kgar"),
        ("KGAR stronger attr", "0.5", "0.1", "plantdoc_resnet50_kgar_attr05"),
        ("KGAR stronger rel", "0.2", "0.5", "plantdoc_resnet50_kgar_rel05"),
    ]
    ablation_lines = [
        f"{name} & {lambda_attr} & {lambda_rel} & {by.loc[run,'accuracy']:.2f} & {by.loc[run,'macro_f1']:.2f} \\\\"
        for name, lambda_attr, lambda_rel, run in ablation
    ]
    (TABLE_OUT / "ablation_rows.tex").write_text("\n".join(ablation_lines) + "\n", encoding="utf-8")

    fgvc8_rows = [
        f"Baseline & ResNet-50 & No & {by.loc['fgvc8_resnet50_baseline','micro_f1']:.2f} & {by.loc['fgvc8_resnet50_baseline','macro_f1']:.2f} & {by.loc['fgvc8_resnet50_baseline','samples_f1']:.2f} \\\\",
        f"KGAR-Net & ResNet-50 & Yes & {by.loc['fgvc8_resnet50_kgar','micro_f1']:.2f} & {by.loc['fgvc8_resnet50_kgar','macro_f1']:.2f} & {by.loc['fgvc8_resnet50_kgar','samples_f1']:.2f} \\\\",
    ]
    (TABLE_OUT / "fgvc8_rows.tex").write_text("\n".join(fgvc8_rows) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    df = collect_metrics()
    make_main_results(df)
    make_ablation(df)
    make_training_curves()
    make_fgvc7_per_class()
    make_statistical_reliability()
    make_confusion_delta()
    make_motivation_examples()
    make_framework_diagrams()
    write_latex_tables(df)
    try:
        make_gradcam()
    except Exception as exc:
        (TABLE_OUT / "gradcam_error.txt").write_text(str(exc), encoding="utf-8")
        print(f"Grad-CAM generation failed: {exc}")
    print(f"Generated figure assets in {OUT}")
    print(f"Generated table summaries in {TABLE_OUT}")


if __name__ == "__main__":
    main()
