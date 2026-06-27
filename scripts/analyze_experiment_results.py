from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "outputs" / "generated"
FIG = ROOT / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def run_name(base: str, seed: int) -> str:
    return base if seed == 42 else f"{base}_seed{seed}"


def read_metrics(run: str) -> dict | None:
    path = RUNS / run / "test_metrics.json"
    if not path.exists():
        return None
    data = load_json(path)
    data["run"] = run
    return data


def metric_value(metrics: dict, metric: str) -> float:
    return float(metrics[metric]) * 100.0


def summarize_group(label: str, base_run: str, metric_names: list[str], seeds=(13, 42, 3407)) -> list[dict]:
    rows = []
    values = {metric: [] for metric in metric_names}
    present = []
    for seed in seeds:
        metrics = read_metrics(run_name(base_run, seed))
        if metrics is None:
            continue
        present.append(seed)
        for metric in metric_names:
            values[metric].append(metric_value(metrics, metric))
        rows.append(
            {
                "group": label,
                "run_base": base_run,
                "seed": seed,
                "complete_seed_group": False,
                **{metric: metric_value(metrics, metric) for metric in metric_names},
            }
        )
    complete = set(present) == set(seeds)
    if present:
        rows.append(
            {
                "group": label,
                "run_base": base_run,
                "seed": "mean_std",
                "complete_seed_group": complete,
                **{
                    metric: f"{np.mean(vals):.2f} ± {np.std(vals, ddof=1 if len(vals) > 1 else 0):.2f}"
                    for metric, vals in values.items()
                },
            }
        )
    return rows


def make_multi_seed_summary() -> pd.DataFrame:
    groups = [
        ("PlantDoc ResNet-50 Baseline", "plantdoc_resnet50_baseline", ["accuracy", "macro_f1"]),
        ("PlantDoc ResNet-50 KGAR default", "plantdoc_resnet50_kgar", ["accuracy", "macro_f1"]),
        ("PlantDoc ResNet-50 KGAR tuned", "plantdoc_resnet50_kgar_rel05", ["accuracy", "macro_f1"]),
        ("PlantDoc MobileNetV3 Baseline", "plantdoc_mobilenet_v3_small_baseline", ["accuracy", "macro_f1"]),
        ("PlantDoc MobileNetV3 KGAR", "plantdoc_mobilenet_v3_small_kgar", ["accuracy", "macro_f1"]),
        ("PlantDoc EfficientNet-B0 Baseline", "plantdoc_efficientnet_b0_baseline", ["accuracy", "macro_f1"]),
        ("PlantDoc EfficientNet-B0 KGAR", "plantdoc_efficientnet_b0_kgar", ["accuracy", "macro_f1"]),
        ("PlantDoc Swin-T Baseline", "plantdoc_swin_t_baseline", ["accuracy", "macro_f1"]),
        ("PlantDoc Swin-T KGAR", "plantdoc_swin_t_kgar", ["accuracy", "macro_f1"]),
        ("FGVC7 ResNet-50 Baseline", "fgvc7_resnet50_baseline", ["accuracy", "macro_f1", "weighted_f1"]),
        ("FGVC7 ResNet-50 KGAR", "fgvc7_resnet50_kgar", ["accuracy", "macro_f1", "weighted_f1"]),
        ("FGVC8 ResNet-50 Baseline", "fgvc8_resnet50_baseline", ["micro_f1", "macro_f1", "samples_f1", "loss"]),
        ("FGVC8 ResNet-50 KGAR", "fgvc8_resnet50_kgar", ["micro_f1", "macro_f1", "samples_f1", "loss"]),
    ]
    rows = []
    for label, base_run, metrics in groups:
        rows.extend(summarize_group(label, base_run, metrics))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "multi_seed_summary.csv", index=False)
    write_focused_multiseed_rows(df)
    return df


def write_focused_multiseed_rows(df: pd.DataFrame) -> None:
    if df.empty:
        return
    means = df[df["seed"].astype(str) == "mean_std"].set_index("group")
    rows = [
        ("PlantDoc", "ResNet-50", "Baseline", "PlantDoc ResNet-50 Baseline", False),
        ("PlantDoc", "ResNet-50", "KGAR-Net tuned", "PlantDoc ResNet-50 KGAR tuned", False),
        ("PlantDoc", "MobileNetV3", "Baseline", "PlantDoc MobileNetV3 Baseline", False),
        ("PlantDoc", "MobileNetV3", "KGAR-Net", "PlantDoc MobileNetV3 KGAR", False),
        ("FGVC7", "ResNet-50", "Baseline", "FGVC7 ResNet-50 Baseline", True),
        ("FGVC7", "ResNet-50", "KGAR-Net", "FGVC7 ResNet-50 KGAR", True),
    ]
    lines = []
    for dataset, backbone, method, group, use_weighted in rows:
        if group not in means.index:
            continue
        row = means.loc[group]
        if not bool(row.get("complete_seed_group", False)):
            continue
        accuracy = str(row["accuracy"]).replace(" ± ", " $\\pm$ ")
        macro_f1 = str(row["macro_f1"]).replace(" ± ", " $\\pm$ ")
        weighted = row["weighted_f1"] if use_weighted and isinstance(row.get("weighted_f1"), str) else "--"
        weighted = str(weighted).replace(" ± ", " $\\pm$ ")
        lines.append(
            f"{dataset} & {backbone} & {method} & {accuracy} & {macro_f1} & {weighted} \\\\"
        )
    (OUT / "focused_multiseed_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    y_true = y_true.reshape(-1).astype(float)
    probs = probs.reshape(-1).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi == 1.0:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if not np.any(mask):
            continue
        conf = float(np.mean(probs[mask]))
        acc = float(np.mean(y_true[mask]))
        ece += float(np.sum(mask) / n) * abs(acc - conf)
    return ece


def classwise_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    return float(np.mean([expected_calibration_error(y_true[:, i], probs[:, i], n_bins) for i in range(y_true.shape[1])]))


def calibration_row(run: str) -> dict | None:
    output = RUNS / run / "test_outputs.npz"
    if not output.exists():
        return None
    arr = np.load(output)
    y_true = arr["y_true"].astype(float)
    probs = arr["probabilities"].astype(float)
    logits = arr["logits"].astype(float)
    logits_t = torch.tensor(logits, dtype=torch.float32)
    y_t = torch.tensor(y_true, dtype=torch.float32)
    bce = float(F.binary_cross_entropy_with_logits(logits_t, y_t).item())
    return {
        "run": run,
        "bce": bce,
        "brier": float(np.mean((probs - y_true) ** 2)),
        "micro_ece": expected_calibration_error(y_true, probs),
        "macro_classwise_ece": classwise_ece(y_true, probs),
    }


def make_calibration_summary() -> pd.DataFrame:
    rows = []
    for seed in [13, 42, 3407]:
        for base in ["fgvc8_resnet50_baseline", "fgvc8_resnet50_kgar"]:
            row = calibration_row(run_name(base, seed))
            if row is not None:
                row["seed"] = seed
                row["method"] = "Baseline" if "baseline" in base else "KGAR-Net"
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "calibration_summary.csv", index=False)
    if not df.empty:
        with (OUT / "calibration_rows.tex").open("w", encoding="utf-8") as f:
            for _, row in df.sort_values(["seed", "method"]).iterrows():
                f.write(
                    f"{row['method']} & {int(row['seed'])} & {row['bce']:.4f} & "
                    f"{row['brier']:.4f} & {row['micro_ece']:.4f} & "
                    f"{row['macro_classwise_ece']:.4f} \\\\\n"
                )
    if not df.empty:
        make_reliability_figure()
    return df


def make_reliability_figure() -> None:
    runs = [("Baseline", "fgvc8_resnet50_baseline"), ("KGAR-Net", "fgvc8_resnet50_kgar")]
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot([0, 1], [0, 1], color="#333333", lw=1, ls="--", label="Perfect")
    bins = np.linspace(0, 1, 11)
    centers = (bins[:-1] + bins[1:]) / 2
    for label, run in runs:
        output = RUNS / run / "test_outputs.npz"
        if not output.exists():
            continue
        arr = np.load(output)
        y_true = arr["y_true"].reshape(-1).astype(float)
        probs = arr["probabilities"].reshape(-1).astype(float)
        accs = []
        xs = []
        for lo, hi, center in zip(bins[:-1], bins[1:], centers):
            mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
            if np.any(mask):
                xs.append(center)
                accs.append(float(np.mean(y_true[mask])))
        ax.plot(xs, accs, marker="o", lw=1.5, label=label)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Empirical positive frequency")
    ax.set_title("FGVC8 reliability diagram from probability outputs")
    ax.grid(color="#d8d8d8", linewidth=0.6, alpha=0.7)
    ax.legend(frameon=False)
    for ext in ["pdf", "png"]:
        fig.savefig(FIG / f"fig_fgvc8_calibration.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_knowledge_control_summary() -> pd.DataFrame:
    variants = [
        "correct",
        "random_attr",
        "shuffled_mapping",
        "no_disease",
        "random_edges",
        "no_symptom",
        "no_visual_terms",
        "no_crop_pathogen",
        "noise10",
    ]
    rows = []
    for variant in variants:
        for seed in [13, 42, 3407]:
            if variant == "correct":
                run = run_name("plantdoc_resnet50_kgar_rel05", seed)
            else:
                run = f"plantdoc_resnet50_kgar_{variant}_seed{seed}"
            metrics = read_metrics(run)
            if metrics is None:
                continue
            rows.append(
                {
                    "variant": variant,
                    "run": run,
                    "seed": seed,
                    "accuracy": metric_value(metrics, "accuracy"),
                    "macro_f1": metric_value(metrics, "macro_f1"),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "knowledge_control_summary.csv", index=False)
    if not df.empty:
        summary = (
            df.groupby("variant")
            .agg(
                seeds=("seed", lambda x: ",".join(str(int(v)) for v in sorted(set(x)))),
                accuracy_mean=("accuracy", "mean"),
                accuracy_std=("accuracy", "std"),
                macro_f1_mean=("macro_f1", "mean"),
                macro_f1_std=("macro_f1", "std"),
            )
            .reset_index()
        )
        summary.to_csv(OUT / "knowledge_control_aggregate.csv", index=False)
        with (OUT / "knowledge_control_rows.tex").open("w", encoding="utf-8") as f:
            for _, row in summary.iterrows():
                acc_std = 0.0 if pd.isna(row["accuracy_std"]) else row["accuracy_std"]
                f1_std = 0.0 if pd.isna(row["macro_f1_std"]) else row["macro_f1_std"]
                f.write(
                    f"{row['variant'].replace('_', ' ')} & {row['seeds']} & "
                    f"{row['accuracy_mean']:.2f} $\\pm$ {acc_std:.2f} & "
                    f"{row['macro_f1_mean']:.2f} $\\pm$ {f1_std:.2f} \\\\\n"
                )
    return df


def write_status() -> None:
    required_outputs = [
        "multi_seed_summary.csv",
        "calibration_summary.csv",
        "knowledge_control_summary.csv",
        "complexity_summary.csv",
    ]
    status = {
        "generated": {name: (OUT / name).exists() for name in required_outputs},
        "complete_seed_groups": {},
    }
    multi_path = OUT / "multi_seed_summary.csv"
    if multi_path.exists():
        df = pd.read_csv(multi_path)
        means = df[df["seed"].astype(str) == "mean_std"]
        status["complete_seed_groups"] = dict(zip(means["group"], means["complete_seed_group"].astype(bool)))
    (OUT / "experiment_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    make_multi_seed_summary()
    make_calibration_summary()
    make_knowledge_control_summary()
    write_status()
    print(f"Wrote experiment analysis outputs to {OUT}")


if __name__ == "__main__":
    main()
