from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from models import BaselineClassifier, KGARNet  # noqa: E402
from utils import load_knowledge_table  # noqa: E402


OUT = ROOT / "outputs" / "generated"

BACKBONE_LABELS = {
    "resnet50": "ResNet-50",
    "mobilenet_v3_small": "MobileNetV3",
    "efficientnet_b0": "EfficientNet-B0",
    "swin_t": "Swin-T",
}


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def infer_flops(model: torch.nn.Module, sample: torch.Tensor) -> int | None:
    try:
        with torch.profiler.profile(with_flops=True, activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            with torch.no_grad():
                model(sample)
        flops = sum(getattr(event, "flops", 0) for event in prof.key_averages())
        return int(flops) if flops > 0 else None
    except Exception:
        return None


def benchmark(model: torch.nn.Module, sample: torch.Tensor, device: torch.device, repeats: int = 20) -> tuple[float, float | None]:
    model.to(device).eval()
    sample = sample.to(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for _ in range(5):
            model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(repeats):
            model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
    images_per_second = float(sample.size(0) * repeats / max(elapsed, 1e-9))
    peak_mem_mb = None
    if device.type == "cuda":
        peak_mem_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2))
    return images_per_second, peak_mem_mb


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    class_names = (ROOT / "runs" / "plantdoc_resnet50_baseline" / "class_names.txt").read_text(encoding="utf-8").splitlines()
    knowledge = load_knowledge_table(ROOT / "knowledge" / "disease_knowledge_template.csv", class_names)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sample = torch.randn(16, 3, 224, 224)
    cpu_sample = torch.randn(1, 3, 224, 224)
    rows = []

    for backbone in ["resnet50", "mobilenet_v3_small", "efficientnet_b0", "swin_t"]:
        baseline = BaselineClassifier(len(class_names), backbone=backbone, pretrained=False)
        kgar = KGARNet(
            len(class_names),
            knowledge_attr=knowledge.attribute_matrix,
            backbone=backbone,
            embedding_dim=512,
            pretrained=False,
        )
        base_params = count_params(baseline)
        kgar_params = count_params(kgar)
        for name, model, params in [("Baseline", baseline, base_params), ("KGAR-Net", kgar, kgar_params)]:
            flops = infer_flops(model.cpu().eval(), cpu_sample)
            throughput, peak_mem = benchmark(model, sample, device)
            rows.append(
                {
                    "backbone": backbone,
                    "method": name,
                    "params_m": params / 1e6,
                    "extra_params_m": (params - base_params) / 1e6 if name == "KGAR-Net" else 0.0,
                    "flops_g": "" if flops is None else flops / 1e9,
                    "throughput_img_s": throughput,
                    "peak_memory_mb": "" if peak_mem is None else peak_mem,
                    "training_time_min": "not_logged",
                    "device": str(device),
                }
            )

    csv_path = OUT / "complexity_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    tex_path = OUT / "complexity_rows.tex"
    with tex_path.open("w", encoding="utf-8") as f:
        for row in rows:
            flops = "NA" if row["flops_g"] == "" else f"{row['flops_g']:.2f}"
            peak = "NA" if row["peak_memory_mb"] == "" else f"{row['peak_memory_mb']:.0f}"
            backbone = BACKBONE_LABELS.get(row["backbone"], row["backbone"])
            f.write(
                f"{row['method']} & {backbone} & {row['params_m']:.2f} & "
                f"{row['extra_params_m']:.2f} & {flops} & {row['throughput_img_s']:.1f} & {peak} \\\\\n"
            )
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
