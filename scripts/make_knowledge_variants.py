from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from utils import ATTRIBUTE_COLUMNS, load_knowledge_table  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create deterministic knowledge-table variants for KGAR controls.")
    parser.add_argument("--knowledge-csv", default=str(ROOT / "knowledge" / "disease_knowledge_template.csv"))
    parser.add_argument("--class-names", default=str(ROOT / "runs" / "plantdoc_resnet50_baseline" / "class_names.txt"))
    parser.add_argument("--output-dir", default=str(ROOT / "knowledge" / "variants"))
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def split_terms(value) -> list[str]:
    if pd.isna(value):
        return []
    raw = str(value).strip()
    if not raw:
        return []
    return [p.strip() for p in raw.replace("|", ";").split(";") if p.strip()]


def join_terms(terms: list[str]) -> str:
    return ";".join(terms)


def write_variant(name: str, df: pd.DataFrame, out_dir: Path, class_names: list[str]) -> dict:
    path = out_dir / f"{name}.csv"
    df.to_csv(path, index=False)
    knowledge = load_knowledge_table(path, class_names)
    return {
        "variant": name,
        "path": str(path.relative_to(ROOT)),
        "matched_count": knowledge.matched_count,
        "num_classes": len(class_names),
        "num_attributes": len(knowledge.vocab),
        "num_confusable_edges": int(knowledge.edge_index.size(1)),
        "missing_classes": knowledge.missing_classes,
    }


def random_attr(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()
    for col in ATTRIBUTE_COLUMNS:
        if col not in out.columns:
            continue
        pool: list[str] = []
        counts: list[int] = []
        for value in out[col]:
            terms = split_terms(value)
            counts.append(len(terms))
            pool.extend(terms)
        if not pool:
            continue
        for i, count in enumerate(counts):
            sampled = [str(pool[int(rng.integers(0, len(pool)))]) for _ in range(count)]
            out.at[i, col] = join_terms(sampled)
    return out


def shuffled_mapping(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()
    perm = rng.permutation(len(out))
    for col in ATTRIBUTE_COLUMNS + ["confusable_classes"]:
        if col in out.columns:
            out[col] = out[col].iloc[perm].to_numpy()
    return out


def random_edges(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()
    class_names = [str(x) for x in out["class_name"].tolist()]
    if "confusable_classes" not in out.columns:
        out["confusable_classes"] = ""
    for i, value in enumerate(out["confusable_classes"]):
        count = len(split_terms(value))
        choices = [c for c in class_names if c != class_names[i]]
        if count == 0 or not choices:
            out.at[i, "confusable_classes"] = ""
            continue
        replace = count > len(choices)
        sampled = rng.choice(choices, size=count, replace=replace)
        out.at[i, "confusable_classes"] = join_terms([str(x) for x in sampled])
    return out


def drop_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = ""
    return out


def noise10(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()
    for col in ATTRIBUTE_COLUMNS:
        if col not in out.columns:
            continue
        for i, value in enumerate(out[col]):
            terms = split_terms(value)
            if not terms:
                continue
            kept = [t for t in terms if rng.random() >= 0.10]
            if not kept and terms:
                kept = [terms[int(rng.integers(0, len(terms)))]]
            out.at[i, col] = join_terms(kept)
    return out


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    source = Path(args.knowledge_csv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    class_names = Path(args.class_names).read_text(encoding="utf-8").splitlines()
    df = pd.read_csv(source).fillna("")

    variants = {
        "correct": df.copy(),
        "random_attr": random_attr(df, rng),
        "shuffled_mapping": shuffled_mapping(df, rng),
        "random_edges": random_edges(df, rng),
        "no_disease": drop_columns(df, ["disease"]),
        "no_symptom": drop_columns(df, ["symptom_terms"]),
        "no_visual_terms": drop_columns(df, ["color_terms", "lesion_shape", "distribution"]),
        "no_crop_pathogen": drop_columns(df, ["crop", "pathogen_type"]),
        "noise10": noise10(df, rng),
    }

    summary = []
    for name, variant_df in variants.items():
        summary.append(write_variant(name, variant_df, out_dir, class_names))
    summary_path = out_dir / "variant_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(summary).to_csv(out_dir / "variant_summary.csv", index=False)
    print(f"Wrote {len(summary)} variants to {out_dir}")


if __name__ == "__main__":
    main()
