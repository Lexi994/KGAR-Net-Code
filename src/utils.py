from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score


ATTRIBUTE_COLUMNS = [
    "crop",
    "disease",
    "pathogen_type",
    "symptom_terms",
    "color_terms",
    "lesion_shape",
    "distribution",
]


@dataclass
class KnowledgeData:
    attribute_matrix: torch.Tensor
    vocab: list[str]
    edge_index: torch.Tensor
    matched_count: int
    missing_classes: list[str]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _split_terms(value) -> list[str]:
    if pd.isna(value):
        return []
    raw = str(value).strip()
    if not raw:
        return []
    terms = []
    for part in raw.replace("|", ";").split(";"):
        term = part.strip().lower()
        if term:
            terms.append("_".join(term.split()))
    return terms


def _row_terms(row: pd.Series) -> list[str]:
    terms: list[str] = []
    for col in ATTRIBUTE_COLUMNS:
        if col not in row:
            continue
        for term in _split_terms(row[col]):
            terms.append(f"{col}:{term}")
    return terms


def load_knowledge_table(csv_path: str | Path, class_names: list[str]) -> KnowledgeData:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Knowledge CSV does not exist: {csv_path}")

    df = pd.read_csv(csv_path).fillna("")
    if "class_name" not in df.columns:
        raise ValueError("Knowledge CSV must contain a class_name column.")

    row_by_class = {str(row["class_name"]): row for _, row in df.iterrows()}
    unknown_row = row_by_class.get("Unknown___class")

    vocab_set: set[str] = set()
    per_class_terms: list[list[str]] = []
    missing_classes: list[str] = []
    matched_count = 0

    for class_name in class_names:
        row = row_by_class.get(class_name)
        if row is None:
            missing_classes.append(class_name)
            row = unknown_row
        else:
            matched_count += 1

        terms = _row_terms(row) if row is not None else []
        per_class_terms.append(terms)
        vocab_set.update(terms)

    if not vocab_set:
        vocab_set.add("unknown:unknown")

    vocab = sorted(vocab_set)
    index = {term: i for i, term in enumerate(vocab)}
    matrix = torch.zeros((len(class_names), len(vocab)), dtype=torch.float32)
    for row_idx, terms in enumerate(per_class_terms):
        for term in terms:
            if term in index:
                matrix[row_idx, index[term]] = 1.0

    class_to_index = {name: i for i, name in enumerate(class_names)}
    edges: list[tuple[int, int]] = []
    if "confusable_classes" in df.columns:
        for class_name in class_names:
            row = row_by_class.get(class_name)
            if row is None:
                continue
            source = class_to_index[class_name]
            for target_name in _split_terms(row.get("confusable_classes", "")):
                restored = target_name
                for candidate in class_names:
                    if candidate.lower() == target_name or candidate.lower().replace(" ", "_") == target_name:
                        restored = candidate
                        break
                if restored in class_to_index:
                    target = class_to_index[restored]
                    edges.append((source, target))
                    edges.append((target, source))

    if edges:
        edge_index = torch.tensor(sorted(set(edges)), dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    return KnowledgeData(
        attribute_matrix=matrix,
        vocab=vocab,
        edge_index=edge_index,
        matched_count=matched_count,
        missing_classes=missing_classes,
    )


def single_label_metrics(y_true, y_pred, class_names: list[str]):
    labels = list(range(len(class_names)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=class_names,
            zero_division=0,
            output_dict=True,
        ),
    }


def multilabel_metrics(y_true, y_pred):
    return {
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "samples_f1": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
    }

