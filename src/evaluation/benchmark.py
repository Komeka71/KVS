"""Evaluate pipeline predictions against labelled JSON — exact same logic as latest Week 1."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import FIELDS, count_items, is_match
from src.pipeline.runner import process_batch


def evaluate(
    use_preprocessing: bool,
    files: list[Path],
    labels: dict | None = None,
    max_workers: int = 1,
) -> tuple[dict, pd.DataFrame, list[dict]]:
    preds = process_batch(files, use_preprocessing=use_preprocessing, max_workers=max_workers)
    summary = {
        "mode": "OpenCV Preprocessed" if use_preprocessing else "Baseline (Raw)",
        "avg_conf": round(float(np.mean([r["avg_ocr_confidence"] for r in preds])), 3) if preds else 0.0,
        "total_items": sum(len(r["fields"]["items"]) for r in preds),
        **{f"{f}_found": f"{sum(r['fields'][f] is not None for r in preds)}/{len(preds)}" for f in FIELDS},
    }
    rows = []
    if labels:
        correct = {f: 0 for f in FIELDS}
        scored = items_ok = items_total = 0
        for r in preds:
            truth = labels.get(r["file"])
            if not truth:
                continue
            row = {"file": r["file"], "math_check": r["math_check"]}
            for f in FIELDS:
                if f not in truth:
                    row[f"{f}_ok"], row[f"{f}_pred"], row[f"{f}_true"] = None, r["fields"][f], None
                    continue
                ok = is_match(f, r["fields"][f], truth[f])
                correct[f] += int(ok)
                scored += 1
                row[f"{f}_ok"], row[f"{f}_pred"], row[f"{f}_true"] = ok, r["fields"][f], truth[f]
            rows.append(row)
            items_ok += count_items(r["fields"]["items"], truth["items"])
            items_total += len(truth["items"])
        if rows and scored:
            summary["accuracy_%"] = round(sum(correct.values()) / scored * 100, 1)
            summary["items_correct"] = f"{items_ok}/{items_total}"
    return summary, pd.DataFrame(rows), preds
