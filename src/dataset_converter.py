"""Convert WildReceipt JSONL annotations into per-image expected-output JSON files.

Reads ``dataset/train.txt`` and ``dataset/test.txt`` (without modifying the originals),
matches records strictly by image filename against ``dataset/train/`` and
``dataset/test/``, writes filtered JSONL subsets, converts each matched record to the
shared Week 1 receipt JSON schema (plus ``gt_boxes`` for the no-OCR oracle), tags each
image ``clean`` / ``noisy`` / ``difficult``, and exports a CSV hand-verification list.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .information_extractor import empty_receipt_schema
from .preprocessing.geometric_correction import to_grayscale
from .preprocessing.quality_assessment import assess_quality, validate_and_load_image

# WildReceipt class_list.txt value label IDs
LABEL_STORE_NAME = 1
LABEL_STORE_ADDR = 3
LABEL_TEL = 5
LABEL_DATE = 7
LABEL_TIME = 9
LABEL_ITEM_NAME = 11
LABEL_ITEM_QTY = 13
LABEL_ITEM_PRICE = 15
LABEL_SUBTOTAL = 17
LABEL_TAX = 19
LABEL_TIPS = 21
LABEL_TOTAL = 23


def poly_to_bbox(box: Sequence[float]) -> Tuple[int, int, int, int]:
    """Convert WildReceipt 8-coord polygon ``[x1,y1,...,x4,y4]`` to ``(x, y, w, h)``."""
    xs = [float(v) for v in box[0::2]]
    ys = [float(v) for v in box[1::2]]
    x0 = int(round(min(xs)))
    y0 = int(round(min(ys)))
    x1 = int(round(max(xs)))
    y1 = int(round(max(ys)))
    return x0, y0, max(1, x1 - x0), max(1, y1 - y0)


def _extract_items_from_annotations(anns: Sequence[Dict[str, Any]]) -> List[Dict[str, Optional[str]]]:
    """Pair WildReceipt item name (11), quantity (13), and price (15) boxes by row."""
    item_anns = []
    for ann in anns:
        lbl = int(ann.get("label", 0))
        txt = str(ann.get("text", "")).strip()
        if lbl in (LABEL_ITEM_NAME, LABEL_ITEM_QTY, LABEL_ITEM_PRICE) and txt:
            x, y, w, h = poly_to_bbox(ann["box"])
            item_anns.append({"label": lbl, "text": txt, "x": x, "y": y, "w": w, "h": h, "cy": y + h * 0.5})

    if not item_anns:
        return []

    heights = sorted(a["h"] for a in item_anns)
    median_h = heights[len(heights) // 2]
    y_tol = max(8.0, median_h * 0.7)

    item_anns.sort(key=lambda a: (a["cy"], a["x"]))
    rows: List[List[Dict[str, Any]]] = []
    row_cys: List[float] = []

    for ann in item_anns:
        if rows and abs(ann["cy"] - row_cys[-1]) <= y_tol:
            rows[-1].append(ann)
            n = len(rows[-1])
            row_cys[-1] = ((row_cys[-1] * (n - 1)) + ann["cy"]) / n
        else:
            rows.append([ann])
            row_cys.append(ann["cy"])

    items: List[Dict[str, Optional[str]]] = []
    for row in rows:
        row.sort(key=lambda a: a["x"])
        names = [a["text"] for a in row if a["label"] == LABEL_ITEM_NAME]
        qtys = [a["text"] for a in row if a["label"] == LABEL_ITEM_QTY]
        prices = [a["text"] for a in row if a["label"] == LABEL_ITEM_PRICE]
        if not names and not prices:
            continue
        items.append(
            {
                "name": " ".join(names) if names else None,
                "quantity": qtys[0] if qtys else None,
                "price": prices[-1] if prices else None,
            }
        )
    return items


def convert_wildreceipt_record(record: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Convert one WildReceipt JSON record into ``(expected_schema, gt_boxes)``."""
    anns = record.get("annotations", [])
    expected = empty_receipt_schema()

    by_label: Dict[int, List[Tuple[float, float, str]]] = {}
    gt_boxes: List[Dict[str, Any]] = []

    for ann in anns:
        txt = str(ann.get("text", "")).strip()
        if not txt:
            continue
        lbl = int(ann.get("label", 0))
        x, y, w, h = poly_to_bbox(ann["box"])
        gt_boxes.append({"text": txt, "x": x, "y": y, "w": w, "h": h, "label": lbl})
        by_label.setdefault(lbl, []).append((y + h * 0.5, float(x), txt))

    for vals in by_label.values():
        vals.sort(key=lambda t: (t[0], t[1]))

    if LABEL_STORE_NAME in by_label:
        expected["store_name"] = " ".join(t[2] for t in by_label[LABEL_STORE_NAME])
    if LABEL_STORE_ADDR in by_label:
        expected["store_address"] = ", ".join(t[2] for t in by_label[LABEL_STORE_ADDR])
    if LABEL_TEL in by_label:
        expected["phone"] = by_label[LABEL_TEL][0][2]
    if LABEL_DATE in by_label:
        expected["date"] = by_label[LABEL_DATE][0][2]
    if LABEL_TIME in by_label:
        expected["time"] = by_label[LABEL_TIME][0][2]
    if LABEL_SUBTOTAL in by_label:
        expected["subtotal"] = by_label[LABEL_SUBTOTAL][-1][2]
    if LABEL_TAX in by_label:
        expected["tax"] = by_label[LABEL_TAX][-1][2]
    if LABEL_TIPS in by_label:
        expected["tips"] = by_label[LABEL_TIPS][-1][2]
    if LABEL_TOTAL in by_label:
        expected["total"] = by_label[LABEL_TOTAL][-1][2]

    expected["items"] = _extract_items_from_annotations(anns)
    return expected, gt_boxes


def tag_image_quality(image_path: Path) -> Tuple[str, str]:
    """Return ``(tag, reason)`` where tag is ``clean``, ``noisy``, or ``difficult``."""
    val = validate_and_load_image(image_path)
    if not val.is_valid or val.image is None:
        return "difficult", "invalid_image"

    gray = to_grayscale(val.image)
    q = assess_quality(
        gray,
        color_image=val.image if val.image.ndim == 3 else None,
        file_size_bytes=val.file_size_bytes,
    )
    reasons = list(q.issues)
    if min(val.width, val.height) < 350:
        reasons.append("small_resolution")
    if q.is_blurry or q.is_dark or q.illumination_std >= 40.0 or min(val.width, val.height) < 350:
        return "difficult", ",".join(reasons) or "hard_image"
    if q.is_noisy or q.is_uneven_lighting or q.is_low_contrast:
        return "noisy", ",".join(reasons)
    return "clean", "none"


def build_dataset_outputs(dataset_root: str | Path = "dataset") -> Dict[str, Any]:
    """Filter WildReceipt JSONL files and write per-image JSONs, manifests, and verify CSV."""
    root = Path(dataset_root)
    train_dir = root / "train"
    test_dir = root / "test"

    # Build lookup from ALL lines across train.txt and test.txt (never modifying originals).
    record_lookup: Dict[str, Tuple[str, str, Dict[str, Any]]] = {}
    for txt_name in ("train.txt", "test.txt"):
        txt_path = root / txt_name
        if not txt_path.exists():
            continue
        with txt_path.open("r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                fname = Path(rec["file_name"]).name
                if fname not in record_lookup:
                    record_lookup[fname] = (txt_name, line, rec)

    summary: Dict[str, Any] = {"splits": {}}
    verify_rows: List[List[Any]] = []

    for split_name, img_dir in (("train", train_dir), ("test", test_dir)):
        images = sorted(p for p in img_dir.iterdir() if p.is_file())
        out_label_dir = root / "labels" / split_name
        out_label_dir.mkdir(parents=True, exist_ok=True)
        filtered_txt = root / f"{split_name}_filtered.txt"
        manifest: List[Dict[str, Any]] = []
        unlabeled: List[str] = []
        tag_counts: Dict[str, int] = {"clean": 0, "noisy": 0, "difficult": 0}
        filtered_lines: List[str] = []

        for img_path in images:
            tag, tag_reason = tag_image_quality(img_path)
            if img_path.name not in record_lookup:
                unlabeled.append(img_path.name)
                if split_name == "train":
                    verify_rows.append(
                        [split_name, img_path.name, tag, tag_reason, "MISSING_LABEL", "", "", "", "", ""]
                    )
                continue

            src_txt, raw_line, rec = record_lookup[img_path.name]
            filtered_lines.append(raw_line)
            expected, gt_boxes = convert_wildreceipt_record(rec)
            tag_counts[tag] = tag_counts.get(tag, 0) + 1

            label_path = out_label_dir / f"{img_path.stem}.json"
            payload = {
                "image_file": img_path.name,
                "split": split_name,
                "source_label_file": src_txt,
                "tag": tag,
                "tag_reason": tag_reason,
                "expected": expected,
                "gt_boxes": gt_boxes,
            }
            label_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            manifest.append(
                {
                    "image_path": str(img_path).replace("\\", "/"),
                    "ground_truth_path": str(label_path).replace("\\", "/"),
                    "tag": tag,
                }
            )
            if split_name == "train":
                verify_rows.append(
                    [
                        split_name,
                        img_path.name,
                        tag,
                        tag_reason,
                        src_txt,
                        expected["store_name"] or "",
                        expected["date"] or "",
                        len(expected["items"]),
                        expected["subtotal"] or "",
                        expected["total"] or "",
                    ]
                )

        filtered_txt.write_text("\n".join(filtered_lines) + ("\n" if filtered_lines else ""), encoding="utf-8")
        manifest_path = root / f"{split_name}_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        summary["splits"][split_name] = {
            "total_images": len(images),
            "labeled_images": len(manifest),
            "unlabeled_images": unlabeled,
            "tags": tag_counts,
            "filtered_txt": str(filtered_txt).replace("\\", "/"),
            "manifest": str(manifest_path).replace("\\", "/"),
        }

    # Export train-only hand-verification CSV (keeps test untouched during tuning).
    verify_csv = root / "hand_verify_train.csv"
    with verify_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "split",
                "image_file",
                "auto_tag",
                "tag_reason",
                "source_label_file",
                "store_name",
                "date",
                "num_items",
                "subtotal",
                "total",
            ]
        )
        writer.writerows(verify_rows)

    summary["hand_verify_csv"] = str(verify_csv).replace("\\", "/")
    return summary


if __name__ == "__main__":
    result = build_dataset_outputs("dataset")
    print(json.dumps(result, indent=2))

