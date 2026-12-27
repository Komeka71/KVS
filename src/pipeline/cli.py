"""Beginner-friendly CLI to run OCR on ANY image, PDF, or folder.

Examples (run from inside the KVS folder):
    python -m src.pipeline.cli "C:/path/to/my_receipt.jpeg"
    python -m src.pipeline.cli "dataset/test/test_01.jpeg" --show-ocr
    python -m src.pipeline.cli "dataset/test/test_01.jpeg" --raw
    python -m src.pipeline.cli "dataset/test" --save test_predictions.json
    python -m src.pipeline.cli "dataset/test" --stream --workers 2
    python -m src.pipeline.cli "dataset/test" --eval labels/test_labels.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.evaluation.benchmark import evaluate
from src.pipeline.runner import (
    list_supported_files,
    process_receipt_detailed,
    save_json,
    stream_receipts,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Receipt OCR on any image, PDF, or folder.")
    parser.add_argument("target", help="Path to an image/PDF file or a folder of files.")
    parser.add_argument("--raw", action="store_true", help="Skip OpenCV preprocessing.")
    parser.add_argument("--show-ocr", action="store_true", help="Print the grouped OCR text lines.")
    parser.add_argument("--stream", action="store_true", help="Print each result as soon as it finishes.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker threads for folders (default: 1).")
    parser.add_argument("--save", metavar="FILENAME", help="Save JSON output to outputs/<FILENAME>.")
    parser.add_argument("--eval", metavar="LABELS_JSON", help="Compare folder output against a labels JSON file.")
    args = parser.parse_args()

    target = Path(args.target)
    use_preprocessing = not args.raw
    start = time.perf_counter()

    # Single file mode (works for ANY path, even outside dataset/test!)
    if target.is_file() or not target.exists():
        result, lines, _, _ = process_receipt_detailed(target, use_preprocessing=use_preprocessing)
        if args.show_ocr:
            print(f"=== OCR Lines ({len(lines)} lines, avg_conf={result['avg_ocr_confidence']}) ===")
            for i, line in enumerate(lines, start=1):
                print(f"{i:2d}: {line}")
            print()
        print("=== Extracted JSON ===")
        print(json.dumps(result, indent=2))
        if args.save:
            save_json([result], args.save)
        print(f"\nDone in {time.perf_counter() - start:.2f}s")
        return

    # Folder mode
    files = list_supported_files(target)
    if not files:
        print(f"No supported image/PDF files found in: {target}")
        return

    if args.eval:
        labels = json.loads(Path(args.eval).read_text(encoding="utf-8"))
        summary, _, preds = evaluate(
            use_preprocessing=use_preprocessing,
            files=files,
            labels=labels,
            max_workers=args.workers,
        )
        print(json.dumps(summary, indent=2))
        if args.save:
            save_json(preds, args.save)
        print(f"\nDone in {time.perf_counter() - start:.2f}s")
        return

    results = []
    for res in stream_receipts(files, use_preprocessing=use_preprocessing, max_workers=args.workers):
        results.append(res)
        if args.stream:
            print(json.dumps(res, indent=2))
            print("-" * 40)

    if not args.stream:
        print(json.dumps(results, indent=2))
    if args.save:
        save_json(results, args.save)
    print(f"\nProcessed {len(results)} file(s) in {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
