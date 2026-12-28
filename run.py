"""CLI entry point: streams partial enriched results concurrently as each file finishes."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from nebula.evaluate import evaluate_results
from nebula.extractors import supported_extensions
from nebula.pipeline import stream_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Nebula Week 2 — Modular Intelligence & Verification Engine")
    parser.add_argument("--input", default="dataset/test", help="File or directory to process")
    parser.add_argument("--labels", default="labels/test_labels.json", help="Ground-truth labels JSON for receipts")
    parser.add_argument("--workers", type=int, default=3, help="Concurrent worker threads")
    parser.add_argument("--compare-raw", action="store_true", help="Also run Baseline (Raw) evaluation for comparison")
    parser.add_argument("--no-multi-pass", action="store_true", help="Disable second pass (faster, no cross-attempt conflict check)")
    parser.add_argument("--no-cache", action="store_true", help="Disable in-memory result cache")
    args = parser.parse_args()

    target = Path(args.input)
    if target.is_file():
        files = [target]
    elif target.is_dir():
        exts = supported_extensions()
        files = sorted(p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    else:
        print(f"ERROR: input not found: {target}", file=sys.stderr)
        sys.exit(1)

    outputs_dir = ROOT / "outputs"
    outputs_dir.mkdir(exist_ok=True)
    stream_path = outputs_dir / "results_stream.jsonl"

    print(f"Streaming {len(files)} files with {args.workers} workers (supported: {sorted(supported_extensions())})...\n")
    results = []
    for i, res in enumerate(
        stream_batch(
            files,
            use_preprocessing=True,
            multi_pass=not args.no_multi_pass,
            use_cache=not args.no_cache,
            max_workers=args.workers,
            jsonl_out=stream_path,
        ),
        start=1,
    ):
        results.append(res)
        if res.get("status") == "ERROR":
            print(f"  [{i:2d}/{len(files)}] ERROR  {res['file']}: {res['error_type']} -> {res['error']}", flush=True)
        else:
            vstat = res["validation"]["status"]
            n_conf = len(res["conflicts"])
            prep = ",".join(res["preprocessing_applied"][:3])
            print(
                f"  [{i:2d}/{len(files)}] {vstat:7s} {res['input_type']:13s} {res['file'][:38]:38s} "
                f"| {res['elapsed_ms']:6.0f}ms | conflicts={n_conf} | prep=[{prep}]",
                flush=True,
            )

    results.sort(key=lambda r: r["file"])
    enriched_path = outputs_dir / "enriched_results.json"
    enriched_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved enriched output -> {enriched_path}")
    print(f"Saved streaming JSONL -> {stream_path}")

    labels_path = Path(args.labels)
    if labels_path.exists():
        summary = evaluate_results(results, labels_path, label_name="adaptive_preprocessed")
        print("\n=== ADAPTIVE PREPROCESSED EVALUATION ===")
        print(json.dumps({k: v for k, v in summary.items() if k != "high_conf_errors_sample"}, indent=2))
        eval_report = {"adaptive": summary}

        if args.compare_raw:
            img_files = [f for f in files if f.suffix.lower() != ".pdf"]
            raw_results = list(stream_batch(img_files, use_preprocessing=False, multi_pass=False, max_workers=args.workers))
            raw_summary = evaluate_results(raw_results, labels_path, label_name="baseline_raw")
            print("\n=== BASELINE (RAW) EVALUATION ===")
            print(json.dumps({k: v for k, v in raw_summary.items() if k != "high_conf_errors_sample"}, indent=2))
            eval_report["baseline_raw"] = raw_summary

        pdf_labels_path = Path("labels/pdf_labels.json")
        if pdf_labels_path.exists():
            from nebula.evaluate import evaluate_pdf_results
            pdf_summary = evaluate_pdf_results(results, pdf_labels_path)
            print("\n=== PDF NOTICE EVALUATION ===")
            print(json.dumps(pdf_summary, indent=2))
            eval_report["pdf"] = pdf_summary

        fee_labels_path = Path("labels/fee_labels.json")
        if fee_labels_path.exists():
            from nebula.evaluate import evaluate_fee_results
            fee_summary = evaluate_fee_results(results, fee_labels_path)
            if fee_summary["docs_scored"] > 0:
                print("\n=== PDF FEE RECEIPT EVALUATION ===")
                print(json.dumps(fee_summary, indent=2))
                eval_report["fee_pdf"] = fee_summary

        (outputs_dir / "evaluation_report.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation report -> {outputs_dir / 'evaluation_report.json'}")


if __name__ == "__main__":
    main()
