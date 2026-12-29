"""Minimal Flask web UI for KVS — upload any receipt image or PDF and get verified JSON."""

from __future__ import annotations

import base64
import json
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from nebula.evaluate import FEE_FIELDS, RECEIPT_FIELDS, evaluate_fee_results, evaluate_results, is_match
from nebula.extractors import supported_extensions
from nebula.extractors.pdf_extractor import _render_pymupdf_page, pymupdf
from nebula.ocr import draw_ocr_boxes
from nebula.pipeline import process_file

DATASET_IMG = ROOT / "dataset" / "test" / "img"
DATASET_PDF = ROOT / "dataset" / "test" / "pdf"
REPORT_PATH = ROOT / "outputs" / "evaluation_report.json"
ENRICHED_PATH = ROOT / "outputs" / "enriched_results.json"
IMG_LABELS_PATH = ROOT / "labels" / "test_labels.json"
FEE_LABELS_PATH = ROOT / "labels" / "fee_labels.json"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB


def _encode_jpeg_data_uri(img_rgb_or_bgr: np.ndarray, *, is_rgb: bool = False, max_dim: int = 1100) -> str:
    h, w = img_rgb_or_bgr.shape[:2]
    work = img_rgb_or_bgr
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        work = cv2.resize(work, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if work.ndim == 2:
        bgr = cv2.cvtColor(work, cv2.COLOR_GRAY2BGR)
    elif is_rgb:
        bgr = cv2.cvtColor(work, cv2.COLOR_RGB2BGR)
    else:
        bgr = work
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _render_pdf_first_page(path: Path, dpi: int = 140) -> np.ndarray | None:
    if pymupdf is None:
        return None
    doc = pymupdf.open(str(path))
    try:
        if doc.page_count == 0:
            return None
        return _render_pymupdf_page(doc[0], dpi=dpi)
    finally:
        doc.close()


def _build_visuals(path: Path, visual_out: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Build compact JPEG data-URI previews with OCR boxes for raw and preprocessed passes."""
    is_pdf = path.suffix.lower() == ".pdf"
    raw_img = visual_out.get("raw_img")
    raw_lines = visual_out.get("raw_lines") or []
    prep_img = visual_out.get("prep_img")
    prep_lines = visual_out.get("prep_lines") or []

    # For embedded PDFs (no OCR ran), show page 1 cleanly so the user still sees the document.
    if raw_img is None and prep_img is None and is_pdf:
        rendered = _render_pdf_first_page(path, dpi=150)
        if rendered is not None:
            uri = _encode_jpeg_data_uri(rendered, is_rgb=False)
            return {
                "raw_boxed": uri,
                "prep_boxed": None,
                "raw_box_count": 0,
                "prep_box_count": 0,
                "raw_note": "Embedded PDF text (no OCR needed)",
                "prep_note": "Not applicable for embedded text PDFs",
                "embedded_pdf": True,
            }

    out: dict[str, Any] = {
        "raw_boxed": None,
        "prep_boxed": None,
        "raw_box_count": 0,
        "prep_box_count": 0,
        "raw_note": "Multi-pass disabled (raw pass skipped)",
        "prep_note": "Adaptive preprocessing disabled",
        "embedded_pdf": False,
    }
    if raw_img is not None:
        boxed = draw_ocr_boxes(raw_img, raw_lines)
        out["raw_boxed"] = _encode_jpeg_data_uri(boxed, is_rgb=True)
        out["raw_box_count"] = sum(len(tl.boxes) for tl in raw_lines)
        notes = visual_out.get("raw_notes") or ["none"]
        out["raw_note"] = f"Pass: raw ({', '.join(notes)})"
    if prep_img is not None:
        boxed = draw_ocr_boxes(prep_img, prep_lines)
        out["prep_boxed"] = _encode_jpeg_data_uri(boxed, is_rgb=True)
        out["prep_box_count"] = sum(len(tl.boxes) for tl in prep_lines)
        notes = visual_out.get("prep_notes") or result.get("preprocessing_applied") or ["none"]
        out["prep_note"] = f"Pass: adaptive ({', '.join(notes)})"
    return out


def _list_samples() -> dict[str, list[str]]:
    imgs = sorted(p.name for p in DATASET_IMG.iterdir() if p.is_file()) if DATASET_IMG.exists() else []
    pdfs = (
        sorted(
            (p.name for p in DATASET_PDF.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"),
            key=lambda n: int(Path(n).stem.split("_")[1]) if "_" in n and Path(n).stem.split("_")[1].isdigit() else 999,
        )
        if DATASET_PDF.exists()
        else []
    )
    return {"img": imgs, "pdf": pdfs}


def _truthy(val: str | None, default: bool = True) -> bool:
    if val is None:
        return default
    return val.lower() not in ("0", "false", "no", "off")


@app.get("/")
def index():
    return render_template("index.html", extensions=sorted(supported_extensions()))


@app.get("/model")
@app.get("/metrics")
def metrics_page():
    return render_template("metrics.html")


def _compute_metrics_payload() -> dict[str, Any]:
    if not ENRICHED_PATH.exists():
        return {"available": False}
    enriched = json.loads(ENRICHED_PATH.read_text(encoding="utf-8"))
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8")) if REPORT_PATH.exists() else {}
    img_labels = json.loads(IMG_LABELS_PATH.read_text(encoding="utf-8")) if IMG_LABELS_PATH.exists() else {}
    fee_labels = json.loads(FEE_LABELS_PATH.read_text(encoding="utf-8")) if FEE_LABELS_PATH.exists() else {}

    imgs = [r for r in enriched if r.get("input_type") == "receipt_image"]
    pdfs = [r for r in enriched if r.get("input_type") == "pdf_document"]

    img_eval = evaluate_results(imgs, IMG_LABELS_PATH, "adaptive_preprocessed") if img_labels else {}
    pdf_eval = evaluate_fee_results(pdfs, FEE_LABELS_PATH) if fee_labels else {}

    img_pf: list[dict[str, Any]] = []
    if img_labels:
        for f in RECEIPT_FIELDS:
            ok = tot = 0
            for r in imgs:
                t = img_labels.get(r["file"], {})
                if f in t:
                    tot += 1
                    ok += int(is_match(f, r["fields"].get(f), t[f]))
            img_pf.append({"field": f, "correct": ok, "total": tot, "pct": round(ok / tot * 100, 1) if tot else 0.0})
        img_pf.sort(key=lambda x: x["pct"], reverse=True)

    pdf_pf: list[dict[str, Any]] = []
    for f, s in (pdf_eval.get("per_field") or {}).items():
        ok, tot = map(int, s.split("/"))
        pdf_pf.append({"field": f, "correct": ok, "total": tot, "pct": round(ok / tot * 100, 1) if tot else 0.0})
    pdf_pf.sort(key=lambda x: x["pct"], reverse=True)

    def _conf_stats(records: list[dict[str, Any]], labels: dict[str, Any], fields: list[str] | set[str]) -> dict[str, Any]:
        ov = [r["overall_confidence"] for r in records if isinstance(r.get("overall_confidence"), (int, float))]
        sr = [r["avg_source_confidence"] for r in records if isinstance(r.get("avg_source_confidence"), (int, float))]
        ok_c: list[float] = []
        bad_c: list[float] = []
        hi_ok = hi_bad = med_ok = med_bad = low_ok = low_bad = 0
        for r in records:
            t = labels.get(r["file"])
            if not t:
                continue
            for f in fields:
                if f not in t:
                    continue
                pv, tv = r["fields"].get(f), t[f]
                if f in ("total_amount", "fee_sum"):
                    ok = (pv is None and tv is None) or (pv is not None and tv is not None and abs(float(pv) - float(tv)) <= 1.0)
                else:
                    ok = is_match(f, pv, tv)
                c = (r.get("confidence") or {}).get(f)
                if not isinstance(c, (int, float)):
                    continue
                (ok_c if ok else bad_c).append(float(c))
                if c >= 0.80:
                    hi_ok += int(ok)
                    hi_bad += int(not ok)
                elif c >= 0.60:
                    med_ok += int(ok)
                    med_bad += int(not ok)
                else:
                    low_ok += int(ok)
                    low_bad += int(not ok)
        return {
            "avg_overall": round(statistics.mean(ov), 3) if ov else 0.0,
            "avg_ocr": round(statistics.mean(sr), 3) if sr else 0.0,
            "on_correct": round(statistics.mean(ok_c), 3) if ok_c else 0.0,
            "on_wrong": round(statistics.mean(bad_c), 3) if bad_c else 0.0,
            "buckets": [
                {"label": "High (>= 0.80)", "correct": hi_ok, "total": hi_ok + hi_bad, "pct": round(hi_ok / (hi_ok + hi_bad) * 100, 1) if (hi_ok + hi_bad) else 0.0},
                {"label": "Medium (0.60-0.79)", "correct": med_ok, "total": med_ok + med_bad, "pct": round(med_ok / (med_ok + med_bad) * 100, 1) if (med_ok + med_bad) else 0.0},
                {"label": "Low (< 0.60)", "correct": low_ok, "total": low_ok + low_bad, "pct": round(low_ok / (low_ok + low_bad) * 100, 1) if (low_ok + low_bad) else 0.0},
            ],
        }

    img_ms = [float(r.get("elapsed_ms") or 0) for r in imgs]
    pdf_ms = [float(r.get("elapsed_ms") or 0) for r in pdfs]
    i_ok, i_tot = map(int, img_eval.get("fields_correct", "0/0").split("/"))
    p_ok, p_tot = map(int, pdf_eval.get("fields_correct", "0/0").split("/"))
    combined_val = {"PASSED": 0, "WARNING": 0, "FAILED": 0}
    for r in enriched:
        st = (r.get("validation") or {}).get("status")
        if st in combined_val:
            combined_val[st] += 1

    hc_errors = list(img_eval.get("high_conf_errors_sample") or []) + list(pdf_eval.get("high_conf_errors_sample") or [])

    return {
        "available": True,
        "counts": {"total": len(enriched), "images": len(imgs), "pdfs": len(pdfs)},
        "combined": {
            "correct": i_ok + p_ok,
            "total": i_tot + p_tot,
            "pct": round((i_ok + p_ok) / (i_tot + p_tot) * 100, 1) if (i_tot + p_tot) else 0.0,
            "validation": combined_val,
            "confidence": _conf_stats(enriched, {**img_labels, **fee_labels}, set(RECEIPT_FIELDS) | set(FEE_FIELDS)),
        },
        "images": {
            "eval": {k: v for k, v in img_eval.items() if k != "high_conf_errors_sample"},
            "per_field": img_pf,
            "confidence": _conf_stats(imgs, img_labels, RECEIPT_FIELDS),
            "timing": {
                "avg_ms": round(statistics.mean(img_ms)) if img_ms else 0,
                "median_ms": round(statistics.median(img_ms)) if img_ms else 0,
            },
        },
        "pdfs": {
            "eval": {k: v for k, v in pdf_eval.items() if k not in ("high_conf_errors_sample", "mismatches_sample")},
            "per_field": pdf_pf,
            "confidence": _conf_stats(pdfs, fee_labels, FEE_FIELDS),
            "timing": {
                "avg_ms": round(statistics.mean(pdf_ms)) if pdf_ms else 0,
                "median_ms": round(statistics.median(pdf_ms)) if pdf_ms else 0,
            },
        },
        "baseline_raw": report.get("baseline_raw") or None,
        "high_conf_errors": hc_errors,
    }


@app.get("/api/metrics")
def api_metrics():
    return jsonify(_compute_metrics_payload())


@app.get("/api/samples")
def api_samples():
    return jsonify(_list_samples())


@app.get("/api/report")
def api_report():
    if not REPORT_PATH.exists():
        return jsonify({"available": False})
    return jsonify({"available": True, "report": json.loads(REPORT_PATH.read_text(encoding="utf-8"))})


_SAMPLE_VISUAL_CACHE: dict[tuple[str, int, bool, bool], dict[str, Any]] = {}


@app.get("/api/sample-preview/<kind>/<name>")
def api_sample_preview(kind: str, name: str):
    """Serve an instant preview of any sample image or page 1 of a sample PDF."""
    safe = secure_filename(name)
    if kind not in ("img", "pdf") or not safe:
        return jsonify({"error": "Invalid sample reference."}), 400
    base = DATASET_IMG if kind == "img" else DATASET_PDF
    target = (base / safe).resolve()
    if target.parent != base.resolve() or not target.is_file():
        return jsonify({"error": f"Sample not found: {kind}/{safe}"}), 404
    if kind == "img":
        return send_from_directory(str(base), safe)
    rendered = _render_pdf_first_page(target, dpi=140)
    if rendered is None:
        return jsonify({"error": "Could not render PDF preview."}), 422
    ok, buf = cv2.imencode(".png", rendered)
    if not ok:
        return jsonify({"error": "Could not encode PDF preview."}), 500
    return Response(buf.tobytes(), mimetype="image/png")


@app.post("/api/extract")
def api_extract():
    uploaded = request.files.get("file")
    if not uploaded or not uploaded.filename:
        return jsonify({"error": "No file uploaded."}), 400

    safe_name = secure_filename(uploaded.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in supported_extensions():
        return jsonify({"error": f"Unsupported file type: {ext or 'unknown'}. Allowed: {sorted(supported_extensions())}"}), 400

    use_preprocessing = _truthy(request.form.get("use_preprocessing"), True)
    multi_pass = _truthy(request.form.get("multi_pass"), True)

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        uploaded.save(tmp_path)

    try:
        visual_out: dict[str, Any] = {}
        result = process_file(
            tmp_path,
            use_preprocessing=use_preprocessing,
            multi_pass=multi_pass,
            use_cache=False,
            visual_out=visual_out,
        )
        result["file"] = safe_name
        result["visuals"] = _build_visuals(tmp_path, visual_out, result)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc), "error_type": type(exc).__name__}), 422
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/extract-sample")
def api_extract_sample():
    body = request.get_json(silent=True) or {}
    kind = str(body.get("kind", "")).strip()
    name = secure_filename(str(body.get("name", "")).strip())
    if kind not in ("img", "pdf") or not name:
        return jsonify({"error": "Provide kind ('img' or 'pdf') and name."}), 400

    base = DATASET_IMG if kind == "img" else DATASET_PDF
    target = (base / name).resolve()
    if target.parent != base.resolve() or not target.is_file():
        return jsonify({"error": f"Sample not found: {kind}/{name}"}), 404

    use_preprocessing = bool(body.get("use_preprocessing", True))
    multi_pass = bool(body.get("multi_pass", True))
    cache_key = (str(target), target.stat().st_mtime_ns, use_preprocessing, multi_pass)
    try:
        if cache_key in _SAMPLE_VISUAL_CACHE:
            return jsonify(_SAMPLE_VISUAL_CACHE[cache_key])
        visual_out: dict[str, Any] = {}
        result = process_file(
            target,
            use_preprocessing=use_preprocessing,
            multi_pass=multi_pass,
            use_cache=False,
            visual_out=visual_out,
        )
        result["visuals"] = _build_visuals(target, visual_out, result)
        _SAMPLE_VISUAL_CACHE[cache_key] = result
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc), "error_type": type(exc).__name__}), 422


if __name__ == "__main__":
    # Pre-warm ONNX RapidOCR session once so the first web request avoids cold-start delay.
    from nebula.ocr import _get_ocr
    _get_ocr()
    app.run(host="127.0.0.1", port=5000, debug=False)
