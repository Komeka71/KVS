"""Minimal Flask web UI for Nebula — upload any receipt image or PDF and get verified JSON."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from nebula.extractors import supported_extensions
from nebula.pipeline import process_file

DATASET_IMG = ROOT / "dataset" / "test" / "img"
DATASET_PDF = ROOT / "dataset" / "test" / "pdf"
DATASET_FEE = ROOT / "dataset" / "fee"
REPORT_PATH = ROOT / "outputs" / "evaluation_report.json"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB


def _list_samples() -> dict[str, list[str]]:
    imgs = sorted(p.name for p in DATASET_IMG.iterdir() if p.is_file()) if DATASET_IMG.exists() else []
    pdfs = sorted(p.name for p in DATASET_PDF.iterdir() if p.is_file()) if DATASET_PDF.exists() else []
    fees = (
        sorted(
            (p.name for p in DATASET_FEE.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"),
            key=lambda n: int(Path(n).stem.split("_")[1]) if "_" in n and Path(n).stem.split("_")[1].isdigit() else 999,
        )
        if DATASET_FEE.exists()
        else []
    )
    return {"img": imgs, "pdf": pdfs, "fee": fees}


def _truthy(val: str | None, default: bool = True) -> bool:
    if val is None:
        return default
    return val.lower() not in ("0", "false", "no", "off")


@app.get("/")
def index():
    return render_template("index.html", extensions=sorted(supported_extensions()))


@app.get("/api/samples")
def api_samples():
    return jsonify(_list_samples())


@app.get("/api/report")
def api_report():
    if not REPORT_PATH.exists():
        return jsonify({"available": False})
    return jsonify({"available": True, "report": json.loads(REPORT_PATH.read_text(encoding="utf-8"))})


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
        result = process_file(tmp_path, use_preprocessing=use_preprocessing, multi_pass=multi_pass)
        result["file"] = safe_name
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
    if kind not in ("img", "pdf", "fee") or not name:
        return jsonify({"error": "Provide kind ('img', 'pdf', or 'fee') and name."}), 400

    base = DATASET_IMG if kind == "img" else (DATASET_PDF if kind == "pdf" else DATASET_FEE)
    target = (base / name).resolve()
    if target.parent != base.resolve() or not target.is_file():
        return jsonify({"error": f"Sample not found: {kind}/{name}"}), 404

    use_preprocessing = bool(body.get("use_preprocessing", True))
    multi_pass = bool(body.get("multi_pass", True))
    try:
        result = process_file(target, use_preprocessing=use_preprocessing, multi_pass=multi_pass)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc), "error_type": type(exc).__name__}), 422


if __name__ == "__main__":
    # Pre-warm ONNX RapidOCR session once so the first web request avoids cold-start delay.
    from nebula.ocr import _get_ocr
    _get_ocr()
    app.run(host="127.0.0.1", port=5000, debug=False)
