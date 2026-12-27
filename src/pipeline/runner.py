"""Pipeline runner: connects ingestion -> adaptive preprocessing -> OCR -> extraction -> math check.

Keeps the exact latest Week 1 output format (commit 37c7366) and adds simple speedups:
1. Shared RapidOCR model (loaded once in rapid_engine.py).
2. In-memory cache so the same image is never OCR'd twice in one session
   (even between previews, OCR box drawing, sample output, and evaluation!).
3. Optional streaming generator + ThreadPoolExecutor for batches.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Iterator

from src.extraction.document_router import get_extractor
from src.ingestion.image_handler import IMAGE_EXTS, load_image
from src.ingestion.pdf_handler import PDF_EXTS, PDFHandler
from src.ingestion.registry import SUPPORTED_EXTS, get_handler
from src.ocr.rapid_engine import run_ocr
from src.preprocessing.adaptive import preprocess_image

OUTPUT_DIR = Path("outputs")

# Cache maps (resolved_path, mtime_ns, use_preprocessing, auto_deskew, hard_fallback)
# -> (result_dict, lines, row_meta, ocr_work_image)
_RESULT_CACHE: dict[tuple[str, int, bool, bool, bool], tuple] = {}
_CACHE_LOCK = threading.Lock()


def clear_cache() -> None:
    """Clear the in-memory OCR cache."""
    with _CACHE_LOCK:
        _RESULT_CACHE.clear()


def _process_pdf(
    path: Path, use_preprocessing: bool, auto_deskew: bool, hard_fallback: bool
) -> tuple:
    """Basic PDF support (digital text pages skip OCR; scanned pages run OCR)."""
    handler = PDFHandler()
    doc = handler.load(path)
    all_lines: list[str] = []
    all_meta: list[dict] = []
    confs: list[float] = []
    last_img = None

    rendered = None
    for page in doc.pages:
        if page.source_type == "pdf_digital" and page.embedded_text:
            page_lines = [ln.strip() for ln in page.embedded_text.splitlines() if ln.strip()]
            all_lines.extend(page_lines)
            all_meta.extend({"text": ln, "confidence": 1.0, "boxes": []} for ln in page_lines)
            confs.append(1.0)
        else:
            if rendered is None:
                rendered = dict(handler.iter_rendered_pages(path))
            img = rendered[page.page_num]
            if use_preprocessing:
                img = preprocess_image(img)
            page_lines, page_conf, page_meta, page_img = run_ocr(
                img,
                auto_deskew=auto_deskew,
                hard_fallback=hard_fallback,
                return_image=True,
            )
            all_lines.extend(page_lines)
            all_meta.extend(page_meta)
            confs.append(page_conf)
            last_img = page_img

    avg_conf = round(sum(confs) / len(confs), 3) if confs else 0.0
    extractor = get_extractor("receipt")
    fields, field_conf, evidence, math_status = extractor.extract(all_lines, all_meta)
    result = {
        "file": path.name,
        "preprocessed": use_preprocessing,
        "avg_ocr_confidence": avg_conf,
        "num_lines": len(all_lines),
        "math_check": math_status,
        "fields": fields,
        "field_confidence": field_conf,
        "evidence": evidence,
    }
    return result, all_lines, all_meta, last_img


def process_receipt_detailed(
    path: str | Path,
    use_preprocessing: bool = True,
    auto_deskew: bool | None = None,
    hard_fallback: bool | None = None,
    use_cache: bool = True,
) -> tuple:
    """Run the full pipeline and return (result_dict, ocr_lines, row_meta, ocr_image)."""
    p = Path(path)
    get_handler(p)

    if auto_deskew is None:
        auto_deskew = use_preprocessing
    if hard_fallback is None:
        hard_fallback = use_preprocessing

    cache_key = (
        str(p.resolve()),
        p.stat().st_mtime_ns,
        bool(use_preprocessing),
        bool(auto_deskew),
        bool(hard_fallback),
    )
    if use_cache:
        with _CACHE_LOCK:
            cached = _RESULT_CACHE.get(cache_key)
        if cached is not None:
            return cached

    suffix = p.suffix.lower()
    if suffix in IMAGE_EXTS:
        img = load_image(p)
        if use_preprocessing:
            img = preprocess_image(img)
        lines, conf, row_meta, ocr_img = run_ocr(
            img,
            auto_deskew=auto_deskew,
            hard_fallback=hard_fallback,
            return_image=True,
        )
        extractor = get_extractor("receipt")
        fields, field_conf, evidence, math_status = extractor.extract(lines, row_meta)
        result = {
            "file": p.name,
            "preprocessed": use_preprocessing,
            "avg_ocr_confidence": conf,
            "num_lines": len(lines),
            "math_check": math_status,
            "fields": fields,
            "field_confidence": field_conf,
            "evidence": evidence,
        }
        payload = (result, lines, row_meta, ocr_img)
    elif suffix in PDF_EXTS:
        payload = _process_pdf(
            p,
            use_preprocessing=use_preprocessing,
            auto_deskew=auto_deskew,
            hard_fallback=hard_fallback,
        )
    else:
        raise ValueError(f"Unsupported file type: {p.suffix}")

    if use_cache:
        with _CACHE_LOCK:
            _RESULT_CACHE[cache_key] = payload
    return payload


def process_receipt(
    path: str | Path,
    use_preprocessing: bool = True,
    auto_deskew: bool | None = None,
    hard_fallback: bool | None = None,
    use_cache: bool = True,
) -> dict:
    """Same interface and JSON output as latest Week 1 process_receipt()."""
    result, _, _, _ = process_receipt_detailed(
        path,
        use_preprocessing=use_preprocessing,
        auto_deskew=auto_deskew,
        hard_fallback=hard_fallback,
        use_cache=use_cache,
    )
    return result


def stream_receipts(
    paths: Iterable[str | Path],
    use_preprocessing: bool = True,
    max_workers: int = 1,
    use_cache: bool = True,
) -> Iterator[dict]:
    """Yield one result at a time as each file finishes."""
    file_list = [Path(p) for p in paths]
    if max_workers <= 1 or len(file_list) <= 1:
        for p in file_list:
            yield process_receipt(p, use_preprocessing=use_preprocessing, use_cache=use_cache)
        return

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for result in pool.map(
            lambda p: process_receipt(p, use_preprocessing=use_preprocessing, use_cache=use_cache),
            file_list,
        ):
            yield result


def process_batch(
    paths: Iterable[str | Path],
    use_preprocessing: bool = True,
    max_workers: int = 1,
    use_cache: bool = True,
) -> list[dict]:
    """Process multiple files and return results in the same order."""
    return list(
        stream_receipts(
            paths,
            use_preprocessing=use_preprocessing,
            max_workers=max_workers,
            use_cache=use_cache,
        )
    )


def save_json(data, filename: str, output_dir: str | Path = OUTPUT_DIR) -> Path:
    """Save pipeline output as pretty-printed JSON."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / filename
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Saved {out}")
    return out


def list_supported_files(folder: str | Path) -> list[Path]:
    """Return sorted image/PDF files inside a folder."""
    folder_path = Path(folder)
    return sorted(p for p in folder_path.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS)
