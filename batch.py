"""Resumable, fault-tolerant batch runner for NEBULA (Week 3).

Usage:
    python batch.py dataset/batch_500/
    python batch.py dataset/batch_500/ --workers 4 --summary-out outputs/batch_500_summary.json
    python batch.py dataset/batch_500/ --retry-failed

Design:
  - Keeps batch status (QUEUED / DONE / FAILED) in a dedicated SQLite table
    ``batch_queue`` separate from the record's route (AUTO_ACCEPT / HUMAN_REVIEW).
  - Calls ``nebula.pipeline.process_record(path)`` if available (Person 1's API);
    otherwise wraps ``nebula.pipeline.process_file(path)`` with a minimal routing
    adapter so batch processing works standalone without modifying pipeline.py.
  - Deduplicates by SHA-256 content hash so running the same file twice (or exact
    copies under different names) never creates duplicate processed records.
    Empty 0-byte files are never treated as duplicates (each fails cleanly), and
    copies of a file whose primary processing FAILED are also marked FAILED rather
    than falsely recorded as DONE/DUPLICATE.
  - Uses a single SQLite writer on the main thread even when ``--workers > 1``.
  - Interrupting with Ctrl+C cancels queued futures immediately and leaves
    unfinished files QUEUED so the next run resumes only unfinished files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
DEFAULT_DB = ROOT / "outputs" / "nebula.db"
EMPTY_FILE_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
VALID_ROUTES = {"AUTO_ACCEPT", "HUMAN_REVIEW", "DUPLICATE"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _unwrap_value(val: Any) -> Any:
    return val.get("value") if isinstance(val, dict) and "value" in val else val


def _is_missing(val: Any) -> bool:
    unwrapped = _unwrap_value(val)
    return unwrapped is None or (isinstance(unwrapped, str) and not unwrapped.strip())


# ---------------------------------------------------------------------------
# Record processor adapter (uses Person 1's process_record when available)
# ---------------------------------------------------------------------------
def _fallback_route(record: dict[str, Any]) -> tuple[str, list[str]]:
    """Minimal routing adapter used until Person 1's routing module is merged."""
    reasons: list[str] = []
    validation = record.get("validation") or {}
    failed_rules = set(validation.get("failed_rules") or [])
    for rule in validation.get("failed_rules") or []:
        reasons.append(f"rule_failed: {rule}")
    for warn in validation.get("warnings") or []:
        if str(warn).endswith("_missing"):
            reasons.append(f"required_missing: {warn}")
    for conflict in record.get("conflicts") or []:
        if isinstance(conflict, dict):
            ctype = conflict.get("type") or "conflict"
            cfield = conflict.get("field") or "unknown"
            # Skip duplicate entry when the exact same validation rule is already listed.
            if ctype == "validation_rule" and cfield in failed_rules:
                continue
            code = conflict.get("reason_code") or f"{ctype}: {cfield}"
            reasons.append(f"conflict: {code}")
        else:
            reasons.append(f"conflict: {conflict}")
    for field in record.get("uncertain_fields") or []:
        reasons.append(f"uncertain_field: {field}")

    fields = record.get("fields") or {}
    if record.get("document_type") == "fee_receipt":
        for req in ("college_name", "student_name", "total_amount"):
            if _is_missing(fields.get(req)) and f"required_missing: {req}_missing" not in reasons:
                reasons.append(f"null_required_field: {req}")
    else:
        for req in ("store_name", "total"):
            if _is_missing(fields.get(req)) and f"required_missing: {req}_missing" not in reasons:
                reasons.append(f"null_required_field: {req}")

    if reasons:
        return "HUMAN_REVIEW", reasons
    return "AUTO_ACCEPT", ["all_checks_passed"]


def _normalise_route(rec: dict[str, Any]) -> tuple[str, list[str]]:
    """Ensure every processed record resolves to a known route (fail-safe to HUMAN_REVIEW)."""
    raw_route = rec.get("route")
    reasons = [str(r) for r in (rec.get("route_reasons") or [])]
    route = str(raw_route).strip().upper() if raw_route is not None else ""
    if route in VALID_ROUTES:
        return route, reasons
    reasons.append(f"invalid_route: {raw_route!r}")
    return "HUMAN_REVIEW", reasons


def get_record_processor() -> tuple[Callable[[Path], dict[str, Any]], str]:
    """Return ``(callable, mode_label)`` preferring ``pipeline.process_record``."""
    from nebula import pipeline

    if hasattr(pipeline, "process_record") and callable(pipeline.process_record):
        return (lambda p: pipeline.process_record(p)), "pipeline.process_record"

    def _adapter(p: Path) -> dict[str, Any]:
        rec = pipeline.process_file(p, use_cache=False)
        if "route" not in rec or "route_reasons" not in rec:
            route, reasons = _fallback_route(rec)
            rec["route"] = route
            rec["route_reasons"] = reasons
        rec.setdefault("template", {"id": rec.get("document_type", "unknown"), "version": 1})
        return rec

    return _adapter, "pipeline.process_file (fallback routing adapter)"


# ---------------------------------------------------------------------------
# SQLite queue storage (single writer)
# ---------------------------------------------------------------------------
def init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS batch_queue (
            file_path     TEXT PRIMARY KEY,
            file_name     TEXT NOT NULL,
            content_hash  TEXT,
            status        TEXT NOT NULL CHECK (status IN ('QUEUED', 'DONE', 'FAILED')),
            route         TEXT,
            route_reasons TEXT,
            error_reason  TEXT,
            elapsed_ms    REAL,
            result_json   TEXT,
            updated_at    TEXT NOT NULL
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_batch_queue_hash ON batch_queue(content_hash);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_batch_queue_status ON batch_queue(status);")
    conn.commit()
    return conn


def _retry_sqlite(fn: Callable[[], Any], *, retries: int = 5, base_delay: float = 0.05) -> Any:
    """Retry transient SQLite lock errors so batch.py coexists safely with Person 1's storage."""
    for attempt in range(retries):
        try:
            return fn()
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower() and "busy" not in str(exc).lower():
                raise
            if attempt == retries - 1:
                raise
            time.sleep(base_delay * (2 ** attempt))


def discover_files(input_dir: Path) -> list[Path]:
    found: list[Path] = []
    for p in input_dir.rglob("*"):
        try:
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                found.append(p)
        except OSError:
            # Skip unreadable entries / broken symlinks without aborting discovery.
            continue
    return sorted(found)


def _safe_sha256(path: Path) -> tuple[str | None, str | None]:
    try:
        return sha256_file(path), None
    except OSError as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _save_outcome(
    conn: sqlite3.Connection,
    path: Path,
    digest: str | None,
    status: str,
    *,
    route: str | None = None,
    route_reasons: list[str] | None = None,
    error_reason: str | None = None,
    elapsed_ms: float | None = None,
    result: dict[str, Any] | None = None,
) -> None:
    def _write() -> None:
        conn.execute(
            """
            UPDATE batch_queue
            SET content_hash=?, status=?, route=?, route_reasons=?, error_reason=?,
                elapsed_ms=?, result_json=?, updated_at=?
            WHERE file_path=?
            """,
            (
                digest,
                status,
                route,
                json.dumps(route_reasons) if route_reasons is not None else None,
                error_reason,
                elapsed_ms,
                json.dumps(result, default=str) if result is not None else None,
                _utc_now(),
                str(path.resolve()),
            ),
        )
        conn.commit()

    _retry_sqlite(_write)


def sync_queue(
    conn: sqlite3.Connection,
    files: list[Path],
    *,
    retry_failed: bool = False,
) -> tuple[list[tuple[Path, str]], int, int, list[dict[str, str]]]:
    """Register newly discovered files as QUEUED; isolate unreadable files as FAILED.

    Returns ``(to_process, already_done, skipped_failed, hash_failures)``.
    Already-DONE and skipped-FAILED files are not re-hashed.
    """
    now = _utc_now()
    existing = {
        row["file_path"]: row["status"]
        for row in conn.execute("SELECT file_path, status FROM batch_queue").fetchall()
    }

    to_process: list[tuple[Path, str]] = []
    already_done = 0
    skipped_failed = 0
    hash_failures: list[dict[str, str]] = []

    for p in files:
        key = str(p.resolve())
        status = existing.get(key)

        if status == "DONE":
            already_done += 1
            continue
        if status == "FAILED" and not retry_failed:
            skipped_failed += 1
            continue

        digest, err = _safe_sha256(p)
        if err is not None or digest is None:
            reason = err or "OSError: unable to read file"
            if status is None:
                conn.execute(
                    """
                    INSERT INTO batch_queue (file_path, file_name, content_hash, status, error_reason, updated_at)
                    VALUES (?, ?, NULL, 'FAILED', ?, ?)
                    """,
                    (key, p.name, reason, now),
                )
            else:
                conn.execute(
                    """
                    UPDATE batch_queue
                    SET content_hash=NULL, status='FAILED', route=NULL, route_reasons=NULL,
                        error_reason=?, updated_at=?
                    WHERE file_path=?
                    """,
                    (reason, now, key),
                )
            hash_failures.append({"file": p.name, "file_path": key, "reason": reason})
            continue

        if status is None:
            conn.execute(
                """
                INSERT INTO batch_queue (file_path, file_name, content_hash, status, updated_at)
                VALUES (?, ?, ?, 'QUEUED', ?)
                """,
                (key, p.name, digest, now),
            )
        elif status == "FAILED":  # retry_failed is True
            conn.execute(
                """
                UPDATE batch_queue
                SET status='QUEUED', content_hash=?, route=NULL, route_reasons=NULL,
                    error_reason=NULL, result_json=NULL, updated_at=?
                WHERE file_path=?
                """,
                (digest, now, key),
            )
        else:  # QUEUED from an interrupted prior run
            conn.execute(
                "UPDATE batch_queue SET content_hash=?, updated_at=? WHERE file_path=?",
                (digest, now, key),
            )
        to_process.append((p, digest))

    _retry_sqlite(conn.commit)
    return to_process, already_done, skipped_failed, hash_failures


def _run_one(processor: Callable[[Path], dict[str, Any]], path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        record = processor(path)
        if not isinstance(record, dict):
            raise TypeError(f"Processor returned {type(record).__name__}, expected dict")
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {"ok": True, "record": record, "elapsed_ms": elapsed_ms}
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "elapsed_ms": elapsed_ms}


def run_batch(
    input_dir: Path,
    *,
    db_path: Path = DEFAULT_DB,
    workers: int = 1,
    retry_failed: bool = False,
    limit: int | None = None,
    processor: Callable[[Path], dict[str, Any]] | None = None,
    processor_label: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if not input_dir.is_dir():
        raise ValueError(f"Expected a directory, got a file: {input_dir}")
    if limit is not None and limit < 0:
        raise ValueError(f"--limit must be >= 0, got {limit}")
    workers = max(1, min(int(workers), 8))

    if processor is None:
        processor, processor_label = get_record_processor()
    elif processor_label is None:
        processor_label = "custom"

    t_start = time.perf_counter()
    conn = init_db(db_path)
    interrupted = False

    try:
        files = discover_files(input_dir)
        to_process, already_done, skipped_failed, hash_failures = sync_queue(
            conn, files, retry_failed=retry_failed
        )
        if limit is not None:
            to_process = to_process[:limit]

        # Seed seen content hashes from already-DONE non-duplicate records
        seen_hashes: dict[str, str] = {
            row["content_hash"]: row["file_name"]
            for row in conn.execute(
                """
                SELECT content_hash, file_name FROM batch_queue
                WHERE status='DONE' AND route IN ('AUTO_ACCEPT', 'HUMAN_REVIEW')
                  AND content_hash IS NOT NULL AND content_hash != ?
                """,
                (EMPTY_FILE_SHA256,),
            ).fetchall()
        }

        # Partition items:
        #   - Empty 0-byte files ALWAYS run so each is recorded FAILED (Empty input file).
        #   - Files matching an already-DONE record in SQLite are immediately skipped as DUPLICATE.
        #   - Identical non-empty files within THIS run run once (primary); copies are resolved
        #     after primary finishes so copies of a FAILED file are also marked FAILED, not DUPLICATE.
        work_items: list[tuple[Path, str]] = []
        in_run_duplicates: dict[str, list[tuple[Path, str]]] = {}
        in_run_primary_digest: dict[str, str] = {}
        run_duplicates = 0

        for p, digest in to_process:
            if digest == EMPTY_FILE_SHA256:
                work_items.append((p, digest))
            elif digest in seen_hashes:
                origin = seen_hashes[digest]
                _save_outcome(
                    conn,
                    p,
                    digest,
                    "DONE",
                    route="DUPLICATE",
                    route_reasons=[f"duplicate_content_hash: matches {origin}"],
                    elapsed_ms=0.0,
                )
                run_duplicates += 1
                if verbose:
                    print(f"[DUPLICATE] {p.name} (matches {origin})")
            elif digest in in_run_primary_digest:
                in_run_duplicates.setdefault(digest, []).append((p, digest))
            else:
                in_run_primary_digest[digest] = p.name
                work_items.append((p, digest))

        run_accepted = 0
        run_review = 0
        run_failed = len(hash_failures)
        run_failures: list[dict[str, str]] = list(hash_failures)

        if verbose:
            dup_pending = sum(len(v) for v in in_run_duplicates.values())
            print(
                f"Batch start: {len(files)} files found | {len(work_items)} to process | "
                f"{run_duplicates} known duplicates | {dup_pending} in-run copies | "
                f"{already_done} already done | {skipped_failed} previously failed | "
                f"workers={workers} | engine={processor_label}"
            )

        def _record_result(p: Path, digest: str, out: dict[str, Any], index_label: str) -> None:
            nonlocal run_accepted, run_review, run_failed, run_duplicates
            copies = in_run_duplicates.pop(digest, []) if digest != EMPTY_FILE_SHA256 else []
            if out["ok"]:
                rec = out["record"]
                route, reasons = _normalise_route(rec)
                _save_outcome(
                    conn, p, digest, "DONE", route=route, route_reasons=reasons,
                    elapsed_ms=out["elapsed_ms"], result=rec,
                )
                if route == "AUTO_ACCEPT":
                    run_accepted += 1
                elif route == "DUPLICATE":
                    run_duplicates += 1
                else:
                    run_review += 1
                if verbose:
                    done_idx, total_idx = (int(x) for x in index_label.split("/"))
                    if done_idx <= 5 or done_idx % 25 == 0 or done_idx == total_idx:
                        print(f"[{index_label}] {route:12s} {p.name} ({out['elapsed_ms']:.0f} ms)")
                # Mark identical in-run copies as DUPLICATE only when primary succeeded
                for cp_path, cp_digest in copies:
                    if route in ("AUTO_ACCEPT", "HUMAN_REVIEW", "DUPLICATE"):
                        _save_outcome(
                            conn, cp_path, cp_digest, "DONE",
                            route="DUPLICATE",
                            route_reasons=[f"duplicate_content_hash: matches {p.name}"],
                            elapsed_ms=0.0,
                        )
                        run_duplicates += 1
                        if verbose:
                            print(f"[DUPLICATE] {cp_path.name} (matches {p.name})")
            else:
                _save_outcome(conn, p, digest, "FAILED", error_reason=out["error"], elapsed_ms=out["elapsed_ms"])
                run_failed += 1
                run_failures.append({"file": p.name, "file_path": str(p.resolve()), "reason": out["error"]})
                if verbose:
                    print(f"[{index_label}] FAILED       {p.name} :: {out['error']}")
                # Identical copies of a FAILED corrupted file must also be FAILED, never DUPLICATE
                for cp_path, cp_digest in copies:
                    dup_err = f"duplicate_of_failed ({p.name}): {out['error']}"
                    _save_outcome(conn, cp_path, cp_digest, "FAILED", error_reason=dup_err, elapsed_ms=0.0)
                    run_failed += 1
                    run_failures.append({"file": cp_path.name, "file_path": str(cp_path.resolve()), "reason": dup_err})
                    if verbose:
                        print(f"[FAILED]    {cp_path.name} :: {dup_err}")

        try:
            if workers == 1:
                for idx, (p, digest) in enumerate(work_items, start=1):
                    out = _run_one(processor, p)
                    _record_result(p, digest, out, f"{idx}/{len(work_items)}")
            else:
                # Concurrent extraction with a SINGLE SQLite writer on the main thread.
                # Manage shutdown explicitly so Ctrl+C cancels queued futures immediately.
                pool = ThreadPoolExecutor(max_workers=workers)
                try:
                    future_map = {
                        pool.submit(_run_one, processor, p): (p, digest)
                        for p, digest in work_items
                    }
                    done_count = 0
                    for fut in as_completed(future_map):
                        p, digest = future_map[fut]
                        out = fut.result()
                        done_count += 1
                        _record_result(p, digest, out, f"{done_count}/{len(work_items)}")
                except KeyboardInterrupt:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
                else:
                    pool.shutdown(wait=True)
        except KeyboardInterrupt:
            interrupted = True
            if verbose:
                print("\n[INTERRUPTED] Stopping cleanly — unfinished files remain QUEUED for the next run.")

        # Cumulative totals from SQLite strictly scoped to this folder
        resolved_dir = input_dir.resolve()
        all_rows = conn.execute(
            "SELECT file_path, status, route, file_name, error_reason FROM batch_queue"
        ).fetchall()
        rows = [
            r for r in all_rows
            if Path(r["file_path"]).is_relative_to(resolved_dir)
        ]
        totals = {
            "total_in_db": len(rows),
            "queued": sum(1 for r in rows if r["status"] == "QUEUED"),
            "accepted": sum(1 for r in rows if r["status"] == "DONE" and r["route"] == "AUTO_ACCEPT"),
            "human_review": sum(1 for r in rows if r["status"] == "DONE" and r["route"] == "HUMAN_REVIEW"),
            "duplicates": sum(1 for r in rows if r["status"] == "DONE" and r["route"] == "DUPLICATE"),
            "failed": sum(1 for r in rows if r["status"] == "FAILED"),
        }
        all_failures = [
            {"file": r["file_name"], "file_path": r["file_path"], "reason": r["error_reason"] or "unknown"}
            for r in rows if r["status"] == "FAILED"
        ]
    finally:
        conn.close()

    total_seconds = round(time.perf_counter() - t_start, 2)
    return {
        "input_dir": str(input_dir),
        "db_path": str(db_path),
        "engine": processor_label,
        "workers": workers,
        "interrupted": interrupted,
        "total_seconds": total_seconds,
        "this_run": {
            "accepted": run_accepted,
            "human_review": run_review,
            "failed": run_failed,
            "duplicates_skipped": run_duplicates,
            "already_done_skipped": already_done,
            "previously_failed_skipped": skipped_failed,
            "failures": run_failures,
        },
        "cumulative": totals,
        "failures": all_failures,
    }


def format_summary(summary: dict[str, Any]) -> str:
    c = summary["cumulative"]
    mins, secs = divmod(summary["total_seconds"], 60.0)
    time_str = f"{int(mins)}m {secs:.1f}s" if mins >= 1 else f"{secs:.2f}s"
    status_tag = " (INTERRUPTED)" if summary["interrupted"] else ""
    lines = [
        f"Batch summary{status_tag}: {c['total_in_db']} files: "
        f"{c['accepted']} accepted, {c['human_review']} sent to review, "
        f"{c['failed']} failed, {c['duplicates']} duplicates skipped, "
        f"{c['queued']} queued. Total time: {time_str}.",
        f"Engine: {summary['engine']} | Workers: {summary['workers']} | DB: {summary['db_path']}",
    ]
    if summary["failures"]:
        lines.append("Failures:")
        for item in summary["failures"][:20]:
            lines.append(f"  - {item['file']}: {item['reason']}")
        if len(summary["failures"]) > 20:
            lines.append(f"  ... and {len(summary['failures']) - 20} more")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NEBULA Week 3 resumable batch processing on a folder.")
    parser.add_argument("input_dir", type=Path, help="Folder of documents to process")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite DB path (default: outputs/nebula.db)")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker threads (default: 1, max: 8)")
    parser.add_argument("--retry-failed", action="store_true", help="Re-queue previously FAILED files")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N unfinished files in this run")
    parser.add_argument("--summary-out", type=Path, default=None, help="Optional JSON path to save batch summary")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-file progress logs")
    args = parser.parse_args()

    try:
        summary = run_batch(
            args.input_dir,
            db_path=args.db,
            workers=args.workers,
            retry_failed=args.retry_failed,
            limit=args.limit,
            verbose=not args.quiet,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    print()
    print(format_summary(summary))
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = args.summary_out.with_suffix(args.summary_out.suffix + ".tmp")
        tmp_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        tmp_path.replace(args.summary_out)
        print(f"Summary saved to: {args.summary_out}")


if __name__ == "__main__":
    main()
