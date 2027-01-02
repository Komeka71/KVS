"""Tests for Week 3 resumable batch processing (batch.py)."""

from __future__ import annotations

import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import batch  # noqa: E402


def _make_dummy_processor(
    *,
    fail_names: set[str] | None = None,
    review_names: set[str] | None = None,
    call_log: list[str] | None = None,
):
    fail_names = fail_names or set()
    review_names = review_names or set()

    def _proc(path: Path) -> dict[str, Any]:
        if call_log is not None:
            call_log.append(path.name)
        if path.name in fail_names:
            raise ValueError(f"corrupted content in {path.name}")
        if path.name in review_names:
            return {
                "file": path.name,
                "route": "HUMAN_REVIEW",
                "route_reasons": ["rule_failed: total_matches_fee_sum"],
                "validation": {"status": "FAILED", "failed_rules": ["total_matches_fee_sum"]},
            }
        return {
            "file": path.name,
            "route": "AUTO_ACCEPT",
            "route_reasons": ["all_checks_passed"],
            "validation": {"status": "PASSED", "failed_rules": []},
        }

    return _proc


def test_corrupted_file_does_not_stop_batch(tmp_path: Path) -> None:
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.pdf").write_bytes(b"%PDF-a")
    (folder / "bad.pdf").write_bytes(b"corrupt")
    (folder / "b.pdf").write_bytes(b"%PDF-b")
    db = tmp_path / "nebula.db"

    summary = batch.run_batch(
        folder,
        db_path=db,
        processor=_make_dummy_processor(fail_names={"bad.pdf"}, review_names={"b.pdf"}),
        verbose=False,
    )

    assert summary["cumulative"]["total_in_db"] == 3
    assert summary["cumulative"]["accepted"] == 1
    assert summary["cumulative"]["human_review"] == 1
    assert summary["cumulative"]["failed"] == 1
    assert summary["cumulative"]["queued"] == 0
    assert summary["failures"][0]["file"] == "bad.pdf"
    assert "corrupted content" in summary["failures"][0]["reason"]


def test_resume_processes_only_unfinished_files(tmp_path: Path) -> None:
    folder = tmp_path / "docs"
    folder.mkdir()
    for i in range(5):
        (folder / f"doc_{i}.pdf").write_bytes(f"%PDF-{i}".encode())
    db = tmp_path / "nebula.db"
    calls: list[str] = []

    # First run simulates interruption after 2 files using --limit=2
    s1 = batch.run_batch(
        folder,
        db_path=db,
        limit=2,
        processor=_make_dummy_processor(call_log=calls),
        verbose=False,
    )
    assert s1["cumulative"]["accepted"] == 2
    assert s1["cumulative"]["queued"] == 3
    assert len(calls) == 2

    # Second run must only process the 3 remaining QUEUED files
    calls.clear()
    s2 = batch.run_batch(
        folder,
        db_path=db,
        processor=_make_dummy_processor(call_log=calls),
        verbose=False,
    )
    assert s2["cumulative"]["accepted"] == 5
    assert s2["cumulative"]["queued"] == 0
    assert s2["this_run"]["already_done_skipped"] == 2
    assert len(calls) == 3

    # Third run skips everything cleanly
    calls.clear()
    s3 = batch.run_batch(
        folder,
        db_path=db,
        processor=_make_dummy_processor(call_log=calls),
        verbose=False,
    )
    assert len(calls) == 0
    assert s3["this_run"]["already_done_skipped"] == 5


def test_duplicate_files_are_skipped_without_reprocessing(tmp_path: Path) -> None:
    folder = tmp_path / "docs"
    folder.mkdir()
    original = folder / "orig.pdf"
    original.write_bytes(b"%PDF-same-bytes")
    shutil.copyfile(original, folder / "copy_1.pdf")
    shutil.copyfile(original, folder / "copy_2.pdf")
    db = tmp_path / "nebula.db"
    calls: list[str] = []

    summary = batch.run_batch(
        folder,
        db_path=db,
        processor=_make_dummy_processor(call_log=calls),
        verbose=False,
    )

    assert len(calls) == 1
    assert summary["cumulative"]["accepted"] == 1
    assert summary["cumulative"]["duplicates"] == 2
    assert summary["cumulative"]["failed"] == 0


def test_retry_failed_reprocesses_only_failed_files(tmp_path: Path) -> None:
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "ok.pdf").write_bytes(b"%PDF-ok")
    (folder / "flaky.pdf").write_bytes(b"%PDF-flaky")
    db = tmp_path / "nebula.db"

    batch.run_batch(
        folder,
        db_path=db,
        processor=_make_dummy_processor(fail_names={"flaky.pdf"}),
        verbose=False,
    )

    # Without retry_failed, flaky.pdf is skipped
    calls: list[str] = []
    s_skip = batch.run_batch(folder, db_path=db, processor=_make_dummy_processor(call_log=calls), verbose=False)
    assert calls == []
    assert s_skip["this_run"]["previously_failed_skipped"] == 1

    # With retry_failed=True, only flaky.pdf runs and recovers
    s_retry = batch.run_batch(
        folder,
        db_path=db,
        retry_failed=True,
        processor=_make_dummy_processor(call_log=calls),
        verbose=False,
    )
    assert calls == ["flaky.pdf"]
    assert s_retry["cumulative"]["accepted"] == 2
    assert s_retry["cumulative"]["failed"] == 0


@pytest.mark.parametrize("workers", [1, 3])
def test_concurrent_single_writer_and_prefix_isolation(tmp_path: Path, workers: int) -> None:
    dir_a = tmp_path / "batch"
    dir_b = tmp_path / "batch_2"
    dir_a.mkdir()
    dir_b.mkdir()
    for i in range(6):
        (dir_a / f"a_{i}.pdf").write_bytes(f"%PDF-A-{i}".encode())
    (dir_b / "b_0.pdf").write_bytes(b"%PDF-B-0")
    db = tmp_path / "nebula.db"

    batch.run_batch(dir_b, db_path=db, workers=1, processor=_make_dummy_processor(), verbose=False)
    summary_a = batch.run_batch(dir_a, db_path=db, workers=workers, processor=_make_dummy_processor(), verbose=False)

    # Must NOT include batch_2/b_0.pdf in batch/ totals
    assert summary_a["cumulative"]["total_in_db"] == 6
    assert summary_a["cumulative"]["accepted"] == 6

    conn = sqlite3.connect(str(db))
    total_rows = conn.execute("SELECT COUNT(*) FROM batch_queue").fetchone()[0]
    conn.close()
    assert total_rows == 7


def test_empty_and_missing_folder(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    db = tmp_path / "nebula.db"

    s = batch.run_batch(empty, db_path=db, processor=_make_dummy_processor(), verbose=False)
    assert s["cumulative"]["total_in_db"] == 0

    with pytest.raises(FileNotFoundError):
        batch.run_batch(tmp_path / "does_not_exist", db_path=db, processor=_make_dummy_processor(), verbose=False)


def test_fallback_route_flags_rule_failure_and_uncertainty() -> None:
    route_ok, _ = batch._fallback_route({
        "document_type": "fee_receipt",
        "fields": {"college_name": "X", "student_name": "Y", "total_amount": 100.0},
        "validation": {"status": "PASSED", "failed_rules": [], "warnings": []},
        "conflicts": [],
        "uncertain_fields": [],
    })
    assert route_ok == "AUTO_ACCEPT"

    route_fail, reasons_fail = batch._fallback_route({
        "document_type": "fee_receipt",
        "fields": {"college_name": "X", "student_name": None, "total_amount": 100.0},
        "validation": {"status": "FAILED", "failed_rules": ["total_matches_fee_sum"], "warnings": []},
        "conflicts": [],
        "uncertain_fields": ["total_amount"],
    })
    assert route_fail == "HUMAN_REVIEW"
    assert any("total_matches_fee_sum" in r for r in reasons_fail)
    assert any("student_name" in r for r in reasons_fail)
    assert any("uncertain_field: total_amount" in r for r in reasons_fail)


def test_real_pipeline_single_corrupt_and_valid_file(tmp_path: Path) -> None:
    """Smoke-test batch.py end-to-end against real nebula pipeline."""
    folder = tmp_path / "real"
    folder.mkdir()
    (folder / "broken.pdf").write_bytes(b"NOT_A_PDF")
    db = tmp_path / "nebula.db"

    summary = batch.run_batch(folder, db_path=db, workers=1, verbose=False)
    assert summary["cumulative"]["failed"] == 1
    assert summary["failures"][0]["file"] == "broken.pdf"


def test_multiple_empty_files_all_fail_not_duplicate(tmp_path: Path) -> None:
    """0-byte files share EMPTY_FILE_SHA256 and must each be marked FAILED, never DUPLICATE."""
    folder = tmp_path / "empties"
    folder.mkdir()
    (folder / "e1.pdf").write_bytes(b"")
    (folder / "e2.pdf").write_bytes(b"")
    (folder / "e3.png").write_bytes(b"")
    db = tmp_path / "nebula.db"

    summary = batch.run_batch(folder, db_path=db, workers=1, verbose=False)
    assert summary["cumulative"]["failed"] == 3
    assert summary["cumulative"]["duplicates"] == 0
    assert summary["cumulative"]["accepted"] == 0


def test_fallback_route_formats_real_conflict_dicts_without_none() -> None:
    route, reasons = batch._fallback_route({
        "document_type": "fee_receipt",
        "fields": {"college_name": "X", "student_name": "Y", "total_amount": 100.0},
        "validation": {"status": "FAILED", "failed_rules": ["total_matches_fee_sum"], "warnings": []},
        "conflicts": [
            {"type": "validation_rule", "field": "total_matches_fee_sum", "explanation": "mismatch"},
            {"type": "cross_attempt", "field": "receipt_no", "explanation": "differs"},
        ],
        "uncertain_fields": [],
    })
    assert route == "HUMAN_REVIEW"
    assert "conflict: None" not in reasons
    assert "rule_failed: total_matches_fee_sum" in reasons
    # Duplicate validation_rule conflict is suppressed; cross_attempt conflict is preserved clearly
    assert "conflict: validation_rule: total_matches_fee_sum" not in reasons
    assert "conflict: cross_attempt: receipt_no" in reasons


def test_get_record_processor_prefers_process_record_when_present(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from nebula import pipeline

    called: list[Path] = []

    def _fake_process_record(p: Path) -> dict[str, Any]:
        called.append(p)
        return {"route": "AUTO_ACCEPT", "route_reasons": ["from_process_record"]}

    monkeypatch.setattr(pipeline, "process_record", _fake_process_record, raising=False)
    proc, label = batch.get_record_processor()
    sample = tmp_path / "doc.pdf"
    res = proc(sample)
    assert label == "pipeline.process_record"
    assert called == [sample]
    assert res["route"] == "AUTO_ACCEPT"


def test_cli_summary_format_and_empty_folder_exit(tmp_path: Path) -> None:
    import subprocess

    folder = tmp_path / "cli_docs"
    folder.mkdir()
    (folder / "bad.pdf").write_bytes(b"BAD")
    db = tmp_path / "cli.db"
    summary_out = tmp_path / "summary.json"

    proc = subprocess.run(
        [sys.executable, str(ROOT / "batch.py"), str(folder), "--db", str(db), "--summary-out", str(summary_out), "--quiet"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Batch summary: 1 files: 0 accepted, 0 sent to review, 1 failed, 0 duplicates skipped, 0 queued." in proc.stdout
    assert "bad.pdf" in proc.stdout
    assert summary_out.exists()


def test_limit_zero_and_negative_limit(tmp_path: Path) -> None:
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.pdf").write_bytes(b"%PDF-a")
    (folder / "b.pdf").write_bytes(b"%PDF-b")
    db = tmp_path / "nebula.db"
    calls: list[str] = []

    s0 = batch.run_batch(folder, db_path=db, limit=0, processor=_make_dummy_processor(call_log=calls), verbose=False)
    assert calls == []
    assert s0["cumulative"]["queued"] == 2
    assert s0["cumulative"]["accepted"] == 0

    with pytest.raises(ValueError):
        batch.run_batch(folder, db_path=db, limit=-1, processor=_make_dummy_processor(), verbose=False)


def test_unreadable_file_during_hashing_does_not_stop_batch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "good.pdf").write_bytes(b"%PDF-good")
    (folder / "locked.pdf").write_bytes(b"%PDF-locked")
    db = tmp_path / "nebula.db"

    real_sha = batch.sha256_file

    def _flaky_sha(p: Path) -> str:
        if p.name == "locked.pdf":
            raise PermissionError("access denied")
        return real_sha(p)

    monkeypatch.setattr(batch, "sha256_file", _flaky_sha)
    summary = batch.run_batch(folder, db_path=db, processor=_make_dummy_processor(), verbose=False)

    assert summary["cumulative"]["accepted"] == 1
    assert summary["cumulative"]["failed"] == 1
    assert summary["failures"][0]["file"] == "locked.pdf"
    assert "PermissionError" in summary["failures"][0]["reason"]


def test_already_done_files_are_not_rehashed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "done.pdf").write_bytes(b"%PDF-done")
    db = tmp_path / "nebula.db"

    batch.run_batch(folder, db_path=db, processor=_make_dummy_processor(), verbose=False)

    hashed: list[str] = []
    real_sha = batch.sha256_file

    def _track_sha(p: Path) -> str:
        hashed.append(p.name)
        return real_sha(p)

    monkeypatch.setattr(batch, "sha256_file", _track_sha)
    batch.run_batch(folder, db_path=db, processor=_make_dummy_processor(), verbose=False)
    assert hashed == []


def test_identical_corrupted_files_both_fail_not_duplicate(tmp_path: Path) -> None:
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "bad_1.pdf").write_bytes(b"SAME_BAD_BYTES")
    (folder / "bad_2.pdf").write_bytes(b"SAME_BAD_BYTES")
    (folder / "good.pdf").write_bytes(b"%PDF-good")
    db = tmp_path / "nebula.db"

    summary = batch.run_batch(
        folder,
        db_path=db,
        processor=_make_dummy_processor(fail_names={"bad_1.pdf"}),
        verbose=False,
    )
    assert summary["cumulative"]["accepted"] == 1
    assert summary["cumulative"]["failed"] == 2
    assert summary["cumulative"]["duplicates"] == 0
    reasons = {f["file"]: f["reason"] for f in summary["failures"]}
    assert "duplicate_of_failed" in reasons["bad_2.pdf"]


def test_non_dict_processor_and_invalid_route_are_handled_safely(tmp_path: Path) -> None:
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "nondict.pdf").write_bytes(b"%PDF-1")
    (folder / "badroute.pdf").write_bytes(b"%PDF-2")
    db = tmp_path / "nebula.db"

    def _proc(p: Path) -> Any:
        if p.name == "nondict.pdf":
            return None  # invalid return type
        return {"route": "MAYBE", "route_reasons": []}

    summary = batch.run_batch(folder, db_path=db, processor=_proc, verbose=False)
    assert summary["cumulative"]["failed"] == 1
    assert "TypeError" in summary["failures"][0]["reason"]
    assert summary["cumulative"]["human_review"] == 1

    conn = sqlite3.connect(str(db))
    reasons = conn.execute("SELECT route_reasons FROM batch_queue WHERE file_name='badroute.pdf'").fetchone()[0]
    conn.close()
    assert "invalid_route" in reasons


def test_fallback_route_catches_whitespace_and_wrapped_null_required_fields() -> None:
    route_fee, reasons_fee = batch._fallback_route({
        "document_type": "fee_receipt",
        "fields": {"college_name": "   ", "student_name": "Meera", "total_amount": {"value": None}},
        "validation": {"status": "PASSED", "failed_rules": [], "warnings": []},
        "conflicts": [],
        "uncertain_fields": [],
    })
    assert route_fee == "HUMAN_REVIEW"
    assert "null_required_field: college_name" in reasons_fee
    assert "null_required_field: total_amount" in reasons_fee

    route_ret, reasons_ret = batch._fallback_route({
        "document_type": "receipt_image",
        "fields": {"store_name": {"value": "  "}, "total": {"value": None}},
        "validation": {"status": "PASSED", "failed_rules": [], "warnings": []},
        "conflicts": [],
        "uncertain_fields": [],
    })
    assert route_ret == "HUMAN_REVIEW"
    assert "null_required_field: store_name" in reasons_ret
    assert "null_required_field: total" in reasons_ret


def test_cross_folder_duplicate_records_origin_name(tmp_path: Path) -> None:
    d1 = tmp_path / "run1"
    d2 = tmp_path / "run2"
    d1.mkdir()
    d2.mkdir()
    (d1 / "orig.pdf").write_bytes(b"%PDF-cross-folder-unique")
    (d2 / "copy.pdf").write_bytes(b"%PDF-cross-folder-unique")
    db = tmp_path / "nebula.db"

    batch.run_batch(d1, db_path=db, processor=_make_dummy_processor(), verbose=False)
    s2 = batch.run_batch(d2, db_path=db, processor=_make_dummy_processor(), verbose=False)
    assert s2["cumulative"]["duplicates"] == 1

    conn = sqlite3.connect(str(db))
    reasons = conn.execute("SELECT route_reasons FROM batch_queue WHERE file_name='copy.pdf'").fetchone()[0]
    conn.close()
    assert "orig.pdf" in reasons


def test_cli_missing_folder_exits_cleanly_without_traceback(tmp_path: Path) -> None:
    import subprocess

    proc = subprocess.run(
        [sys.executable, str(ROOT / "batch.py"), str(tmp_path / "missing_dir")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "Error: Input directory not found:" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_keyboard_interrupt_leaves_unfinished_files_queued(tmp_path: Path) -> None:
    folder = tmp_path / "docs"
    folder.mkdir()
    for i in range(4):
        (folder / f"doc_{i}.pdf").write_bytes(f"%PDF-{i}".encode())
    db = tmp_path / "nebula.db"

    def _interrupt_after_one(p: Path) -> dict[str, Any]:
        if p.name == "doc_1.pdf":
            raise KeyboardInterrupt
        return {"route": "AUTO_ACCEPT", "route_reasons": ["ok"]}

    s1 = batch.run_batch(folder, db_path=db, workers=1, processor=_interrupt_after_one, verbose=False)
    assert s1["interrupted"] is True
    assert s1["cumulative"]["accepted"] == 1
    assert s1["cumulative"]["queued"] == 3

    s2 = batch.run_batch(folder, db_path=db, workers=1, processor=_make_dummy_processor(), verbose=False)
    assert s2["interrupted"] is False
    assert s2["cumulative"]["accepted"] == 4
    assert s2["cumulative"]["queued"] == 0


def test_file_path_instead_of_directory_is_rejected_cleanly(tmp_path: Path) -> None:
    import subprocess

    single_file = tmp_path / "one.pdf"
    single_file.write_bytes(b"%PDF-1")

    with pytest.raises(ValueError, match="Expected a directory"):
        batch.run_batch(single_file, db_path=tmp_path / "nebula.db", processor=_make_dummy_processor(), verbose=False)

    proc = subprocess.run(
        [sys.executable, str(ROOT / "batch.py"), str(single_file)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "Error: Expected a directory" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_retry_sqlite_handles_transient_lock() -> None:
    attempts = {"n": 0}

    def _flaky_write() -> str:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise sqlite3.OperationalError("database is locked")
        return "ok"

    assert batch._retry_sqlite(_flaky_write, retries=5, base_delay=0.001) == "ok"
    assert attempts["n"] == 3


def test_nested_subdirs_preserve_distinct_failure_paths(tmp_path: Path) -> None:
    folder = tmp_path / "docs"
    (folder / "sub1").mkdir(parents=True)
    (folder / "sub2").mkdir(parents=True)
    (folder / "sub1" / "bad.pdf").write_bytes(b"BAD-1")
    (folder / "sub2" / "bad.pdf").write_bytes(b"BAD-2")
    db = tmp_path / "nebula.db"

    summary = batch.run_batch(
        folder,
        db_path=db,
        processor=_make_dummy_processor(fail_names={"bad.pdf"}),
        verbose=False,
    )
    assert summary["cumulative"]["failed"] == 2
    paths = {f["file_path"] for f in summary["failures"]}
    assert len(paths) == 2
    assert any("sub1" in p for p in paths)
    assert any("sub2" in p for p in paths)


def test_concurrent_keyboard_interrupt_cancels_and_keeps_queued(tmp_path: Path) -> None:
    import threading

    folder = tmp_path / "docs"
    folder.mkdir()
    for i in range(6):
        (folder / f"doc_{i}.pdf").write_bytes(f"%PDF-{i}".encode())
    db = tmp_path / "nebula.db"
    hit = threading.Event()

    def _proc(p: Path) -> dict[str, Any]:
        if p.name == "doc_0.pdf":
            hit.set()
            raise KeyboardInterrupt
        return {"route": "AUTO_ACCEPT", "route_reasons": ["ok"]}

    s1 = batch.run_batch(folder, db_path=db, workers=2, processor=_proc, verbose=False)
    # Note: KeyboardInterrupt raised inside a worker thread is surfaced via fut.result()
    assert s1["interrupted"] is True
    assert s1["cumulative"]["queued"] + s1["cumulative"]["accepted"] == 6

    s2 = batch.run_batch(folder, db_path=db, workers=2, processor=_make_dummy_processor(), verbose=False)
    assert s2["interrupted"] is False
    assert s2["cumulative"]["accepted"] == 6
    assert s2["cumulative"]["queued"] == 0


def test_generate_500_small_manifest_consistency(tmp_path: Path) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import generate_500  # noqa: E402

    out = tmp_path / "mini"
    manifest_path = tmp_path / "manifest.json"
    summary = generate_500.generate_batch(out, pdf_count=10, img_count=10, seed=123, manifest_out=manifest_path)

    assert summary["total_files"] == 20
    assert summary["pdf_count"] == 10
    assert summary["img_count"] == 10
    assert manifest_path.exists()
    for f in summary["files"]:
        if f["type"] == "pdf" and "bank_ref" in f.get("fields", []):
            assert "payment_mode" in f["fields"]
