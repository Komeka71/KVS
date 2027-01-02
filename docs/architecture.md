# NEBULA — Week 3 Architecture

End-to-end architecture covering **batch processing**, **template matching / dynamic drafting**, the **Week 2 extraction & verification pipeline**, **routing**, **SQLite storage**, and the **human-review path**.

```mermaid
flowchart LR
    subgraph Input["Batch Input (batch.py)"]
        F["Folder of mixed docs\n(PDF fee receipts + PNG retail receipts)"]
        H["SHA-256 hash check\n(skip duplicates)"]
    end

    subgraph Queue["SQLite: batch_queue (Single Writer)"]
        Q["QUEUED -> DONE / FAILED\n(resumable across restarts)"]
    end

    subgraph Templates["Template Layer (config/templates/)"]
        M{"Known template\nmatch?"}
        L["Local LLM (Ollama)\nDraft JSON template"]
        C{"Code check:\nlabels & types valid?"}
        A["Human approval CLI\n(approve.py: DRAFT -> ACTIVE)"]
    end

    subgraph Core["pipeline.process_record()"]
        E["Week 2 Extractors\n(PDF text / RapidOCR + OpenCV)"]
        Conf["Confidence Module\n(score_fields_detailed)"]
        Val["Independent Validation\n(validation.py + dynamic_schema.py)"]
        Cf["Conflict Detector\n(conflicts.py)"]
    end

    subgraph Route["Routing & Storage"]
        R{"Any failed rule,\nconflict, null required,\nor uncertain field?"}
        AA["AUTO_ACCEPT"]
        HR["HUMAN_REVIEW\n(status = PENDING)"]
        DB[("SQLite\noutputs/nebula.db")]
    end

    W4["Week 4 Review App\n(Streamlit / Gradio)"]

    F --> H --> Q
    Q -->|"unique QUEUED file"| M
    M -->|"matched ACTIVE"| E
    M -->|"unknown / ambiguous"| L
    L --> C
    C -->|"pass"| A
    C -->|"reject"| HR
    A -->|"approved ACTIVE"| M
    A -->|"pending approval"| HR

    E --> Conf --> Val --> Cf --> R
    R -->|"No"| AA
    R -->|"Yes"| HR
    AA --> DB
    HR --> DB
    HR -->|"PENDING queue"| W4
    DB -->|"DONE / FAILED + reason"| Q
```

## Key Design Decisions

- **Separate status vs route:** `batch_queue.status` (`QUEUED`, `DONE`, `FAILED`) tracks file execution reliability independently from the record's decision `route` (`AUTO_ACCEPT`, `HUMAN_REVIEW`, or `DUPLICATE`).
- **Fault isolation:** Corrupted, empty, or malformed documents are caught inside `batch.py`, saved as `FAILED` with the exception reason, and never stop the remaining batch.
- **Resumability:** Interrupting a run (`Ctrl+C`) cancels queued futures immediately and leaves unfinished files `QUEUED`; re-running the same command skips `DONE` (and `FAILED` unless `--retry-failed` is passed).
- **Deduplication:** Non-empty files are hashed with SHA-256 so exact copies (or re-runs) never produce duplicate records. Empty 0-byte files bypass dedup so each fails cleanly with `Empty input file`, and identical copies of a `FAILED` corrupted file are also marked `FAILED`.
- **Single SQLite writer:** Even with `--workers 2..4` (`concurrent.futures.ThreadPoolExecutor`), only the main thread writes to SQLite (`WAL` mode + `busy_timeout=5000`).
- **Decoupled integration:** `batch.py` calls `nebula.pipeline.process_record()` when available and falls back to `nebula.pipeline.process_file()` with a local routing adapter until Person 1's routing module is merged.
