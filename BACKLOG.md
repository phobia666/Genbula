# BACKLOG.md — VeriDoc Development Backlog

> **Single Source of Truth:** Every development branch, commit, and PR must reference a task ID from this file.  
> **Priorities:** `P0` = MVP Blocker · `P1` = Important for strong demo/evaluation · `P2` = Nice-to-have / polish  
> **Statuses:** `TODO` · `IN PROGRESS` · `BLOCKED` · `DONE`

---

## 1. Initialization & Governance (Shared)

| ID | Priority | Task | Owner | Dependencies | Acceptance Criteria | Expected Deliverable | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| INIT-01 | P0 | Create core docs (`AGENTS.md`, `SPEC.md`, `BACKLOG.md`) | Team | None | All 3 files created, consistent, defining roles, contracts & backlog | `AGENTS.md`, `SPEC.md`, `BACKLOG.md` | DONE |
| INIT-02 | P0 | Scaffold folder structure, `requirements.txt`, `.gitignore`, `pyproject.toml` | Team | INIT-01 | Matches `SPEC.md` Section 4 | Config & directory tree | DONE |
| INIT-03 | P0 | Write `README.md` (with Windows setup) and `architecture.md` | Team | INIT-01 | Clear Windows venv, install, test & run instructions + compatibility notes | `README.md`, `architecture.md` | DONE |
| INIT-04 | P0 | Define shared Pydantic schemas & module interfaces | M2 / Team | INIT-01 | Approved by all 3 members; validated by smoke import | `src/veridoc/schemas.py`, `src/veridoc/interfaces.py` | DONE |
| INIT-05 | P0 | Create placeholder modules for all 3 members & basic pytest structure | Team | INIT-02, INIT-04 | Imports succeed; pytest suite ready | Placeholder `.py` files + `tests/` | DONE |
| INIT-06 | P0 | Verify Python environment & run initial tests | Team | INIT-05 | Python 3.11 venv created, `pytest` installed & passing | Passing test report / setup note | DONE (Python 3.11.9 `.venv`; `15 passed in 0.90s`) |

---

## 2. Member 1 — Input Ingestion, PDF Handling & OpenCV Preprocessing

| ID | Priority | Task | Dependencies | Acceptance Criteria | Expected Deliverable | Status |
| --- | --- | --- | --- | --- | --- | --- |
| M1-01 | P0 | Implement `ingestion.py` image/PDF loader & extension validation | INIT-04 | Loads PNG/JPG/JPEG/TIFF/BMP/WEBP/PDF; rejects unsupported/missing/corrupt files; never mutates source | `src/veridoc/ingestion.py` | DONE |
| M1-02 | P0 | Implement `pdf_handler.py` embedded text extraction & page rendering | INIT-04 | Uses PyMuPDF to detect/extract text and render pages at configurable DPI (default 300) to NumPy BGR arrays | `src/veridoc/pdf_handler.py` | DONE |
| M1-03 | P0 | Implement baseline OpenCV preprocessing steps (grayscale, denoise, contrast/CLAHE, thresholding) | INIT-04 | Deterministic functions returning transformed image + step names in `preprocessing_applied` | `src/veridoc/preprocessing.py` | DONE |
| M1-04 | P1 | Implement automatic deskew (rotation angle estimation & correction) | M1-03 | Corrects tilted synthetic images within ±2°; skips safely when angle is negligible or blank | `src/veridoc/preprocessing.py` | DONE |
| M1-05 | P1 | Add optional adaptive resizing for low-resolution receipts | M1-03 | Upscales small images while preserving aspect ratio without distorting crisp scans | `src/veridoc/preprocessing.py` | DONE |
| M1-06 | P0 | Write unit tests for ingestion, PDF handler & preprocessing | M1-01, M1-02, M1-03 | Happy path + error path covered with synthetic images/PDFs; passes offline | `tests/test_ingestion.py`, `tests/test_pdf_handler.py`, `tests/test_preprocessing.py` | DONE |
| M1-07 | P2 | Add optional debug image saving helper to `data/outputs/debug/` | M1-03 | Disabled by default; never writes into `data/raw/` | Flag/helper in `preprocessing.py` | TODO |

---

## 3. Member 2 — OCR Integration, Information Extraction, Regex & Pydantic Schemas

| ID | Priority | Task | Dependencies | Acceptance Criteria | Expected Deliverable | Status |
| --- | --- | --- | --- | --- | --- | --- |
| M2-01 | P0 | Review & finalize shared Pydantic schemas (`schemas.py`) | INIT-04 | Team sign-off on field names, types, defaults, and null rules | `src/veridoc/schemas.py` | DONE (pending team sign-off) |
| M2-02 | P0 | Implement PaddleOCR wrapper (`ocr.py`) with single shared config | M2-01 | Returns `OCRResult` with `raw_text`, tokens, bounding boxes, and mean confidence; handles blank images cleanly | `src/veridoc/ocr.py` | DONE |
| M2-03 | P0 | Implement Regex extractors for `merchant`, `invoice_number`, `date` | M2-01 | Handles common label variations (`INV`, `Invoice No`, `Date`, DD/MM/YYYY, YYYY-MM-DD); returns `None` when absent | `src/veridoc/extraction.py` | DONE |
| M2-04 | P0 | Implement Regex extractors for `subtotal`, `tax`, `total` | M2-01 | Handles currency symbols (`₹`, `$`, `€`), commas, decimal formats; avoids picking phone/PIN numbers | `src/veridoc/extraction.py` | DONE |
| M2-05 | P0 | Implement line-item extraction (`items`: name, quantity, price) | M2-01 | Parses common receipt table patterns; returns `[]` when no items reliably match | `src/veridoc/extraction.py` | DONE |
| M2-06 | P0 | Implement `validation.py` schema validation, missing-field list & warnings | M2-01 | Validates against `ExtractedDocument`, computes `missing_fields`, flags arithmetic mismatch without altering values | `src/veridoc/validation.py` | DONE |
| M2-07 | P0 | Write unit tests for schemas, OCR wrapper (mocked), extraction & validation | M2-02..M2-06 | Fast offline tests covering clean, noisy, and missing-field OCR strings | `tests/test_schemas.py`, `tests/test_ocr.py`, `tests/test_extraction.py`, `tests/test_validation.py` | DONE |
| M2-08 | P1 | Add OCR post-cleanup for common character confusions (e.g., `O` vs `0` in amounts) | M2-04, M2-07 | Only runs inside numeric parsing; verified by evaluation not to introduce regressions | Helper in `extraction.py` | DONE |

---

## 4. Member 3 — Dataset, Ground Truth, Evaluation, Pipeline, FastAPI & Streamlit

| ID | Priority | Task | Dependencies | Acceptance Criteria | Expected Deliverable | Status |
| --- | --- | --- | --- | --- | --- | --- |
| M3-01 | P0 | Curate/generate >= 20 fictional invoices & receipts (clean, noisy, difficult) | INIT-02 | Stored in `data/raw/{clean,noisy,difficult}/`; no real personal/financial data | 20+ raw sample files | DONE (24 samples: 8 clean, 8 noisy, 8 difficult; `scripts/generate_dataset.py`) |
| M3-02 | P0 | Manually label all 20+ ground-truth JSON files | M3-01, M2-01 | Every file in `data/ground_truth/` validates against `ExtractedDocument` | 20+ JSON files | DONE (24/24 visually labelled, validated & cross-checked) |
| M3-03 | P0 | Implement `pipeline.py` orchestrating `baseline` & `improved` modes | INIT-04, M1-01..M1-03, M2-02..M2-06 | Same OCR & extraction config for both modes; returns `PipelineResult` with timing & metadata | `src/veridoc/pipeline.py` | IN PROGRESS (implemented with mocks; awaiting M1/M2 integration & PDF embedded-text decision) |
| M3-04 | P0 | Implement `evaluation.py` metrics & repeatable report exporter | M2-01 | Computes field-level accuracy, exact-match accuracy, missing-field rate & deltas; exports JSON & CSV via pandas | `src/veridoc/evaluation.py` | DONE |
| M3-05 | P0 | Implement FastAPI backend (`src/veridoc/api/app.py`) | M3-03 | `/health`, `/extract`, `/compare`, `/evaluation/latest` conform to `SPEC.md` Section 7 | `src/veridoc/api/app.py` | DONE |
| M3-06 | P0 | Implement Streamlit demo UI (`src/veridoc/frontend/app.py`) | M3-03, M3-04 | Upload receipt/invoice, view side-by-side baseline vs. improved JSON, missing fields & eval summary | `src/veridoc/frontend/app.py` | IN PROGRESS (UI built & AppTest smoke-checked; awaiting M1/M2 for full demo check) |
| M3-07 | P0 | Write unit tests for pipeline (mocked), evaluation & FastAPI endpoints | M3-03, M3-04, M3-05 | All tests pass offline using `pytest` and `TestClient` | `tests/test_pipeline.py`, `tests/test_evaluation.py`, `tests/test_api.py` | DONE |
| M3-08 | P1 | Create CLI runner script for batch evaluation on dataset | M3-03, M3-04 | One command evaluates all 20+ samples in both modes and writes `data/outputs/comparison_report.json` | CLI entrypoint in `evaluation.py` | IN PROGRESS (CLI implemented & mock-tested; awaiting M3-02 & M1/M2 for real 20+ sample run) |

---

## 5. Integration & Final Verification Tasks (Shared)

| ID | Priority | Task | Owner | Dependencies | Acceptance Criteria | Expected Deliverable | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| INT-01 | P0 | End-to-end smoke test (M1 → M2 → M3) on 3 sample docs | All | M1-06, M2-07, M3-03 | Both modes produce valid `PipelineResult` JSON without errors | Verified smoke-test output | TODO |
| INT-02 | P0 | Full 20+ document Baseline vs. Improved evaluation run | All | M3-02, M3-08, INT-01 | Repeatable comparison report saved to `data/outputs/` | `comparison_report.json` + `field_summary.csv` | TODO |
| INT-03 | P1 | Tune preprocessing & Regex using evaluation failure analysis | M1, M2, M3 | INT-02 | Changes documented, re-evaluated on same frozen dataset | Updated accuracy report | TODO |
| INT-04 | P1 | Rehearse Windows demo (FastAPI + Streamlit) end-to-end | All | M3-05, M3-06, INT-02 | Demo runs smoothly on target Windows machine with clear steps | Demo checklist verified | TODO |
| INT-05 | P2 | Finalize documentation & submission summary | All | INT-02, INT-04 | `README.md`, `SPEC.md`, `BACKLOG.md` reflect final results & metrics | Up-to-date docs | TODO |
