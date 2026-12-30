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
| M3-01 | P0 | Curate/generate >= 20 fictional invoices & receipts (clean, noisy, difficult) | INIT-02 | Stored in `data/raw/{clean,noisy,difficult}/`; no real personal/financial data | 20+ raw sample files | DONE (30 samples: 10 clean, 10 noisy, 10 difficult; `scripts/generate_dataset.py`) |
| M3-02 | P0 | Manually label all 20+ ground-truth JSON files | M3-01, M2-01 | Every file in `data/ground_truth/` validates against `ExtractedDocument` | 20+ JSON files | DONE (30/30 visually labelled, validated & cross-checked) |
| M3-03 | P0 | Implement `pipeline.py` orchestrating `baseline` & `improved` modes | INIT-04, M1-01..M1-03, M2-02..M2-06 | Same OCR & extraction config for both modes; returns `PipelineResult` with timing & metadata | `src/veridoc/pipeline.py` | DONE (code & `tests/test_pipeline.py` exist; PDF embedded-text fast path remains open team decision) |
| M3-04 | P0 | Implement `evaluation.py` metrics & repeatable report exporter | M2-01 | Computes field-level accuracy, exact-match accuracy, missing-field rate & deltas; exports JSON & CSV via pandas | `src/veridoc/evaluation.py` | DONE |
| M3-05 | P0 | Implement FastAPI backend (`src/veridoc/api/app.py`) | M3-03 | `/health`, `/extract`, `/compare`, `/evaluation/latest` conform to `SPEC.md` Section 7 | `src/veridoc/api/app.py` | DONE |
| M3-06 | P0 | Implement Streamlit demo UI (`src/veridoc/frontend/app.py`) | M3-03, M3-04 | Upload receipt/invoice, view side-by-side baseline vs. improved JSON, missing fields & eval summary | `src/veridoc/frontend/app.py`, `tests/test_frontend.py` | IN PROGRESS (UI built with 4 sections + Latest Evaluation Summary incl. `reliability_report.json`; 24 tests in `tests/test_frontend.py`, full suite `224 passed`; live FastAPI `/health`/`/extract`/`/compare`/`/evaluation/latest` & Streamlit HTTP/`AppTest` verified 2026-12-29; only live Chrome visual check remains blocked by `DevToolsActivePort` ENOENT) |
| M3-07 | P0 | Write unit tests for pipeline (mocked), evaluation & FastAPI endpoints | M3-03, M3-04, M3-05 | All tests pass offline using `pytest` and `TestClient` | `tests/test_pipeline.py`, `tests/test_evaluation.py`, `tests/test_api.py` | DONE |
| M3-08 | P1 | Create CLI runner script for batch evaluation on dataset | M3-03, M3-04 | One command evaluates all 20+ samples in both modes and writes `data/outputs/comparison_report.json` | CLI entrypoint in `evaluation.py` | DONE (CLI & `tests/test_evaluation.py` exist; 30-doc reports generated in `data/outputs/`) |
| M3-09 | P1 | Implement conflict detection between Baseline & Improved `PipelineResult` | M3-03, M3-04 | Compares 7 fields + `items` with `evaluation.py` normalization, preserves OCR & page evidence and warnings, never chooses a value | `src/veridoc/conflict_detection.py`, `tests/test_conflict_detection.py` | DONE (numeric-boundary evidence fix verified by 9 tests in `tests/test_conflict_detection.py`) |
| M3-10a | P1 | Add `VeriDocPipeline.compare()` returning Baseline/Improved results, conflicts & confidence | M3-03, M3-09 | Reuses shared OCR engine, passes per-page OCR to `detect_conflicts()`, leaves `run()` unchanged | `src/veridoc/pipeline.py`, `tests/test_pipeline.py` | DONE |
| M3-10b | P1 | Add ground-truth-free per-field confidence scoring & reliability metrics | M3-04, M3-10a | Scores 7 fields from OCR/format/arithmetic signals; exports companion `reliability_report.json` | `src/veridoc/confidence.py`, `tests/test_confidence.py`, `src/veridoc/evaluation.py` | DONE |
| M3-11 | P1 | Extend dataset with 6 deliberate-failure samples (`_09`/`_10`) & validated ground truth | M3-01, M3-02 | 2 clean, 2 noisy, 2 difficult covering wrong total, cut-off tax, blurred date, item-subtotal mismatch & missing invoice number; existing 24 untouched | 6 raw files + 6 JSONs + `scripts/generate_dataset.py` | DONE (automated 6-sample pipeline checks recorded in `CHECKS.md`: 1 PASS, 4 PARTIAL, 1 FAIL; independent human buddy-check pending) |

---

## 5. Integration & Final Verification Tasks (Shared)

| ID | Priority | Task | Owner | Dependencies | Acceptance Criteria | Expected Deliverable | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| INT-01 | P0 | End-to-end smoke test (M1 → M2 → M3) on 3 sample docs | All | M1-06, M2-07, M3-03 | Both modes produce valid `PipelineResult` JSON without errors | Verified smoke-test output | DONE (automated E2E PASS on `clean_01_freshmart.png`, `noisy_08_stationery.pdf`, `clean_09_wrong_total.png` across fairness, `/extract`, `/compare`, conflicts, confidence, validation, eval & `AppTest` — see `CHECKS.md`; independent human buddy sign-off & live Chrome check still pending) |
| INT-02 | P0 | Full 20+ document Baseline vs. Improved evaluation run | All | M3-02, M3-08, INT-01 | Repeatable comparison report saved to `data/outputs/` | `comparison_report.json` + `field_summary.csv` | DONE (30-doc eval re-run & verified @ `2026-12-29T15:59:09.414660+00:00`: EM `6/30->6/30`, FM `151->150/210`, missing `18->24`, VF `16->11`, HCE `25->25`, conflicts `71/24`; outputs in `data/outputs/` & `docs/RESULTS.md`; human buddy sign-off pending) |
| INT-03 | P1 | Tune preprocessing & Regex using evaluation failure analysis | M1, M2, M3 | INT-02 | Changes documented, re-evaluated on same frozen dataset | Updated accuracy report | IN PROGRESS (M3 fixes DONE: `confidence.py` OCR punctuation/header-noise & `no_arithmetic_check`, `evaluation.py` `per_document_diagnostics.json`, `frontend/app.py` Reliability Metrics; 30-doc HCE `25/25 -> 24/19`, 0 false positives; `224 passed`; M1/M2 tuning pending) |
| INT-04 | P1 | Rehearse Windows demo (FastAPI + Streamlit) end-to-end | All | M3-05, M3-06, INT-02 | Demo runs smoothly on target Windows machine with clear steps | Demo checklist verified | TODO |
| INT-05 | P2 | Finalize documentation & submission summary | All | INT-02, INT-04 | `README.md`, `SPEC.md`, `BACKLOG.md` reflect final results & metrics | Up-to-date docs | TODO |

---

## 6. Week 2 — Member 1 (Image Quality & Preprocessing Reliability)

| ID | Priority | Task | Dependencies | Acceptance Criteria | Expected Deliverable | Status |
| --- | --- | --- | --- | --- | --- | --- |
| M1-W2-01 | P0 | Propose shared `ImageQualityMetrics` contract (`blur_variance`, `skew_degrees`, `contrast_stddev`, `brightness_mean`) | M1-03 | Documented locally without modifying `schemas.py` or `interfaces.py` pending team approval | Proposal in `src/veridoc/image_quality.py` | DONE (contract promotion pending M2/M3 approval) |
| M1-W2-02 | P0 | Implement `image_quality.py` (Laplacian blur, projection-profile skew, contrast stddev, brightness mean) | M1-W2-01 | Handles grayscale/BGR/BGRA, blank/sparse images (`skew_degrees=None`), invalid inputs; never mutates source | `src/veridoc/image_quality.py` | DONE |
| M1-W2-03 | P0 | Support per-page (`IngestedDocument`/`IngestedPage`) and before/after preprocessing measurements | M1-W2-02 | Pages evaluated independently; reuses `preprocessing.py` without duplicating or rewriting it | `measure_page_quality`, `measure_document_quality`, `measure_preprocessing_quality` | DONE |
| M1-W2-04 | P0 | Write unit tests for image-quality metrics and run Week 1 regression suite | M1-W2-02, M1-W2-03 | Covers sharp, blurred, rotated, low-contrast, bright, dark, blank, sparse, formats, invalid, multi-page & comparison | `tests/test_image_quality.py` (`185 passed` full suite) | DONE |
| M1-W2-05 | P1 | Promote `ImageQualityMetrics` to `schemas.py` and wire `input_quality` into Member 2's `confidence.py` | M1-W2-01 | Approved by M1, M2, and M3; `SPEC.md` updated in same PR | Shared contract PR | TODO (awaiting team approval) |
| M1-W2-06 | P0 | Fix OpenCV preprocessing regression & improve OCR input quality | M1-03, M1-W2-02, INT-02 | Investigate hard `adaptive_threshold` degradation; compare original, grayscale, denoised, deskewed & thresholded images; preserve thin strokes, currency symbols, decimals & small characters; explore optional/adaptive preprocessing selection; add OCR regression tests; evaluate on full 30-doc benchmark (exact-match, field accuracy, missing-field rate & category-wise results) | `src/veridoc/preprocessing.py`, `tests/test_preprocessing.py`, updated evaluation comparison | IN PROGRESS (default binarization disabled & non-binary defaults benchmarked on 30 docs; adaptive selection & category-wise breakdown pending) |

### Week 2 Member 1 Handoff Notes (for Member 2 `confidence.py`)
- **Module:** `src/veridoc/image_quality.py` (reuses `to_grayscale`, `estimate_blur_score`, `estimate_skew_angle`, and `preprocess_image` from `src/veridoc/preprocessing.py` without changing Week 1 behavior).
- **Available functions:** `measure_blur_variance`, `measure_skew_degrees`, `measure_contrast_stddev`, `measure_brightness_mean`, `measure_image_quality`, `measure_page_quality`, `measure_document_quality`, `compare_image_quality`, `measure_preprocessing_quality`.
- **Metric semantics & limitations:**
  - `blur_variance`: Laplacian variance of grayscale intensity (higher = sharper edges; `0.0` on blank/uniform images; inflated by noise, sharpening, or binarization — not directly comparable across raw vs. thresholded images and no universal threshold).
  - `skew_degrees`: estimated tilt in degrees (`-45.0..45.0`, CCW-positive OpenCV convention; deskew correction = `-skew_degrees`; `None` when blank/sparse `< 50` foreground px or unestimable; bounded by `0.25°` fine sweep; assumes dominant horizontal text lines).
  - `contrast_stddev`: global grayscale standard deviation (`0.0..~127.5`; does not localize faded ink inside shadows).
  - `brightness_mean`: global mean grayscale intensity (`0.0..255.0`; bright paper and dark ink average together).
- **No final confidence score is computed in Member 1's module** — raw physical signals are returned so Member 2 can normalize and combine them inside `confidence.py`.

