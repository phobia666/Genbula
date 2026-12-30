# SPEC.md — VeriDoc Technical Specification

> **Project:** VeriDoc — Document Intelligence & Information Extraction Engine  
> **Event / Organization:** GENESIS 2.0 / NEBULA / CEV × ACM  
> **Version:** 0.1.0 (Initial Architecture & Contract Specification)  
> **Single Source of Truth:** Must stay synchronized with `AGENTS.md` and `BACKLOG.md`.

---

## 1. Problem Statement & Project Objectives

### 1.1 Problem Statement
Scanned receipts and invoices frequently suffer from noise, skew, uneven lighting, low contrast, shadows, and blur. Running OCR directly on raw inputs often leads to garbled characters, missed line items, misread totals, and broken downstream automation.

### 1.2 Primary Objective
Build a modular, local, open-source Python pipeline that ingests images and PDFs of invoices/receipts, optionally applies OpenCV image preprocessing, extracts text via PaddleOCR, converts extracted text into validated structured JSON using Regex and Pydantic, and **quantitatively measures whether preprocessing improves information extraction accuracy**.

### 1.3 Non-Goals (Out of Scope)
- Paid APIs or external LLM dependencies.
- User authentication, role-based access control, or multi-tenancy.
- Relational/NoSQL databases or persistent cloud storage.
- Training custom deep learning OCR models from scratch.
- Non-invoice/receipt document types during the initial milestone.

---

## 2. Technology Stack

| Layer | Technology | Purpose |
| --- | --- | --- |
| Language | Python 3.11+ | Core runtime |
| Image Processing | OpenCV (`opencv-python-headless` or `opencv-python`) + NumPy | Denoising, deskewing, thresholding, contrast enhancement |
| PDF Handling | PyMuPDF (`pymupdf` / `fitz`) | Embedded text detection/extraction and page rendering |
| OCR Engine | PaddleOCR + PaddlePaddle (CPU) | Local text detection and recognition |
| Extraction | Python `re` (Regex) | Deterministic field & line-item extraction |
| Validation | Pydantic v2 | Strict JSON schema validation |
| Backend API | FastAPI + Uvicorn + `python-multipart` | REST API for extraction & evaluation |
| Frontend UI | Streamlit | Interactive demo & comparison UI |
| Evaluation & Testing | pandas + pytest (+ httpx for FastAPI tests) | Metrics, reports, unit & integration testing |

> **Compatibility Note (Windows & Python):**  
> `paddlepaddle` and `paddleocr` have strict wheel availability for Python versions and `numpy` versions. **Python 3.11 (64-bit)** is the strongly recommended runtime on Windows to minimize build failures and dependency conflicts. See `README.md` and `architecture.md` for full compatibility guidance.

---

## 3. System Architecture

### 3.1 Execution Modes
The system **must** support two execution modes using the **same** OCR configuration, extraction logic, and Pydantic schema:

- **Mode A — Baseline (`baseline`):**  
  `Original Input → Ingestion / PDF Render → OCR → Regex Extraction → Pydantic Validation → JSON`
- **Mode B — Improved (`improved`):**  
  `Original Input → Ingestion / PDF Render → OpenCV Preprocessing → OCR → Regex Extraction → Pydantic Validation → JSON`

### 3.2 High-Level Data Flow

```text
  [Raw File: PNG/JPG/PDF]
            │
            ▼
   ┌──────────────────┐
   │  1. Ingestion    │  (Member 1: ingestion.py, pdf_handler.py)
   │  & PDF Handling  │
   └────────┬─────────┘
            │  IngestedDocument (list[IngestedPage])
            ├───────────────────────────────────────────┐
            │ (baseline)                                │ (improved)
            │                                           ▼
            │                              ┌─────────────────────────┐
            │                              │  2. Image Preprocessing │ (Member 1: preprocessing.py)
            │                              │  (OpenCV + NumPy)       │
            │                              └────────────┬────────────┘
            ▼                                           ▼
   ┌────────────────────────────────────────────────────────────┐
   │  3. OCR Engine (PaddleOCR — identical config both modes)   │ (Member 2: ocr.py)
   └────────────────────────────┬───────────────────────────────┘
                                │  OCRResult (raw_text, tokens, confidence)
                                ▼
   ┌────────────────────────────────────────────────────────────┐
   │  4. Information Extraction (Regex rules)                   │ (Member 2: extraction.py)
   └────────────────────────────┬───────────────────────────────┘
                                │  raw extracted dict
                                ▼
   ┌────────────────────────────────────────────────────────────┐
   │  5. JSON Validation (Pydantic v2 + missing-field audit)    │ (Member 2: validation.py, schemas.py)
   └────────────────────────────┬───────────────────────────────┘
                                │  PipelineResult
            ┌───────────────────┴──────────────────┐
            ▼                                      ▼
   ┌──────────────────┐                 ┌───────────────────────┐
   │  6. Evaluation   │                 │  7. API & Frontend    │ (Member 3)
   │  (evaluation.py) │                 │  FastAPI + Streamlit  │
   └──────────────────┘                 └───────────────────────┘
```

### 3.3 Preprocessing & OCR Input-Selection Strategy
- **Original Input Preservation (Implemented):** Raw files under `data/raw/` and loaded page arrays are never mutated. Preprocessing always operates on a copy, and Baseline mode passes the original image directly to OCR.
- **Supported Preprocessing Stages (Implemented):** `resize` and `deskew` run by default in `DEFAULT_PREPROCESSING_CONFIG` to preserve anti-aliased strokes, currency symbols, decimal points, and small characters for PaddleOCR. `grayscale`, `denoise`, `sharpen`, `clahe`, and hard binarization (`adaptive_threshold` / `otsu_threshold`) remain available as opt-in configuration flags.
- **Adaptive OCR Input Selection (Planned / Pending):** Selecting preprocessing stages dynamically per page using `ImageQualityMetrics` and OCR signals is **not yet implemented** (tracked under `M1-W2-06`).
- **Original-Image Fallback (Planned / Pending):** Automatically falling back to the un-preprocessed original image when a preprocessed OCR pass degrades recognition confidence is **not yet implemented** (tracked under `M1-W2-06`).

---

## 4. Repository & Folder Structure

```text
VeriDoc/
├── AGENTS.md                     # Team rules, ownership, Git & AI guidelines
├── SPEC.md                       # Complete technical specification (this file)
├── BACKLOG.md                    # Actionable task backlog (M1, M2, M3, Shared)
├── README.md                     # Project overview & Windows setup guide
├── architecture.md               # Visual architecture & compatibility notes
├── requirements.txt              # Python dependencies
├── pyproject.toml                # Package metadata & pytest configuration
├── .gitignore                    # Ignored files (venv, caches, weights, outputs)
├── data/
│   ├── raw/                      # Original fictional inputs (read-only)
│   │   ├── clean/
│   │   ├── noisy/
│   │   └── difficult/
│   ├── ground_truth/             # Manually labelled expected JSON files
│   └── outputs/                  # Generated evaluation reports & temp artifacts (gitignored)
├── src/
│   └── veridoc/
│       ├── __init__.py
│       ├── schemas.py            # Shared Pydantic v2 schemas (CONTRACT)
│       ├── interfaces.py         # Module protocols & signatures (CONTRACT)
│       ├── ingestion.py          # Member 1: Input file loading & validation
│       ├── pdf_handler.py        # Member 1: PyMuPDF text extraction & rendering
│       ├── preprocessing.py      # Member 1: OpenCV preprocessing pipeline
│       ├── ocr.py                # Member 2: PaddleOCR wrapper
│       ├── extraction.py         # Member 2: Regex-based field extraction
│       ├── validation.py         # Member 2: Pydantic validation & consistency checks
│       ├── pipeline.py           # Member 3: Baseline vs. improved orchestrator
│       ├── evaluation.py         # Member 3: Accuracy & comparison evaluator
│       ├── api/
│       │   ├── __init__.py
│       │   └── app.py            # Member 3: FastAPI application
│       └── frontend/
│           ├── __init__.py
│           └── app.py            # Member 3: Streamlit demo interface
└── tests/
    ├── __init__.py
    ├── conftest.py               # Shared pytest fixtures
    ├── test_schemas.py           # Member 2
    ├── test_ingestion.py         # Member 1
    ├── test_pdf_handler.py       # Member 1
    ├── test_preprocessing.py     # Member 1
    ├── test_ocr.py               # Member 2
    ├── test_extraction.py        # Member 2
    ├── test_validation.py        # Member 2
    ├── test_pipeline.py          # Member 3
    ├── test_evaluation.py        # Member 3
    └── test_api.py               # Member 3
```

---

## 5. Shared JSON Schema Contract

Defined authoritatively in `src/veridoc/schemas.py`. Any change requires team approval.

### 5.1 Primary Extracted Document (`ExtractedDocument`)

```json
{
  "merchant": "FreshMart Grocery",
  "invoice_number": "INV-2026-0042",
  "date": "2026-12-10",
  "items": [
    {
      "name": "Whole Milk 1L",
      "quantity": 2.0,
      "price": 120.0
    },
    {
      "name": "Sourdough Bread",
      "quantity": 1.0,
      "price": 85.0
    }
  ],
  "subtotal": 205.0,
  "tax": 10.25,
  "total": 215.25
}
```

### 5.2 Field Definitions & Null Rules

| Field | Type | Missing Representation | Notes |
| --- | --- | --- | --- |
| `merchant` | `str \| null` | `null` | Store/vendor name, trimmed |
| `invoice_number` | `str \| null` | `null` | Invoice/receipt ID as printed |
| `date` | `str \| null` | `null` | ISO `YYYY-MM-DD` preferred; else trimmed string |
| `items` | `list[LineItem]` | `[]` | Ordered list of extracted line items |
| `items[].name` | `str` | *(required per item)* | Item description, trimmed |
| `items[].quantity` | `float \| null` | `null` | Non-negative number (`>= 0`) |
| `items[].price` | `float \| null` | `null` | Non-negative number (`>= 0`), line price as printed |
| `subtotal` | `float \| null` | `null` | Non-negative number (`>= 0`) |
| `tax` | `float \| null` | `null` | Non-negative number (`>= 0`) |
| `total` | `float \| null` | `null` | Non-negative number (`>= 0`) |

### 5.3 Pipeline Output (`PipelineResult`)

Wraps `ExtractedDocument` with execution metadata:
- `document_id: str`
- `source_filename: str`
- `mode: "baseline" | "improved"`
- `input_type: "image" | "pdf"`
- `page_count: int`
- `ocr_mean_confidence: float | null`
- `extracted: ExtractedDocument`
- `missing_fields: list[str]`
- `warnings: list[str]`
- `processing_time_ms: float`
- `preprocessing_applied: list[str]`

---

## 6. Module Interfaces & Contracts

Defined authoritatively in `src/veridoc/interfaces.py`:

- **Member 1**
  - `load_document(file_path: Path) -> IngestedDocument`
  - `extract_pdf_text(file_path: Path) -> list[Optional[str]]`
  - `render_pdf_pages(file_path: Path, dpi: int = 300) -> list[Any]`
  - `preprocess_image(image: Any, config: Optional[dict[str, Any]] = None) -> tuple[Any, list[str]]`
- **Member 2**
  - `OCREngine.run(image: Any, page_number: int = 1) -> OCRResult`
  - `extract_fields(ocr_text: str, ocr_result: Optional[OCRResult] = None) -> dict[str, Any]`
  - `validate_extracted_data(raw_data: dict[str, Any], raw_text: str = "") -> ExtractionResult`
- **Member 3**
  - `VeriDocPipeline.run(file_path: Path, mode: ExecutionMode = ExecutionMode.BASELINE) -> PipelineResult`
  - `evaluate_mode(predictions: dict[str, ExtractedDocument], ground_truth: dict[str, ExtractedDocument], mode: ExecutionMode) -> EvaluationReport`
  - `compare_modes(baseline: EvaluationReport, improved: EvaluationReport) -> ComparisonReport`

---

## 7. API Contracts (FastAPI)

Base URL (local dev): `http://127.0.0.1:8000`

### `GET /health`
Returns service readiness and version.
```json
{ "status": "ok", "service": "veridoc", "version": "0.1.0" }
```

### `POST /extract`
Multipart file upload (`file`) + query/form parameter `mode` (`"baseline"` | `"improved"`, default `"improved"`).
- **200 OK:** Returns `PipelineResult` JSON.
- **400 Bad Request:** Unsupported file extension or empty upload.
- **422 Unprocessable Entity:** Corrupted/unreadable image or PDF.
- **500 Internal Server Error:** Unexpected processing failure with structured error detail.

### `POST /compare`
Multipart file upload (`file`). Calls `pipeline.compare()` to run **both** `baseline` and `improved` modes once each on the same uploaded document.
- **200 OK:** Returns `{ "baseline": PipelineResult, "improved": PipelineResult, "conflicts": ConflictReport, "baseline_confidence": DocumentConfidence | null, "improved_confidence": DocumentConfidence | null }`. Existing `baseline` and `improved` fields are unchanged.
- **400 Bad Request:** Unsupported file extension, invalid filename, or empty upload.
- **422 Unprocessable Entity:** Corrupted/unreadable image or PDF.
- **500 Internal Server Error:** Unexpected processing failure with structured error detail.

### `GET /evaluation/latest`
Returns the latest saved `ComparisonReport` JSON from `data/outputs/`, or `404 Not Found` if no evaluation report has been generated yet.

---

## 8. Dataset Specification

- **Minimum Size:** 20 manually labelled fictional invoices/receipts.
- **Categories (recommended split):**
  - `data/raw/clean/` — 7+ crisp, well-lit, straight samples.
  - `data/raw/noisy/` — 7+ samples with tilt/skew, shadows, speckle noise, or low contrast.
  - `data/raw/difficult/` — 6+ samples with creases, faint thermal print, dense tables, or mixed layouts.
- **Ground Truth:** Stored in `data/ground_truth/<same_stem>.json` strictly conforming to `ExtractedDocument`.
- **Immutability:** Never alter raw files after freezing the dataset.
- **Privacy:** Only use fictional/synthetic receipts and invoices—no real personal or financial data.

---

## 9. Evaluation Methodology

Both `baseline` and `improved` modes are evaluated on the **exact same** set of ground-truth documents using identical normalization rules:

1. **Field Normalization (for fair scoring):**
   - Strings (`merchant`, `invoice_number`, `date`, `items[].name`): trim whitespace, collapse internal spaces, case-insensitive comparison.
   - Numeric fields (`subtotal`, `tax`, `total`, `items[].quantity`, `items[].price`): compare with tolerance `abs(pred - gt) <= 0.01`.
   - `null` vs `null`: counts as a match. `null` vs non-null: counts as a mismatch **and** increments missing-field count when predicted is `null`.
   - `items`: exact-order or sorted-by-name comparison (default: sorted by normalized `name` so OCR order jitter does not penalize matching items; document this rule in reports).
2. **Metrics:**
   - **Field-Level Accuracy:** `correct_count / total_count` for each top-level field (`merchant`, `invoice_number`, `date`, `items`, `subtotal`, `tax`, `total`).
   - **Document-Level Exact-Match Accuracy:** Percentage of documents where **all** 7 top-level fields match ground truth.
   - **Missing Field Detection:** Count and rate of fields where ground truth is non-null but prediction is `null` or `[]`.
   - **Baseline vs. Improved Delta:** `improved_accuracy - baseline_accuracy` per field and exact-match.
   - **Category-Wise Breakdown (Planned / Pending):** Reporting exact-match, field accuracy, and missing-field rate separately for `clean`, `noisy`, and `difficult` subsets (tracked under `M1-W2-06`).
3. **Repeatable Reports:** Exported to `data/outputs/evaluation_<mode>.json`, `data/outputs/comparison_report.json`, and `data/outputs/field_summary.csv` via `pandas`.

---

## 10. Error Handling Strategy

- **Unsupported file type:** Raise `ValueError` in `ingestion.py`; return HTTP `400` in FastAPI.
- **Missing file:** Raise `FileNotFoundError` in `ingestion.py`.
- **Corrupted / unreadable image or PDF:** Raise `ValueError` with contextual message; return HTTP `422` in FastAPI.
- **Empty OCR output:** Do **not** crash; return `OCRResult` with `raw_text=""`, `tokens=[]`, `mean_confidence=0.0`, and let validation record all fields as missing.
- **Partial extraction failure:** Return valid `ExtractedDocument` with extracted fields populated and unextracted fields set to `null` / `[]`. Append explanations to `warnings`.
- **Arithmetic mismatch** (`subtotal + tax != total` beyond tolerance `0.05`): Do **not** overwrite extracted numbers; add a warning message to `warnings`.

---

## 11. Testing Strategy

- **Unit Tests (fast, offline):** Test every module independently using synthetic NumPy images, tiny fixture files, and mocked OCR outputs.
- **Schema & Validation Tests:** Ensure valid payloads pass, missing fields remain `null`/`[]`, and negative numbers/invalid types fail or produce expected errors.
- **Evaluation Tests:** Verify exact-match, field-level accuracy, missing-field detection, and delta calculation on known prediction/ground-truth pairs.
- **API Tests:** Use FastAPI `TestClient` with a mocked pipeline for fast contract verification.
- **Slow / OCR Tests:** Mark end-to-end PaddleOCR tests with `@pytest.mark.ocr` so they can be run selectively (`pytest -m ocr`).

---

## 12. Acceptance Criteria (Milestone 1 / MVP)

- [ ] Project structure matches Section 4 and installs cleanly on Python 3.11 (Windows).
- [ ] Baseline and Improved modes execute end-to-end using identical OCR & extraction configs.
- [ ] At least 20 fictional labelled invoices/receipts exist across clean, noisy, and difficult sets.
- [ ] Evaluation script produces repeatable JSON & CSV comparison reports.
- [ ] FastAPI endpoints (`/health`, `/extract`, `/compare`, `/evaluation/latest`) pass contract tests.
- [ ] Streamlit app runs locally and visually demonstrates Baseline vs. Improved extraction.
- [ ] All unit tests pass via `pytest` with zero paid API or external LLM usage.
