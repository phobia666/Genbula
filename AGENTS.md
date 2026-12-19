# AGENTS.md — VeriDoc Development Rules & Team Governance

> **Project:** VeriDoc — Document Intelligence & Information Extraction Engine  
> **Event / Organization:** GENESIS 2.0 / NEBULA / CEV × ACM  
> **Status:** Single Source of Truth (Read alongside `SPEC.md` and `BACKLOG.md`)

All team members and AI coding agents **must** read `AGENTS.md` and `SPEC.md` before implementing any task, and every change **must** be traceable to a task ID in `BACKLOG.md`.

---

## 1. Core Governance Rules

1. **Docs as Single Source of Truth:** `AGENTS.md`, `SPEC.md`, and `BACKLOG.md` govern the project. If an approved architectural or technical decision changes, update the affected doc(s) in the same pull request.
2. **Contract Freeze:** Common contracts—specifically `src/veridoc/schemas.py`, `src/veridoc/interfaces.py`, API contracts in `SPEC.md`, and `requirements.txt`—must **not** be modified independently by a single member or AI agent without explicit team approval.
3. **Traceability:** Every commit, branch, and pull request must reference a `BACKLOG.md` task ID (e.g., `M1-01`, `M2-03`, `M3-02`, `INT-01`).
4. **No Fabricated Data:** Never invent, hardcode, or guess extracted field values. Missing fields must remain `null` (`None` in Python) or empty lists (`[]`).
5. **Preserve Raw Inputs:** Never modify, overwrite, or delete files in `data/raw/`. All intermediate or preprocessed images must be written in memory or to `data/outputs/` / temporary directories.
6. **Zero Paid APIs / External LLMs:** The entire pipeline must run locally using open-source Python packages listed in `SPEC.md`. Do not add OpenAI, Gemini, Anthropic, AWS Textract, or other external/paid API calls.
7. **Fair Comparison Rule:** Baseline and Improved execution modes must use the **exact same** OCR configuration, extraction logic, validation schema, dataset samples, and evaluation rules. The **only** difference is whether Member 1's preprocessing pipeline runs before OCR.

---

## 2. Team Roles, Ownership Boundaries & Deliverables

To let all three members work in parallel with zero merge conflicts, each member strictly owns their assigned modules.

### Member 1 — Input Ingestion, PDF Handling & OpenCV Preprocessing
- **Owned Paths:**
  - `src/veridoc/ingestion.py`
  - `src/veridoc/pdf_handler.py`
  - `src/veridoc/preprocessing.py`
  - `tests/test_ingestion.py`
  - `tests/test_pdf_handler.py`
  - `tests/test_preprocessing.py`
- **Deliverables:**
  - Safe file loader supporting PNG, JPG/JPEG, TIFF, BMP, WEBP, and PDF without modifying originals.
  - PyMuPDF PDF handler for embedded text detection/extraction and fixed-DPI page rendering to NumPy arrays.
  - Configurable, deterministic OpenCV preprocessing pipeline (grayscale conversion, denoising, deskewing, adaptive thresholding/binarization, contrast enhancement/CLAHE, optional resizing).
  - Step-by-step audit list (`preprocessing_applied`) documenting which transforms ran.
- **Must Not Edit Independently:** OCR logic, Regex extraction rules, Pydantic schemas, evaluation metrics, FastAPI routes, or Streamlit UI.

### Member 2 — OCR Integration, Information Extraction, Regex & Pydantic Schemas
- **Owned Paths:**
  - `src/veridoc/schemas.py` *(shared contract — PR requires review from Member 1 & Member 3)*
  - `src/veridoc/ocr.py`
  - `src/veridoc/extraction.py`
  - `src/veridoc/validation.py`
  - `tests/test_schemas.py`
  - `tests/test_ocr.py`
  - `tests/test_extraction.py`
  - `tests/test_validation.py`
- **Deliverables:**
  - Shared Pydantic v2 schemas (`ExtractedDocument`, `LineItem`, `OCRResult`, `PipelineResult`, evaluation report models).
  - PaddleOCR wrapper returning normalized text, bounding boxes, token confidences, and mean confidence with a single shared deterministic configuration.
  - Regex- and layout-aware field extractor for `merchant`, `invoice_number`, `date`, `items`, `subtotal`, `tax`, and `total`.
  - Validation layer enforcing schema constraints, recording `missing_fields`, and emitting non-fatal `warnings` (e.g., subtotal + tax != total).
- **Must Not Edit Independently:** Image preprocessing operations, PDF rendering internals, raw dataset files, evaluation scripts, FastAPI routes, or Streamlit UI.

### Member 3 — Dataset, Ground Truth, Evaluation, Pipeline Integration, FastAPI & Streamlit
- **Owned Paths:**
  - `data/raw/` (read-only once frozen)
  - `data/ground_truth/`
  - `src/veridoc/pipeline.py`
  - `src/veridoc/evaluation.py`
  - `src/veridoc/api/app.py`
  - `src/veridoc/frontend/app.py`
  - `tests/test_pipeline.py`
  - `tests/test_evaluation.py`
  - `tests/test_api.py`
- **Deliverables:**
  - At least 20 fictional, manually labelled invoices/receipts spanning clean, noisy, and difficult categories with matching ground-truth JSON files in `data/ground_truth/`.
  - Pipeline orchestrator executing both `baseline` and `improved` modes via the shared module interfaces.
  - Repeatable evaluation suite computing field-level accuracy, document-level exact-match accuracy, missing-field rate, and baseline-vs-improved comparison reports (JSON/CSV/pandas).
  - FastAPI backend exposing health check, document extraction, and evaluation endpoints.
  - Streamlit demo UI supporting file upload, side-by-side baseline vs. improved extraction, structured JSON view, and evaluation dashboard.
- **Must Not Edit Independently:** OpenCV preprocessing internals, PaddleOCR engine configuration, Regex extraction patterns, or Pydantic schema definitions without team approval.

---

## 3. Collaboration & Integration Rules

1. **Work Against Interfaces:** Import and code against the abstract protocols and signatures in `src/veridoc/interfaces.py` and data models in `src/veridoc/schemas.py`. Use mocks/fixtures in unit tests until sibling modules are ready.
2. **Contract Change Protocol:**
   - Open an issue/proposal describing the needed change to `schemas.py`, `interfaces.py`, or `SPEC.md`.
   - Get approval from all affected members.
   - Update `SPEC.md` and the contract file in the same PR.
3. **Sync Checkpoints:**
   - **Checkpoint 1:** Scaffold merged, all members agree on `schemas.py` and `interfaces.py`.
   - **Checkpoint 2:** Member 1 returns `IngestedDocument` / preprocessed images; Member 2 returns `OCRResult` and `ExtractionResult` on sample fixtures; Member 3 finishes >= 10 initial ground-truth samples.
   - **Checkpoint 3:** End-to-end `pipeline.py` connects M1 → M2 in both modes; Member 3 completes >= 20 samples and runs first baseline vs. improved evaluation.
   - **Checkpoint 4:** FastAPI + Streamlit demo polished, tests passing, evaluation report generated.

---

## 4. Coding Standards

- **Language:** Python 3.11+
- **Type Hints:** Required on all public functions, methods, and return types.
- **Docstrings:** Short Google-style docstrings on every module and public function/class.
- **Formatting & Style:** Follow PEP 8, 4-space indentation, `snake_case` for functions/variables/modules, `PascalCase` for classes/Pydantic models, `UPPER_SNAKE_CASE` for constants. Line length <= 100 characters.
- **Simplicity:** Keep functions small, modular, readable, and beginner-friendly. Avoid unnecessary frameworks, ORMs, databases, or over-abstracted design patterns.
- **Error Handling:** Raise clear, domain-specific exceptions (or `ValueError` / `FileNotFoundError`) with actionable messages. Never silently swallow exceptions.
- **Logging:** Use Python's built-in `logging` module (`logger = logging.getLogger(__name__)`). Avoid `print()` in `src/veridoc/`.
- **Paths:** Use `pathlib.Path` for all filesystem operations so code works identically on Windows and POSIX.

---

## 5. Git Workflow

- **Branch Naming:** `<member-id>/<task-id>-<short-slug>` (e.g., `m1/M1-02-opencv-deskew`, `m2/M2-03-regex-totals`, `m3/M3-05-fastapi-extract`).
- **Commit Messages:** Conventional format with task ID: `<type>(<task-id>): <concise summary>`  
  Examples:
  - `feat(M1-03): implement adaptive thresholding and CLAHE`
  - `fix(M2-04): handle comma decimal separators in total regex`
  - `test(M3-04): add unit tests for exact-match evaluator`
  - `docs(INIT-01): add AGENTS.md, SPEC.md, and BACKLOG.md`
- **Pull Requests:**
  - Must reference the `BACKLOG.md` task ID and update its status.
  - Must pass `pytest` locally before requesting review.
  - Keep PRs small and focused on one backlog task.
  - Require at least **1 peer review** for module PRs and **2 peer reviews** for shared contract PRs.
- **Never commit:** Virtual environments (`.venv/`), caches (`__pycache__/`, `.pytest_cache/`), downloaded OCR model weights, secrets (`.env`), or temporary output artifacts.

---

## 6. Testing Responsibilities

- **Every member** writes unit tests for the modules they own under `tests/`.
- Unit tests must be fast, deterministic, and runnable **without** downloading PaddleOCR weights (use fakes/mocks or synthetic images).
- Integration tests that invoke real PaddleOCR must be marked with `@pytest.mark.slow` or `@pytest.mark.ocr` so fast CI checks stay quick.
- Target baseline: Every public function has at least one happy-path test and one edge-case / error-path test.
- Run tests from repo root: `pytest`

---

## 7. Instructions for AI Coding Agents

When assisting any team member on VeriDoc:

1. **Read First:** Always inspect `AGENTS.md`, `SPEC.md`, and the relevant task in `BACKLOG.md` before writing code.
2. **Respect Ownership:** Only edit files owned by the requested member/task unless explicitly asked to perform a shared integration change.
3. **Never Break Contracts:** Do not alter `schemas.py`, `interfaces.py`, or API response shapes silently. If a change is required, flag it explicitly to the user and propose updating `SPEC.md`.
4. **Stay Minimal & Free:** Do not introduce paid APIs, cloud services, databases, auth systems, or heavy unlisted dependencies.
5. **Preserve Evidence:** Never modify `data/raw/` files or fake evaluation metrics.
6. **Verify Changes:** Run `pytest` (or the relevant test subset) after every code change and report exact results.
7. **Sync Docs:** When completing a task or changing behavior, remind/update `BACKLOG.md` status and relevant docs.
