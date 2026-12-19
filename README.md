# VeriDoc — Document Intelligence & Information Extraction Engine

> **GENESIS 2.0 / NEBULA / CEV × ACM**

VeriDoc is a modular, local, open-source Python application that ingests scanned receipts, invoices, images, and PDFs, optionally applies OpenCV image preprocessing, extracts text using **PaddleOCR**, parses structured fields with **Regex**, and validates output against **Pydantic** JSON schemas.

Its primary goal is to **measure whether image preprocessing improves information extraction accuracy** by comparing two execution modes under identical OCR and extraction settings:

- **Baseline:** `Original Input → OCR → Extraction → JSON`
- **Improved:** `Original Input → OpenCV Preprocessing → OCR → Extraction → JSON`

---

## Core Documentation (Single Source of Truth)

Read these before writing code:

1. [AGENTS.md](AGENTS.md) — Development rules, team ownership boundaries, Git workflow & AI instructions
2. [SPEC.md](SPEC.md) — Technical specification, shared JSON schema, interfaces, API contracts & evaluation methodology
3. [BACKLOG.md](BACKLOG.md) — Actionable tasks (`P0`/`P1`/`P2`) with dependencies and status tracking
4. [architecture.md](architecture.md) — Visual architecture diagrams & dependency compatibility notes

---

## Team Ownership

| Member | Focus Area | Owned Modules |
| --- | --- | --- |
| **Member 1** | Input ingestion, PDF handling & OpenCV preprocessing | `ingestion.py`, `pdf_handler.py`, `preprocessing.py` |
| **Member 2** | OCR, Regex extraction & Pydantic schemas | `schemas.py` *(contract)*, `ocr.py`, `extraction.py`, `validation.py` |
| **Member 3** | Dataset, ground truth, evaluation, pipeline, FastAPI & Streamlit | `data/`, `pipeline.py`, `evaluation.py`, `api/app.py`, `frontend/app.py` |

---

## Windows Setup Guide (PowerShell)

### Prerequisites
- **Python 3.11 (64-bit)** (strongly recommended for PaddlePaddle/PaddleOCR wheel compatibility on Windows)
- **Git**
- **Microsoft Visual C++ Redistributable (x64)** (required by OpenCV / PaddlePaddle on fresh Windows machines)

### 1. Create and activate a virtual environment
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```
> If PowerShell blocks script activation, run once in the current window:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process`

### 2. Upgrade `pip` and install dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-deps
```

> **Tip for fast initial testing without OCR weights:**  
> You can install core + dev dependencies without PaddleOCR first:
> ```powershell
> pip install -e ".[dev]"
> ```

### 3. Run unit tests
```powershell
pytest
```
To skip slow tests requiring downloaded PaddleOCR weights:
```powershell
pytest -m "not ocr"
```

### 4. Run the FastAPI backend *(after M3-05 is implemented)*
```powershell
uvicorn veridoc.api.app:app --reload --host 127.0.0.1 --port 8000
```
Interactive API docs: `http://127.0.0.1:8000/docs`

### 5. Run the Streamlit demo UI *(after M3-06 is implemented)*
In a second PowerShell terminal (with `.venv` activated):
```powershell
streamlit run src/veridoc/frontend/app.py
```

---

## Extracted Fields (`ExtractedDocument`)

- `merchant` (`str | null`)
- `invoice_number` (`str | null`)
- `date` (`str | null`)
- `items` (`list[{ name, quantity, price }]`, empty `[]` if none found)
- `subtotal` (`float | null`)
- `tax` (`float | null`)
- `total` (`float | null`)

Missing fields are always represented as `null` or `[]`—never fabricated.

---

## Current Status

Project documentation, architecture, shared Pydantic schemas, module interfaces, placeholder modules, and initial pytest structure are scaffolded. See [BACKLOG.md](BACKLOG.md) for next assigned tasks per member.
