# Lensify — Architecture & Dependency Compatibility

> Companion visual guide to [SPEC.md](SPEC.md).

---

## 1. End-to-End Pipeline Architecture

```mermaid
flowchart LR
    A["Raw Input<br/>(PNG / JPG / PDF)"] --> B["Ingestion & PDF Handler<br/>(Member 1)"]
    B -->|"Baseline Mode"| D["PaddleOCR Engine<br/>(Member 2)"]
    B -->|"Improved Mode"| C["OpenCV Preprocessing<br/>(Member 1)"]
    C --> D
    D --> E["Regex Extraction<br/>(Member 2)"]
    E --> F["Pydantic Validation<br/>(Member 2)"]
    F --> G["Evaluation Engine<br/>(Member 3)"]
    F --> H["FastAPI Backend<br/>(Member 3)"]
    H --> I["Streamlit UI<br/>(Member 3)"]
```

### Fairness Guarantee
Both **Baseline** and **Improved** modes invoke the exact same:
- `OCREngine` instance & configuration
- `extract_fields()` Regex rules
- `validate_extracted_data()` Pydantic schema checks
- Ground-truth dataset & scoring logic

Only the optional `preprocess_image()` step differs between modes.

---

## 2. Module Dependency Graph

```mermaid
flowchart TD
    S["schemas.py (Shared Contract)"]
    I["interfaces.py (Shared Contract)"]

    M1A["ingestion.py (M1)"]
    M1B["pdf_handler.py (M1)"]
    M1C["preprocessing.py (M1)"]

    M2A["ocr.py (M2)"]
    M2B["extraction.py (M2)"]
    M2C["validation.py (M2)"]

    M3P["pipeline.py (M3)"]
    M3E["evaluation.py (M3)"]
    M3API["api/app.py (M3)"]
    M3UI["frontend/app.py (M3)"]

    I --> S
    M1A --> S
    M1A --> M1B
    M1C --> S
    M2A --> S
    M2B --> S
    M2C --> S

    M3P --> M1A
    M3P --> M1C
    M3P --> M2A
    M3P --> M2B
    M3P --> M2C
    M3P --> S

    M3E --> S
    M3API --> M3P
    M3API --> M3E
    M3UI --> M3P
    M3UI --> M3E
```

---

## 3. Dependency Compatibility Concerns (Windows)

Before installing packages, watch out for these known compatibility issues:

| Concern | Details | Mitigation Adopted |
| --- | --- | --- |
| **Python Version vs. PaddlePaddle** | `paddlepaddle` CPU wheels on Windows historically lag behind Python 3.13/3.14. | Target **Python 3.11 (64-bit)** explicitly (`py -3.11 -m venv .venv`). |
| **NumPy 2.x ABI Breakage** | `paddlepaddle 2.6.x` and several `paddleocr 2.x` builds fail or emit binary incompatibility errors with `numpy>=2.0`. | Pin `numpy>=1.24.0,<2.0.0` in `requirements.txt` and `pyproject.toml`. |
| **PaddleOCR 2.x vs. 3.x API** | `paddleocr 3.x` changed constructor flags and return structures relative to `2.x`. | Pin `paddleocr>=2.7.3,<2.10.0` with `paddlepaddle>=2.6.1,<2.7.0`. |
| **OpenCV Package Conflict** | Installing both `opencv-python` and `opencv-python-headless` breaks `cv2` imports. | Standardize on `opencv-python-headless>=4.8.0,<4.11.0`. |
| **PyMuPDF Import Name** | Installed as `pymupdf`; traditionally imported as `fitz` (or `pymupdf` in 1.24+). | Documented clearly; Member 1 should use `import pymupdf` (PyMuPDF 1.24+). |
| **FastAPI Multipart Uploads** | `UploadFile` / `File(...)` fails at runtime without `python-multipart`. | Included explicitly in `requirements.txt`. |
| **First-Run OCR Weight Downloads** | PaddleOCR downloads model weights to `~/.paddleocr/` on first execution; offline runs fail if weights aren't cached. | Keep unit tests mocked/offline; mark real OCR tests with `@pytest.mark.ocr`. |
| **Windows C++ Runtime** | Fresh Windows environments may miss DLLs needed by OpenCV / PaddlePaddle. | Document installing Microsoft Visual C++ Redistributable (x64) in `README.md`. |
