"""PaddleOCR wrapper module for VeriDoc.

Owner: Member 2
Backlog: M2-02

Important: Baseline and Improved execution modes must share the exact same
OCREngine configuration (see AGENTS.md Section 1.7).
"""

from __future__ import annotations

from typing import Any

from veridoc.schemas import OCRResult


class OCREngine:
    """Deterministic wrapper around PaddleOCR returning normalized OCRResult."""

    def __init__(self, lang: str = "en", use_angle_cls: bool = True) -> None:
        self.lang = lang
        self.use_angle_cls = use_angle_cls
        self._ocr: Any = None

    def run(self, image: Any, page_number: int = 1) -> OCRResult:
        """Run OCR on a single NumPy image array.

        Args:
            image: NumPy image array (BGR or grayscale).
            page_number: 1-indexed page number.

        Returns:
            Normalized OCRResult with raw_text, tokens, and mean confidence.
        """
        raise NotImplementedError("M2-02: OCREngine.run is not implemented yet.")
