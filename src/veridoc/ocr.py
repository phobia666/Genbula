"""PaddleOCR wrapper module for VeriDoc.

Owner: Member 2
Backlog: M2-02

Important: Baseline and Improved execution modes must share the exact same
OCREngine configuration (see AGENTS.md Section 1.7).
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from veridoc.schemas import OCRResult, OCRToken

logger = logging.getLogger(__name__)

DEFAULT_ENGINE_VERSION = "paddleocr-2.x"


class OCREngine:
    """Deterministic wrapper around PaddleOCR returning normalized OCRResult."""

    def __init__(
        self,
        lang: str = "en",
        use_angle_cls: bool = True,
        ocr_client: Optional[Any] = None,
    ) -> None:
        self.lang = lang
        self.use_angle_cls = use_angle_cls
        self._ocr: Optional[Any] = ocr_client

    def _get_ocr(self) -> Any:
        """Lazily initialize and reuse a single PaddleOCR instance."""
        if self._ocr is None:
            from paddleocr import PaddleOCR  # type: ignore[import-not-found]

            self._ocr = PaddleOCR(
                use_angle_cls=self.use_angle_cls,
                lang=self.lang,
                use_gpu=False,
                show_log=False,
            )
            logger.info(
                "Initialized PaddleOCR (lang=%s, use_angle_cls=%s, use_gpu=False)",
                self.lang,
                self.use_angle_cls,
            )
        return self._ocr

    def _validate_image(self, image: Any) -> None:
        """Validate that image is a non-empty 2D or 3D image array."""
        if image is None or not hasattr(image, "shape") or not hasattr(image, "size"):
            raise ValueError("image must be a non-empty NumPy array.")
        if int(image.size) == 0:
            raise ValueError("image array is empty.")
        shape = tuple(image.shape)
        if len(shape) == 2:
            return
        if len(shape) == 3 and shape[2] in (1, 3, 4):
            return
        raise ValueError(f"Unsupported image shape for OCR: {shape}")

    def _is_blank_image(self, image: Any) -> bool:
        """Return True if all pixel values in the image are identical."""
        return bool(image.min() == image.max())

    def _empty_result(self, page_number: int) -> OCRResult:
        return OCRResult(
            page_number=page_number,
            raw_text="",
            tokens=[],
            mean_confidence=0.0,
            engine_version=DEFAULT_ENGINE_VERSION,
        )

    def _parse_paddle_output(self, raw_output: Any) -> list[OCRToken]:
        """Parse PaddleOCR 2.x output lines into normalized OCRToken items."""
        if not raw_output:
            return []

        lines = raw_output[0] if isinstance(raw_output, list) else []
        if not lines:
            return []

        tokens: list[OCRToken] = []
        for entry in lines:
            if not entry or len(entry) != 2:
                logger.warning("Skipping malformed PaddleOCR entry: %r", entry)
                continue
            raw_bbox, text_info = entry
            if not text_info or len(text_info) != 2:
                logger.warning("Skipping malformed PaddleOCR text info: %r", text_info)
                continue
            text_raw, conf_raw = text_info
            text = str(text_raw).strip()
            if not text:
                continue
            try:
                confidence = max(0.0, min(1.0, float(conf_raw)))
                bbox = [[float(pt[0]), float(pt[1])] for pt in (raw_bbox or [])]
            except (TypeError, ValueError, IndexError):
                logger.warning("Skipping PaddleOCR entry with invalid values: %r", entry)
                continue
            tokens.append(OCRToken(text=text, confidence=confidence, bbox=bbox))
        return tokens

    def run(self, image: Any, page_number: int = 1) -> OCRResult:
        """Run OCR on a single NumPy image array.

        Args:
            image: NumPy image array (BGR or grayscale).
            page_number: 1-indexed page number.

        Returns:
            Normalized OCRResult with raw_text, tokens, and mean confidence.

        Raises:
            ValueError: If page_number < 1 or image is invalid/empty.
        """
        if page_number < 1:
            raise ValueError(f"page_number must be >= 1, got {page_number}")

        self._validate_image(image)
        if self._is_blank_image(image):
            logger.debug("Blank image detected on page %d; skipping OCR.", page_number)
            return self._empty_result(page_number)

        raw_output = self._get_ocr().ocr(image, cls=self.use_angle_cls)
        tokens = self._parse_paddle_output(raw_output)
        if not tokens:
            return self._empty_result(page_number)

        raw_text = "\n".join(token.text for token in tokens)
        mean_confidence = sum(token.confidence for token in tokens) / len(tokens)
        return OCRResult(
            page_number=page_number,
            raw_text=raw_text,
            tokens=tokens,
            mean_confidence=mean_confidence,
            engine_version=DEFAULT_ENGINE_VERSION,
        )
