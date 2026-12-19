"""End-to-end pipeline orchestrator for Baseline and Improved modes.

Owner: Member 3
Backlog: M3-03
"""

from __future__ import annotations

from pathlib import Path

from veridoc.schemas import ExecutionMode, PipelineResult


class VeriDocPipeline:
    """Runs ingestion, optional preprocessing, OCR, extraction, and validation."""

    def run(
        self,
        file_path: Path,
        mode: ExecutionMode = ExecutionMode.BASELINE,
    ) -> PipelineResult:
        """Process a single invoice/receipt in the requested execution mode.

        Both modes must use identical OCR configuration and extraction logic.

        Args:
            file_path: Path to the input image or PDF file.
            mode: ExecutionMode.BASELINE or ExecutionMode.IMPROVED.

        Returns:
            PipelineResult containing extracted JSON, metadata, and warnings.
        """
        raise NotImplementedError("M3-03: VeriDocPipeline.run is not implemented yet.")
