"""FastAPI application for VeriDoc.

Owner: Member 3
Backlog: M3-05

Planned endpoints (see SPEC.md Section 7):
    - GET  /health
    - POST /extract
    - POST /compare
    - GET  /evaluation/latest
"""

from __future__ import annotations

from fastapi import FastAPI

from veridoc import __version__

app = FastAPI(
    title="VeriDoc API",
    description="Document Intelligence & Information Extraction Engine",
    version=__version__,
)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return basic service health status."""
    return {"status": "ok", "service": "veridoc", "version": __version__}
