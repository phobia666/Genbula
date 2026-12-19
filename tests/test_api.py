"""Contract tests for FastAPI backend (Member 3 / M3-05, M3-07)."""

from __future__ import annotations

import pytest


def test_health_endpoint() -> None:
    fastapi = pytest.importorskip("fastapi")
    testclient = pytest.importorskip("fastapi.testclient")
    assert fastapi is not None

    from veridoc.api.app import app

    client = testclient.TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "veridoc"
