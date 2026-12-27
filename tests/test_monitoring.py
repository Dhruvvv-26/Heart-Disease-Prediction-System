"""
Additive pytest suite for artifact SHA-256 verification and live input drift monitoring.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import app as fastapi_app
from src.database import reset_db_state
from src.inference import reset_runtime_bundle
from src.monitoring import (
    TRACKED_ARTIFACTS,
    compute_input_drift,
    verify_artifact_checksums,
    write_artifact_checksums,
)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def test_checksum_verification_and_tamper_detection(tmp_path: Path):
    """SHA-256 checksums verify clean artifacts and immediately catch modified files."""
    for name in TRACKED_ARTIFACTS:
        shutil.copy2(MODELS_DIR / name, tmp_path / name)

    assert verify_artifact_checksums(tmp_path)["status"] == "unconfigured"
    write_artifact_checksums(tmp_path)
    assert verify_artifact_checksums(tmp_path)["status"] == "verified"

    (tmp_path / "model_metadata.json").write_text('{"tampered": true}', encoding="utf-8")
    result = verify_artifact_checksums(tmp_path)
    assert result["status"] == "mismatch"
    assert result["mismatches"][0]["file"] == "model_metadata.json"


def test_input_drift_detection_stable_vs_shifted():
    """Drift monitor distinguishes insufficient traffic, stable inputs, and extreme shift."""
    meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    stats = meta["tiers"]["basic"]["training_stats"]

    few = compute_input_drift("basic", stats, [{"age": 50}] * 2, min_samples=5)
    assert few["status"] == "insufficient_samples"

    normal_row = {
        "age": 53.0, "sex": 0, "height": 164.0, "weight": 73.0,
        "ap_hi": 126.0, "ap_lo": 81.0, "cholesterol": 1, "gluc": 1,
        "smoke": 0, "alco": 0, "active": 1,
    }
    stable = compute_input_drift("basic", stats, [normal_row] * 10, min_samples=5)
    assert stable["status"] == "stable"

    shifted_row = {**normal_row, "age": 85.0, "ap_hi": 210.0, "weight": 150.0}
    alert = compute_input_drift("basic", stats, [shifted_row] * 10, min_samples=5)
    assert alert["status"] == "drift_alert"


def test_api_monitoring_drift_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """GET /monitoring/drift and /health artifact integrity work end-to-end."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'drift_api.db'}")
    reset_db_state()
    reset_runtime_bundle()

    with TestClient(fastapi_app) as client:
        health = client.get("/health").json()
        assert health["artifact_integrity"] in ("verified", "unconfigured")

        sample = {
            "age": 54, "sex": 1, "height": 170, "weight": 75,
            "ap_hi": 125, "ap_lo": 80, "cholesterol": 1, "gluc": 1,
            "smoke": 0, "alco": 0, "active": 1,
        }
        for _ in range(5):
            assert client.post("/predict/basic", json=sample).status_code == 200

        drift_res = client.get("/monitoring/drift?mode=basic")
        assert drift_res.status_code == 200
        body = drift_res.json()
        assert body["sample_count"] == 5
        assert body["status"] in ("stable", "watch", "drift_alert")

    reset_db_state()
    reset_runtime_bundle()
