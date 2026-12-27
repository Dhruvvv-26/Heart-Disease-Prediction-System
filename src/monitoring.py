"""
Artifact integrity verification (SHA-256 checksums) and lightweight live input
data-drift monitoring comparing logged inference traffic against training-cohort
statistics stored in model_metadata.json.

CLI usage:
    python -m src.monitoring --write-checksums
    python -m src.monitoring --verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.preprocessing import CardioFeatureEngineer, TIER_SCHEMAS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
CHECKSUM_FILE = "checksums.json"
TRACKED_ARTIFACTS = ("basic_model.joblib", "full_model.joblib", "model_metadata.json")


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming 64 KB chunks."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_artifact_checksums(models_dir: Path = MODELS_DIR) -> Dict[str, str]:
    """Generate and persist SHA-256 checksums for trained model artifacts."""
    checksums: Dict[str, str] = {}
    for name in TRACKED_ARTIFACTS:
        path = models_dir / name
        if not path.exists():
            raise FileNotFoundError(f"Cannot hash missing artifact: {path}")
        checksums[name] = compute_file_sha256(path)

    out_path = models_dir / CHECKSUM_FILE
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(checksums, f, indent=2, sort_keys=True)
    return checksums


def verify_artifact_checksums(models_dir: Path = MODELS_DIR) -> Dict[str, Any]:
    """
    Verify serialized artifacts against models/checksums.json.
    Returns status: 'verified', 'unconfigured' (no checksums.json yet), or 'mismatch'.
    """
    manifest_path = models_dir / CHECKSUM_FILE
    if not manifest_path.exists():
        return {"status": "unconfigured", "checked": 0, "mismatches": []}

    with open(manifest_path, "r", encoding="utf-8") as f:
        expected: Dict[str, str] = json.load(f)

    mismatches: List[Dict[str, str]] = []
    for name, exp_hash in expected.items():
        path = models_dir / name
        if not path.exists():
            mismatches.append({"file": name, "reason": "missing"})
            continue
        actual = compute_file_sha256(path)
        if actual != exp_hash:
            mismatches.append({"file": name, "reason": "hash_mismatch"})

    return {
        "status": "mismatch" if mismatches else "verified",
        "checked": len(expected),
        "mismatches": mismatches,
    }


def compute_input_drift(
    mode: str,
    training_stats: Dict[str, Any],
    payloads: List[Dict[str, Any]],
    min_samples: int = 5,
) -> Dict[str, Any]:
    """
    Compare recent logged inference payloads against training-cohort quantiles
    and standardized mean shifts (z-shift) for numeric features.
    """
    n = len(payloads)
    if n < min_samples:
        return {
            "mode": mode,
            "status": "insufficient_samples",
            "sample_count": n,
            "min_samples_required": min_samples,
            "features": [],
        }

    raw_cols = TIER_SCHEMAS[mode]["raw_inputs"]
    df = pd.DataFrame(payloads)
    missing_raw = [c for c in raw_cols if c not in df.columns]
    if missing_raw:
        return {
            "mode": mode,
            "status": "schema_incomplete",
            "sample_count": n,
            "min_samples_required": min_samples,
            "features": [],
        }

    df = df[raw_cols].copy()
    if mode == "basic":
        df = CardioFeatureEngineer().transform(df)

    num_stats = training_stats.get("numeric", {})
    skip_discrete = {"cholesterol", "gluc"}
    feature_reports: List[Dict[str, Any]] = []
    any_alert = False
    any_watch = False

    for col in TIER_SCHEMAS[mode]["numeric"]:
        if col in skip_discrete or col not in num_stats or col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if vals.empty:
            continue

        ref = num_stats[col]
        train_mean = float(ref["mean"])
        train_std = max(float(ref["std"]), 1e-6)
        p01 = float(ref["p01"])
        p99 = float(ref["p99"])

        live_mean = float(vals.mean())
        z_shift = (live_mean - train_mean) / train_std
        oor_rate = float(((vals < p01) | (vals > p99)).mean())

        if abs(z_shift) >= 1.0 or oor_rate >= 0.20:
            f_status = "drift_alert"
            any_alert = True
        elif abs(z_shift) >= 0.5 or oor_rate >= 0.10:
            f_status = "watch"
            any_watch = True
        else:
            f_status = "stable"

        feature_reports.append(
            {
                "feature": col,
                "train_mean": round(train_mean, 2),
                "live_mean": round(live_mean, 2),
                "z_shift": round(float(z_shift), 3),
                "out_of_range_rate": round(oor_rate, 3),
                "status": f_status,
            }
        )

    overall = "drift_alert" if any_alert else ("watch" if any_watch else "stable")
    return {
        "mode": mode,
        "status": overall,
        "sample_count": n,
        "min_samples_required": min_samples,
        "features": feature_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Artifact checksum manager")
    parser.add_argument("--write-checksums", action="store_true", help="Write models/checksums.json")
    parser.add_argument("--verify", action="store_true", help="Verify models against checksums.json")
    args = parser.parse_args()

    if args.write_checksums:
        hashes = write_artifact_checksums()
        print("Wrote models/checksums.json:")
        for k, v in hashes.items():
            print(f"  {k}: {v[:16]}...")
    elif args.verify:
        result = verify_artifact_checksums()
        print(json.dumps(result, indent=2))
        if result["status"] == "mismatch":
            sys.exit(1)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
    