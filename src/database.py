"""
Database persistence layer using SQLAlchemy 2.x ORM.
Supports PostgreSQL via DATABASE_URL with automatic fallback to local SQLite
(data/predictions.db). Stores normalized summary fields plus the full anonymized
feature payload JSON for both 'basic' (70k Cardio) and 'full' (UCI Clinical) tiers.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv
from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine, inspect, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SQLITE_PATH = PROJECT_ROOT / "data" / "predictions.db"
DEFAULT_SQLITE_URL = f"sqlite:///{DEFAULT_SQLITE_PATH}"


class Base(DeclarativeBase):
    pass


class PredictionLog(Base):
    """Anonymized audit log for dual-cohort screening predictions."""

    __tablename__ = "prediction_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    mode: Mapped[str] = mapped_column(String(16), nullable=False)
    age: Mapped[float] = mapped_column(Float, nullable=False)
    sex: Mapped[int] = mapped_column(Integer, nullable=False)
    systolic_bp: Mapped[float] = mapped_column(Float, nullable=False)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    risk_probability: Mapped[float] = mapped_column(Float, nullable=False)
    risk_tier: Mapped[str] = mapped_column(String(32), nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)


_ENGINE: Engine | None = None
_SESSION_FACTORY: sessionmaker | None = None
_ACTIVE_BACKEND: str = "Uninitialized"


def _normalize_db_url(raw_url: str) -> str:
    cleaned = raw_url.strip()
    if cleaned.startswith("postgres://"):
        return cleaned.replace("postgres://", "postgresql://", 1)
    return cleaned


def _ensure_schema(engine: Engine) -> None:
    """Create tables; archive older v1/v2 local tables cleanly if payload_json is absent."""
    inspector = inspect(engine)
    if inspector.has_table("prediction_logs"):
        existing_cols = {col["name"] for col in inspector.get_columns("prediction_logs")}
        if "payload_json" not in existing_cols:
            with engine.begin() as conn:
                if engine.dialect.name == "sqlite":
                    if inspector.has_table("prediction_logs_legacy"):
                        conn.execute(text("DROP TABLE prediction_logs_legacy"))
                    conn.execute(
                        text("ALTER TABLE prediction_logs RENAME TO prediction_logs_legacy")
                    )
                else:
                    conn.execute(
                        text(
                            "ALTER TABLE prediction_logs "
                            "ADD COLUMN IF NOT EXISTS systolic_bp FLOAT NOT NULL DEFAULT 0"
                        )
                    )
                    conn.execute(
                        text(
                            "ALTER TABLE prediction_logs "
                            "ADD COLUMN IF NOT EXISTS payload_json TEXT NOT NULL DEFAULT '{}'"
                        )
                    )
    Base.metadata.create_all(bind=engine)


def _build_sqlite_engine(sqlite_url: str = DEFAULT_SQLITE_URL) -> Tuple[Engine, str]:
    if sqlite_url == DEFAULT_SQLITE_URL:
        DEFAULT_SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
        label = f"SQLite ({DEFAULT_SQLITE_PATH.name})"
    else:
        label = "SQLite (custom)"
    engine = create_engine(
        sqlite_url,
        connect_args={"check_same_thread": False},
        future=True,
    )
    _ensure_schema(engine)
    return engine, label


def reset_db_state() -> None:
    """Dispose cached engine/session state (used for isolated pytest runs)."""
    global _ENGINE, _SESSION_FACTORY, _ACTIVE_BACKEND
    if _ENGINE is not None:
        _ENGINE.dispose()
    _ENGINE = None
    _SESSION_FACTORY = None
    _ACTIVE_BACKEND = "Uninitialized"


def init_db(db_url_override: str | None = None) -> str:
    """Initialize DB engine and return a human-readable backend label."""
    global _ENGINE, _SESSION_FACTORY, _ACTIVE_BACKEND

    if _ENGINE is not None and db_url_override is None:
        return _ACTIVE_BACKEND

    if db_url_override is not None:
        reset_db_state()

    target_url = (
        db_url_override if db_url_override is not None else os.getenv("DATABASE_URL", "")
    ).strip()

    if target_url.startswith("sqlite"):
        _ENGINE, _ACTIVE_BACKEND = _build_sqlite_engine(target_url)
    elif target_url:
        try:
            pg_url = _normalize_db_url(target_url)
            engine = create_engine(pg_url, pool_pre_ping=True, future=True)
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            _ensure_schema(engine)
            _ENGINE = engine
            _ACTIVE_BACKEND = "PostgreSQL"
        except Exception as exc:
            _ENGINE, sqlite_label = _build_sqlite_engine()
            _ACTIVE_BACKEND = f"{sqlite_label} (PostgreSQL fallback: {type(exc).__name__})"
    else:
        _ENGINE, _ACTIVE_BACKEND = _build_sqlite_engine()

    _SESSION_FACTORY = sessionmaker(bind=_ENGINE, autoflush=False, autocommit=False)
    return _ACTIVE_BACKEND


def log_prediction(
    features: Dict[str, Any],
    model_name: str,
    risk_probability: float,
    risk_tier: str,
    mode: str = "basic",
) -> int:
    """Persist an anonymized prediction record and return its inserted row ID."""
    if _SESSION_FACTORY is None:
        init_db()

    systolic = float(features.get("ap_hi", features.get("trestbps", 0.0)))
    record = PredictionLog(
        mode=str(mode),
        age=float(features["age"]),
        sex=int(features["sex"]),
        systolic_bp=systolic,
        model_name=str(model_name),
        risk_probability=round(float(risk_probability), 6),
        risk_tier=str(risk_tier),
        payload_json=json.dumps(features, sort_keys=True),
    )

    assert _SESSION_FACTORY is not None
    with _SESSION_FACTORY() as session:
        session.add(record)
        session.commit()
        session.refresh(record)
        return record.id


def fetch_recent_predictions(limit: int = 15) -> List[Dict[str, Any]]:
    """Return recent anonymized prediction logs for audit display."""
    if _SESSION_FACTORY is None:
        init_db()

    assert _SESSION_FACTORY is not None
    with _SESSION_FACTORY() as session:
        stmt = select(PredictionLog).order_by(PredictionLog.id.desc()).limit(limit)
        rows = session.scalars(stmt).all()
        return [
            {
                "id": r.id,
                "timestamp_utc": r.created_at.strftime("%Y-%m-%d %H:%M:%S")
                if r.created_at
                else "",
                "mode": r.mode,
                "age": int(round(r.age)),
                "sex": "M" if r.sex == 1 else "F",
                "systolic_bp": int(round(r.systolic_bp)),
                "model": r.model_name,
                "probability": round(r.risk_probability, 3),
                "risk_tier": r.risk_tier,
            }
            for r in rows
        ]

def fetch_logged_payloads(mode: str, limit: int = 200) -> List[Dict[str, Any]]:
    """Return recent raw anonymized input payloads for a given tier for drift monitoring."""
    if _SESSION_FACTORY is None:
        init_db()

    assert _SESSION_FACTORY is not None
    with _SESSION_FACTORY() as session:
        stmt = (
            select(PredictionLog)
            .where(PredictionLog.mode == mode)
            .order_by(PredictionLog.id.desc())
            .limit(limit)
        )
        rows = session.scalars(stmt).all()
        payloads: List[Dict[str, Any]] = []
        for r in rows:
            try:
                payloads.append(json.loads(r.payload_json))
            except json.JSONDecodeError:
                continue
        return payloads