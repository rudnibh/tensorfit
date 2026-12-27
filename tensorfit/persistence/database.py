"""Database connection management, session scoping, and snapshot persistence helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from tensorfit.config import get_settings
from tensorfit.hardware import EnvironmentSnapshot, capture_environment_snapshot
from tensorfit.persistence.models import Base, HardwareProfile, SoftwareEnvironment


def canonical_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()[:16]


class DatabaseManager:
    """Thread-safe SQLAlchemy engine & session manager supporting SQLite and PostgreSQL."""

    def __init__(self, database_url: str | None = None) -> None:
        settings = get_settings()
        self.database_url = database_url or settings.database_url
        connect_args: dict[str, Any] = {}
        if self.database_url.startswith("sqlite"):
            connect_args = {"check_same_thread": False, "timeout": 30}
        self.engine: Engine = create_engine(
            self.database_url,
            future=True,
            pool_pre_ping=True,
            connect_args=connect_args,
        )
        if self.database_url.startswith("sqlite"):
            @event.listens_for(self.engine, "connect")
            def _set_sqlite_pragmas(dbapi_conn: Any, _rec: Any) -> None:
                cursor = dbapi_conn.cursor()
                cursor.execute("PRAGMA journal_mode=WAL;")
                cursor.execute("PRAGMA foreign_keys=ON;")
                cursor.execute("PRAGMA busy_timeout=30000;")
                cursor.close()

        self.SessionLocal = sessionmaker(bind=self.engine, autoflush=False, expire_on_commit=False)

    def init_db(self) -> None:
        Base.metadata.create_all(bind=self.engine)

    @contextmanager
    def session(self) -> Iterator[Session]:
        sess = self.SessionLocal()
        try:
            yield sess
            sess.commit()
        except Exception:
            sess.rollback()
            raise
        finally:
            sess.close()


_DEFAULT_DB: DatabaseManager | None = None


def get_db_manager(database_url: str | None = None) -> DatabaseManager:
    global _DEFAULT_DB
    if database_url is not None:
        mgr = DatabaseManager(database_url)
        mgr.init_db()
        return mgr
    if _DEFAULT_DB is None:
        _DEFAULT_DB = DatabaseManager()
        _DEFAULT_DB.init_db()
    return _DEFAULT_DB


def record_environment_snapshot(
    session: Session,
    snapshot: EnvironmentSnapshot | None = None,
) -> tuple[HardwareProfile, SoftwareEnvironment, EnvironmentSnapshot]:
    snap = snapshot or capture_environment_snapshot()
    hw_data = snap.to_dict()

    hw = session.query(HardwareProfile).filter_by(fingerprint=snap.fingerprint).first()
    if hw is None:
        hw = HardwareProfile(
            fingerprint=snap.fingerprint,
            cpu_model=snap.cpu.model_name,
            cpu_arch=snap.cpu.architecture,
            physical_cores=snap.cpu.physical_cores,
            logical_cores=snap.cpu.logical_cores,
            total_ram_bytes=snap.cpu.total_ram_bytes,
            instruction_sets=snap.cpu.instruction_sets,
            cache_sizes=snap.cpu.cache_sizes,
            blas_backend=snap.cpu.blas_backend,
            gpus_json=[g for g in hw_data["gpus"]],
            raw_json=hw_data,
        )
        session.add(hw)
        session.flush()

    sw_payload = dict(hw_data["software"])
    sw_hash_source = {k: v for k, v in sw_payload.items() if k != "captured_at_utc"}
    sw_hash = canonical_hash(sw_hash_source)
    sw = session.query(SoftwareEnvironment).filter_by(env_hash=sw_hash).first()
    if sw is None:
        sw = SoftwareEnvironment(
            env_hash=sw_hash,
            os_name=snap.software.os_name,
            os_release=snap.software.os_release,
            python_version=snap.software.python_version,
            pytorch_version=snap.software.pytorch_version,
            onnxruntime_version=snap.software.onnxruntime_version,
            cuda_version=snap.software.cuda_version,
            cudnn_version=snap.software.cudnn_version,
            execution_backends=snap.software.execution_backends,
            git_commit=snap.software.git_commit,
            raw_json=sw_payload,
        )
        session.add(sw)
        session.flush()

    return hw, sw, snap
