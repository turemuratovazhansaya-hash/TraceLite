"""Local SQLite or cloud PostgreSQL storage for TRACE Lite accounts and reports."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import (Column, Float, ForeignKey, Index, Integer, LargeBinary,
                        MetaData, String, Table, Text, create_engine, delete,
                        func, insert, select)
from sqlalchemy.exc import IntegrityError
from sqlalchemy import event

DB_PATH = Path(__file__).with_name("trace_lite.db")
ITERATIONS = 310_000


def _build_engine():
    database_url = os.getenv("DATABASE_URL", "").strip()
    if database_url:
        if database_url.startswith("postgres://"):
            database_url = "postgresql+psycopg://" + database_url.removeprefix("postgres://")
        elif database_url.startswith("postgresql://"):
            database_url = "postgresql+psycopg://" + database_url.removeprefix("postgresql://")
        return create_engine(database_url, pool_pre_ping=True)
    engine = create_engine(f"sqlite:///{DB_PATH.as_posix()}", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    return engine


engine = _build_engine()
metadata = MetaData()
users = Table(
    "users", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("username", String(48), nullable=False),
    Column("salt", LargeBinary, nullable=False),
    Column("password_hash", LargeBinary, nullable=False),
    Column("created_at", String(40), nullable=False),
)
Index("uq_users_username_lower", func.lower(users.c.username), unique=True)
reports = Table(
    "reports", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("fingerprint", String(64), nullable=False),
    Column("filename", Text, nullable=False),
    Column("created_at", String(40), nullable=False),
    Column("row_count", Integer, nullable=False),
    Column("high_count", Integer, nullable=False),
    Column("medium_count", Integer, nullable=False),
    Column("low_count", Integer, nullable=False),
    Column("account_count", Integer, nullable=False),
    Column("total_amount", Float, nullable=False),
    Column("results_csv", LargeBinary, nullable=False),
    Column("summary_json", Text, nullable=False),
    sqlite_autoincrement=True,
)
Index("uq_reports_user_fingerprint", reports.c.user_id, reports.c.fingerprint, unique=True)


def init_database() -> None:
    metadata.create_all(engine)


def register_user(username: str, password: str) -> tuple[bool, str, int | None]:
    username = username.strip()
    if len(username) < 3 or len(username) > 48:
        return False, "Имя пользователя должно содержать от 3 до 48 символов.", None
    if len(password) < 8:
        return False, "Пароль должен содержать не менее 8 символов.", None
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)
    try:
        with engine.begin() as con:
            result = con.execute(insert(users).values(
                username=username, salt=salt, password_hash=digest,
                created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            ))
            return True, "Аккаунт создан.", int(result.inserted_primary_key[0])
    except IntegrityError:
        return False, "Такое имя пользователя уже занято.", None


def authenticate_user(username: str, password: str) -> tuple[bool, int | None]:
    with engine.connect() as con:
        user = con.execute(select(users.c.id, users.c.salt, users.c.password_hash)
                           .where(func.lower(users.c.username) == username.strip().lower())).mappings().first()
    if user is None:
        return False, None
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), user["salt"], ITERATIONS)
    return hmac.compare_digest(candidate, user["password_hash"]), int(user["id"])


def save_report(user_id: int, fingerprint: str, filename: str, scored_csv: bytes,
                summary: dict[str, Any]) -> tuple[int, bool]:
    values = {
        "user_id": user_id, "fingerprint": fingerprint, "filename": filename,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "row_count": int(summary["row_count"]), "high_count": int(summary["high_count"]),
        "medium_count": int(summary["medium_count"]), "low_count": int(summary["low_count"]),
        "account_count": int(summary["account_count"]), "total_amount": float(summary["total_amount"]),
        "results_csv": scored_csv, "summary_json": json.dumps(summary, ensure_ascii=False),
    }
    created = True
    try:
        with engine.begin() as con:
            con.execute(insert(reports).values(**values))
    except IntegrityError:
        created = False
    with engine.connect() as con:
        report_id = con.execute(select(reports.c.id).where(
            reports.c.user_id == user_id, reports.c.fingerprint == fingerprint)).scalar_one()
    return int(report_id), created


def list_reports(user_id: int) -> list[dict[str, Any]]:
    fields = [reports.c.id, reports.c.filename, reports.c.created_at, reports.c.row_count,
              reports.c.high_count, reports.c.medium_count, reports.c.low_count,
              reports.c.account_count, reports.c.total_amount]
    with engine.connect() as con:
        rows = con.execute(select(*fields).where(reports.c.user_id == user_id)
                           .order_by(reports.c.id.desc())).mappings().all()
    return [dict(row) for row in rows]


def get_report(user_id: int, report_id: int) -> dict[str, Any] | None:
    with engine.connect() as con:
        row = con.execute(select(reports).where(
            reports.c.id == report_id, reports.c.user_id == user_id)).mappings().first()
    if row is None:
        return None
    out = dict(row)
    out["summary"] = json.loads(out.pop("summary_json"))
    return out


def delete_report(user_id: int, report_id: int) -> bool:
    with engine.begin() as con:
        result = con.execute(delete(reports).where(
            reports.c.id == report_id, reports.c.user_id == user_id))
        return result.rowcount > 0
