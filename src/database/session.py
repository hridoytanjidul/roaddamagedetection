"""
Opening the SQLite database, and upgrading older database files.

The file lives at data/app/road_damage.db (override with the RDD_DB environment
variable, e.g. RDD_DB=/tmp/test.db). Tables are created on first use.

Schema versions are stored in SQLite's built-in `PRAGMA user_version`:
  0  first version (2026-12-04)
  1  'gpx' allowed as a location source (positions matched from a GPS track)
An older file is upgraded automatically when the app starts. A copy of the old file
is kept next to it (road_damage.db.bak-v<old version>) before anything is changed.
"""
from __future__ import annotations

import logging
import os
import shutil
import sqlite3
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.dialects import sqlite as sqlite_dialect
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.schema import CreateIndex, CreateTable

from src.config import DATA_DIR
from src.database.models import Base

DEFAULT_DB_PATH = DATA_DIR / "app" / "road_damage.db"
SCHEMA_VERSION = 1
log = logging.getLogger("rdd.db")


def _rebuild_tables(con: sqlite3.Connection) -> None:
    """Re-create both tables with the current constraints, keeping every row.

    SQLite cannot change a CHECK constraint in place, so this follows SQLite's documented
    12-step procedure: create new_<table> with the new definition, copy the rows, drop the
    old table, rename the new one, re-create the indexes, check the foreign keys."""
    dialect = sqlite_dialect.dialect()
    con.execute("PRAGMA foreign_keys = OFF")              # must be set outside a transaction
    con.execute("BEGIN")
    try:
        for table in (Base.metadata.tables["captures"], Base.metadata.tables["detections"]):
            name = table.name
            old_cols = {r[1] for r in con.execute(f"PRAGMA table_info({name})")}
            cols = ", ".join(c.name for c in table.columns if c.name in old_cols)
            ddl = str(CreateTable(table).compile(dialect=dialect)).replace(
                f"CREATE TABLE {name} ", f"CREATE TABLE new_{name} ", 1)
            con.execute(ddl)
            con.execute(f"INSERT INTO new_{name} ({cols}) SELECT {cols} FROM {name}")
            con.execute(f"DROP TABLE {name}")
            con.execute(f"ALTER TABLE new_{name} RENAME TO {name}")
            for idx in table.indexes:
                con.execute(str(CreateIndex(idx).compile(dialect=dialect)))
        bad = con.execute("PRAGMA foreign_key_check").fetchall()
        if bad:
            raise RuntimeError(f"foreign key check failed after migration: {bad[:5]}")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.execute("PRAGMA foreign_keys = ON")


def migrate(path: Path) -> None:
    """Bring an existing database file up to SCHEMA_VERSION."""
    if not path.exists():
        return
    con = sqlite3.connect(path, isolation_level=None)     # autocommit; transactions are explicit
    try:
        version = con.execute("PRAGMA user_version").fetchone()[0]
        if version >= SCHEMA_VERSION:
            return
        tables = dict(con.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table'").fetchall())
        if "detections" in tables and "'gpx'" not in tables["detections"]:
            con.execute("PRAGMA wal_checkpoint(TRUNCATE)")  # put everything into the main file first
            backup = path.with_name(f"{path.name}.bak-v{version}")
            shutil.copy2(path, backup)
            log.info("upgrading database %s (v%s -> v%s), backup at %s", path, version, SCHEMA_VERSION, backup)
            _rebuild_tables(con)
        con.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    finally:
        con.close()


def make_engine(db_path: str | Path | None = None) -> Engine:
    path = Path(db_path or os.environ.get("RDD_DB") or DEFAULT_DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    migrate(path)
    engine = create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _sqlite_pragmas(dbapi_conn, _):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON")      # SQLite ignores FKs unless asked
        cur.execute("PRAGMA journal_mode = WAL")     # readers don't block the video worker's writes
        cur.close()

    Base.metadata.create_all(engine)
    with engine.begin() as conn:                     # a brand-new file starts at the current version
        if conn.exec_driver_sql("PRAGMA user_version").scalar() < SCHEMA_VERSION:
            conn.exec_driver_sql(f"PRAGMA user_version = {SCHEMA_VERSION}")
    return engine


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)
