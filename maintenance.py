"""Backup and rotate maintenance operations for the LCM store.

These are the data-layer maintenance primitives behind ``/lcm backup`` and
``/lcm rotate``: they flush the engine's SQLite connections and snapshot the
store to a timestamped or rolling backup file. They are pure functions that
take the engine so the command layer (``command.py``) keeps only the text
formatting, and the store/dag/lifecycle connection handling lives in one place.
"""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import re
import sqlite3
import stat
from typing import Any

from .sqlite_util import (
    _prepare_private_sqlite_file,
    _restrict_existing_sqlite_artifacts,
)


_FCHMOD = getattr(os, "fchmod", None)


def _prepare_private_backup_directory(path: Path) -> None:
    path.mkdir(parents=True, mode=0o700, exist_ok=True)
    expected = os.lstat(path)
    if stat.S_ISLNK(expected.st_mode) or not stat.S_ISDIR(expected.st_mode):
        raise OSError(f"backup directory is not a real directory: {path}")

    if os.name != "posix":  # pragma: no cover - Windows compatibility fallback
        path.chmod(0o700)
        return

    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        opened = os.fstat(fd)
        if (
            not stat.S_ISDIR(opened.st_mode)
            or (opened.st_dev, opened.st_ino) != (expected.st_dev, expected.st_ino)
        ):
            raise OSError(f"backup directory changed during validation: {path}")
        if callable(_FCHMOD):
            _FCHMOD(fd, 0o700)
        elif os.chmod in getattr(os, "supports_fd", ()):
            os.chmod(fd, 0o700)
        else:
            raise OSError("descriptor-based directory chmod is unavailable")
    finally:
        os.close(fd)

def flush_engine_connections(engine) -> None:
    """Commit pending writes on every SQLite connection the engine owns.

    Shared by ``backup_database`` (timestamped backup) and
    ``rotate_backup_database`` (rolling backup) so the connection-flush
    contract stays in one place.
    """
    engine._store.commit()
    engine._dag._conn.commit()
    lifecycle_conn = getattr(getattr(engine, "_lifecycle", None), "_conn", None)
    if lifecycle_conn is not None:
        lifecycle_conn.commit()
    assertion_store = getattr(engine, "_assertions", None)
    if assertion_store is not None:
        # AssertionStore owns a multi-statement publication transaction. Its
        # lock-taking API must serialize this flush with publish_source() so a
        # backup cannot commit a half-written receipt behind the publisher.
        assertion_store.commit()
    query_views = getattr(engine, "_query_views", None)
    if query_views is not None:
        query_views.commit()


def backup_database(engine) -> dict[str, Any]:
    db_path = Path(engine._store.db_path)
    if not db_path.exists():
        return {
            "ok": False,
            "db_path": db_path,
            "error": "database file does not exist",
        }

    backup_dir = engine.backup_dir()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_dir / f"{db_path.stem}-{timestamp}.sqlite3"

    try:
        _prepare_private_backup_directory(backup_dir)
        flush_engine_connections(engine)
        _prepare_private_sqlite_file(backup_path)

        dest = sqlite3.connect(str(backup_path))
        try:
            engine._store.backup(dest)
        finally:
            dest.close()
        _restrict_existing_sqlite_artifacts(backup_path)
    except (OSError, sqlite3.Error) as exc:
        return {
            "ok": False,
            "db_path": db_path,
            "error": str(exc),
        }

    backup_size = backup_path.stat().st_size if backup_path.exists() else 0
    return {
        "ok": True,
        "db_path": db_path,
        "backup_path": backup_path,
        "backup_size": backup_size,
    }


def rotate_backup_database(engine) -> dict[str, Any]:
    """Write a rolling rotate-latest SQLite snapshot of the LCM store.

    Atomic via tmp-then-rename so the slot is never half-written. Unlike
    ``backup_database`` which produces timestamped files, this overwrites a
    single rolling slot so disk usage stays bounded across repeated rotates.
    """
    db_path = Path(engine._store.db_path)
    if not db_path.exists():
        return {
            "ok": False,
            "db_path": db_path,
            "error": "database file does not exist",
        }

    backup_path = engine.rotate_backup_path()
    backup_dir = backup_path.parent
    tmp_path = backup_path.with_name(backup_path.name + ".tmp")

    try:
        _prepare_private_backup_directory(backup_dir)
        _restrict_existing_sqlite_artifacts(backup_path)
        flush_engine_connections(engine)

        if tmp_path.exists():
            tmp_path.unlink()
        _prepare_private_sqlite_file(tmp_path)
        dest = sqlite3.connect(str(tmp_path))
        try:
            engine._store.backup(dest)
        finally:
            dest.close()
        _restrict_existing_sqlite_artifacts(tmp_path)
        # Atomic replace so the rolling slot is never half-written.
        tmp_path.replace(backup_path)
        _restrict_existing_sqlite_artifacts(backup_path)
    except (OSError, sqlite3.Error) as exc:
        # Best-effort cleanup of the tmp file if something failed midway.
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        return {
            "ok": False,
            "db_path": db_path,
            "backup_path": backup_path,
            "error": str(exc),
        }

    backup_size = backup_path.stat().st_size if backup_path.exists() else 0
    return {
        "ok": True,
        "db_path": db_path,
        "backup_path": backup_path,
        "backup_size": backup_size,
    }


def cleanup_old_backups(engine, keep_count: int = 7) -> dict[str, Any]:
    """Remove old timestamped backup files, keeping only the *keep_count*
    most recent files that follow the ``lcm-YYYYMMDD_HHMMSS.sqlite3`` naming
    convention.

    Only files matching the timestamped backup pattern are counted toward the
    keep quota; the rolling ``rotate-latest`` slot is never deleted and is
    excluded from the count. After cleanup a dict is returned with the
    deleted file list and the remaining files.
    """
    db_path = Path(engine._store.db_path)
    backup_dir = engine.backup_dir()

    if not backup_dir.is_dir():
        return {
            "ok": False,
            "backup_dir": backup_dir,
            "deleted": [],
            "remaining": [],
            "note": "backup directory does not exist",
        }

    # Only match timestamped LCM backups (not the rolling rotate-latest file).
    pattern = re.compile(
        rf"^{re.escape(db_path.stem)}-\d{{8}}_\d{{6}}\.sqlite3$"
    )
    candidates: list[Path] = []
    for p in backup_dir.iterdir():
        if p.is_file() and pattern.match(p.name):
            candidates.append(p)

    # Sort most recent first by mtime.
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    to_delete = candidates[keep_count:]  # keep N, delete the rest
    remaining = candidates[:keep_count]

    deleted: list[str] = []
    for p in to_delete:
        try:
            p.unlink()
            deleted.append(p.name)
        except OSError as exc:
            deleted.append(f"{p.name} (failed: {exc})")

    return {
        "ok": True,
        "backup_dir": backup_dir,
        "keep_count": keep_count,
        "deleted": deleted,
        "remaining": [p.name for p in remaining],
    }