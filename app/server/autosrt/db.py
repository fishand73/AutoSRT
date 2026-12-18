"""Thread-safe SQLite (WAL) persistence for tasks, logs, glossaries, and scan cache."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


ACTIVE_STATUSES = ("pending", "probing", "extracting", "transcribing", "glossary", "translating", "writing")
RUNNING_STATUSES = ("probing", "extracting", "transcribing", "glossary", "translating", "writing")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Database:
    """SQLite database wrapper optimized for low-overhead NAS workloads."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), timeout=15.0)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute("PRAGMA busy_timeout=5000;")
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    video_path TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    file_size INTEGER DEFAULT 0,
                    file_mtime REAL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'pending',
                    stage_label TEXT DEFAULT '等待处理',
                    progress REAL DEFAULT 0.0,
                    skip_reason TEXT DEFAULT '',
                    error_message TEXT DEFAULT '',
                    asr_engine TEXT DEFAULT '',
                    detected_language TEXT DEFAULT '',
                    duration_sec REAL DEFAULT 0.0,
                    segment_count INTEGER DEFAULT 0,
                    audio_track_index INTEGER DEFAULT 0,
                    orig_srt_path TEXT DEFAULT '',
                    output_srt_paths TEXT DEFAULT '[]',
                    glossary_json TEXT DEFAULT '',
                    llm_provider TEXT DEFAULT '',
                    llm_model TEXT DEFAULT '',
                    prompt_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    elapsed_sec REAL DEFAULT 0.0,
                    priority INTEGER DEFAULT 0,
                    retranslate_only INTEGER DEFAULT 0,
                    force_overwrite INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    started_at TEXT DEFAULT '',
                    finished_at TEXT DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_tasks_status_prio
                    ON tasks (status, priority DESC, created_at ASC);
                CREATE INDEX IF NOT EXISTS idx_tasks_video_path
                    ON tasks (video_path);
                CREATE INDEX IF NOT EXISTS idx_tasks_updated
                    ON tasks (updated_at DESC);

                CREATE TABLE IF NOT EXISTS task_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    level TEXT NOT NULL DEFAULT 'INFO',
                    stage TEXT NOT NULL DEFAULT 'system',
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_task_logs_task_id
                    ON task_logs (task_id, id ASC);

                CREATE TABLE IF NOT EXISTS scan_cache (
                    video_path TEXT PRIMARY KEY,
                    file_size INTEGER DEFAULT 0,
                    file_mtime REAL DEFAULT 0,
                    status TEXT NOT NULL,
                    reason TEXT DEFAULT '',
                    updated_at TEXT NOT NULL
                );
                """
            )

    def recover_interrupted_tasks(self) -> int:
        """Reset tasks left in running state after unexpected NAS reboot/restart."""
        now = utc_now_iso()
        placeholders = ",".join("?" for _ in RUNNING_STATUSES)
        with self._connect() as conn:
            cur = conn.execute(
                f"""
                UPDATE tasks
                SET status = 'pending',
                    stage_label = '服务重启，等待恢复执行',
                    progress = 0.0,
                    updated_at = ?
                WHERE status IN ({placeholders})
                """,
                (now, *RUNNING_STATUSES),
            )
            return cur.rowcount

    def has_active_task(self, video_path: str) -> bool:
        placeholders = ",".join("?" for _ in ACTIVE_STATUSES)
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT 1 FROM tasks WHERE video_path = ? AND status IN ({placeholders}) LIMIT 1",
                (video_path, *ACTIVE_STATUSES),
            ).fetchone()
            return row is not None

    def create_task(
        self,
        video_path: str,
        *,
        priority: int = 0,
        retranslate_only: bool = False,
        force_overwrite: bool = False,
        glossary_json: str = "",
        asr_engine: str = "",
    ) -> dict[str, Any]:
        p = Path(video_path)
        file_size = 0
        file_mtime = 0.0
        try:
            st = p.stat()
            file_size = st.st_size
            file_mtime = st.st_mtime
        except OSError:
            pass

        now = utc_now_iso()
        task_id = uuid.uuid4().hex[:12]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    id, video_path, file_name, file_size, file_mtime,
                    status, stage_label, progress, asr_engine,
                    glossary_json, priority, retranslate_only, force_overwrite,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'pending', ?, 0.0, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    str(video_path),
                    p.name,
                    file_size,
                    file_mtime,
                    "等待仅重译" if retranslate_only else "排队等待处理",
                    asr_engine,
                    glossary_json,
                    priority,
                    1 if retranslate_only else 0,
                    1 if force_overwrite else 0,
                    now,
                    now,
                ),
            )
        task = self.get_task(task_id)
        assert task is not None
        return task

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return self._row_to_task(row) if row else None

    def get_next_pending_task(self) -> dict[str, Any] | None:
        items = self.list_pending_tasks(limit=1)
        return items[0] if items else None

    def list_pending_tasks(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM tasks
                WHERE status = 'pending'
                ORDER BY priority DESC, created_at ASC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [self._row_to_task(r) for r in rows]

    def list_tasks(
        self,
        *,
        status: str | None = None,
        search: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        where: list[str] = []
        params: list[Any] = []
        if status and status != "all":
            if status == "running":
                placeholders = ",".join("?" for _ in RUNNING_STATUSES)
                where.append(f"status IN ({placeholders})")
                params.extend(RUNNING_STATUSES)
            else:
                where.append("status = ?")
                params.append(status)
        if search:
            where.append("(file_name LIKE ? OR video_path LIKE ?)")
            q = f"%{search}%"
            params.extend([q, q])

        clause = f"WHERE {' AND '.join(where)}" if where else ""
        with self._connect() as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM tasks {clause}", params).fetchone()[0]
            rows = conn.execute(
                f"""
                SELECT * FROM tasks {clause}
                ORDER BY
                    CASE
                        WHEN status IN ('probing','extracting','transcribing','glossary','translating','writing') THEN 0
                        WHEN status = 'pending' THEN 1
                        ELSE 2
                    END ASC,
                    updated_at DESC
                LIMIT ? OFFSET ?
                """,
                (*params, limit, offset),
            ).fetchall()
        return [self._row_to_task(r) for r in rows], int(total)

    def update_task(self, task_id: str, **fields: Any) -> dict[str, Any] | None:
        if not fields:
            return self.get_task(task_id)
        allowed = {
            "status",
            "stage_label",
            "progress",
            "skip_reason",
            "error_message",
            "asr_engine",
            "detected_language",
            "duration_sec",
            "segment_count",
            "audio_track_index",
            "orig_srt_path",
            "output_srt_paths",
            "glossary_json",
            "llm_provider",
            "llm_model",
            "prompt_tokens",
            "completion_tokens",
            "elapsed_sec",
            "priority",
            "retranslate_only",
            "force_overwrite",
            "started_at",
            "finished_at",
        }
        sets: list[str] = []
        vals: list[Any] = []
        for k, v in fields.items():
            if k not in allowed:
                continue
            if k == "output_srt_paths" and isinstance(v, list):
                v = json.dumps(v, ensure_ascii=False)
            elif k == "glossary_json" and isinstance(v, dict):
                v = json.dumps(v, ensure_ascii=False)
            sets.append(f"{k} = ?")
            vals.append(v)

        if not sets:
            return self.get_task(task_id)

        sets.append("updated_at = ?")
        vals.append(utc_now_iso())
        vals.append(task_id)

        with self._connect() as conn:
            conn.execute(f"UPDATE tasks SET {', '.join(sets)} WHERE id = ?", vals)
        return self.get_task(task_id)

    def delete_task(self, task_id: str) -> bool:
        with self._connect() as conn:
            conn.execute("DELETE FROM task_logs WHERE task_id = ?", (task_id,))
            cur = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
            return cur.rowcount > 0

    def clear_tasks(self, statuses: list[str]) -> int:
        if not statuses:
            return 0
        placeholders = ",".join("?" for _ in statuses)
        with self._connect() as conn:
            ids = [
                r[0]
                for r in conn.execute(
                    f"SELECT id FROM tasks WHERE status IN ({placeholders})", statuses
                ).fetchall()
            ]
            if not ids:
                return 0
            id_ph = ",".join("?" for _ in ids)
            conn.execute(f"DELETE FROM task_logs WHERE task_id IN ({id_ph})", ids)
            cur = conn.execute(f"DELETE FROM tasks WHERE id IN ({id_ph})", ids)
            return cur.rowcount

    def add_log(self, task_id: str, message: str, *, level: str = "INFO", stage: str = "pipeline") -> dict[str, Any]:
        now = utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO task_logs (task_id, level, stage, message, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (task_id, level, stage, message, now),
            )
            log_id = cur.lastrowid
        return {
            "id": log_id,
            "task_id": task_id,
            "level": level,
            "stage": stage,
            "message": message,
            "created_at": now,
        }

    def get_logs(self, task_id: str, limit: int = 300) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM task_logs
                WHERE task_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (task_id, limit),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def get_scan_cache(self, video_path: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM scan_cache WHERE video_path = ?", (video_path,)).fetchone()
            return dict(row) if row else None

    def upsert_scan_cache(
        self, video_path: str, file_size: int, file_mtime: float, status: str, reason: str = ""
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO scan_cache (video_path, file_size, file_mtime, status, reason, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(video_path) DO UPDATE SET
                    file_size = excluded.file_size,
                    file_mtime = excluded.file_mtime,
                    status = excluded.status,
                    reason = excluded.reason,
                    updated_at = excluded.updated_at
                """,
                (video_path, file_size, file_mtime, status, reason, now),
            )

    def clear_scan_cache(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM scan_cache")
            return cur.rowcount

    def get_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute("SELECT status, COUNT(*) AS cnt FROM tasks GROUP BY status").fetchall()
            counts = {r["status"]: r["cnt"] for r in rows}
            agg = conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN status = 'completed' THEN duration_sec ELSE 0 END), 0) AS total_duration_sec,
                    COALESCE(SUM(CASE WHEN status = 'completed' THEN segment_count ELSE 0 END), 0) AS total_segments,
                    COALESCE(SUM(prompt_tokens), 0) AS total_prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS total_completion_tokens
                FROM tasks
                """
            ).fetchone()

        running_count = sum(counts.get(s, 0) for s in RUNNING_STATUSES)
        return {
            "counts": {
                "total": sum(counts.values()),
                "pending": counts.get("pending", 0),
                "running": running_count,
                "completed": counts.get("completed", 0),
                "skipped": counts.get("skipped", 0),
                "failed": counts.get("failed", 0),
                "cancelled": counts.get("cancelled", 0),
            },
            "total_duration_sec": float(agg["total_duration_sec"]),
            "total_segments": int(agg["total_segments"]),
            "total_prompt_tokens": int(agg["total_prompt_tokens"]),
            "total_completion_tokens": int(agg["total_completion_tokens"]),
        }

    @staticmethod
    def _row_to_task(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        try:
            d["output_srt_paths"] = json.loads(d.get("output_srt_paths") or "[]")
        except Exception:
            d["output_srt_paths"] = []
        raw_glossary = d.get("glossary_json") or ""
        if raw_glossary:
            try:
                d["glossary"] = json.loads(raw_glossary)
            except Exception:
                d["glossary"] = None
        else:
            d["glossary"] = None
        d["retranslate_only"] = bool(d.get("retranslate_only"))
        d["force_overwrite"] = bool(d.get("force_overwrite"))
        return d
