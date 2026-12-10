"""Append-only DuckDB storage for versioned market covariate observations."""
from __future__ import annotations

import json
import math
import os
import random
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import duckdb
from core.duckdb_lock import DuckDBBusyError


class CovariateStore:
    """Owns independent covariate tables; does not alter DuckDBManager schema."""

    def __init__(self, db_path: str | Path | None = None):
        if db_path is None:
            from core.config import config
            db_path = config.db.DUCKDB_PATH
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    _REQUIRED_TABLES = (
        "covariate_observations",
        "covariate_sync_runs",
        "feature_profiles",
        "feature_snapshots",
    )

    def _connect(self, read_only: bool = False, max_retries: int = 8, retry_delay: float = 0.15):
        effective_ro = read_only and (self.db_path != ":memory:")
        for attempt in range(max_retries + 1):
            try:
                con = duckdb.connect(self.db_path, read_only=effective_ro)
                if effective_ro:
                    try:
                        con.execute("PRAGMA memory_limit='512MB'")
                    except Exception:
                        pass
                return con
            except Exception as exc:
                err_msg = str(exc).lower()
                is_lock = any(
                    k in err_msg
                    for k in (
                        "conflicting lock",
                        "could not set lock",
                        "unique file handle",
                        "resource temporarily unavailable",
                    )
                )
                is_diff_config = ("different configuration" in err_msg) or ("different config" in err_msg)
                if is_diff_config:
                    if attempt >= 2:
                        raise DuckDBBusyError(f"CovariateStore DuckDB connection busy: {exc}") from exc
                    time.sleep(0.08 * (attempt + 1) + random.uniform(0.005, 0.02))
                    continue
                if not is_lock or attempt >= max_retries:
                    if is_lock:
                        raise DuckDBBusyError(f"CovariateStore DuckDB connection busy: {exc}") from exc
                    raise
                sleep_dur = min(retry_delay * (2 ** attempt), 3.0) + random.uniform(0.01, 0.05)
                time.sleep(sleep_dur)

    def _schema_ready_read_only(self) -> bool:
        if not self.db_path or self.db_path == ":memory:" or not os.path.exists(self.db_path):
            return False
        try:
            if os.path.getsize(self.db_path) <= 0:
                return False
            with self._connect(read_only=True, max_retries=2, retry_delay=0.05) as con:
                existing = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
                return all(tbl in existing for tbl in self._REQUIRED_TABLES)
        except Exception:
            return False

    @contextmanager
    def _write_lock(self):
        """Serialize DuckDB access across threads and processes for this database."""
        from core.duckdb_lock import duckdb_write_lock
        with duckdb_write_lock(self.db_path):
            yield

    @staticmethod
    def _json(value):
        try:
            return json.dumps(value, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"strict JSON validation failed: {exc}") from exc

    def _init_schema(self):
        if self._schema_ready_read_only():
            return
        with self._write_lock(), self._connect() as con:
            con.execute("""
                CREATE TABLE IF NOT EXISTS covariate_observations (
                    series_id VARCHAR NOT NULL, observation_date DATE NOT NULL,
                    value DOUBLE, raw_value DOUBLE, unit VARCHAR, source VARCHAR NOT NULL,
                    published_at TIMESTAMPTZ, available_at TIMESTAMPTZ,
                    ingested_at TIMESTAMPTZ NOT NULL, revision VARCHAR NOT NULL,
                    quality VARCHAR DEFAULT 'ok', metadata_json VARCHAR DEFAULT '{}',
                    PRIMARY KEY(series_id, observation_date, source, revision)
                )
            """)
            con.execute("""
                CREATE TABLE IF NOT EXISTS covariate_sync_runs (
                    sync_id VARCHAR PRIMARY KEY, started_at TIMESTAMPTZ NOT NULL,
                    finished_at TIMESTAMPTZ, requested_json VARCHAR NOT NULL,
                    result_json VARCHAR, status VARCHAR NOT NULL
                )
            """)
            con.execute("""
                CREATE TABLE IF NOT EXISTS feature_profiles (
                    profile_id VARCHAR PRIMARY KEY, market VARCHAR NOT NULL,
                    definition_json VARCHAR NOT NULL, created_at TIMESTAMPTZ NOT NULL
                )
            """)
            con.execute("""
                CREATE TABLE IF NOT EXISTS feature_snapshots (
                    snapshot_id VARCHAR PRIMARY KEY, ticker VARCHAR NOT NULL,
                    as_of TIMESTAMPTZ NOT NULL, profile_id VARCHAR NOT NULL,
                    payload_json VARCHAR NOT NULL, created_at TIMESTAMPTZ NOT NULL
                )
            """)

    @staticmethod
    def _require_aware_datetime(dt: datetime, name: str = "as_of") -> datetime:
        if not isinstance(dt, datetime) or dt.tzinfo is None or dt.utcoffset() is None:
            raise ValueError(f"{name} must be timezone-aware")
        return dt

    def upsert_observations(self, observations: Iterable) -> int:
        rows = list(observations)
        if not rows:
            return 0
        now = datetime.now(timezone.utc)
        params_list = []
        for o in rows:
            if o.value is not None and not math.isfinite(float(o.value)):
                raise ValueError("covariate values must be finite")
            if getattr(o, 'raw_value', None) is not None and not math.isfinite(float(o.raw_value)):
                raise ValueError("raw covariate values must be finite")
            if getattr(o, 'published_at', None) is not None:
                self._require_aware_datetime(o.published_at, "published_at")
            if getattr(o, 'available_at', None) is not None:
                self._require_aware_datetime(o.available_at, "available_at")
            if getattr(o, 'ingested_at', None) is not None:
                self._require_aware_datetime(o.ingested_at, "ingested_at")
            meta_json = self._json(getattr(o, 'metadata', {}) or {})
            ingested_at = o.ingested_at if getattr(o, 'ingested_at', None) is not None else now
            params_list.append([
                o.series_id, o.observation_date, o.value, getattr(o, 'raw_value', o.value),
                o.unit, o.source, o.published_at, o.available_at, ingested_at, o.revision,
                getattr(o, 'quality', 'ok'), meta_json,
            ])
        with self._write_lock():
            con = self._connect()
            try:
                con.execute("BEGIN TRANSACTION")
                before_cnt = con.execute("SELECT COUNT(*) FROM covariate_observations").fetchone()[0]
                con.executemany(
                    """INSERT OR IGNORE INTO covariate_observations
                    (series_id, observation_date, value, raw_value, unit, source,
                     published_at, available_at, ingested_at, revision, quality, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    params_list,
                )
                after_cnt = con.execute("SELECT COUNT(*) FROM covariate_observations").fetchone()[0]
                con.execute("COMMIT")
                return max(0, int(after_cnt - before_cnt))
            except Exception:
                con.execute("ROLLBACK")
                raise
            finally:
                con.close()

    def get_observations_batch(
        self,
        series_ids: Iterable[str],
        *,
        as_of: Optional[datetime] = None,
        include_revisions: bool = False,
        mode: str = "replay",
        strict_pit: bool = False,
    ) -> dict[str, list]:
        from data.covariates import Observation

        unique_ids = list(dict.fromkeys(str(s) for s in series_ids if s))
        out: dict[str, list] = {sid: [] for sid in unique_ids}
        if not unique_ids:
            return out

        if mode not in ("replay", "live_pit"):
            raise ValueError(f"invalid PIT mode: {mode!r}; expected 'replay' or 'live_pit'")
        effective_mode = "live_pit" if strict_pit else mode
        if as_of is not None:
            self._require_aware_datetime(as_of, "as_of")
        if effective_mode == "live_pit" and as_of is None:
            raise ValueError("as_of is required when mode='live_pit' or strict_pit=True")

        try:
            with self._connect(read_only=True) as con:
                for idx in range(0, len(unique_ids), 500):
                    chunk = unique_ids[idx:idx + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    if effective_mode == "live_pit":
                        sql = f"""SELECT series_id, observation_date, value, source, unit,
                            published_at, available_at, revision, raw_value, quality, metadata_json, ingested_at
                            FROM covariate_observations
                            WHERE series_id IN ({placeholders})
                              AND (published_at IS NULL OR published_at <= ?)
                              AND available_at IS NOT NULL AND available_at <= ?
                              AND ingested_at IS NOT NULL AND ingested_at <= ?
                            ORDER BY series_id, observation_date, available_at, ingested_at, source, revision"""
                        params = [*chunk, as_of, as_of, as_of]
                    elif as_of is None:
                        sql = f"""SELECT series_id, observation_date, value, source, unit,
                            published_at, available_at, revision, raw_value, quality, metadata_json, ingested_at
                            FROM covariate_observations WHERE series_id IN ({placeholders})
                            ORDER BY series_id, observation_date, available_at NULLS FIRST, ingested_at, source, revision"""
                        params = chunk
                    else:
                        sql = f"""SELECT series_id, observation_date, value, source, unit,
                            published_at, available_at, revision, raw_value, quality, metadata_json, ingested_at
                            FROM covariate_observations
                            WHERE series_id IN ({placeholders})
                              AND (published_at IS NULL OR published_at <= ?)
                              AND available_at IS NOT NULL AND available_at <= ?
                            ORDER BY series_id, observation_date, available_at, ingested_at, source, revision"""
                        params = [*chunk, as_of, as_of]

                    rows = con.execute(sql, params).fetchall()
                    grouped_latest: dict[str, dict] = {}
                    for row in rows:
                        sid = row[0]
                        bucket = grouped_latest.setdefault(sid, {})
                        key = (sid, row[1])
                        if include_revisions:
                            bucket[(key, row[3], row[7])] = row
                        else:
                            bucket[key] = row
                    for sid, latest in grouped_latest.items():
                        out[sid] = [
                            Observation(
                                series_id=r[0], observation_date=r[1], value=r[2], source=r[3], unit=r[4],
                                published_at=r[5], available_at=r[6], revision=r[7], raw_value=r[8],
                                quality=r[9], metadata=json.loads(r[10] or '{}'), ingested_at=r[11],
                            )
                            for r in latest.values()
                        ]
        except duckdb.CatalogException:
            return out
        return out

    def get_observations(
        self,
        series_id: str,
        *,
        as_of: Optional[datetime] = None,
        include_revisions: bool = False,
        mode: str = "replay",
        strict_pit: bool = False,
    ):
        from data.covariates import Observation

        if mode not in ("replay", "live_pit"):
            raise ValueError(f"invalid PIT mode: {mode!r}; expected 'replay' or 'live_pit'")
        effective_mode = "live_pit" if strict_pit else mode
        if as_of is not None:
            self._require_aware_datetime(as_of, "as_of")
        if effective_mode == "live_pit" and as_of is None:
            raise ValueError("as_of is required when mode='live_pit' or strict_pit=True")

        try:
            with self._connect(read_only=True) as con:
                if effective_mode == "live_pit":
                    rows = con.execute("""SELECT series_id, observation_date, value, source, unit,
                        published_at, available_at, revision, raw_value, quality, metadata_json, ingested_at
                        FROM covariate_observations
                        WHERE series_id=?
                          AND (published_at IS NULL OR published_at <= ?)
                          AND available_at IS NOT NULL AND available_at <= ?
                          AND ingested_at IS NOT NULL AND ingested_at <= ?
                        ORDER BY observation_date, available_at, ingested_at, source, revision""", [series_id, as_of, as_of, as_of]).fetchall()
                elif as_of is None:
                    rows = con.execute("""SELECT series_id, observation_date, value, source, unit,
                        published_at, available_at, revision, raw_value, quality, metadata_json, ingested_at
                        FROM covariate_observations WHERE series_id=?
                        ORDER BY observation_date, available_at NULLS FIRST, ingested_at, source, revision""", [series_id]).fetchall()
                else:
                    rows = con.execute("""SELECT series_id, observation_date, value, source, unit,
                        published_at, available_at, revision, raw_value, quality, metadata_json, ingested_at
                        FROM covariate_observations
                        WHERE series_id=?
                          AND (published_at IS NULL OR published_at <= ?)
                          AND available_at IS NOT NULL AND available_at <= ?
                        ORDER BY observation_date, available_at, ingested_at, source, revision""", [series_id, as_of, as_of]).fetchall()
        except duckdb.CatalogException:
            return []
        latest = {}
        for row in rows:
            key = (row[0], row[1])
            if include_revisions:
                latest[(key, row[3], row[7])] = row
            else:
                latest[key] = row
        return [Observation(series_id=r[0], observation_date=r[1], value=r[2], source=r[3], unit=r[4],
                            published_at=r[5], available_at=r[6], revision=r[7], raw_value=r[8],
                            quality=r[9], metadata=json.loads(r[10] or '{}'), ingested_at=r[11]) for r in latest.values()]

    def latest_observation_date(self, series_id: str):
        try:
            with self._connect(read_only=True) as con:
                row = con.execute("SELECT MAX(observation_date) FROM covariate_observations WHERE series_id=?", [series_id]).fetchone()
            return row[0] if row else None
        except duckdb.CatalogException:
            return None

    def save_snapshot(self, snapshot_id, ticker, as_of, profile_id, payload):
        self.save_snapshots_batch([(snapshot_id, ticker, as_of, profile_id, payload)])

    def save_snapshots_batch(self, snapshots: Iterable[tuple]) -> int:
        items = list(snapshots)
        if not items:
            return 0
        now = datetime.now(timezone.utc)
        profile_rows = {}
        snapshot_params = []
        for snapshot_id, ticker, as_of, profile_id, payload in items:
            payload_json = self._json(payload)
            if profile_id not in profile_rows:
                definition = {"profile_id": profile_id, "features": payload.get("features", []), "observations_are_asof": True}
                profile_rows[profile_id] = [profile_id, profile_id.split("-v", 1)[0], self._json(definition), now]
            snapshot_params.append([snapshot_id, ticker, as_of, profile_id, payload_json, now])
        with self._write_lock(), self._connect() as con:
            con.execute("BEGIN TRANSACTION")
            try:
                con.executemany(
                    "INSERT OR IGNORE INTO feature_profiles VALUES (?, ?, ?, ?)",
                    list(profile_rows.values()),
                )
                con.executemany(
                    "INSERT OR REPLACE INTO feature_snapshots VALUES (?, ?, ?, ?, ?, ?)",
                    snapshot_params,
                )
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK")
                raise
        return len(snapshot_params)

    def record_sync_run(self, sync_id, series_ids, result, status):
        now=datetime.now(timezone.utc)
        requested_json=self._json(list(series_ids))
        result_json=self._json(result)
        with self._write_lock(), self._connect() as con:
            con.execute("""INSERT OR REPLACE INTO covariate_sync_runs
                (sync_id,started_at,finished_at,requested_json,result_json,status)
                VALUES (?, ?, ?, ?, ?, ?)""",
                [sync_id,now,now,requested_json,result_json,status])
