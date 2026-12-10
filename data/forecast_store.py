"""Append-only local DuckDB evidence store for forecasts and settlements."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import random
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb
from core.duckdb_lock import DuckDBBusyError

_WRITE_LOCK = threading.RLock()


def _json(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("payload must be strict JSON (finite numbers only)") from exc


def _as_utc(value: str | dt.datetime, *, reject_naive: bool = False) -> dt.datetime:
    if isinstance(value, dt.datetime):
        parsed = value
    else:
        if value is None or isinstance(value, (bool, dt.date)):
            raise ValueError(f"invalid timestamp: {value!r}")
        text = str(value).strip()
        if not text:
            raise ValueError("timestamp must not be empty")
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        parsed = dt.datetime.fromisoformat(text)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        if reject_naive:
            raise ValueError(f"naive timestamp is rejected: {value!r}")
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


class ForecastStore:
    def __init__(self, db_path: str | Path, read_only: bool = False):
        self.db_path = str(db_path)
        self.read_only = read_only
        if not read_only:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        if not read_only:
            with self._lock(), self._connect() as con:
                con.execute("""CREATE TABLE IF NOT EXISTS model_runs (
                run_id VARCHAR PRIMARY KEY, payload_json VARCHAR NOT NULL, created_at TIMESTAMPTZ DEFAULT current_timestamp)""")
                con.execute("""CREATE TABLE IF NOT EXISTS forecast_records (
                forecast_id VARCHAR PRIMARY KEY, run_id VARCHAR NOT NULL, ticker VARCHAR NOT NULL, market VARCHAR NOT NULL,
                model_revision VARCHAR NOT NULL, target_date DATE NOT NULL, horizon INTEGER NOT NULL,
                issued_at VARCHAR NOT NULL, last_complete_bar DATE NOT NULL, payload_json VARCHAR NOT NULL,
                created_at TIMESTAMPTZ DEFAULT current_timestamp)""")
                con.execute("""CREATE TABLE IF NOT EXISTS forecast_actuals (
                actual_version_id VARCHAR PRIMARY KEY, forecast_id VARCHAR NOT NULL, status VARCHAR NOT NULL,
                reason VARCHAR, actual DOUBLE, target_date DATE, source VARCHAR, source_revision VARCHAR,
                price_basis VARCHAR, payload_json VARCHAR NOT NULL, verified_at VARCHAR NOT NULL,
                invalidated_at VARCHAR)""")
                con.execute("""CREATE TABLE IF NOT EXISTS performance_snapshots (
                snapshot_id VARCHAR PRIMARY KEY, payload_json VARCHAR NOT NULL, invalidated_at VARCHAR)""")
                con.execute("""CREATE TABLE IF NOT EXISTS health_snapshots (
                snapshot_id VARCHAR PRIMARY KEY, payload_json VARCHAR NOT NULL, invalidated_at VARCHAR)""")
                con.execute("""CREATE TABLE IF NOT EXISTS supabase_outbox (
                event_id VARCHAR PRIMARY KEY, payload_json VARCHAR NOT NULL, status VARCHAR NOT NULL DEFAULT 'pending',
                attempts INTEGER NOT NULL DEFAULT 0, last_error VARCHAR, created_at TIMESTAMPTZ DEFAULT current_timestamp)""")

    def _connect(self, max_retries: int = 8, retry_delay: float = 0.15):
        for attempt in range(max_retries + 1):
            try:
                con = duckdb.connect(self.db_path, read_only=self.read_only)
                if self.read_only and self.db_path != ":memory:":
                    try:
                        con.execute("PRAGMA memory_limit='512MB'")
                    except Exception:
                        pass
                return con
            except Exception as exc:
                err_msg = str(exc).lower()
                is_lock = any(k in err_msg for k in ("conflicting lock", "could not set lock", "unique file handle", "resource temporarily unavailable"))
                is_diff_config = ("different configuration" in err_msg) or ("different config" in err_msg)
                if is_diff_config:
                    if attempt >= 2:
                        raise DuckDBBusyError(f"ForecastStore DuckDB connection busy: {exc}") from exc
                    time.sleep(0.08 * (attempt + 1) + random.uniform(0.005, 0.02))
                    continue
                if not is_lock or attempt >= max_retries:
                    if is_lock:
                        raise DuckDBBusyError(f"ForecastStore DuckDB connection busy: {exc}") from exc
                    raise
                sleep_dur = min(retry_delay * (2 ** attempt), 3.0) + random.uniform(0.01, 0.05)
                time.sleep(sleep_dur)

    @contextmanager
    def _lock(self):
        if self.read_only:
            with _WRITE_LOCK:
                yield
            return
        from core.duckdb_lock import duckdb_write_lock
        with _WRITE_LOCK:
            with duckdb_write_lock(self.db_path):
                yield

    @staticmethod
    def _identity(prefix: str, value: Mapping[str, Any]) -> str:
        return prefix + "_" + hashlib.sha256(_json(value).encode()).hexdigest()[:32]

    def record_run(self, run: Mapping[str, Any]) -> str:
        payload = dict(run)
        run_id = str(payload.get("run_id") or self._identity("run", payload))
        payload["run_id"] = run_id
        encoded = _json(payload)
        with self._lock(), self._connect() as con:
            row = con.execute("SELECT payload_json FROM model_runs WHERE run_id=?", [run_id]).fetchone()
            if row and row[0] != encoded:
                raise ValueError("run_id already exists with different immutable content")
            con.execute("INSERT OR IGNORE INTO model_runs(run_id,payload_json) VALUES (?,?)", [run_id, encoded])
        return run_id

    def record_forecast(self, forecast: Mapping[str, Any]) -> str:
        p = dict(forecast)
        if "prediction" not in p and "predicted_price" in p:
            p["prediction"] = p["predicted_price"]
        if "last_complete_bar" not in p and "last_bar_date" in p:
            p["last_complete_bar"] = p["last_bar_date"]
        if "last_complete_bar" not in p and "data_cutoff" in p:
            p["last_complete_bar"] = str(p["data_cutoff"])[:10]
        if "current_price" not in p:
            p["current_price"] = p.get("price_basis_value")
        required = ("run_id", "ticker", "market", "model_revision", "target_date", "horizon", "issued_at", "last_complete_bar", "prediction")
        missing = [key for key in required if key not in p]
        if missing:
            raise ValueError("forecast missing required fields: " + ", ".join(missing))
        if int(p["horizon"]) < 1:
            raise ValueError("horizon must be positive")
        _as_utc(p["issued_at"], reject_naive=True)
        identity_fields = ("run_id", "ticker", "model_revision", "config_hash", "target_date", "horizon", "target_type", "feature_profile")
        fid = str(p.get("forecast_id") or self._identity("fc", {k: p[k] for k in identity_fields if k in p}))
        p["forecast_id"] = fid
        created_utc = _as_utc(p["created_at"], reject_naive=True) if p.get("created_at") is not None else None
        encoded = _json(p)
        with self._lock(), self._connect() as con:
            if not con.execute("SELECT 1 FROM model_runs WHERE run_id=?", [str(p["run_id"])]).fetchone():
                raise ValueError("forecast run_id does not exist")
            row = con.execute("SELECT payload_json FROM forecast_records WHERE forecast_id=?", [fid]).fetchone()
            if row and row[0] != encoded:
                raise ValueError("forecast identity already exists with different immutable content")
            if created_utc is not None:
                con.execute("""INSERT OR IGNORE INTO forecast_records
                    (forecast_id,run_id,ticker,market,model_revision,target_date,horizon,issued_at,last_complete_bar,payload_json,created_at)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?)""", [fid, str(p["run_id"]), str(p["ticker"]), str(p["market"]).upper(), str(p["model_revision"]),
                     p["target_date"], int(p["horizon"]), str(p["issued_at"]), p["last_complete_bar"], encoded, created_utc])
            else:
                con.execute("""INSERT OR IGNORE INTO forecast_records
                    (forecast_id,run_id,ticker,market,model_revision,target_date,horizon,issued_at,last_complete_bar,payload_json)
                    VALUES (?,?,?,?,?,?,?,?,?,?)""", [fid, str(p["run_id"]), str(p["ticker"]), str(p["market"]).upper(), str(p["model_revision"]),
                     p["target_date"], int(p["horizon"]), str(p["issued_at"]), p["last_complete_bar"], encoded])
        return fid

    def record_forecasts_batch(self, forecasts: Sequence[Mapping[str, Any]]) -> list[str]:
        """批次持久化預測記錄，使用單一連線與單一鎖定，大幅降低連線開銷與檔案鎖競爭"""
        if not forecasts:
            return []
        prepared: list[tuple[str, str, list[Any], dt.datetime | None]] = []
        required = ("run_id", "ticker", "market", "model_revision", "target_date", "horizon", "issued_at", "last_complete_bar", "prediction")
        identity_fields = ("run_id", "ticker", "model_revision", "config_hash", "target_date", "horizon", "target_type", "feature_profile")
        unique_run_ids = set()

        for forecast in forecasts:
            p = dict(forecast)
            if "prediction" not in p and "predicted_price" in p:
                p["prediction"] = p["predicted_price"]
            if "last_complete_bar" not in p and "last_bar_date" in p:
                p["last_complete_bar"] = p["last_bar_date"]
            if "last_complete_bar" not in p and "data_cutoff" in p:
                p["last_complete_bar"] = str(p["data_cutoff"])[:10]
            if "current_price" not in p:
                p["current_price"] = p.get("price_basis_value")
            missing = [key for key in required if key not in p]
            if missing:
                raise ValueError("forecast missing required fields: " + ", ".join(missing))
            if int(p["horizon"]) < 1:
                raise ValueError("horizon must be positive")
            _as_utc(p["issued_at"], reject_naive=True)
            created_utc = _as_utc(p["created_at"], reject_naive=True) if p.get("created_at") is not None else None
            fid = str(p.get("forecast_id") or self._identity("fc", {k: p[k] for k in identity_fields if k in p}))
            p["forecast_id"] = fid
            encoded = _json(p)
            r_id = str(p["run_id"])
            unique_run_ids.add(r_id)
            params = [
                fid, r_id, str(p["ticker"]), str(p["market"]).upper(), str(p["model_revision"]),
                p["target_date"], int(p["horizon"]), str(p["issued_at"]), p["last_complete_bar"], encoded
            ]
            prepared.append((fid, encoded, params, created_utc))

        with self._lock(), self._connect() as con:
            for r_id in unique_run_ids:
                if not con.execute("SELECT 1 FROM model_runs WHERE run_id=?", [r_id]).fetchone():
                    raise ValueError(f"forecast run_id does not exist: {r_id}")
            con.execute("BEGIN TRANSACTION")
            try:
                for fid, encoded, params, created_utc in prepared:
                    row = con.execute("SELECT payload_json FROM forecast_records WHERE forecast_id=?", [fid]).fetchone()
                    if row and row[0] != encoded:
                        raise ValueError(f"forecast identity already exists with different immutable content: {fid}")
                    if created_utc is not None:
                        con.execute("""INSERT OR IGNORE INTO forecast_records
                            (forecast_id,run_id,ticker,market,model_revision,target_date,horizon,issued_at,last_complete_bar,payload_json,created_at)
                            VALUES (?,?,?,?,?,?,?,?,?,?,?)""", [*params, created_utc])
                    else:
                        con.execute("""INSERT OR IGNORE INTO forecast_records
                            (forecast_id,run_id,ticker,market,model_revision,target_date,horizon,issued_at,last_complete_bar,payload_json)
                            VALUES (?,?,?,?,?,?,?,?,?,?)""", params)
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK")
                raise

        return [item[0] for item in prepared]

    def list_forecasts(self, filters: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        filters = filters or {}
        allowed = {"forecast_id", "run_id", "ticker", "market", "model_revision", "target_date"}
        if set(filters) - allowed:
            raise ValueError("unsupported forecast filter")
        sql, args = "SELECT payload_json FROM forecast_records", []
        if filters:
            sql += " WHERE " + " AND ".join(f"{key}=?" for key in filters)
            args = list(filters.values())
        sql += " ORDER BY created_at, forecast_id"
        with self._lock(), self._connect() as con:
            return [json.loads(r[0]) for r in con.execute(sql, args).fetchall()]

    def get_forecast(self, forecast_id: str) -> dict[str, Any] | None:
        rows = self.list_forecasts({"forecast_id": forecast_id})
        return rows[0] if rows else None

    _ACTUAL_STABLE_KEYS = ("actual", "actual_price", "target_date", "source", "source_revision", "price_basis", "reason")

    def _prepare_actual(self, forecast_id: str, status: str, actual: Mapping[str, Any]):
        p = dict(actual)
        if status == "settled":
            if "actual" not in p and "actual_price" in p:
                p["actual"] = p["actual_price"]
            if "actual" not in p or "source" not in p or "price_basis" not in p:
                raise ValueError("settlement requires actual, source, and price_basis")
        encoded = _json(p)
        stable = {key: p[key] for key in self._ACTUAL_STABLE_KEYS if key in p}
        version = str(p.get("actual_version_id") or self._identity("act", {"forecast_id": forecast_id, "status": status, "data": stable}))
        verified_at = str(p.get("verified_at") or dt.datetime.now(dt.timezone.utc).isoformat())
        params = [version, forecast_id, status, p.get("reason"), p.get("actual"), p.get("target_date"), p.get("source"), p.get("source_revision"), p.get("price_basis"), encoded, verified_at]
        return version, status, stable, verified_at, params

    def _write_actual(self, forecast_id: str, status: str, actual: Mapping[str, Any]) -> str:
        version, status, stable, verified_at, params = self._prepare_actual(forecast_id, status, actual)
        with self._lock(), self._connect() as con:
            con.execute("BEGIN TRANSACTION")
            try:
                if not con.execute("SELECT 1 FROM forecast_records WHERE forecast_id=?", [forecast_id]).fetchone():
                    raise KeyError(f"unknown forecast_id: {forecast_id}")
                existing = con.execute("SELECT payload_json,status FROM forecast_actuals WHERE actual_version_id=?", [version]).fetchone()
                if existing:
                    old = json.loads(existing[0])
                    old_stable = {key: old[key] for key in self._ACTUAL_STABLE_KEYS if key in old}
                    if existing[1] != status or old_stable != stable:
                        raise ValueError("actual version identity already has different content")
                    con.execute("COMMIT")
                    return version
                if status == "settled":
                    con.execute("UPDATE forecast_actuals SET invalidated_at=? WHERE forecast_id=? AND status='settled' AND invalidated_at IS NULL", [verified_at, forecast_id])
                    con.execute("UPDATE performance_snapshots SET invalidated_at=? WHERE invalidated_at IS NULL", [verified_at])
                    con.execute("UPDATE health_snapshots SET invalidated_at=? WHERE invalidated_at IS NULL", [verified_at])
                con.execute("""INSERT INTO forecast_actuals(actual_version_id,forecast_id,status,reason,actual,target_date,source,source_revision,price_basis,payload_json,verified_at)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?)""", params)
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK")
                raise
        return version

    def list_unsettled_forecasts(self) -> list[dict[str, Any]]:
        """Return all forecast records without an active settled actual in a single query."""
        with self._lock(), self._connect() as con:
            rows = con.execute("""SELECT f.payload_json FROM forecast_records f
                WHERE NOT EXISTS (
                    SELECT 1 FROM forecast_actuals a
                    WHERE a.forecast_id = f.forecast_id AND a.status = 'settled' AND a.invalidated_at IS NULL
                )
                ORDER BY f.created_at, f.forecast_id""").fetchall()
            return [json.loads(r[0]) for r in rows]

    def load_local_bars(self, pairs: Sequence[tuple[str, str]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
        """Look up locally stored daily closes in global_daily_bars and tw_daily_bars."""
        if not pairs:
            return {}
        pair_set = {(str(t), str(d)[:10]) for t, d in pairs}
        dates = sorted({d for _, d in pair_set})
        out: dict[tuple[str, str], list[dict[str, Any]]] = {}
        with self._lock(), self._connect() as con:
            tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
            placeholders = ",".join("?" for _ in dates)
            if "tw_daily_bars" in tables:
                for ticker, bar_date, close in con.execute(
                    f"SELECT ticker, date, close FROM tw_daily_bars WHERE date IN ({placeholders}) AND close IS NOT NULL",
                    dates,
                ).fetchall():
                    key = (str(ticker), str(bar_date)[:10])
                    if key in pair_set:
                        out[key] = [{"date": key[1], "close": float(close), "complete": True, "source": "tw_daily_bars"}]
            if "global_daily_bars" in tables:
                for ticker, bar_date, close in con.execute(
                    f"SELECT ticker, date, close FROM global_daily_bars WHERE date IN ({placeholders}) AND close IS NOT NULL",
                    dates,
                ).fetchall():
                    key = (str(ticker), str(bar_date)[:10])
                    if key in pair_set:
                        out[key] = [{"date": key[1], "close": float(close), "complete": True, "source": "global_daily_bars"}]
        return out

    def write_actuals_batch(self, entries: Sequence[tuple[str, str, Mapping[str, Any]]]) -> list[str]:
        """Persist forecast verification outcomes in one transaction."""
        if not entries:
            return []
        prepared = []
        seen_versions: dict[str, tuple[str, dict[str, Any]]] = {}
        for forecast_id, status, actual in entries:
            version, st, stable, verified_at, params = self._prepare_actual(forecast_id, status, actual)
            if version in seen_versions:
                if seen_versions[version] != (st, stable):
                    raise ValueError("actual version identity already has different content")
                continue
            seen_versions[version] = (st, stable)
            prepared.append((forecast_id, version, st, stable, verified_at, params))

        with self._lock(), self._connect() as con:
            known_fids = {r[0] for r in con.execute("SELECT forecast_id FROM forecast_records").fetchall()}
            for forecast_id, *_ in prepared:
                if forecast_id not in known_fids:
                    raise KeyError(f"unknown forecast_id: {forecast_id}")
            existing_map = {
                r[0]: (r[1], json.loads(r[2]))
                for r in con.execute("SELECT actual_version_id, status, payload_json FROM forecast_actuals").fetchall()
            }
            to_insert = []
            settled_invalidation = []
            latest_settled_ts = None
            for forecast_id, version, st, stable, verified_at, params in prepared:
                if version in existing_map:
                    ex_status, old = existing_map[version]
                    old_stable = {key: old[key] for key in self._ACTUAL_STABLE_KEYS if key in old}
                    if ex_status != st or old_stable != stable:
                        raise ValueError("actual version identity already has different content")
                    continue
                to_insert.append(params)
                if st == "settled":
                    settled_invalidation.append((verified_at, forecast_id))
                    latest_settled_ts = verified_at

            if to_insert:
                con.execute("BEGIN TRANSACTION")
                try:
                    if settled_invalidation:
                        con.executemany(
                            "UPDATE forecast_actuals SET invalidated_at=? WHERE forecast_id=? AND status='settled' AND invalidated_at IS NULL",
                            settled_invalidation,
                        )
                        con.execute("UPDATE performance_snapshots SET invalidated_at=? WHERE invalidated_at IS NULL", [latest_settled_ts])
                        con.execute("UPDATE health_snapshots SET invalidated_at=? WHERE invalidated_at IS NULL", [latest_settled_ts])
                    con.executemany(
                        """INSERT INTO forecast_actuals(actual_version_id,forecast_id,status,reason,actual,target_date,source,source_revision,price_basis,payload_json,verified_at)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                        to_insert,
                    )
                    con.execute("COMMIT")
                except Exception:
                    con.execute("ROLLBACK")
                    raise
        return [item[1] for item in prepared]

    def settle_forecast(self, forecast_id: str, actual: Mapping[str, Any]) -> str:
        actual = dict(actual)
        if "actual" not in actual and "actual_price" in actual:
            actual["actual"] = actual["actual_price"]
        if "actual" not in actual or "source" not in actual or "price_basis" not in actual:
            raise ValueError("settlement requires actual, source, and price_basis")
        return self._write_actual(forecast_id, "settled", actual)

    def mark_pending(self, forecast_id: str, reason: str, **details: Any) -> str:
        return self._write_actual(forecast_id, "pending", {"reason": reason, **details})

    def mark_invalid(self, forecast_id: str, reason: str, **details: Any) -> str:
        return self._write_actual(forecast_id, "invalid", {"reason": reason, **details})

    def list_actuals(self, forecast_id: str, include_invalidated: bool = True) -> list[dict[str, Any]]:
        sql = "SELECT payload_json,status,reason,actual_version_id,invalidated_at FROM forecast_actuals WHERE forecast_id=?"
        if not include_invalidated:
            sql += " AND invalidated_at IS NULL"
        sql += " ORDER BY verified_at"
        with self._lock(), self._connect() as con:
            result = []
            for r in con.execute(sql, [forecast_id]).fetchall():
                payload = json.loads(r[0])
                result.append({**payload, "actual_price": payload.get("actual_price", payload.get("actual")),
                               "status": r[1], "reason": r[2], "actual_version_id": r[3], "invalidated_at": r[4]})
            return result

    def record_snapshot(self, snapshot: Mapping[str, Any]) -> str:
        p = dict(snapshot)
        sid = str(p.get("snapshot_id") or self._identity("snap", p))
        with self._lock(), self._connect() as con:
            con.execute("INSERT OR IGNORE INTO performance_snapshots(snapshot_id,payload_json) VALUES (?,?)", [sid, _json(p)])
        return sid

    def record_health_snapshot(self, snapshot: Mapping[str, Any]) -> str:
        p = dict(snapshot)
        sid = str(p.get("snapshot_id") or self._identity("health", p))
        encoded = _json(p)
        with self._lock(), self._connect() as con:
            row = con.execute("SELECT payload_json FROM health_snapshots WHERE snapshot_id=?", [sid]).fetchone()
            if row and row[0] != encoded:
                raise ValueError("health snapshot_id already exists with different content")
            con.execute("INSERT OR IGNORE INTO health_snapshots(snapshot_id,payload_json) VALUES (?,?)", [sid, encoded])
        return sid

    def list_invalidated_snapshots(self) -> list[dict[str, Any]]:
        with self._lock(), self._connect() as con:
            return [{"snapshot_id": r[0], "payload": json.loads(r[1]), "invalidated_at": r[2]} for r in con.execute("SELECT snapshot_id,payload_json,invalidated_at FROM performance_snapshots WHERE invalidated_at IS NOT NULL").fetchall()]

    def list_invalidated_health_snapshots(self) -> list[dict[str, Any]]:
        with self._lock(), self._connect() as con:
            return [{"snapshot_id": r[0], "payload": json.loads(r[1]), "invalidated_at": r[2]} for r in con.execute("SELECT snapshot_id,payload_json,invalidated_at FROM health_snapshots WHERE invalidated_at IS NOT NULL").fetchall()]

    def enqueue_supabase(self, event_id: str, payload: Mapping[str, Any]) -> None:
        encoded = _json(payload)
        with self._lock(), self._connect() as con:
            row = con.execute("SELECT payload_json FROM supabase_outbox WHERE event_id=?", [event_id]).fetchone()
            if row and row[0] != encoded:
                raise ValueError("outbox event_id already exists with different payload")
            con.execute("INSERT OR IGNORE INTO supabase_outbox(event_id,payload_json) VALUES (?,?)", [event_id, encoded])

    def list_outbox(self, status: str = "pending") -> list[dict[str, Any]]:
        with self._lock(), self._connect() as con:
            return [{"event_id": r[0], "payload": json.loads(r[1]), "status": r[2], "attempts": r[3], "last_error": r[4]}
                    for r in con.execute("SELECT event_id,payload_json,status,attempts,last_error FROM supabase_outbox WHERE status=? ORDER BY created_at", [status]).fetchall()]

    def mark_outbox_result(self, event_id: str, error: str | None = None) -> None:
        with self._lock(), self._connect() as con:
            status = "pending" if error else "delivered"
            # Never persist raw remote exception text; it can contain credentials or URLs.
            safe_error = "remote_write_failed" if error else None
            con.execute("UPDATE supabase_outbox SET status=?, attempts=attempts+1, last_error=? WHERE event_id=?", [status, safe_error, event_id])

    def query_records(
        self,
        as_of: str | dt.datetime | None = None,
        *,
        strict_tz: bool = False,
        ticker: str | None = None,
        market: str | None = None,
        horizon: int | None = None,
        min_target_date: str | None = None,
        settled_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Return forecast/settlement rows visible at an optional ISO as-of cutoff.

        Supports optional SQL filter pushdown (`ticker`, `market`, `horizon`,
        `min_target_date`, `settled_only`) and streams rows in bounded chunks
        to avoid loading all historical JSON blobs into RAM at once.
        """
        cutoff = _as_utc(as_of, reject_naive=strict_tz) if as_of is not None else None
        where_clauses: list[str] = []
        args: list[Any] = []
        if ticker:
            where_clauses.append("UPPER(f.ticker) = UPPER(?)")
            args.append(str(ticker).strip())
        if market:
            where_clauses.append("UPPER(f.market) = UPPER(?)")
            args.append(str(market).strip())
        if horizon is not None:
            where_clauses.append("f.horizon = ?")
            args.append(int(horizon))
        if min_target_date:
            where_clauses.append("CAST(f.target_date AS VARCHAR) >= ?")
            args.append(str(min_target_date)[:10])
        if settled_only:
            where_clauses.append(
                "EXISTS (SELECT 1 FROM forecast_actuals sa WHERE sa.forecast_id = f.forecast_id AND sa.status = 'settled')"
            )

        where_sql = (" WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
        sql = (
            "SELECT f.forecast_id,f.payload_json,f.issued_at,f.created_at,"
            "a.actual_version_id,a.payload_json,a.status,a.verified_at,a.invalidated_at "
            "FROM forecast_records f LEFT JOIN forecast_actuals a ON a.forecast_id=f.forecast_id"
            f"{where_sql} "
            "ORDER BY f.created_at,f.forecast_id,a.verified_at,a.actual_version_id"
        )

        min_dt = dt.datetime.min.replace(tzinfo=dt.timezone.utc)
        out: list[dict[str, Any]] = []

        def _flush_group(group_rows: list[tuple[Any, ...]]) -> None:
            if not group_rows:
                return
            _, forecast_json, row_issued_at, row_created_at, *_ = group_rows[0]
            f = json.loads(forecast_json)
            if cutoff is not None or strict_tz:
                raw_issued = f.get("issued_at") if f.get("issued_at") is not None else row_issued_at
                if raw_issued is None:
                    return
                try:
                    issued_utc = _as_utc(raw_issued, reject_naive=strict_tz)
                except (TypeError, ValueError):
                    return
                if cutoff is not None and issued_utc > cutoff:
                    return

                created_candidates = [c for c in (row_created_at, f.get("created_at")) if c is not None]
                if strict_tz and not created_candidates:
                    return
                for cand in created_candidates:
                    try:
                        created_utc = _as_utc(cand, reject_naive=strict_tz)
                    except (TypeError, ValueError):
                        return
                    if cutoff is not None and created_utc > cutoff:
                        return

            best_rank: tuple[int, int, dt.datetime, str] | None = None
            best_entry: dict[str, Any] | None = None
            for _, _, _, _, actual_version_id, actual_json, status, verified_at, invalidated_at in group_rows:
                if not actual_json:
                    continue
                a = json.loads(actual_json)
                verified_utc = min_dt
                is_non_invalidated = 1 if invalidated_at is None else 0
                if cutoff is not None:
                    if verified_at is None:
                        continue
                    try:
                        verified_utc = _as_utc(verified_at, reject_naive=strict_tz)
                        if verified_utc > cutoff:
                            continue
                        if invalidated_at is not None:
                            inv_utc = _as_utc(invalidated_at, reject_naive=strict_tz)
                            if inv_utc <= cutoff:
                                continue
                            is_non_invalidated = 1
                        if a.get("actual_available_at") is not None and _as_utc(a["actual_available_at"], reject_naive=strict_tz) > cutoff:
                            continue
                    except (TypeError, ValueError):
                        continue
                elif verified_at is not None:
                    try:
                        verified_utc = _as_utc(verified_at, reject_naive=strict_tz)
                    except (TypeError, ValueError):
                        if strict_tz:
                            continue

                is_settled = 1 if status == "settled" else 0
                rank = (is_non_invalidated, is_settled, verified_utc, str(actual_version_id or ""))
                if best_rank is None or rank > best_rank:
                    best_rank = rank
                    best_entry = {
                        "forecast": f,
                        "actual": a,
                        "status": status,
                        "verified_at": verified_at,
                        "invalidated_at": invalidated_at,
                    }

            if best_entry is not None:
                out.append(best_entry)
            else:
                out.append({"forecast": f, "actual": None, "status": "unverified"})

        try:
            with self._lock(), self._connect() as con:
                cur = con.execute(sql, args)
                current_fid: str | None = None
                current_group: list[tuple[Any, ...]] = []
                while True:
                    chunk = cur.fetchmany(4096)
                    if not chunk:
                        break
                    for row in chunk:
                        fid = str(row[0])
                        if current_fid is None:
                            current_fid = fid
                            current_group = [row]
                        elif fid == current_fid:
                            current_group.append(row)
                        else:
                            _flush_group(current_group)
                            current_fid = fid
                            current_group = [row]
                if current_group:
                    _flush_group(current_group)
        except DuckDBBusyError:
            raise
        except duckdb.CatalogException:
            # A newly deployed service may precede the first forecast run. This
            # is an empty evidence set, not an application crash or fake score.
            return []
        return out
