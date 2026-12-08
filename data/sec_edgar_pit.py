"""Point-in-Time (PIT) SEC EDGAR XBRL facts & 8-K black-swan event store.

Provides:
- A compliant SEC EDGAR HTTP client with mandatory custom User-Agent and
  thread-safe rate limiting (<= 8 req/s, well under SEC's 10 req/s ceiling).
- Pure offline parsers (`parse_companyfacts_to_pit`, `parse_submissions_8k_to_pit`,
  `merge_submission_pages`) for deterministic fixture ingestion without live HTTP.
- Append-only DuckDB persistence (`sec_edgar_pit_facts`, `sec_edgar_pit_events`)
  and dual-mode PIT query helpers (`replay` vs `live_pit`).
"""
from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
from datetime import date, datetime, time as dtime, timedelta, timezone
from typing import Any, Callable, Iterable, Optional
from zoneinfo import ZoneInfo

import duckdb
import requests

from core.market_calendar import MarketCalendar

logger = logging.getLogger(__name__)

TZ_NY = ZoneInfo("America/New_York")
DEFAULT_USER_AGENT = os.environ.get(
    "SEC_EDGAR_USER_AGENT",
    "StockUnderdogML/1.0 (research@stock-underdog-ml.local)",
)
MAX_SEC_REQUESTS_PER_SEC = 8.0
BLACK_SWAN_8K_ITEMS: frozenset[str] = frozenset({"1.03", "3.01", "4.02"})
_SUPPORTED_MODES = ("replay", "live_pit")


def _require_aware_datetime(dt: datetime, name: str = "timestamp") -> datetime:
    if not isinstance(dt, datetime) or dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return dt


def _validate_mode(mode: str) -> str:
    if mode not in _SUPPORTED_MODES:
        raise ValueError(f"invalid PIT mode: {mode!r}; expected 'replay' or 'live_pit'")
    return mode


def normalize_cik(cik: str | int) -> str:
    """Normalize a SEC CIK into a zero-padded 10-digit string."""
    raw = str(cik).strip()
    if not raw or not re.fullmatch(r"\d{1,10}", raw):
        raise ValueError(f"invalid CIK: {cik!r}")
    return raw.zfill(10)


def _conservative_filing_available_at(filed_date: date) -> datetime:
    """Return next US trading day 08:00 America/New_York converted to UTC."""
    next_day = MarketCalendar.get_next_trading_day(filed_date, market_or_ticker="US")
    return datetime.combine(next_day, dtime(8, 0), TZ_NY).astimezone(timezone.utc)


def _parse_utc_timestamp(raw: Any) -> Optional[datetime]:
    """Parse an ISO-8601 SEC acceptanceDateTime string into UTC datetime."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class SecEdgarClient:
    """Compliant SEC EDGAR HTTP client with custom User-Agent and <= 8 req/s throttling."""

    COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
    SUBMISSIONS_ARCHIVE_URL = "https://data.sec.gov/submissions/{filename}"

    def __init__(
        self,
        user_agent: str = DEFAULT_USER_AGENT,
        *,
        max_requests_per_sec: float = MAX_SEC_REQUESTS_PER_SEC,
        timeout: float = 30.0,
        session: Optional[requests.Session] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        ua = str(user_agent or "").strip()
        if not ua or ua.lower().startswith("mozilla/"):
            raise ValueError(
                "SEC EDGAR requires a descriptive custom User-Agent (e.g. 'AppName/1.0 contact@domain')"
            )
        if max_requests_per_sec <= 0 or max_requests_per_sec > MAX_SEC_REQUESTS_PER_SEC:
            raise ValueError(f"max_requests_per_sec must be in (0, {MAX_SEC_REQUESTS_PER_SEC}]")
        self.user_agent = ua
        self.max_requests_per_sec = float(max_requests_per_sec)
        self.min_interval = 1.0 / self.max_requests_per_sec
        self.timeout = float(timeout)
        self.session = session or requests.Session()
        self._clock = clock
        self._sleep = sleep_fn
        self._lock = threading.Lock()
        self._last_request_ts: Optional[float] = None

    def _throttle(self) -> None:
        with self._lock:
            now = self._clock()
            if self._last_request_ts is not None:
                elapsed = now - self._last_request_ts
                if elapsed < self.min_interval:
                    self._sleep(self.min_interval - elapsed)
                    now = self._clock()
            self._last_request_ts = now

    def _get_json(self, url: str) -> dict[str, Any]:
        self._throttle()
        headers = {
            "User-Agent": self.user_agent,
            "Accept": "application/json",
            "Accept-Encoding": "gzip, deflate",
        }
        resp = self.session.get(url, headers=headers, timeout=self.timeout)
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict):
            raise ValueError(f"expected JSON object from {url}")
        return payload

    def fetch_companyfacts(self, cik: str | int) -> dict[str, Any]:
        cik_10 = normalize_cik(cik)
        return self._get_json(self.COMPANY_FACTS_URL.format(cik=cik_10))

    def fetch_submission_archive(self, filename: str) -> dict[str, Any]:
        clean = os.path.basename(str(filename).strip())
        if not clean:
            raise ValueError("archive filename must not be empty")
        return self._get_json(self.SUBMISSIONS_ARCHIVE_URL.format(filename=clean))

    def fetch_submissions(
        self,
        cik: str | int,
        *,
        include_archives: bool = True,
        max_archive_files: int = 20,
    ) -> dict[str, Any]:
        cik_10 = normalize_cik(cik)
        main_payload = self._get_json(self.SUBMISSIONS_URL.format(cik=cik_10))
        if not include_archives:
            return main_payload
        archive_files = main_payload.get("filings", {}).get("files", [])
        if not isinstance(archive_files, list) or not archive_files:
            return main_payload
        archive_pages: list[dict[str, Any]] = []
        for file_meta in archive_files[:max_archive_files]:
            if isinstance(file_meta, dict) and file_meta.get("name"):
                archive_pages.append(self.fetch_submission_archive(file_meta["name"]))
        return merge_submission_pages(main_payload, archive_pages)


def _extract_columnar_filings(container: dict[str, Any]) -> dict[str, list[Any]]:
    if not isinstance(container, dict):
        return {}
    if "filings" in container and isinstance(container["filings"], dict):
        recent = container["filings"].get("recent")
        if isinstance(recent, dict):
            return recent
    if "accessionNumber" in container:
        return container
    return {}


def merge_submission_pages(
    main_payload: dict[str, Any],
    archive_pages: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Merge SEC submissions `recent` arrays with archived `CIK...-submissions-NNN.json` pages."""
    recent = dict(_extract_columnar_filings(main_payload))
    list_keys = [k for k, v in recent.items() if isinstance(v, list)]
    merged: dict[str, list[Any]] = {k: list(recent[k]) for k in list_keys}

    for page in archive_pages:
        page_data = _extract_columnar_filings(page)
        if not page_data:
            continue
        page_keys = [k for k, v in page_data.items() if isinstance(v, list)]
        if not merged and page_keys:
            merged = {k: [] for k in page_keys}
        target_len = max((len(page_data[k]) for k in page_keys), default=0)
        for k in set(merged.keys()) | set(page_keys):
            existing_len = len(merged.get(k, []))
            if k not in merged:
                merged[k] = [None] * existing_len
            vals = page_data.get(k)
            if isinstance(vals, list):
                merged[k].extend(vals)
                if len(vals) < target_len:
                    merged[k].extend([None] * (target_len - len(vals)))
            else:
                merged[k].extend([None] * target_len)

    out = dict(main_payload)
    filings = dict(out.get("filings") or {})
    filings["recent"] = merged
    out["filings"] = filings
    return out


def _utc_dt(dt: Any, name: str = "timestamp") -> datetime:
    parsed = _require_aware_datetime(dt, name)
    return parsed.astimezone(timezone.utc)


def _entry_rank_for_dedup(entry: dict[str, Any], fp: str) -> tuple[int, str, int]:
    """Rank competing XBRL facts sharing (ticker, concept, fiscal_period, unit, accession_no)."""
    has_frame = 1 if entry.get("frame") else 0
    end_str = str(entry.get("end") or "")
    start_str = str(entry.get("start") or "")
    duration_score = 0
    if start_str and end_str:
        try:
            days = (date.fromisoformat(end_str) - date.fromisoformat(start_str)).days
            if fp == "FY":
                duration_score = -abs(days - 365)
            elif fp in ("Q1", "Q2", "Q3", "Q4"):
                duration_score = -abs(days - 91)
        except ValueError:
            pass
    return (has_frame, end_str, duration_score)


def parse_companyfacts_to_pit(
    ticker: str,
    cik: str | int,
    payload: dict[str, Any],
    ingested_at: datetime,
    *,
    concepts: Optional[set[str]] = None,
    forms: Optional[set[str]] = None,
) -> list[dict[str, Any]]:
    """Parse SEC EDGAR companyfacts JSON into PIT rows for `sec_edgar_pit_facts`."""
    ingested_utc = _require_aware_datetime(ingested_at, "ingested_at").astimezone(timezone.utc)
    ticker_clean = str(ticker or "").strip().upper()
    if not ticker_clean:
        raise ValueError("ticker must not be empty")
    cik_10 = normalize_cik(cik)

    facts_root = payload.get("facts") if isinstance(payload, dict) else None
    if not isinstance(facts_root, dict):
        return []

    best_by_pk: dict[tuple[str, str, str, str, str], tuple[tuple[int, str, int], dict[str, Any]]] = {}

    for taxonomy, concept_map in facts_root.items():
        if not isinstance(concept_map, dict):
            continue
        for concept_name, concept_body in concept_map.items():
            if concepts is not None and concept_name not in concepts and f"{taxonomy}:{concept_name}" not in concepts:
                continue
            units_map = concept_body.get("units") if isinstance(concept_body, dict) else None
            if not isinstance(units_map, dict):
                continue
            for unit_name, entries in units_map.items():
                if not isinstance(entries, list):
                    continue
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    form = str(entry.get("form") or "").strip().upper()
                    if not form:
                        continue
                    if forms is not None and form not in forms:
                        continue
                    accn = str(entry.get("accn") or "").strip()
                    filed_raw = str(entry.get("filed") or "").strip()
                    if not accn or not filed_raw:
                        continue
                    try:
                        filed_date = date.fromisoformat(filed_raw)
                    except ValueError:
                        continue
                    raw_val = entry.get("val")
                    if raw_val is None or isinstance(raw_val, bool):
                        continue
                    try:
                        val = float(raw_val)
                    except (TypeError, ValueError):
                        continue
                    if not math.isfinite(val):
                        continue

                    fy = entry.get("fy")
                    fp = str(entry.get("fp") or "").strip().upper()
                    end_raw = str(entry.get("end") or "").strip()
                    if not fp:
                        continue
                    if fy is not None and str(fy).strip():
                        fiscal_period = f"{fy}-{fp}"
                    elif end_raw and len(end_raw) >= 4:
                        fiscal_period = f"{end_raw[:4]}-{fp}"
                    else:
                        continue

                    unit_clean = str(unit_name or "").strip()
                    if not unit_clean:
                        continue

                    available_at = _conservative_filing_available_at(filed_date)
                    row = {
                        "ticker": ticker_clean,
                        "cik": cik_10,
                        "concept": concept_name,
                        "fiscal_period": fiscal_period,
                        "form": form,
                        "unit": unit_clean,
                        "value": val,
                        "filed_date": filed_date,
                        "available_at": available_at,
                        "ingested_at": ingested_utc,
                        "accession_no": accn,
                    }
                    pk = (ticker_clean, concept_name, fiscal_period, unit_clean, accn)
                    rank = _entry_rank_for_dedup(entry, fp)
                    existing = best_by_pk.get(pk)
                    if existing is None or rank > existing[0]:
                        best_by_pk[pk] = (rank, row)

    return [pair[1] for pair in best_by_pk.values()]


def _normalize_8k_items(raw_items: Any) -> list[str]:
    if raw_items is None:
        return []
    if isinstance(raw_items, (list, tuple)):
        tokens = [str(x).strip() for x in raw_items]
    else:
        tokens = [t.strip() for t in re.split(r"[,;\s]+", str(raw_items)) if t.strip()]
    seen: list[str] = []
    for tok in tokens:
        if tok and tok not in seen:
            seen.append(tok)
    return seen


def parse_submissions_8k_to_pit(
    ticker: str,
    cik: str | int,
    payload: dict[str, Any],
    ingested_at: datetime,
    *,
    archive_pages: Optional[Iterable[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Parse SEC EDGAR submissions (8-K and 8-K/A) into PIT rows for `sec_edgar_pit_events`."""
    ingested_utc = _require_aware_datetime(ingested_at, "ingested_at").astimezone(timezone.utc)
    ticker_clean = str(ticker or "").strip().upper()
    if not ticker_clean:
        raise ValueError("ticker must not be empty")
    cik_10 = normalize_cik(cik)

    combined = merge_submission_pages(payload, archive_pages) if archive_pages is not None else payload
    recent = _extract_columnar_filings(combined)
    if not recent:
        return []

    forms = recent.get("form") or []
    accessions = recent.get("accessionNumber") or []
    filing_dates = recent.get("filingDate") or []
    acceptance_dts = recent.get("acceptanceDateTime") or []
    items_list = recent.get("items") or []

    n = min(len(forms), len(accessions))
    rows: list[dict[str, Any]] = []
    seen_pks: set[tuple[str, str]] = set()

    for idx in range(n):
        form = str(forms[idx] or "").strip().upper()
        if form not in ("8-K", "8-K/A"):
            continue
        accn = str(accessions[idx] or "").strip()
        if not accn:
            continue

        raw_acc_dt = acceptance_dts[idx] if idx < len(acceptance_dts) else None
        acceptance_ts = _parse_utc_timestamp(raw_acc_dt)
        if acceptance_ts is None:
            raw_filed = filing_dates[idx] if idx < len(filing_dates) else None
            if not raw_filed:
                continue
            try:
                filed_d = date.fromisoformat(str(raw_filed).strip())
            except ValueError:
                continue
            available_at = _conservative_filing_available_at(filed_d)
            acceptance_ts = available_at
        else:
            available_at = acceptance_ts

        raw_items = items_list[idx] if idx < len(items_list) else None
        item_codes = _normalize_8k_items(raw_items) or [""]
        for item_code in item_codes:
            pk = (accn, item_code)
            if pk in seen_pks:
                continue
            seen_pks.add(pk)
            rows.append({
                "ticker": ticker_clean,
                "cik": cik_10,
                "accession_no": accn,
                "form": form,
                "item_code": item_code,
                "acceptance_ts_utc": acceptance_ts,
                "available_at": available_at,
                "ingested_at": ingested_utc,
                "is_black_swan": item_code in BLACK_SWAN_8K_ITEMS,
            })
    return rows


def ensure_sec_edgar_pit_tables(con: Any) -> None:
    """Create `sec_edgar_pit_facts` and `sec_edgar_pit_events` tables if absent."""
    con.execute("""
        CREATE TABLE IF NOT EXISTS sec_edgar_pit_facts (
            ticker VARCHAR NOT NULL,
            cik VARCHAR NOT NULL,
            concept VARCHAR NOT NULL,
            fiscal_period VARCHAR NOT NULL,
            form VARCHAR NOT NULL,
            unit VARCHAR NOT NULL,
            value DOUBLE NOT NULL,
            filed_date DATE NOT NULL,
            available_at TIMESTAMPTZ NOT NULL,
            ingested_at TIMESTAMPTZ NOT NULL,
            accession_no VARCHAR NOT NULL,
            PRIMARY KEY (ticker, concept, fiscal_period, unit, accession_no)
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS sec_edgar_pit_events (
            ticker VARCHAR NOT NULL,
            cik VARCHAR NOT NULL,
            accession_no VARCHAR NOT NULL,
            form VARCHAR NOT NULL,
            item_code VARCHAR NOT NULL,
            acceptance_ts_utc TIMESTAMPTZ NOT NULL,
            available_at TIMESTAMPTZ NOT NULL,
            ingested_at TIMESTAMPTZ NOT NULL,
            is_black_swan BOOLEAN NOT NULL,
            PRIMARY KEY (accession_no, item_code)
        )
    """)


def _sec_fact_matches(existing_row: tuple[Any, ...], incoming: dict[str, Any]) -> bool:
    ex_filed = existing_row[3].date() if isinstance(existing_row[3], datetime) else existing_row[3]
    in_filed = incoming["filed_date"]
    if isinstance(in_filed, datetime):
        in_filed = in_filed.date()
    elif isinstance(in_filed, str):
        in_filed = date.fromisoformat(in_filed.strip())
    return (
        str(existing_row[0]) == str(incoming["cik"])
        and str(existing_row[1]) == str(incoming["form"])
        and math.isclose(float(existing_row[2]), float(incoming["value"]), rel_tol=1e-9, abs_tol=1e-9)
        and ex_filed == in_filed
        and _utc_dt(existing_row[4], "available_at") == _utc_dt(incoming["available_at"], "available_at")
        and _utc_dt(existing_row[5], "ingested_at") == _utc_dt(incoming["ingested_at"], "ingested_at")
    )


def upsert_sec_facts(con: Any, rows: Iterable[dict[str, Any]]) -> int:
    """Append-only insert for `sec_edgar_pit_facts` (fails closed on same-PK payload conflict)."""
    row_list = list(rows)
    ensure_sec_edgar_pit_tables(con)
    if not row_list:
        return 0
    deduped: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for r in row_list:
        if not str(r.get("fiscal_period") or "").strip():
            raise ValueError("SEC fact fiscal_period must not be empty")
        if not str(r.get("unit") or "").strip():
            raise ValueError("SEC fact unit must not be empty")
        val = float(r["value"])
        if not math.isfinite(val):
            raise ValueError(f"SEC fact value must be finite: {r}")
        avail = _utc_dt(r["available_at"], "available_at")
        ingest = _utc_dt(r["ingested_at"], "ingested_at")
        filed_d = r["filed_date"].date() if isinstance(r["filed_date"], datetime) else (
            date.fromisoformat(r["filed_date"].strip()) if isinstance(r["filed_date"], str) else r["filed_date"]
        )
        norm = {
            "ticker": str(r["ticker"]).strip().upper(),
            "cik": str(r["cik"]).strip(),
            "concept": str(r["concept"]).strip(),
            "fiscal_period": str(r["fiscal_period"]).strip(),
            "form": str(r["form"]).strip().upper(),
            "unit": str(r["unit"]).strip(),
            "value": val,
            "filed_date": filed_d,
            "available_at": avail,
            "ingested_at": ingest,
            "accession_no": str(r["accession_no"]).strip(),
        }
        pk = (norm["ticker"], norm["concept"], norm["fiscal_period"], norm["unit"], norm["accession_no"])
        if pk in deduped:
            ex = deduped[pk]
            if not _sec_fact_matches((ex["cik"], ex["form"], ex["value"], ex["filed_date"], ex["available_at"], ex["ingested_at"]), norm):
                raise ValueError(f"Conflicting duplicate SEC fact in batch for PK={pk}")
            continue
        deduped[pk] = norm

    inserted = 0
    con.execute("BEGIN TRANSACTION")
    try:
        for pk, r in deduped.items():
            existing = con.execute(
                """SELECT cik, form, value, filed_date, available_at, ingested_at
                   FROM sec_edgar_pit_facts
                   WHERE ticker=? AND concept=? AND fiscal_period=? AND unit=? AND accession_no=?""",
                list(pk),
            ).fetchone()
            if existing:
                if not _sec_fact_matches(existing, r):
                    raise ValueError(f"Append-only conflict on sec_edgar_pit_facts PK={pk}")
                continue
            con.execute(
                """INSERT INTO sec_edgar_pit_facts
                   (ticker, cik, concept, fiscal_period, form, unit, value,
                    filed_date, available_at, ingested_at, accession_no)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    r["ticker"],
                    r["cik"],
                    r["concept"],
                    r["fiscal_period"],
                    r["form"],
                    r["unit"],
                    r["value"],
                    r["filed_date"],
                    r["available_at"],
                    r["ingested_at"],
                    r["accession_no"],
                ],
            )
            inserted += 1
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return inserted


def _sec_event_matches(existing_row: tuple[Any, ...], incoming: dict[str, Any]) -> bool:
    return (
        str(existing_row[0]) == str(incoming["ticker"])
        and str(existing_row[1]) == str(incoming["cik"])
        and str(existing_row[2]) == str(incoming["form"])
        and _utc_dt(existing_row[3], "acceptance_ts_utc") == _utc_dt(incoming["acceptance_ts_utc"], "acceptance_ts_utc")
        and _utc_dt(existing_row[4], "available_at") == _utc_dt(incoming["available_at"], "available_at")
        and _utc_dt(existing_row[5], "ingested_at") == _utc_dt(incoming["ingested_at"], "ingested_at")
        and bool(existing_row[6]) == bool(incoming["is_black_swan"])
    )


def upsert_sec_events(con: Any, rows: Iterable[dict[str, Any]]) -> int:
    """Append-only insert for `sec_edgar_pit_events` (fails closed on conflict; recomputes is_black_swan)."""
    row_list = list(rows)
    ensure_sec_edgar_pit_tables(con)
    if not row_list:
        return 0
    deduped: dict[tuple[str, str], dict[str, Any]] = {}
    for r in row_list:
        acc_ts = _utc_dt(r["acceptance_ts_utc"], "acceptance_ts_utc")
        avail = _utc_dt(r["available_at"], "available_at")
        ingest = _utc_dt(r["ingested_at"], "ingested_at")
        item_code = str(r["item_code"]).strip()
        norm = {
            "ticker": str(r["ticker"]).strip().upper(),
            "cik": str(r["cik"]).strip(),
            "accession_no": str(r["accession_no"]).strip(),
            "form": str(r["form"]).strip().upper(),
            "item_code": item_code,
            "acceptance_ts_utc": acc_ts,
            "available_at": avail,
            "ingested_at": ingest,
            "is_black_swan": item_code in BLACK_SWAN_8K_ITEMS,
        }
        pk = (norm["accession_no"], norm["item_code"])
        if pk in deduped:
            ex = deduped[pk]
            if not _sec_event_matches((ex["ticker"], ex["cik"], ex["form"], ex["acceptance_ts_utc"], ex["available_at"], ex["ingested_at"], ex["is_black_swan"]), norm):
                raise ValueError(f"Conflicting duplicate SEC event in batch for PK={pk}")
            continue
        deduped[pk] = norm

    inserted = 0
    con.execute("BEGIN TRANSACTION")
    try:
        for pk, r in deduped.items():
            existing = con.execute(
                """SELECT ticker, cik, form, acceptance_ts_utc, available_at, ingested_at, is_black_swan
                   FROM sec_edgar_pit_events
                   WHERE accession_no=? AND item_code=?""",
                list(pk),
            ).fetchone()
            if existing:
                if not _sec_event_matches(existing, r):
                    raise ValueError(f"Append-only conflict on sec_edgar_pit_events PK={pk}")
                continue
            con.execute(
                """INSERT INTO sec_edgar_pit_events
                   (ticker, cik, accession_no, form, item_code,
                    acceptance_ts_utc, available_at, ingested_at, is_black_swan)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    r["ticker"],
                    r["cik"],
                    r["accession_no"],
                    r["form"],
                    r["item_code"],
                    r["acceptance_ts_utc"],
                    r["available_at"],
                    r["ingested_at"],
                    r["is_black_swan"],
                ],
            )
            inserted += 1
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return inserted


def ingest_companyfacts_fixture(
    con: Any,
    ticker: str,
    cik: str | int,
    payload: dict[str, Any],
    ingested_at: datetime,
    *,
    concepts: Optional[set[str]] = None,
    forms: Optional[set[str]] = None,
) -> int:
    """Offline fixture ingestion helper for SEC EDGAR companyfacts JSON."""
    rows = parse_companyfacts_to_pit(
        ticker, cik, payload, ingested_at, concepts=concepts, forms=forms
    )
    return upsert_sec_facts(con, rows)


def ingest_submissions_8k_fixture(
    con: Any,
    ticker: str,
    cik: str | int,
    payload: dict[str, Any],
    ingested_at: datetime,
    *,
    archive_pages: Optional[Iterable[dict[str, Any]]] = None,
) -> int:
    """Offline fixture ingestion helper for SEC EDGAR 8-K / 8-K/A submissions JSON."""
    rows = parse_submissions_8k_to_pit(
        ticker, cik, payload, ingested_at, archive_pages=archive_pages
    )
    return upsert_sec_events(con, rows)


def query_sec_facts_pit(
    con: Any,
    ticker: str,
    decision_at: datetime,
    *,
    mode: str = "replay",
    concept: Optional[str] = None,
    fiscal_period: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Query latest visible SEC XBRL facts per (ticker, concept, fiscal_period, unit) as of `decision_at`.

    Selects strictly by `(available_at DESC, filed_date DESC, accession_no DESC)` so 10-K/A
    restatements replace prior filings only once visible, without lookahead or lexicographical traps.
    """
    _require_aware_datetime(decision_at, "decision_at")
    _validate_mode(mode)

    ticker_clean = str(ticker or "").strip().upper()
    where_clauses = ["ticker = ?", "available_at <= ?"]
    params: list[Any] = [ticker_clean, decision_at]
    if mode == "live_pit":
        where_clauses.append("ingested_at <= ?")
        params.append(decision_at)
    if concept is not None:
        where_clauses.append("concept = ?")
        params.append(concept)
    if fiscal_period is not None:
        where_clauses.append("fiscal_period = ?")
        params.append(fiscal_period)

    sql = f"""
        WITH ranked AS (
            SELECT
                ticker, cik, concept, fiscal_period, form, unit, value,
                filed_date, available_at, ingested_at, accession_no,
                ROW_NUMBER() OVER (
                    PARTITION BY ticker, concept, fiscal_period, unit
                    ORDER BY available_at DESC, filed_date DESC, accession_no DESC
                ) AS rn
            FROM sec_edgar_pit_facts
            WHERE {' AND '.join(where_clauses)}
        )
        SELECT
            ticker, cik, concept, fiscal_period, form, unit, value,
            filed_date, available_at, ingested_at, accession_no
        FROM ranked
        WHERE rn = 1
        ORDER BY concept ASC, fiscal_period DESC, unit ASC
    """
    try:
        rows = con.execute(sql, params).fetchall()
    except duckdb.CatalogException:
        return []
    return [
        {
            "ticker": r[0],
            "cik": r[1],
            "concept": r[2],
            "fiscal_period": r[3],
            "form": r[4],
            "unit": r[5],
            "value": r[6],
            "filed_date": r[7],
            "available_at": r[8],
            "ingested_at": r[9],
            "accession_no": r[10],
        }
        for r in rows
    ]


def query_sec_events_pit(
    con: Any,
    ticker: str,
    decision_at: datetime,
    *,
    mode: str = "replay",
    only_black_swans: bool = False,
    lookback_days: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Query visible SEC 8-K / 8-K/A events for `ticker` as of `decision_at`.

    Deduplicates 8-K and 8-K/A per `(ticker, item_code)` group selecting the latest
    `(available_at DESC, acceptance_ts_utc DESC, accession_no DESC)`.
    """
    _require_aware_datetime(decision_at, "decision_at")
    _validate_mode(mode)

    ticker_clean = str(ticker or "").strip().upper()
    where_clauses = ["ticker = ?", "available_at <= ?"]
    params: list[Any] = [ticker_clean, decision_at]
    if mode == "live_pit":
        where_clauses.append("ingested_at <= ?")
        params.append(decision_at)
    if lookback_days is not None:
        if lookback_days < 0:
            raise ValueError("lookback_days must be >= 0")
        where_clauses.append("available_at >= ?")
        params.append(decision_at - timedelta(days=lookback_days))

    outer_where = ["rn = 1"]
    if only_black_swans:
        outer_where.append("is_black_swan = TRUE")

    sql = f"""
        WITH ranked AS (
            SELECT
                ticker, cik, accession_no, form, item_code,
                acceptance_ts_utc, available_at, ingested_at, is_black_swan,
                ROW_NUMBER() OVER (
                    PARTITION BY ticker, item_code
                    ORDER BY available_at DESC, acceptance_ts_utc DESC, accession_no DESC
                ) AS rn
            FROM sec_edgar_pit_events
            WHERE {' AND '.join(where_clauses)}
        )
        SELECT
            ticker, cik, accession_no, form, item_code,
            acceptance_ts_utc, available_at, ingested_at, is_black_swan
        FROM ranked
        WHERE {' AND '.join(outer_where)}
        ORDER BY available_at DESC, acceptance_ts_utc DESC, accession_no DESC, item_code ASC
    """
    try:
        rows = con.execute(sql, params).fetchall()
    except duckdb.CatalogException:
        return []
    return [
        {
            "ticker": r[0],
            "cik": r[1],
            "accession_no": r[2],
            "form": r[3],
            "item_code": r[4],
            "acceptance_ts_utc": r[5],
            "available_at": r[6],
            "ingested_at": r[7],
            "is_black_swan": bool(r[8]),
        }
        for r in rows
    ]


def query_sec_black_swans_pit(
    con: Any,
    ticker: str,
    decision_at: datetime,
    *,
    mode: str = "replay",
    lookback_days: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Query visible SEC 8-K black-swan events (items 1.03, 3.01, 4.02) as of `decision_at`."""
    return query_sec_events_pit(
        con,
        ticker,
        decision_at,
        mode=mode,
        only_black_swans=True,
        lookback_days=lookback_days,
    )
