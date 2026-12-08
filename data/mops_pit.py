"""Append-only Point-in-Time (PIT) TWSE/TPEx MOPS revenue & material events store.

Enforces:
- Monthly revenue `available_at` strictly set to next Taiwan trading day
  08:30 Asia/Taipei after `published_date`.
- Material events black-swan flagging strictly via explicit TWSE Material
  Information Procedures Art. 4 clause whitelist (`TWSE_ART4_C01`, `C02`,
  `C03`, `C32`, `C35`) — never fuzzy headline keywords.
- Append-only revision history (`revision_seq`) with deterministic PIT
  ordering `(available_at DESC, revision_seq DESC)` and dual-mode
  (`replay` vs `live_pit`) timezone-aware timestamp enforcement.
"""
from __future__ import annotations

import math
import re
from datetime import date, datetime, time as dtime, timedelta, timezone
from typing import Any, Iterable, Optional
from zoneinfo import ZoneInfo

import duckdb

from core.market_calendar import MarketCalendar

TZ_TAIPEI = ZoneInfo("Asia/Taipei")

MOPS_BLACK_SWAN_CLAUSES: frozenset[str] = frozenset({
    "TWSE_ART4_C01",
    "TWSE_ART4_C02",
    "TWSE_ART4_C03",
    "TWSE_ART4_C32",
    "TWSE_ART4_C35",
})

_SUPPORTED_MODES = ("replay", "live_pit")


def _require_aware_datetime(dt: datetime, name: str = "timestamp") -> datetime:
    if not isinstance(dt, datetime) or dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return dt


def _validate_mode(mode: str) -> str:
    if mode not in _SUPPORTED_MODES:
        raise ValueError(f"invalid PIT mode: {mode!r}; expected 'replay' or 'live_pit'")
    return mode


def _parse_date(raw_date: date | datetime | str) -> date:
    if isinstance(raw_date, datetime):
        return raw_date.date()
    if isinstance(raw_date, date):
        return raw_date
    if isinstance(raw_date, str):
        return date.fromisoformat(raw_date.strip())
    raise ValueError(f"invalid date: {raw_date!r}")


def normalize_twse_clause_code(raw_clause: Any) -> str:
    """Normalize a TWSE Art. 4 clause indicator (e.g. '1', '第32款', 'TWSE_ART4_C35') -> 'TWSE_ART4_Cxx'.

    Returns empty string if no valid numeric clause code can be parsed.
    """
    codes = extract_twse_clause_codes(raw_clause)
    return codes[0] if codes else ""


def extract_twse_clause_codes(raw_clause: Any) -> list[str]:
    """Extract all normalized `TWSE_ART4_Cxx` clause codes from a raw clause field."""
    if raw_clause is None:
        return []
    text = str(raw_clause).strip()
    if not text:
        return []

    found: list[str] = []

    def _add(num: int) -> None:
        if 1 <= num <= 99:
            code = f"TWSE_ART4_C{num:02d}"
            if code not in found:
                found.append(code)

    # 1. Explicit canonical codes like TWSE_ART4_C01 / TWSE_ART4_C32
    for m in re.finditer(r"\bTWSE_ART4_C(\d{1,2})\b", text, flags=re.IGNORECASE):
        _add(int(m.group(1)))

    # 2. Chinese forms like 第4條第1款 or 第 32 款 (avoid matching '4' in 第4條)
    cleaned = re.sub(r"第\s*4\s*條", "", text)
    for m in re.finditer(r"第\s*(\d{1,2})\s*款", cleaned):
        _add(int(m.group(1)))

    # 3. Bare / delimited integers like "1", "02", "1,32", "35、51"
    if not found:
        tokens = [t.strip() for t in re.split(r"[,;、/\s]+", cleaned) if t.strip()]
        if tokens and all(re.fullmatch(r"\d{1,2}", tok) for tok in tokens):
            for tok in tokens:
                _add(int(tok))

    return found


def is_mops_black_swan_clause(raw_clause: Any) -> bool:
    """Return True strictly if raw_clause contains an allowed TWSE Art. 4 black-swan clause."""
    return any(code in MOPS_BLACK_SWAN_CLAUSES for code in extract_twse_clause_codes(raw_clause))


def compute_mops_revenue_available_at(published_date: date | datetime | str) -> datetime:
    """Return next Taiwan trading day 08:30 Asia/Taipei after `published_date`."""
    pub_d = _parse_date(published_date)
    next_tw_day = MarketCalendar.get_next_trading_day(pub_d, market_or_ticker="TW")
    return datetime.combine(next_tw_day, dtime(8, 30), TZ_TAIPEI)


def ensure_mops_pit_tables(con: Any) -> None:
    """Create `mops_pit_revenue` and `mops_pit_events` tables if absent."""
    con.execute("""
        CREATE TABLE IF NOT EXISTS mops_pit_revenue (
            ticker VARCHAR NOT NULL,
            revenue_ym VARCHAR NOT NULL,
            revenue DOUBLE NOT NULL,
            yoy_pct DOUBLE,
            published_date DATE NOT NULL,
            available_at TIMESTAMPTZ NOT NULL,
            ingested_at TIMESTAMPTZ NOT NULL,
            revision_seq INTEGER NOT NULL,
            PRIMARY KEY (ticker, revenue_ym, revision_seq)
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS mops_pit_events (
            ticker VARCHAR NOT NULL,
            event_id VARCHAR NOT NULL,
            revision_seq INTEGER NOT NULL,
            clause_code VARCHAR NOT NULL,
            headline VARCHAR NOT NULL,
            available_at TIMESTAMPTZ NOT NULL,
            ingested_at TIMESTAMPTZ NOT NULL,
            is_black_swan BOOLEAN NOT NULL,
            PRIMARY KEY (event_id, revision_seq)
        )
    """)


def build_mops_revenue_pit_row(
    ticker: str,
    revenue_ym: str,
    revenue: float,
    yoy_pct: Optional[float],
    published_date: date | datetime | str,
    ingested_at: datetime,
    *,
    revision_seq: int = 1,
) -> dict[str, Any]:
    """Construct a validated PIT row for `mops_pit_revenue`."""
    ticker_clean = str(ticker or "").strip().upper()
    if not ticker_clean:
        raise ValueError("ticker must not be empty")
    ym_clean = str(revenue_ym or "").strip()
    if not re.fullmatch(r"\d{4}-\d{2}", ym_clean):
        raise ValueError(f"revenue_ym must be YYYY-MM, got {revenue_ym!r}")
    rev_val = float(revenue)
    if not math.isfinite(rev_val):
        raise ValueError(f"revenue must be finite, got {revenue!r}")
    yoy_val: Optional[float] = None
    if yoy_pct is not None:
        yoy_val = float(yoy_pct)
        if not math.isfinite(yoy_val):
            raise ValueError(f"yoy_pct must be finite, got {yoy_pct!r}")
    if not isinstance(revision_seq, int) or revision_seq < 1:
        raise ValueError(f"revision_seq must be a positive integer, got {revision_seq!r}")

    pub_d = _parse_date(published_date)
    _require_aware_datetime(ingested_at, "ingested_at")
    available_at = compute_mops_revenue_available_at(pub_d)

    return {
        "ticker": ticker_clean,
        "revenue_ym": ym_clean,
        "revenue": rev_val,
        "yoy_pct": yoy_val,
        "published_date": pub_d,
        "available_at": available_at,
        "ingested_at": ingested_at,
        "revision_seq": revision_seq,
    }


def build_mops_event_pit_row(
    ticker: str,
    event_id: str,
    clause_code: Any,
    headline: str,
    available_at: datetime,
    ingested_at: datetime,
    *,
    revision_seq: int = 1,
) -> dict[str, Any]:
    """Construct a validated PIT row for `mops_pit_events`.

    Black-swan status is determined STRICTLY by `MOPS_BLACK_SWAN_CLAUSES`,
    never by headline keyword matching.
    """
    ticker_clean = str(ticker or "").strip().upper()
    if not ticker_clean:
        raise ValueError("ticker must not be empty")
    eid_clean = str(event_id or "").strip()
    if not eid_clean:
        raise ValueError("event_id must not be empty")
    if not isinstance(revision_seq, int) or revision_seq < 1:
        raise ValueError(f"revision_seq must be a positive integer, got {revision_seq!r}")
    _require_aware_datetime(available_at, "available_at")
    _require_aware_datetime(ingested_at, "ingested_at")

    codes = extract_twse_clause_codes(clause_code)
    normalized_clause = ",".join(codes) if codes else str(clause_code or "").strip()
    is_black_swan = any(c in MOPS_BLACK_SWAN_CLAUSES for c in codes)

    return {
        "ticker": ticker_clean,
        "event_id": eid_clean,
        "revision_seq": revision_seq,
        "clause_code": normalized_clause,
        "headline": str(headline or "").strip(),
        "available_at": available_at,
        "ingested_at": ingested_at,
        "is_black_swan": is_black_swan,
    }


def _utc_dt(dt: Any, name: str = "timestamp") -> datetime:
    return _require_aware_datetime(dt, name).astimezone(timezone.utc)


def _mops_revenue_matches(existing_row: tuple[Any, ...], incoming: dict[str, Any]) -> bool:
    ex_yoy = existing_row[1]
    in_yoy = incoming["yoy_pct"]
    if (ex_yoy is None) != (in_yoy is None):
        return False
    if ex_yoy is not None and not math.isclose(float(ex_yoy), float(in_yoy), rel_tol=1e-9, abs_tol=1e-9):
        return False
    return (
        math.isclose(float(existing_row[0]), float(incoming["revenue"]), rel_tol=1e-9, abs_tol=1e-9)
        and _parse_date(existing_row[2]) == incoming["published_date"]
        and _utc_dt(existing_row[3], "available_at") == _utc_dt(incoming["available_at"], "available_at")
        and _utc_dt(existing_row[4], "ingested_at") == _utc_dt(incoming["ingested_at"], "ingested_at")
    )


def upsert_mops_revenue(con: Any, rows: Iterable[dict[str, Any]]) -> int:
    """Append-only insert for `mops_pit_revenue` (fails closed on conflict; validates available_at)."""
    row_list = list(rows)
    ensure_mops_pit_tables(con)
    if not row_list:
        return 0
    deduped: dict[tuple[str, str, int], dict[str, Any]] = {}
    for r in row_list:
        rev_val = float(r["revenue"])
        if not math.isfinite(rev_val):
            raise ValueError("revenue must be finite")
        yoy_val: Optional[float] = None
        if r.get("yoy_pct") is not None:
            yoy_val = float(r["yoy_pct"])
            if not math.isfinite(yoy_val):
                raise ValueError("yoy_pct must be finite")
        pub_d = _parse_date(r["published_date"])
        avail = _utc_dt(r["available_at"], "available_at")
        ingest = _utc_dt(r["ingested_at"], "ingested_at")
        min_avail = compute_mops_revenue_available_at(pub_d).astimezone(timezone.utc)
        if avail < min_avail:
            raise ValueError(
                f"mops_pit_revenue available_at ({avail.isoformat()}) must be >= "
                f"next TW trading day 08:30 Asia/Taipei ({min_avail.isoformat()})"
            )
        norm = {
            "ticker": str(r["ticker"]).strip().upper(),
            "revenue_ym": str(r["revenue_ym"]).strip(),
            "revenue": rev_val,
            "yoy_pct": yoy_val,
            "published_date": pub_d,
            "available_at": avail,
            "ingested_at": ingest,
            "revision_seq": int(r["revision_seq"]),
        }
        pk = (norm["ticker"], norm["revenue_ym"], norm["revision_seq"])
        if pk in deduped:
            ex = deduped[pk]
            if not _mops_revenue_matches((ex["revenue"], ex["yoy_pct"], ex["published_date"], ex["available_at"], ex["ingested_at"]), norm):
                raise ValueError(f"Conflicting duplicate MOPS revenue in batch for PK={pk}")
            continue
        deduped[pk] = norm

    inserted = 0
    con.execute("BEGIN TRANSACTION")
    try:
        for pk, r in deduped.items():
            existing = con.execute(
                """SELECT revenue, yoy_pct, published_date, available_at, ingested_at
                   FROM mops_pit_revenue
                   WHERE ticker=? AND revenue_ym=? AND revision_seq=?""",
                list(pk),
            ).fetchone()
            if existing:
                if not _mops_revenue_matches(existing, r):
                    raise ValueError(f"Append-only conflict on mops_pit_revenue PK={pk}")
                continue
            con.execute(
                """INSERT INTO mops_pit_revenue
                   (ticker, revenue_ym, revenue, yoy_pct, published_date,
                    available_at, ingested_at, revision_seq)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    r["ticker"],
                    r["revenue_ym"],
                    r["revenue"],
                    r["yoy_pct"],
                    r["published_date"],
                    r["available_at"],
                    r["ingested_at"],
                    r["revision_seq"],
                ],
            )
            inserted += 1
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return inserted


def _mops_event_matches(existing_row: tuple[Any, ...], incoming: dict[str, Any]) -> bool:
    return (
        str(existing_row[0]) == str(incoming["ticker"])
        and str(existing_row[1]) == str(incoming["clause_code"])
        and str(existing_row[2]) == str(incoming["headline"])
        and _utc_dt(existing_row[3], "available_at") == _utc_dt(incoming["available_at"], "available_at")
        and _utc_dt(existing_row[4], "ingested_at") == _utc_dt(incoming["ingested_at"], "ingested_at")
        and bool(existing_row[5]) == bool(incoming["is_black_swan"])
    )


def upsert_mops_events(con: Any, rows: Iterable[dict[str, Any]]) -> int:
    """Append-only insert for `mops_pit_events` (fails closed on conflict; recomputes is_black_swan)."""
    row_list = list(rows)
    ensure_mops_pit_tables(con)
    if not row_list:
        return 0
    deduped: dict[tuple[str, int], dict[str, Any]] = {}
    for r in row_list:
        avail = _utc_dt(r["available_at"], "available_at")
        ingest = _utc_dt(r["ingested_at"], "ingested_at")
        if r.get("clause_code") is None or r.get("headline") is None:
            raise ValueError("mops_pit_events clause_code and headline must not be None")
        clause_code = str(r["clause_code"]).strip()
        headline = str(r["headline"]).strip()
        norm = {
            "ticker": str(r["ticker"]).strip().upper(),
            "event_id": str(r["event_id"]).strip(),
            "revision_seq": int(r["revision_seq"]),
            "clause_code": clause_code,
            "headline": headline,
            "available_at": avail,
            "ingested_at": ingest,
            "is_black_swan": is_mops_black_swan_clause(clause_code),
        }
        pk = (norm["event_id"], norm["revision_seq"])
        if pk in deduped:
            ex = deduped[pk]
            if not _mops_event_matches((ex["ticker"], ex["clause_code"], ex["headline"], ex["available_at"], ex["ingested_at"], ex["is_black_swan"]), norm):
                raise ValueError(f"Conflicting duplicate MOPS event in batch for PK={pk}")
            continue
        deduped[pk] = norm

    inserted = 0
    con.execute("BEGIN TRANSACTION")
    try:
        for pk, r in deduped.items():
            existing = con.execute(
                """SELECT ticker, clause_code, headline, available_at, ingested_at, is_black_swan
                   FROM mops_pit_events
                   WHERE event_id=? AND revision_seq=?""",
                list(pk),
            ).fetchone()
            if existing:
                if not _mops_event_matches(existing, r):
                    raise ValueError(f"Append-only conflict on mops_pit_events PK={pk}")
                continue
            con.execute(
                """INSERT INTO mops_pit_events
                   (ticker, event_id, revision_seq, clause_code, headline,
                    available_at, ingested_at, is_black_swan)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    r["ticker"],
                    r["event_id"],
                    r["revision_seq"],
                    r["clause_code"],
                    r["headline"],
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


def query_mops_revenue_pit(
    con: Any,
    ticker: str,
    decision_at: datetime,
    *,
    mode: str = "replay",
    revenue_ym: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Query latest visible MOPS monthly revenue per `(ticker, revenue_ym)` as of `decision_at`.

    Ordered strictly by `(available_at DESC, revision_seq DESC)` per month.
    """
    _require_aware_datetime(decision_at, "decision_at")
    _validate_mode(mode)

    ticker_clean = str(ticker or "").strip().upper()
    where_clauses = ["ticker = ?", "available_at <= ?"]
    params: list[Any] = [ticker_clean, decision_at]
    if mode == "live_pit":
        where_clauses.append("ingested_at <= ?")
        params.append(decision_at)
    if revenue_ym is not None:
        where_clauses.append("revenue_ym = ?")
        params.append(revenue_ym)

    sql = f"""
        WITH ranked AS (
            SELECT
                ticker, revenue_ym, revenue, yoy_pct, published_date,
                available_at, ingested_at, revision_seq,
                ROW_NUMBER() OVER (
                    PARTITION BY ticker, revenue_ym
                    ORDER BY available_at DESC, revision_seq DESC
                ) AS rn
            FROM mops_pit_revenue
            WHERE {' AND '.join(where_clauses)}
        )
        SELECT
            ticker, revenue_ym, revenue, yoy_pct, published_date,
            available_at, ingested_at, revision_seq
        FROM ranked
        WHERE rn = 1
        ORDER BY revenue_ym DESC
    """
    try:
        rows = con.execute(sql, params).fetchall()
    except duckdb.CatalogException:
        return []
    return [
        {
            "ticker": r[0],
            "revenue_ym": r[1],
            "revenue": r[2],
            "yoy_pct": r[3],
            "published_date": r[4],
            "available_at": r[5],
            "ingested_at": r[6],
            "revision_seq": r[7],
        }
        for r in rows
    ]


def query_mops_events_pit(
    con: Any,
    ticker: str,
    decision_at: datetime,
    *,
    mode: str = "replay",
    only_black_swans: bool = False,
    lookback_days: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Query latest visible revision per `event_id` for `ticker` as of `decision_at`.

    Selects latest visible revision per `event_id` via `(available_at DESC, revision_seq DESC)`
    before applying `only_black_swans` so corrected/retracted revisions take effect cleanly.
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
                ticker, event_id, revision_seq, clause_code, headline,
                available_at, ingested_at, is_black_swan,
                ROW_NUMBER() OVER (
                    PARTITION BY event_id
                    ORDER BY available_at DESC, revision_seq DESC
                ) AS rn
            FROM mops_pit_events
            WHERE {' AND '.join(where_clauses)}
        )
        SELECT
            ticker, event_id, revision_seq, clause_code, headline,
            available_at, ingested_at, is_black_swan
        FROM ranked
        WHERE {' AND '.join(outer_where)}
        ORDER BY available_at DESC, revision_seq DESC, event_id ASC
    """
    try:
        rows = con.execute(sql, params).fetchall()
    except duckdb.CatalogException:
        return []
    return [
        {
            "ticker": r[0],
            "event_id": r[1],
            "revision_seq": r[2],
            "clause_code": r[3],
            "headline": r[4],
            "available_at": r[5],
            "ingested_at": r[6],
            "is_black_swan": bool(r[7]),
        }
        for r in rows
    ]


def query_mops_black_swans_pit(
    con: Any,
    ticker: str,
    decision_at: datetime,
    *,
    mode: str = "replay",
    lookback_days: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Query visible MOPS Art. 4 whitelisted black-swan events as of `decision_at`."""
    return query_mops_events_pit(
        con,
        ticker,
        decision_at,
        mode=mode,
        only_black_swans=True,
        lookback_days=lookback_days,
    )
