#!/usr/bin/env python3
"""
scripts/backfill_backtest_bars.py - Dual-Track PIT Historical Bars Backfill CLI

Fetches 3-5 years of dual-track daily OHLCV bars for TW and US markets:
  - Unadjusted OHLC (`auto_adjust=False`) -> raw_open, raw_high, raw_low, raw_close, split_ratio, cash_dividend
  - Total-return adjusted Close (`auto_adjust=True`) -> adj_close, adj_factor
  - Volume strictly normalized in shares (`volume_shares`)

Writes append-only to `backtest_daily_bars` via `DuckDBManager.append_backtest_daily_bars()`,
never silently overwriting existing rows for the same `(market, ticker, date, vintage_id)`.
"""
from __future__ import annotations

import argparse
import datetime
import logging
import math
import os
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import zoneinfo

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from core.market_calendar import MarketCalendar
from data.duckdb_manager import DuckDBManager

logger = logging.getLogger("backfill_backtest_bars")

TZ_TAIPEI = zoneinfo.ZoneInfo("Asia/Taipei")
TZ_NEW_YORK = zoneinfo.ZoneInfo("America/New_York")

MARKET_BENCHMARKS: Dict[str, List[str]] = {
    "TW": ["0050.TW", "^TWII"],
    "US": ["SPY"],
}


def infer_ticker_market(ticker: str) -> str:
    tk = str(ticker or "").strip().upper()
    if tk.endswith((".TW", ".TWO")) or tk == "^TWII":
        return "TW"
    return "US"


def parse_tickers_arg(raw_tickers: Optional[Sequence[str]]) -> List[str]:
    if not raw_tickers:
        return []
    out: List[str] = []
    seen = set()
    for token in raw_tickers:
        for part in str(token).split(","):
            tk = part.strip().upper()
            if tk and tk not in seen:
                seen.add(tk)
                out.append(tk)
    return out


def resolve_universe_tickers(
    market: str,
    tickers: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
) -> List[Tuple[str, str]]:
    """Return ordered list of `(market, ticker)` pairs for backfill."""
    mkt = str(market or "ALL").strip().upper()
    if mkt not in ("TW", "US", "ALL"):
        raise ValueError(f"Unsupported market: {market!r} (expected TW, US, or ALL)")

    explicit = parse_tickers_arg(tickers)
    if explicit:
        pairs: List[Tuple[str, str]] = []
        for tk in explicit:
            tk_mkt = infer_ticker_market(tk) if mkt == "ALL" else mkt
            pairs.append((tk_mkt, tk))
        return pairs[:limit] if limit and limit > 0 else pairs

    from data.fetcher import StockFetcher

    target_markets = ["TW", "US"] if mkt == "ALL" else [mkt]
    resolved: List[Tuple[str, str]] = []
    seen = set()

    def _add(m: str, items: Iterable[str], cap: Optional[int] = None):
        added_for_mkt = 0
        for item in items:
            tk = str(item or "").strip().upper()
            if not tk or (m, tk) in seen:
                continue
            seen.add((m, tk))
            resolved.append((m, tk))
            added_for_mkt += 1
            if cap is not None and added_for_mkt >= cap:
                break

    for target_mkt in target_markets:
        benchmarks = list(MARKET_BENCHMARKS[target_mkt])
        pool: List[str] = list(benchmarks)
        try:
            if target_mkt == "TW":
                pool.extend(StockFetcher.get_tw0050_stocks())
                pool.extend(StockFetcher.get_tw0051_stocks(exclude_tw0050=False))
            else:
                pool.extend(StockFetcher.get_sp500_stocks(limit=limit))
        except Exception as exc:
            logger.warning("Failed to load default %s universe from StockFetcher: %s", target_mkt, exc)
        _add(target_mkt, pool, cap=limit)

    return resolved


def compute_bar_available_at(market: str, bar_date: datetime.date) -> datetime.datetime:
    """Compute UTC timestamp when the daily close bar becomes available."""
    mkt = str(market).strip().upper()
    if mkt == "TW":
        local_dt = datetime.datetime.combine(bar_date, datetime.time(13, 30), tzinfo=TZ_TAIPEI)
        return local_dt.astimezone(datetime.timezone.utc)
    if mkt == "US":
        close_time = datetime.time(13, 0) if MarketCalendar._is_us_early_close(bar_date) else datetime.time(16, 0)
        local_dt = datetime.datetime.combine(bar_date, close_time, tzinfo=TZ_NEW_YORK)
        return local_dt.astimezone(datetime.timezone.utc)
    raise ValueError(f"Unsupported market for available_at calculation: {market!r}")


def yfinance_bar_provider(
    ticker: str,
    start_date: datetime.date,
    end_date: datetime.date,
    auto_adjust: bool = False,
) -> pd.DataFrame:
    """Default yfinance provider fetching daily OHLCV (+ actions when auto_adjust=False)."""
    import yfinance as yf

    end_exclusive = end_date + datetime.timedelta(days=1)
    df = yf.Ticker(ticker).history(
        start=start_date.isoformat(),
        end=end_exclusive.isoformat(),
        auto_adjust=auto_adjust,
        actions=not auto_adjust,
    )
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df


def _normalize_frame_by_date(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    idx = pd.to_datetime(out.index, errors="coerce")
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    valid_mask = ~idx.isna()
    out = out.loc[valid_mask].copy()
    out["_bar_date"] = [ts.date() for ts in idx[valid_mask]]
    out = out.drop_duplicates(subset=["_bar_date"], keep="last").set_index("_bar_date").sort_index()
    return out


def _finite_or_none(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def backfill_bars(
    db_manager: DuckDBManager,
    market: str = "ALL",
    tickers: Optional[Sequence[str]] = None,
    years: int = 5,
    vintage_id: Optional[str] = None,
    provider: Optional[Callable[..., pd.DataFrame]] = None,
    ingested_at: Optional[datetime.datetime] = None,
    end_date: Optional[datetime.date] = None,
    limit: Optional[int] = None,
    volume_unit: str = "shares",
    universe_snapshot_date: Optional[datetime.date | str] = None,
) -> Dict[str, Any]:
    """Backfill dual-track daily bars into `backtest_daily_bars` and return coverage summary."""
    mkt = str(market or "ALL").strip().upper()
    if mkt not in ("TW", "US", "ALL"):
        raise ValueError(f"Unsupported market: {market!r}")
    if int(years) < 1:
        raise ValueError("years must be >= 1")
    if int(years) < 3:
        logger.warning("Backfilling %s years (< 3y recommended minimum for walk-forward backtests)", years)

    vol_unit_clean = str(volume_unit or "shares").strip().lower()
    if vol_unit_clean not in ("shares", "lots"):
        raise ValueError(f"Unsupported volume_unit: {volume_unit!r} (expected 'shares' or 'lots')")
    vol_multiplier = 1000 if vol_unit_clean == "lots" else 1

    if ingested_at is None:
        ingested_utc = datetime.datetime.now(datetime.timezone.utc)
    else:
        ingested_utc = DuckDBManager._parse_tz_aware_utc(ingested_at, "ingested_at")

    if not vintage_id:
        vintage_id = f"backfill-{ingested_utc.strftime('%Y-%m-%dT%H:%M:%SZ')}"

    ref_end = end_date or ingested_utc.date()
    ref_start = ref_end - datetime.timedelta(days=int(round(int(years) * 365.25)))
    if universe_snapshot_date is None:
        snapshot_date_iso = ref_end.isoformat()
    else:
        snapshot_date_iso = DuckDBManager._parse_pit_date(
            universe_snapshot_date, "universe_snapshot_date"
        ).isoformat()
    bar_provider = provider or yfinance_bar_provider

    pairs = resolve_universe_tickers(mkt, tickers=tickers, limit=limit)
    requested_tickers = [tk for _, tk in pairs]

    all_rows: List[Dict[str, Any]] = []
    succeeded_tickers: List[str] = []
    missing_tickers: List[str] = []
    rejected_count = 0
    min_bar_date: Optional[datetime.date] = None
    max_bar_date: Optional[datetime.date] = None

    for item_mkt, ticker in pairs:
        try:
            raw_raw = bar_provider(ticker, ref_start, ref_end, auto_adjust=False)
            adj_raw = bar_provider(ticker, ref_start, ref_end, auto_adjust=True)
        except Exception as exc:
            logger.warning("Provider failed for %s (%s): %s", ticker, item_mkt, exc)
            missing_tickers.append(ticker)
            continue

        raw_df = _normalize_frame_by_date(raw_raw)
        adj_df = _normalize_frame_by_date(adj_raw)

        if raw_df.empty:
            missing_tickers.append(ticker)
            continue

        for req_col in ("Open", "High", "Low", "Close", "Volume"):
            if req_col not in raw_df.columns:
                raw_df = pd.DataFrame()
                break
        if raw_df.empty:
            missing_tickers.append(ticker)
            continue

        if not adj_df.empty and "Close" in adj_df.columns:
            adj_close_series = adj_df["Close"]
        elif "Adj Close" in raw_df.columns:
            adj_close_series = raw_df["Adj Close"]
        else:
            missing_tickers.append(ticker)
            continue

        matched_dates = sorted(set(raw_df.index) & set(adj_close_series.index))
        unmatched_raw = len(set(raw_df.index) - set(adj_close_series.index))
        unmatched_adj = len(set(adj_close_series.index) - set(raw_df.index))
        rejected_count += unmatched_raw + unmatched_adj

        currency = "TWD" if item_mkt == "TW" else "USD"
        source_name = getattr(bar_provider, "source_name", "yfinance")

        ticker_rows: List[Dict[str, Any]] = []
        for bar_date in matched_dates:
            row = raw_df.loc[bar_date]
            r_open = _finite_or_none(row.get("Open"))
            r_high = _finite_or_none(row.get("High"))
            r_low = _finite_or_none(row.get("Low"))
            r_close = _finite_or_none(row.get("Close"))
            a_close = _finite_or_none(adj_close_series.loc[bar_date])
            vol_val = _finite_or_none(row.get("Volume"))

            if (
                r_open is None or r_high is None or r_low is None
                or r_close is None or a_close is None or vol_val is None
                or r_open <= 0 or r_high <= 0 or r_low <= 0 or r_close <= 0 or a_close <= 0
                or vol_val < 0
                or r_high < r_low
                or not (r_low <= r_open <= r_high and r_low <= r_close <= r_high)
            ):
                rejected_count += 1
                continue

            adj_factor = a_close / r_close

            split_val = _finite_or_none(row.get("Stock Splits"))
            split_ratio = split_val if (split_val is not None and split_val > 0.0) else 1.0

            div_val = _finite_or_none(row.get("Dividends"))
            cash_dividend = div_val if (div_val is not None and div_val >= 0.0) else 0.0

            volume_shares = int(round(vol_val * vol_multiplier))

            open_vol_val = _finite_or_none(
                row.get("Open Volume") if "Open Volume" in raw_df.columns else row.get("open_volume_shares")
            )
            open_volume_shares = int(round(open_vol_val * vol_multiplier)) if open_vol_val is not None and open_vol_val >= 0 else None

            ticker_rows.append({
                "market": item_mkt,
                "ticker": ticker,
                "date": bar_date,
                "vintage_id": vintage_id,
                "raw_open": r_open,
                "raw_high": r_high,
                "raw_low": r_low,
                "raw_close": r_close,
                "adj_close": a_close,
                "adj_factor": adj_factor,
                "volume_shares": volume_shares,
                "open_volume_shares": open_volume_shares,
                "split_ratio": split_ratio,
                "cash_dividend": cash_dividend,
                "currency": currency,
                "source": source_name,
                "available_at": compute_bar_available_at(item_mkt, bar_date),
                "ingested_at": ingested_utc,
                "delisted_date": None,
                "delist_return": None,
            })

            if min_bar_date is None or bar_date < min_bar_date:
                min_bar_date = bar_date
            if max_bar_date is None or bar_date > max_bar_date:
                max_bar_date = bar_date

        if not ticker_rows:
            missing_tickers.append(ticker)
        else:
            succeeded_tickers.append(ticker)
            all_rows.extend(ticker_rows)

    rows_inserted = db_manager.append_backtest_daily_bars(all_rows) if all_rows else 0
    rows_prepared = len(all_rows)
    rows_skipped = rows_prepared - rows_inserted

    target_markets = ["TW", "US"] if mkt == "ALL" else [mkt]
    expected_benchmarks: List[str] = []
    for target_m in target_markets:
        expected_benchmarks.extend(MARKET_BENCHMARKS[target_m])

    succeeded_set = set(succeeded_tickers)
    benchmarks_present = [b for b in expected_benchmarks if b in succeeded_set]
    missing_benchmarks = [b for b in expected_benchmarks if b not in succeeded_set]

    return {
        "vintage_id": vintage_id,
        "market": mkt,
        "years": int(years),
        "start_date": ref_start.isoformat(),
        "end_date": ref_end.isoformat(),
        "volume_unit": vol_unit_clean,
        "universe_snapshot_date": snapshot_date_iso,
        "survivorship_bias_disclosed": True,
        "requested_tickers": requested_tickers,
        "succeeded_tickers": succeeded_tickers,
        "missing_tickers": missing_tickers,
        "benchmarks_present": benchmarks_present,
        "missing_benchmarks": missing_benchmarks,
        "min_date": min_bar_date.isoformat() if min_bar_date else None,
        "max_date": max_bar_date.isoformat() if max_bar_date else None,
        "rows_prepared": rows_prepared,
        "rows_inserted": rows_inserted,
        "rows_skipped_idempotent": rows_skipped,
        "rejected_count": rejected_count,
    }


def format_coverage_summary(summary: Dict[str, Any]) -> str:
    lines = [
        "=== Backtest Daily Bars Backfill Coverage Summary ===",
        f"vintage_id                 : {summary['vintage_id']}",
        f"market                     : {summary['market']} ({summary['years']}y: {summary['start_date']} .. {summary['end_date']})",
        f"volume_unit                : {summary.get('volume_unit', 'shares')}",
        f"universe_snapshot_date     : {summary.get('universe_snapshot_date')}",
        f"survivorship_bias_disclosed: {summary.get('survivorship_bias_disclosed', True)} (point-in-time backfill uses supplied/current constituent list; delisted symbols require explicit inclusion)",
        f"tickers requested          : {len(summary['requested_tickers'])}",
        f"tickers succeeded          : {len(summary['succeeded_tickers'])}",
        f"min_date / max_dt          : {summary['min_date']} .. {summary['max_date']}",
        f"rows prepared/ins/rej      : {summary['rows_prepared']} prepared, {summary['rows_inserted']} inserted, {summary['rows_skipped_idempotent']} skipped (idempotent), {summary.get('rejected_count', 0)} rejected",
        f"benchmarks ok              : {summary['benchmarks_present'] or 'NONE'}",
    ]
    if summary["missing_benchmarks"]:
        lines.append(f"MISSING BENCHMARKS: {summary['missing_benchmarks']}")
    if summary["missing_tickers"]:
        lines.append(f"missing_tickers   : {summary['missing_tickers']}")
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backfill dual-track PIT historical bars (unadjusted + total-return) into DuckDB backtest_daily_bars."
    )
    parser.add_argument("--market", default="ALL", choices=["TW", "US", "ALL", "tw", "us", "all"], help="Target market (TW|US|ALL)")
    parser.add_argument("--tickers", nargs="+", default=None, help="Optional ticker list (space or comma separated)")
    parser.add_argument("--years", type=int, default=5, help="Lookback years (default: 5, recommended 3-5)")
    parser.add_argument("--vintage-id", default=None, help="Immutable vintage identifier for this backfill snapshot")
    parser.add_argument("--db-path", default=None, help="Optional DuckDB file path")
    parser.add_argument("--limit", type=int, default=None, help="Optional max tickers per market when using default universe")
    parser.add_argument("--volume-unit", default="shares", choices=["shares", "lots"], help="Input provider volume unit (shares or lots)")
    parser.add_argument("--universe-snapshot-date", default=None, help="Explicit YYYY-MM-DD snapshot date of the universe list")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    db_mgr = DuckDBManager(db_path=args.db_path)
    if not db_mgr.enabled:
        logger.error("DuckDB is disabled; aborting backfill.")
        return 1

    summary = backfill_bars(
        db_manager=db_mgr,
        market=args.market.upper(),
        tickers=args.tickers,
        years=args.years,
        vintage_id=args.vintage_id,
        limit=args.limit,
        volume_unit=args.volume_unit,
        universe_snapshot_date=args.universe_snapshot_date,
    )
    print(format_coverage_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
