"""Offline contract tests for PIT macro covariates, SEC EDGAR PIT, and MOPS PIT."""
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd
import pytest

from data.covariate_store import CovariateStore
from data.covariates import (
    COVARIATE_REGISTRY,
    CovariateBuilder,
    LiveSourceProvider,
    Observation,
    normalize_observations,
)
from data.forecast_store import ForecastStore
from data.mops_pit import (
    MOPS_BLACK_SWAN_CLAUSES,
    build_mops_event_pit_row,
    build_mops_revenue_pit_row,
    compute_mops_revenue_available_at,
    normalize_twse_clause_code,
    query_mops_black_swans_pit,
    query_mops_events_pit,
    query_mops_revenue_pit,
    upsert_mops_events,
    upsert_mops_revenue,
)
from data.sec_edgar_pit import (
    SecEdgarClient,
    ingest_companyfacts_fixture,
    ingest_submissions_8k_fixture,
    merge_submission_pages,
    parse_companyfacts_to_pit,
    query_sec_black_swans_pit,
    query_sec_events_pit,
    query_sec_facts_pit,
    upsert_sec_events,
    upsert_sec_facts,
)

TZ_NY = ZoneInfo("America/New_York")
TZ_TAIPEI = ZoneInfo("Asia/Taipei")


# ---------------------------------------------------------------------------
# 1. Macro & Cross-Asset Covariates Registry, FRED/Yahoo Adapters & PIT Fixes
# ---------------------------------------------------------------------------


def test_new_covariates_registered_with_explicit_proxy_labels():
    assert "EFFR" in COVARIATE_REGISTRY
    effr = COVARIATE_REGISTRY["EFFR"]
    assert effr.source == "FRED"
    assert effr.source_code == "DFF"
    assert effr.unit == "percent_per_annum"
    assert effr.status == "verified"

    assert "BROAD_USD" in COVARIATE_REGISTRY
    busd = COVARIATE_REGISTRY["BROAD_USD"]
    assert busd.source == "FRED"
    assert busd.source_code == "DTWEXBGS"
    assert "not ice dxy" in busd.label.lower()
    assert "not ice dxy" in busd.status_detail.lower()

    for sid in ("HYG", "IEF"):
        assert sid in COVARIATE_REGISTRY
        assert COVARIATE_REGISTRY[sid].unit == "USD_per_share"
        assert COVARIATE_REGISTRY[sid].source == "Yahoo Finance chart API"

    assert "HYG_IEF_PRICE_RATIO" in COVARIATE_REGISTRY
    ratio_def = COVARIATE_REGISTRY["HYG_IEF_PRICE_RATIO"]
    assert "not direct oas bps" in ratio_def.label.lower()
    assert "not direct credit oas bps" in ratio_def.status_detail.lower()

    for commodity_sid in ("GLD", "USO", "CPER"):
        assert commodity_sid in COVARIATE_REGISTRY
        cdef = COVARIATE_REGISTRY[commodity_sid]
        assert "etf proxy" in cdef.label.lower()
        assert "etf proxy" in cdef.status_detail.lower()
        assert cdef.proxy_of is not None and "etf proxy" in cdef.proxy_of.lower()


def test_live_source_provider_fetches_effr_broad_usd_and_hyg_ief_ratio(monkeypatch):
    def fake_fred_get(url, *, params, timeout):
        code = params["id"]
        if code == "DFF":
            text = "observation_date,DFF\n2026-09-04,4.33\n"
        elif code == "DTWEXBGS":
            text = "observation_date,DTWEXBGS\n2026-09-04,126.45\n"
        else:
            raise AssertionError(f"unexpected FRED code: {code}")
        return type("Resp", (), {"text": text, "raise_for_status": lambda self: None})()

    monkeypatch.setattr("data.covariates.requests.get", fake_fred_get)

    effr_rows = LiveSourceProvider()("EFFR", date(2026, 9, 4), date(2026, 9, 4))
    assert len(effr_rows) == 1
    assert effr_rows[0].value == pytest.approx(4.33)
    assert effr_rows[0].unit == "percent_per_annum"
    # 2026-09-04 is Friday; 2026-09-07 is Labor Day -> next federal business day is 2026-09-08 08:00 ET
    assert effr_rows[0].available_at == datetime(2026, 9, 8, 8, 0, tzinfo=TZ_NY)

    usd_rows = LiveSourceProvider()("BROAD_USD", date(2026, 9, 4), date(2026, 9, 4))
    assert len(usd_rows) == 1
    assert usd_rows[0].value == pytest.approx(126.45)
    assert usd_rows[0].available_at == datetime(2026, 9, 8, 8, 0, tzinfo=TZ_NY)

    # HYG_IEF_PRICE_RATIO uses Adj Close when present
    def fake_yf_download(ticker, **kwargs):
        idx = pd.to_datetime(["2026-10-30"])
        if ticker == "HYG":
            return pd.DataFrame({"Close": [78.0], "Adj Close": [80.0]}, index=idx)
        if ticker == "IEF":
            return pd.DataFrame({"Close": [95.0], "Adj Close": [100.0]}, index=idx)
        raise AssertionError(f"unexpected yahoo ticker: {ticker}")

    monkeypatch.setattr("yfinance.download", fake_yf_download)
    ratio_rows = LiveSourceProvider()("HYG_IEF_PRICE_RATIO", date(2026, 10, 30), date(2026, 10, 30))
    assert len(ratio_rows) == 1
    assert ratio_rows[0].value == pytest.approx(0.80)
    assert ratio_rows[0].metadata["formula"] == "HYG_adj / IEF_adj"
    assert ratio_rows[0].metadata["proxy_type"] == "total_return_price_ratio_not_oas_bps"

    # normalize_observations also derives HYG_IEF_PRICE_RATIO from HYG & IEF
    pub = datetime(2026, 10, 30, 20, 0, tzinfo=timezone.utc)
    avail = datetime(2026, 10, 30, 20, 30, tzinfo=timezone.utc)
    norm = normalize_observations([
        Observation("HYG", date(2026, 10, 30), 78.0, "Yahoo Finance chart API", "USD_per_share", pub, avail, metadata={"adj_close": 80.0}),
        Observation("IEF", date(2026, 10, 30), 95.0, "Yahoo Finance chart API", "USD_per_share", pub, avail, metadata={"adj_close": 100.0}),
    ])
    assert norm["HYG_IEF_PRICE_RATIO"].value == pytest.approx(0.80)


def test_covariate_store_and_builder_live_pit_vs_replay_and_no_vintage_bypass(tmp_path):
    store = CovariateStore(tmp_path / "cov_pit.duckdb")

    obs_day = date(2026, 10, 29)
    pub = datetime(2026, 10, 29, 20, 0, tzinfo=timezone.utc)
    avail = datetime(2026, 10, 29, 20, 30, tzinfo=timezone.utc)
    backfilled_ingested = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    timely_ingested = datetime(2026, 10, 29, 20, 35, tzinfo=timezone.utc)

    # Row with vintage_verified=True backfilled AFTER as_of
    backfilled_spy = Observation(
        series_id="SPY",
        observation_date=obs_day,
        value=580.0,
        source="Yahoo Finance chart API",
        unit="USD_per_share",
        published_at=pub,
        available_at=avail,
        revision="backfill-v1",
        ingested_at=backfilled_ingested,
        metadata={"vintage_verified": True},
    )
    # Row ingested on time for EFFR
    timely_effr = Observation(
        series_id="EFFR",
        observation_date=obs_day,
        value=4.5,
        source="FRED",
        unit="percent_per_annum",
        published_at=pub,
        available_at=avail,
        revision="timely-v1",
        ingested_at=timely_ingested,
    )
    store.upsert_observations([backfilled_spy, timely_effr])

    decision_as_of = datetime(2026, 10, 30, 21, 0, tzinfo=timezone.utc)

    # Naive as_of must fail closed
    with pytest.raises(ValueError, match="timezone-aware"):
        store.get_observations("SPY", as_of=datetime(2026, 10, 30, 21, 0))
    with pytest.raises(ValueError, match="timezone-aware"):
        store.get_observations("SPY", as_of=datetime(2026, 10, 30, 21, 0), mode="live_pit")

    # Replay mode sees backfilled SPY (available_at <= as_of)
    replay_rows = store.get_observations("SPY", as_of=decision_as_of, mode="replay")
    assert len(replay_rows) == 1
    assert replay_rows[0].value == pytest.approx(580.0)

    # Live PIT mode rejects backfilled SPY (ingested_at > as_of), keeps timely EFFR
    assert store.get_observations("SPY", as_of=decision_as_of, mode="live_pit") == []
    assert store.get_observations("SPY", as_of=decision_as_of, strict_pit=True) == []
    effr_live = store.get_observations("EFFR", as_of=decision_as_of, mode="live_pit")
    assert len(effr_live) == 1
    assert effr_live[0].value == pytest.approx(4.5)

    # CovariateBuilder in live_pit MUST NOT bypass ingested_at even with vintage_verified=True
    builder = CovariateBuilder(
        store=store,
        provider=lambda *_: [],
        session_provider=lambda ticker, as_of, lookback: [date(2026, 10, 29)],
    )
    res_live = builder.build_market_features(
        ["AAPL"],
        decision_as_of,
        lookback=1,
        profile="US",
        series_ids=["SPY", "EFFR"],
        persist_snapshot=False,
        pit_mode="live_pit",
    )["AAPL"]
    assert np.isnan(res_live.values[0, 0])
    assert not res_live.mask[0, 0]
    assert res_live.values[0, 1] == pytest.approx(4.5)
    assert res_live.mask[0, 1]

    # Replay mode includes backfilled SPY
    res_replay = builder.build_market_features(
        ["AAPL"],
        decision_as_of,
        lookback=1,
        profile="US",
        series_ids=["SPY", "EFFR"],
        persist_snapshot=False,
        pit_mode="replay",
    )["AAPL"]
    assert res_replay.values[0, 0] == pytest.approx(580.0)
    assert res_replay.mask[0, 0]


# ---------------------------------------------------------------------------
# 2. SEC EDGAR PIT: Client Compliance, 10-K/A Restatements & 8-K Black Swans
# ---------------------------------------------------------------------------


def test_sec_edgar_client_enforces_user_agent_and_rate_limit():
    with pytest.raises(ValueError, match="User-Agent"):
        SecEdgarClient(user_agent="")
    with pytest.raises(ValueError, match="User-Agent"):
        SecEdgarClient(user_agent="Mozilla/5.0")
    with pytest.raises(ValueError, match="max_requests_per_sec"):
        SecEdgarClient(user_agent="TestBot/1.0 test@example.com", max_requests_per_sec=10.0)

    clock_now = [0.0]
    sleeps = []

    def fake_clock():
        return clock_now[0]

    def fake_sleep(secs):
        sleeps.append(secs)
        clock_now[0] += secs

    class FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"ok": True}

    seen_headers = []

    class FakeSession:
        def get(self, url, headers=None, timeout=None):
            seen_headers.append(headers)
            return FakeResp()

    client = SecEdgarClient(
        user_agent="StockUnderdogML/1.0 research@example.com",
        max_requests_per_sec=8.0,
        session=FakeSession(),
        clock=fake_clock,
        sleep_fn=fake_sleep,
    )
    client.fetch_companyfacts("320193")
    client.fetch_companyfacts("320193")
    assert seen_headers[0]["User-Agent"] == "StockUnderdogML/1.0 research@example.com"
    assert len(sleeps) == 1
    assert sleeps[0] == pytest.approx(0.125)


def test_sec_edgar_10k_restatement_pit_selection_and_live_mode():
    con = duckdb.connect(":memory:")

    # Querying empty DB safely initializes DDL
    assert query_sec_facts_pit(con, "AAPL", datetime(2025, 1, 1, tzinfo=timezone.utc)) == []

    # Naive decision_at rejected
    with pytest.raises(ValueError, match="timezone-aware"):
        query_sec_facts_pit(con, "AAPL", datetime(2025, 1, 1))

    # Note: 10-K/A accession_no ('0000320193-25-000001') is intentionally lexicographically
    # SMALLER than original 10-K ('0000320193-24-000999' > no, let's test an even stronger case:
    # same year prefix or inverted accession_no '0000320193-24-000100' vs '0000320193-24-000999'!)
    # Original 10-K filed 2024-11-01 with accession '0000320193-24-000999'
    # Restated 10-K/A filed 2025-02-10 with accession '0000320193-24-000100' (lexicographically smaller!)
    payload = {
        "cik": 320193,
        "facts": {
            "us-gaap": {
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            {
                                "start": "2023-10-01",
                                "end": "2024-09-28",
                                "val": 93_736_000_000,
                                "accn": "0000320193-24-000999",
                                "fy": 2024,
                                "fp": "FY",
                                "form": "10-K",
                                "filed": "2024-11-01",
                            },
                            {
                                "start": "2023-10-01",
                                "end": "2024-09-28",
                                "val": 91_000_000_000,
                                "accn": "0000320193-24-000100",
                                "fy": 2024,
                                "fp": "FY",
                                "form": "10-K/A",
                                "filed": "2025-02-10",
                            },
                        ]
                    }
                }
            }
        },
    }

    # Ingest original vs restatement at different times
    ingested_2024 = datetime(2024, 11, 4, 14, 0, tzinfo=timezone.utc)
    ingested_2025_late = datetime(2025, 3, 1, 14, 0, tzinfo=timezone.utc)

    orig_payload = {
        "cik": 320193,
        "facts": {"us-gaap": {"NetIncomeLoss": {"units": {"USD": [payload["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"][0]]}}}},
    }
    restated_payload = {
        "cik": 320193,
        "facts": {"us-gaap": {"NetIncomeLoss": {"units": {"USD": [payload["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"][1]]}}}},
    }

    assert ingest_companyfacts_fixture(con, "AAPL", "0000320193", orig_payload, ingested_2024) == 1
    assert ingest_companyfacts_fixture(con, "AAPL", "0000320193", restated_payload, ingested_2025_late) == 1

    # Before 2024-11-01 next US trading day 08:00 ET (2024-11-04 13:00 UTC): nothing visible
    assert query_sec_facts_pit(con, "AAPL", datetime(2024, 11, 2, 12, 0, tzinfo=timezone.utc)) == []

    # On 2025-01-15: only original 10-K is visible (no lookahead to 10-K/A!)
    before_restatement = query_sec_facts_pit(
        con, "AAPL", datetime(2025, 1, 15, 22, 0, tzinfo=timezone.utc)
    )
    assert len(before_restatement) == 1
    assert before_restatement[0]["form"] == "10-K"
    assert before_restatement[0]["value"] == pytest.approx(93_736_000_000)

    # On 2025-02-11 17:00 ET (22:00 UTC): 10-K/A available_at (2025-02-11 08:00 ET) <= decision_at
    # Replay mode selects 10-K/A over 10-K by (available_at DESC, filed_date DESC, accession_no DESC)
    after_replay = query_sec_facts_pit(
        con, "AAPL", datetime(2025, 2, 11, 22, 0, tzinfo=timezone.utc), mode="replay"
    )
    assert len(after_replay) == 1
    assert after_replay[0]["form"] == "10-K/A"
    assert after_replay[0]["value"] == pytest.approx(91_000_000_000)

    # In live_pit on 2025-02-11, 10-K/A was ingested on 2025-03-01 so live_pit still sees 10-K
    after_live_before_ingest = query_sec_facts_pit(
        con, "AAPL", datetime(2025, 2, 11, 22, 0, tzinfo=timezone.utc), mode="live_pit"
    )
    assert len(after_live_before_ingest) == 1
    assert after_live_before_ingest[0]["form"] == "10-K"

    # After 2025-03-01 ingestion, live_pit also sees 10-K/A
    after_live_ingested = query_sec_facts_pit(
        con, "AAPL", datetime(2025, 3, 2, 22, 0, tzinfo=timezone.utc), mode="live_pit"
    )
    assert len(after_live_ingested) == 1
    assert after_live_ingested[0]["form"] == "10-K/A"


def test_sec_edgar_8k_black_swan_and_archived_pagination():
    con = duckdb.connect(":memory:")
    ingested = datetime(2025, 5, 1, 0, 0, tzinfo=timezone.utc)

    main_payload = {
        "cik": "0000320193",
        "filings": {
            "recent": {
                "accessionNumber": [
                    "0000320193-25-000010",  # benign 8-K (2.02, 9.01)
                    "0000320193-25-000011",  # black swan 8-K (3.01) accepted after 17:00 ET
                    "0000320193-25-000012",  # 10-Q should be ignored by 8-K parser
                ],
                "filingDate": ["2025-04-01", "2025-04-10", "2025-04-15"],
                "acceptanceDateTime": [
                    "2025-04-01T14:00:00.000Z",
                    "2025-04-10T21:30:00.000Z",  # 17:30 EDT (after 17:00 EDT cutoff!)
                    "2025-04-15T20:00:00.000Z",
                ],
                "form": ["8-K", "8-K", "10-Q"],
                "items": ["2.02,9.01", "3.01", ""],
            },
            "files": [{"name": "CIK0000320193-submissions-001.json"}],
        },
    }
    archive_page = {
        "accessionNumber": ["0000320193-24-000501", "0000320193-24-000502"],
        "filingDate": ["2024-06-03", "2024-08-05"],
        "acceptanceDateTime": ["2024-06-03T12:00:00.000Z", "2024-08-05T13:00:00.000Z"],
        "form": ["8-K", "8-K/A"],
        "items": ["1.03", "4.02,9.01"],
    }

    merged = merge_submission_pages(main_payload, [archive_page])
    assert len(merged["filings"]["recent"]["accessionNumber"]) == 5

    inserted = ingest_submissions_8k_fixture(
        con, "TEST", "320193", main_payload, ingested, archive_pages=[archive_page]
    )
    # (2.02, 9.01) + (3.01) + (1.03) + (4.02, 9.01) = 6 rows (10-Q ignored)
    assert inserted == 6

    # At 2025-04-10 17:00 EDT (21:00 UTC), 3.01 accepted at 21:30 UTC is NOT visible yet
    day_t_cutoff = datetime(2025, 4, 10, 17, 0, tzinfo=TZ_NY)
    swans_t = query_sec_black_swans_pit(con, "TEST", day_t_cutoff, mode="replay")
    assert {r["item_code"] for r in swans_t} == {"1.03", "4.02"}

    # Next day 17:00 EDT: 3.01 becomes visible
    day_t1_cutoff = datetime(2025, 4, 11, 17, 0, tzinfo=TZ_NY)
    swans_t1 = query_sec_black_swans_pit(con, "TEST", day_t1_cutoff, mode="replay")
    assert {r["item_code"] for r in swans_t1} == {"1.03", "3.01", "4.02"}

    # Benign 8-K (2.02, 9.01) is present in all events with is_black_swan=False
    all_events = query_sec_events_pit(con, "TEST", day_t1_cutoff, mode="replay")
    benign = [r for r in all_events if r["accession_no"] == "0000320193-25-000010"]
    assert len(benign) == 2
    assert all(not r["is_black_swan"] for r in benign)


# ---------------------------------------------------------------------------
# 3. MOPS PIT: Monthly Revenue Availability & Art. 4 Black-Swan Whitelist
# ---------------------------------------------------------------------------


def test_mops_revenue_next_tw_trading_day_0830_and_revision_ordering():
    con = duckdb.connect(":memory:")

    # Empty DB query safely runs DDL and returns []
    assert query_mops_revenue_pit(con, "2330.TW", datetime(2026, 10, 15, 18, 0, tzinfo=TZ_TAIPEI)) == []
    with pytest.raises(ValueError, match="timezone-aware"):
        query_mops_revenue_pit(con, "2330.TW", datetime(2026, 10, 15, 18, 0))

    # Published 2026-10-08 (Thu); 2026-10-09..11 are National Day holidays -> next TW trading day is 2026-10-12 08:30 Taipei
    expected_avail = datetime(2026, 10, 12, 8, 30, tzinfo=TZ_TAIPEI)
    assert compute_mops_revenue_available_at("2026-10-08") == expected_avail

    ingested_early = datetime(2026, 10, 9, 10, 0, tzinfo=TZ_TAIPEI)
    ingested_late = datetime(2026, 10, 20, 10, 0, tzinfo=TZ_TAIPEI)

    rev1 = build_mops_revenue_pit_row(
        "2330.TW", "2026-09", 250_000_000.0, 22.5, "2026-10-08", ingested_early, revision_seq=1
    )
    # Same published_date (same available_at), higher revision_seq=2
    rev2 = build_mops_revenue_pit_row(
        "2330.TW", "2026-09", 255_000_000.0, 25.0, "2026-10-08", ingested_late, revision_seq=2
    )
    assert upsert_mops_revenue(con, [rev1, rev2]) == 2
    # Idempotent append-only
    assert upsert_mops_revenue(con, [rev1]) == 0

    # Before 2026-10-12 08:30 Taipei: invisible
    assert query_mops_revenue_pit(con, "2330.TW", datetime(2026, 10, 12, 8, 29, tzinfo=TZ_TAIPEI)) == []

    # At 2026-10-12 08:30 Taipei in replay mode: rev2 wins by (available_at DESC, revision_seq DESC)
    got_replay = query_mops_revenue_pit(con, "2330.TW", datetime(2026, 10, 12, 8, 30, tzinfo=TZ_TAIPEI), mode="replay")
    assert len(got_replay) == 1
    assert got_replay[0]["revision_seq"] == 2
    assert got_replay[0]["revenue"] == pytest.approx(255_000_000.0)

    # At 2026-10-12 08:30 Taipei in live_pit mode: rev2 ingested on 10-20 is hidden, so rev1 is returned
    got_live = query_mops_revenue_pit(con, "2330.TW", datetime(2026, 10, 12, 8, 30, tzinfo=TZ_TAIPEI), mode="live_pit")
    assert len(got_live) == 1
    assert got_live[0]["revision_seq"] == 1
    assert got_live[0]["revenue"] == pytest.approx(250_000_000.0)


def test_mops_events_strict_clause_whitelist_and_revisions():
    assert MOPS_BLACK_SWAN_CLAUSES == {
        "TWSE_ART4_C01",
        "TWSE_ART4_C02",
        "TWSE_ART4_C03",
        "TWSE_ART4_C32",
        "TWSE_ART4_C35",
    }
    assert normalize_twse_clause_code("1") == "TWSE_ART4_C01"
    assert normalize_twse_clause_code("第2款") == "TWSE_ART4_C02"
    assert normalize_twse_clause_code("第4條第3款") == "TWSE_ART4_C03"
    assert normalize_twse_clause_code("32") == "TWSE_ART4_C32"
    assert normalize_twse_clause_code("TWSE_ART4_C35") == "TWSE_ART4_C35"
    assert normalize_twse_clause_code("51") == "TWSE_ART4_C51"

    con = duckdb.connect(":memory:")
    t1 = datetime(2026, 10, 15, 14, 0, tzinfo=TZ_TAIPEI)
    t2 = datetime(2026, 10, 16, 14, 0, tzinfo=TZ_TAIPEI)

    # Benign clause (C11) with scary keywords MUST NOT trigger black swan
    benign_scary = build_mops_event_pit_row(
        "2330.TW",
        "evt_benign",
        "11",
        "本公司發行轉換公司債及現金增資，並說明重大損失與部分停工評估",
        t1,
        t1,
        revision_seq=1,
    )
    assert not benign_scary["is_black_swan"]

    # Whitelisted clause C32 triggers black swan
    swan_c32 = build_mops_event_pit_row(
        "2330.TW",
        "evt_c32",
        "第32款",
        "證交所公告變更交易方法",
        t1,
        t1,
        revision_seq=1,
    )
    assert swan_c32["clause_code"] == "TWSE_ART4_C32"
    assert swan_c32["is_black_swan"] is True

    # Event tagged C01 in rev 1, later corrected to C51 in rev 2
    rev1_c01 = build_mops_event_pit_row("2330.TW", "evt_retract", "1", "退票更正前", t1, t1, revision_seq=1)
    rev2_c51 = build_mops_event_pit_row("2330.TW", "evt_retract", "51", "誤植條款更正為第51款", t2, t2, revision_seq=2)

    assert upsert_mops_events(con, [benign_scary, swan_c32, rev1_c01, rev2_c51]) == 4

    # At t1 + 1h: evt_c32 and evt_retract (rev 1) are black swans; evt_benign is NOT
    swans_t1 = query_mops_black_swans_pit(con, "2330.TW", t1 + timedelta(hours=1), mode="live_pit")
    assert {r["event_id"] for r in swans_t1} == {"evt_c32", "evt_retract"}

    # At t2 + 1h: evt_retract rev 2 supersedes rev 1 so only evt_c32 remains black swan
    swans_t2 = query_mops_black_swans_pit(con, "2330.TW", t2 + timedelta(hours=1), mode="live_pit")
    assert {r["event_id"] for r in swans_t2} == {"evt_c32"}

    # Latest event query returns rev 2 for evt_retract
    all_t2 = query_mops_events_pit(con, "2330.TW", t2 + timedelta(hours=1), mode="live_pit")
    by_id = {r["event_id"]: r for r in all_t2}
    assert by_id["evt_retract"]["revision_seq"] == 2
    assert by_id["evt_retract"]["clause_code"] == "TWSE_ART4_C51"
    assert by_id["evt_benign"]["is_black_swan"] is False


# ---------------------------------------------------------------------------
# 4. P0/P1 Hardening Regression Contracts (Covariates, EDGAR, MOPS, ForecastStore)
# ---------------------------------------------------------------------------


def test_covariates_yahoo_no_vintage_verified_allow_live_fetch_and_normalize_checks(tmp_path, monkeypatch):
    # 1. Yahoo Finance observations never set vintage_verified=True
    frame = pd.DataFrame(
        {"Open": [100.0], "High": [101.0], "Low": [99.0], "Close": [100.5], "Adj Close": [100.5], "Volume": [1000]},
        index=pd.to_datetime(["2026-10-30"]),
    )
    monkeypatch.setattr("yfinance.download", lambda *a, **k: frame)
    y_rows = LiveSourceProvider()._fetch_yahoo("SPY", "SPY", date(2026, 10, 30), date(2026, 10, 30))
    assert y_rows and y_rows[0].metadata["vintage_verified"] is False
    y_ohlcv = LiveSourceProvider()._fetch_yahoo("SPY", "OHLCV:SPY", date(2026, 10, 30), date(2026, 10, 30), ohlcv=True)
    assert y_ohlcv and all(r.metadata["vintage_verified"] is False for r in y_ohlcv)

    # 2. CovariateStore rejects naive published_at / available_at
    store = CovariateStore(tmp_path / "cov_strict.duckdb")
    aware = datetime(2026, 10, 30, 20, 0, tzinfo=timezone.utc)
    naive = datetime(2026, 10, 30, 20, 0)
    with pytest.raises(ValueError, match="published_at"):
        store.upsert_observations([Observation("SPY", date(2026, 10, 30), 100.0, "fixture", "USD", published_at=naive, available_at=aware)])
    with pytest.raises(ValueError, match="available_at"):
        store.upsert_observations([Observation("SPY", date(2026, 10, 30), 100.0, "fixture", "USD", published_at=aware, available_at=naive)])

    # 3. get_observations checks published_at <= as_of and works on uninitialized table
    empty_db = tmp_path / "uninit_cov.duckdb"
    duckdb.connect(str(empty_db)).close()
    empty_store = CovariateStore.__new__(CovariateStore)
    empty_store.db_path = str(empty_db)
    assert empty_store.get_observations("SPY", as_of=aware, mode="replay") == []

    store.upsert_observations([
        Observation(
            "SPY", date(2026, 10, 30), 500.0, "fixture", "USD",
            published_at=datetime(2026, 10, 31, 12, 0, tzinfo=timezone.utc),
            available_at=datetime(2026, 10, 30, 20, 0, tzinfo=timezone.utc),
            ingested_at=datetime(2026, 10, 30, 20, 0, tzinfo=timezone.utc),
        )
    ])
    assert store.get_observations("SPY", as_of=aware, mode="replay") == []

    # 4. allow_live_fetch=False and pit_mode="live_pit" never call provider
    called = []
    builder = CovariateBuilder(
        store=store,
        provider=lambda *a: called.append(a) or [],
        session_provider=lambda *a: [date(2026, 10, 30)],
    )
    builder.build_market_features(["AAPL"], aware, lookback=1, series_ids=["SPY"], persist_snapshot=False, pit_mode="replay", allow_live_fetch=False)
    builder.build_market_features(["AAPL"], aware, lookback=1, series_ids=["SPY"], persist_snapshot=False, pit_mode="live_pit", allow_live_fetch=True)
    assert called == []

    # 5. normalize_observations rejects mismatched dates, naive/missing ts, and missing adj_close on HYG/IEF
    with pytest.raises(ValueError, match="observation_date"):
        normalize_observations([
            Observation("UST_2Y", date(2026, 10, 29), 4.0, "FRED", "percent_per_annum", aware, aware),
            Observation("UST_10Y", date(2026, 10, 30), 4.5, "FRED", "percent_per_annum", aware, aware),
        ])
    with pytest.raises(ValueError, match="adj_close"):
        normalize_observations([
            Observation("HYG", date(2026, 10, 30), 78.0, "Yahoo", "USD", aware, aware, metadata={}),
            Observation("IEF", date(2026, 10, 30), 95.0, "Yahoo", "USD", aware, aware, metadata={"adj_close": 100.0}),
        ])
    with pytest.raises(ValueError, match="timezone-aware"):
        normalize_observations([
            Observation("HYG", date(2026, 10, 30), 78.0, "Yahoo", "USD", naive, aware, metadata={"adj_close": 80.0}),
            Observation("IEF", date(2026, 10, 30), 95.0, "Yahoo", "USD", aware, aware, metadata={"adj_close": 100.0}),
        ])


def test_sec_edgar_and_mops_readonly_conflict_and_dedup_hardening(tmp_path):
    db_file = tmp_path / "pit_ro.duckdb"
    duckdb.connect(str(db_file)).close()
    ro_con = duckdb.connect(str(db_file), read_only=True)
    now = datetime(2026, 10, 15, 12, 0, tzinfo=timezone.utc)
    # Querying uninitialized DB on read_only=True returns [] safely
    assert query_sec_facts_pit(ro_con, "AAPL", now) == []
    assert query_sec_events_pit(ro_con, "AAPL", now) == []
    assert query_mops_revenue_pit(ro_con, "2330.TW", now) == []
    assert query_mops_events_pit(ro_con, "2330.TW", now) == []
    ro_con.close()

    con = duckdb.connect(":memory:")
    # parse_companyfacts_to_pit skips rows lacking fp (no END: fallback) and preserves distinct units
    facts_payload = {
        "facts": {
            "us-gaap": {
                "EarningsPerShareBasic": {
                    "units": {
                        "USD/shares": [
                            {"end": "2024-09-28", "val": 6.11, "accn": "0001-24-000001", "fy": 2024, "fp": "FY", "form": "10-K", "filed": "2024-11-01"},
                            {"end": "2024-09-28", "val": 99.0, "accn": "0001-24-000002", "form": "10-K", "filed": "2024-11-01"},  # missing fp -> skipped
                        ],
                        "EUR/shares": [
                            {"end": "2024-09-28", "val": 5.60, "accn": "0001-24-000001", "fy": 2024, "fp": "FY", "form": "10-K", "filed": "2024-11-01"},
                        ],
                    }
                }
            }
        }
    }
    parsed_facts = parse_companyfacts_to_pit("AAPL", "320193", facts_payload, now)
    assert len(parsed_facts) == 2
    assert {r["unit"] for r in parsed_facts} == {"USD/shares", "EUR/shares"}
    assert upsert_sec_facts(con, parsed_facts) == 2
    assert len(query_sec_facts_pit(con, "AAPL", datetime(2025, 1, 1, tzinfo=timezone.utc))) == 2

    # Same-PK conflict on upsert_sec_facts fails closed
    bad_fact = dict(parsed_facts[0], value=999.0)
    with pytest.raises(ValueError, match="conflict"):
        upsert_sec_facts(con, [bad_fact])

    # upsert_sec_events recomputes is_black_swan ignoring untrusted caller boolean and deduplicates 8-K vs 8-K/A
    evt_orig = {
        "ticker": "AAPL", "cik": "0000320193", "accession_no": "0001-25-000010",
        "form": "8-K", "item_code": "3.01",
        "acceptance_ts_utc": datetime(2025, 4, 1, 14, 0, tzinfo=timezone.utc),
        "available_at": datetime(2025, 4, 1, 14, 0, tzinfo=timezone.utc),
        "ingested_at": now,
        "is_black_swan": False,  # caller lied! item 3.01 MUST be True
    }
    evt_amend = {
        "ticker": "AAPL", "cik": "0000320193", "accession_no": "0001-25-000020",
        "form": "8-K/A", "item_code": "3.01",
        "acceptance_ts_utc": datetime(2025, 4, 2, 14, 0, tzinfo=timezone.utc),
        "available_at": datetime(2025, 4, 2, 14, 0, tzinfo=timezone.utc),
        "ingested_at": now,
        "is_black_swan": False,
    }
    assert upsert_sec_events(con, [evt_orig, evt_amend]) == 2
    evts = query_sec_events_pit(con, "AAPL", datetime(2025, 4, 5, tzinfo=timezone.utc))
    assert len(evts) == 1
    assert evts[0]["accession_no"] == "0001-25-000020"
    assert evts[0]["form"] == "8-K/A"
    assert evts[0]["is_black_swan"] is True
    with pytest.raises(ValueError, match="conflict"):
        upsert_sec_events(con, [dict(evt_orig, form="8-K/A")])

    # MOPS revenue available_at < compute_mops_revenue_available_at fails closed
    bad_rev = build_mops_revenue_pit_row("2330.TW", "2026-09", 100.0, 10.0, "2026-10-08", now)
    bad_rev["available_at"] = datetime(2026, 10, 8, 15, 0, tzinfo=TZ_TAIPEI)
    with pytest.raises(ValueError, match="available_at"):
        upsert_mops_revenue(con, [bad_rev])

    good_rev = build_mops_revenue_pit_row("2330.TW", "2026-09", 100.0, 10.0, "2026-10-08", now)
    assert upsert_mops_revenue(con, [good_rev]) == 1
    with pytest.raises(ValueError, match="conflict"):
        upsert_mops_revenue(con, [dict(good_rev, revenue=200.0)])

    # MOPS events recomputes is_black_swan ignoring untrusted caller boolean & fails closed on conflict
    m_evt = build_mops_event_pit_row("2330.TW", "m1", "11", "benign", now, now)
    m_evt["is_black_swan"] = True  # untrusted caller lie for C11
    assert upsert_mops_events(con, [m_evt]) == 1
    got_m = query_mops_events_pit(con, "2330.TW", now + timedelta(minutes=1))
    assert got_m[0]["is_black_swan"] is False
    with pytest.raises(ValueError, match="conflict"):
        upsert_mops_events(con, [dict(m_evt, headline="altered")])


def test_forecast_store_issued_at_tz_and_query_records_dedup(tmp_path):
    store = ForecastStore(tmp_path / "fs_hardening.duckdb")
    store.record_run({"run_id": "r1", "model": "m"})

    # Naive issued_at rejected in record_forecast and record_forecasts_batch
    with pytest.raises(ValueError, match="naive"):
        store.record_forecast({
            "forecast_id": "f_naive", "run_id": "r1", "ticker": "AAPL", "market": "US",
            "model_revision": "a", "issued_at": "2026-01-02T06:00:00",
            "last_complete_bar": "2026-01-01", "target_date": "2026-01-02", "horizon": 1, "prediction": 100,
        })
    with pytest.raises(ValueError, match="naive"):
        store.record_forecasts_batch([{
            "forecast_id": "f_naive_b", "run_id": "r1", "ticker": "AAPL", "market": "US",
            "model_revision": "a", "issued_at": "2026-01-02T06:00:00",
            "last_complete_bar": "2026-01-01", "target_date": "2026-01-02", "horizon": 1, "prediction": 100,
        }])

    store.record_forecast({
        "forecast_id": "f1", "run_id": "r1", "ticker": "AAPL", "market": "US",
        "model_revision": "a", "issued_at": "2026-01-02T06:00:00Z",
        "created_at": "2026-01-02T06:00:00Z",
        "last_complete_bar": "2026-01-01", "target_date": "2026-01-02", "horizon": 1, "prediction": 100,
    })
    store.mark_pending("f1", "waiting", verified_at="2026-01-02T20:00:00Z")
    store.settle_forecast("f1", {"actual": 101.0, "source": "yf", "price_basis": "close", "source_revision": "v1", "verified_at": "2026-01-03T00:00:00Z"})
    store.settle_forecast("f1", {"actual": 102.0, "source": "yf", "price_basis": "close", "source_revision": "v2", "verified_at": "2026-01-04T00:00:00Z"})

    # Each forecast_id emits at most ONE row:
    all_rows = store.query_records()
    assert len(all_rows) == 1
    assert all_rows[0]["status"] == "settled"
    assert all_rows[0]["actual"]["actual"] == pytest.approx(102.0)

    # At 2026-01-03T12:00:00Z (before v2), v1 is still active (invalidated_at = 2026-01-04 > cutoff)
    mid_rows = store.query_records(as_of="2026-01-03T12:00:00Z", strict_tz=True)
    assert len(mid_rows) == 1
    assert mid_rows[0]["actual"]["actual"] == pytest.approx(101.0)

    # At 2026-01-02T12:00:00Z (before pending), emits 1 unverified row
    early_rows = store.query_records(as_of="2026-01-02T12:00:00Z", strict_tz=True)
    assert len(early_rows) == 1
    assert early_rows[0]["status"] == "unverified"

    # IOException propagates instead of being swallowed
    ro_missing = ForecastStore(tmp_path / "does_not_exist.duckdb", read_only=True)
    with pytest.raises(duckdb.IOException):
        ro_missing.query_records()
