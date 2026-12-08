from datetime import date, datetime, timedelta, timezone

import pytest

from backtest.simulation import (
    CostSchedule,
    execute_open,
    validate_portfolio_walk_forward_params,
    walk_forward_windows,
)


def costs():
    return CostSchedule(market="US", instrument="equity", effective_from=date(2020, 1, 1),
        commission_rate=0.001, minimum_commission=1, tax_rate=0, slippage_bps=10,
        impact_bps=0, lot_size=1, version="test")


def test_signal_after_close_fills_only_next_open_and_charges_costs():
    signal = {"issued_at": "2026-01-05T22:00:00+00:00", "ticker": "AAPL", "side": "buy", "quantity": 10}
    same_day = {"date": "2026-01-05", "open": 100, "open_at": "2026-01-05T14:30:00+00:00"}
    later = {"date": "2026-01-06", "open": 101, "open_at": "2026-01-06T14:30:00+00:00"}
    hist = [{"date": (date(2025, 12, 1) + timedelta(days=i)).isoformat(), "open_volume": 20000, "volume": 30000} for i in range(20)]
    denied = execute_open(signal, same_day, hist, costs())
    assert denied["status"] == "rejected" and denied["reason"] == "signal_not_available_before_open"
    fill = execute_open(signal, later, hist, costs())
    assert fill["status"] == "filled"
    assert fill["fill_price"] == pytest.approx(101.101)
    assert fill["commission"] == pytest.approx(1.01101)
    assert fill["net_cash_change"] == pytest.approx(-1012.02101)


def test_opening_capacity_uses_only_available_history_and_partial_fills():
    signal = {"issued_at": "2026-01-05T22:00:00+00:00", "ticker": "AAPL", "side": "buy", "quantity": 20}
    bar = {"date": "2026-01-06", "open": 100, "volume": 10**9, "open_at": "2026-01-06T14:30:00+00:00"}
    hist = [{"date": (date(2025, 12, 1) + timedelta(days=i)).isoformat(), "open_volume": 1000, "volume": 5000} for i in range(20)]
    result = execute_open(signal, bar, hist, costs())
    assert result["status"] == "partially_filled"
    assert result["filled_quantity"] == 10 and result["cancelled_quantity"] == 10
    assert result["remaining_quantity"] == 0
    assert execute_open(signal, bar, hist[:9], costs())["reason"] == "capacity_unavailable"


def test_rejects_limit_open_and_missing_cost_schedule():
    signal = {"issued_at": "2026-01-05T22:00:00+00:00", "ticker": "AAPL", "side": "buy", "quantity": 10}
    bar = {"date": "2026-01-06", "open": 100, "open_at": "2026-01-06T14:30:00+00:00", "limit_locked": True}
    assert execute_open(signal, bar, [], costs())["reason"] == "limit_locked"
    with pytest.raises(ValueError, match="cost"):
        execute_open(signal, bar, [], None)


def test_walk_forward_purges_overlapping_labels():
    sessions = [(date(2024, 1, 1) + timedelta(days=i)).isoformat() for i in range(150)]
    folds = walk_forward_windows(sessions, calibration=120, test=20, horizon=5)
    assert len(folds) == 1
    assert folds[0]["train"][-1] == sessions[114]
    assert folds[0]["purged"] == sessions[115:120]
    assert folds[0]["test"] == sessions[120:140]
    assert folds[0]["embargo"] == []


def test_capacity_mode_validation_and_capacity_basis_on_all_outcomes():
    signal = {"issued_at": "2026-01-05T22:00:00+00:00", "ticker": "AAPL", "side": "buy", "quantity": 10}
    bar = {"date": "2026-01-06", "open": 100, "open_at": "2026-01-06T14:30:00+00:00"}

    with pytest.raises(ValueError, match="capacity_mode"):
        execute_open(signal, bar, [], costs(), capacity_mode="invalid_mode")
    for bad_rate in (0.0, -0.001, 0.11, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="adv_participation_rate"):
            execute_open(signal, bar, [], costs(), capacity_mode="adv_proxy", adv_participation_rate=bad_rate)
    for bad_max in (0.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="max_adv_participation"):
            execute_open(signal, bar, [], costs(), capacity_mode="adv_proxy", max_adv_participation=bad_max)

    # Every reject path carries capacity_basis in both modes
    for mode in ("strict_open_volume", "adv_proxy"):
        too_late = execute_open(signal, {"date": "2026-01-05", "open": 100, "open_at": "2026-01-05T14:30:00+00:00"}, [], costs(), capacity_mode=mode)
        susp = execute_open(signal, {**bar, "suspended": True}, [], costs(), capacity_mode=mode)
        lim = execute_open(signal, {**bar, "limit_locked": True}, [], costs(), capacity_mode=mode)
        no_open = execute_open(signal, {**bar, "open": 0}, [], costs(), capacity_mode=mode)
        no_cap = execute_open(signal, bar, [], costs(), capacity_mode=mode)
        for outcome in (too_late, susp, lim, no_open, no_cap):
            assert outcome["status"] == "rejected"
            assert outcome["capacity_basis"] == mode


def test_adv_proxy_uses_split_normalized_pre_decision_median_and_effective_rate():
    signal = {"issued_at": "2026-01-25T22:00:00+00:00", "ticker": "AAPL", "side": "buy", "quantity": 500}
    bar = {"date": "2026-01-26", "open": 100, "volume_shares": 10**9, "open_at": "2026-01-26T14:30:00+00:00"}

    # 12 pre-decision days (with 1 massive outlier burst day that median should ignore)
    # and a 2-for-1 split normalization factor on older shares.
    hist = []
    for i in range(11):
        hist.append({
            "date": (date(2026, 1, 1) + timedelta(days=i)).isoformat(),
            "volume_shares": 100_000,
            "split_ratio": 2.0,
            "cumulative_split_factor": 2.0,  # normalized to 200_000 decision-date shares
            "available_at": (datetime(2026, 1, 1, 21, 0, tzinfo=timezone.utc) + timedelta(days=i)).isoformat(),
        })
    # Outlier volume spike day should not distort median
    hist.append({
        "date": "2026-01-12",
        "volume_shares": 50_000_000,
        "cumulative_split_factor": 1.0,
        "available_at": "2026-01-12T21:00:00+00:00",
    })
    # Target session and post-decision rows MUST be excluded
    hist.append({
        "date": "2026-01-26",
        "volume_shares": 999_999_999,
        "available_at": "2026-01-25T21:00:00+00:00",
    })
    hist.append({
        "date": "2026-01-24",
        "volume_shares": 999_999_999,
        "available_at": "2026-01-26T01:00:00+00:00",
    })

    # effective_rate = min(0.001, 0.0005) = 0.0005 -> median(200_000) * 0.0005 = 100 shares
    res = execute_open(
        signal,
        bar,
        hist,
        costs(),
        capacity_mode="adv_proxy",
        adv_participation_rate=0.001,
        max_adv_participation=0.0005,
    )
    assert res["capacity_basis"] == "adv_proxy"
    assert res["status"] == "partially_filled"
    assert res["capacity"] == pytest.approx(100.0)
    assert res["filled_quantity"] == 100
    assert res["capacity_sample_count"] == 12


def test_adv_proxy_duplicate_dates_are_invalidated():
    signal = {"issued_at": "2026-01-25T22:00:00+00:00", "ticker": "AAPL", "side": "buy", "quantity": 10}
    bar = {"date": "2026-01-26", "open": 100, "open_at": "2026-01-26T14:30:00+00:00"}
    hist = [{"date": (date(2026, 1, 1) + timedelta(days=i)).isoformat(), "volume_shares": 100_000} for i in range(10)]
    # Duplicate one date -> drops valid unique dates from 10 to 9 -> capacity_unavailable
    hist.append({"date": "2026-01-01", "volume_shares": 100_000})
    res = execute_open(signal, bar, hist, costs(), capacity_mode="adv_proxy")
    assert res["status"] == "rejected"
    assert res["reason"] == "capacity_unavailable"
    assert res["capacity_basis"] == "adv_proxy"


def test_walk_forward_windows_with_embargo_excludes_prior_embargo_from_train():
    sessions = [(date(2024, 1, 1) + timedelta(days=i)).isoformat() for i in range(140)]
    folds = walk_forward_windows(
        sessions,
        calibration=40,
        test=30,
        horizon=5,
        purge_sessions=10,
        embargo_sessions=5,
    )
    # Starts at 40, 70, 100
    assert len(folds) == 3
    assert folds[0]["purged"] == sessions[30:40]
    assert folds[0]["test"] == sessions[40:70]
    assert folds[0]["embargo"] == sessions[70:75]

    # Fold 2 has start=100, raw train [60, 90) overlaps Fold 0 embargo [70, 75)
    assert folds[2]["test"] == sessions[100:130]
    assert folds[2]["embargo"] == sessions[130:135]
    for emb_day in folds[0]["embargo"]:
        assert emb_day not in folds[2]["train"]
    for emb_day in folds[1]["embargo"]:
        assert emb_day not in folds[2]["train"]

    with pytest.raises(ValueError):
        walk_forward_windows(sessions, calibration=40, test=30, horizon=5, purge_sessions=-1)
    with pytest.raises(ValueError):
        walk_forward_windows(sessions, calibration=40, test=30, horizon=5, embargo_sessions=-1)


def test_validate_portfolio_walk_forward_params():
    validate_portfolio_walk_forward_params(test=30, horizon=5, max_holding_days=10, purge_sessions=10)
    with pytest.raises(ValueError, match="30"):
        validate_portfolio_walk_forward_params(test=20, horizon=5, max_holding_days=10, purge_sessions=10)
    with pytest.raises(ValueError, match="purge_sessions"):
        validate_portfolio_walk_forward_params(test=30, horizon=5, max_holding_days=10, purge_sessions=9)


def test_adv_proxy_requires_cumulative_split_factor_when_split_ratio_present():
    signal = {"issued_at": "2026-01-25T22:00:00+00:00", "ticker": "AAPL", "side": "buy", "quantity": 100}
    bar = {"date": "2026-01-26", "open": 100, "open_at": "2026-01-26T14:30:00+00:00"}

    hist_missing = [
        {"date": (date(2026, 1, 1) + timedelta(days=i)).isoformat(), "volume_shares": 100_000, "split_ratio": 2.0}
        for i in range(12)
    ]
    with pytest.raises(ValueError, match="cumulative_split_factor required when split_ratio != 1.0"):
        execute_open(signal, bar, hist_missing, costs(), capacity_mode="adv_proxy")

    # Even if split row itself has cumulative_split_factor=1.0, other rows lacking it must fail
    hist_partial = [
        {"date": (date(2026, 1, 1) + timedelta(days=i)).isoformat(), "volume_shares": 100_000}
        for i in range(11)
    ] + [{"date": "2026-01-12", "volume_shares": 100_000, "split_ratio": 2.0, "cumulative_split_factor": 1.0}]
    with pytest.raises(ValueError, match="cumulative_split_factor required when split_ratio != 1.0"):
        execute_open(signal, bar, hist_partial, costs(), capacity_mode="adv_proxy")


def test_strict_open_volume_caps_capacity_with_max_adv_participation():
    signal = {"issued_at": "2026-01-25T22:00:00+00:00", "ticker": "AAPL", "side": "buy", "quantity": 500}
    bar = {"date": "2026-01-26", "open": 100, "open_at": "2026-01-26T14:30:00+00:00"}
    hist = [
        {"date": (date(2026, 1, 1) + timedelta(days=i)).isoformat(), "open_volume": 10_000, "volume": 50_000}
        for i in range(15)
    ]
    res = execute_open(
        signal,
        bar,
        hist,
        costs(),
        capacity_mode="strict_open_volume",
        max_adv_participation=0.002,
    )
    assert res["status"] == "partially_filled"
    assert res["capacity"] == pytest.approx(20.0)
    assert res["filled_quantity"] == 20


def test_require_ingested_before_issued_and_market_timezone_date():
    # US signal issued at 20:00 EST on 2026-01-05 -> 2026-01-06T01:00:00Z (UTC date is Jan 6, NY date is Jan 5)
    signal = {
        "issued_at": "2026-01-05T20:00:00-05:00",
        "ticker": "AAPL",
        "side": "buy",
        "quantity": 10,
        "market": "US",
    }
    bar = {"date": "2026-01-06", "open": 100, "open_at": "2026-01-06T14:30:00+00:00"}

    # 9 rows from Dec 25..Jan 2 + 1 undated-available_at row on Jan 5 (US market date of issued)
    # Without market timezone, UTC issued date Jan 6 > Jan 5 would wrongly admit Jan 5 undated row!
    hist = [
        {
            "date": (date(2025, 12, 25) + timedelta(days=i)).isoformat(),
            "open_volume": 20_000,
            "volume": 30_000,
            "ingested_at": "2026-01-05T22:00:00+00:00",
        }
        for i in range(9)
    ] + [
        {"date": "2026-01-05", "open_volume": 20_000, "volume": 30_000}
    ]
    res_tz = execute_open(signal, bar, hist, costs(), capacity_mode="strict_open_volume")
    assert res_tz["status"] == "rejected"
    assert res_tz["reason"] == "capacity_unavailable"

    # Now provide 10 valid dated rows, one of which was ingested AFTER issued_at
    hist_ingest = [
        {
            "date": (date(2025, 12, 20) + timedelta(days=i)).isoformat(),
            "open_volume": 20_000,
            "volume": 30_000,
            "available_at": "2026-01-04T21:00:00+00:00",
            "ingested_at": "2026-01-07T00:00:00+00:00" if i == 0 else "2026-01-05T00:00:00+00:00",
        }
        for i in range(10)
    ]
    assert execute_open(signal, bar, hist_ingest, costs(), require_ingested_before_issued=False)["status"] == "filled"
    res_ing = execute_open(signal, bar, hist_ingest, costs(), require_ingested_before_issued=True)
    assert res_ing["status"] == "rejected"
    assert res_ing["reason"] == "capacity_unavailable"
