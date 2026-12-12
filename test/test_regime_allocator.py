"""Unit tests for `backtest/regime_allocator.py`."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
import math
from zoneinfo import ZoneInfo

import pytest

from backtest.regime_allocator import (
    AlphaSleeveSpec,
    RegimeAllocatorSpec,
    SleeveSignalResult,
    allocate_sleeve_weights,
    classify_pit_regime,
    compute_canonical_sha256,
    compute_regime_performance_breakdown,
    compute_rolling_decay_windows,
    derive_adj_open,
    project_simplex_box,
    spearman_rank_ic,
)

TZ_TAIPEI = ZoneInfo("Asia/Taipei")
TZ_NY = ZoneInfo("America/New_York")


def _make_daily_macro_series(
    start: date,
    n_days: int,
    *,
    vix_val: float = 15.0,
    hyg_ief_vals: list[float] | None = None,
    ust_val: float | None = 0.5,
    bm_vals: list[float] | None = None,
) -> tuple[dict[str, list[dict]], list[dict]]:
    vix_rows = []
    ratio_rows = []
    ust_rows = []
    bm_rows = []
    for i in range(n_days):
        d = start + timedelta(days=i)
        avail = datetime(d.year, d.month, d.day, 21, 0, tzinfo=timezone.utc)
        ing = avail + timedelta(minutes=5)
        vix_rows.append(
            {
                "observation_date": d,
                "value": vix_val,
                "available_at": avail,
                "ingested_at": ing,
                "revision": "v1",
            }
        )
        r_val = hyg_ief_vals[i] if hyg_ief_vals is not None else 1.0
        ratio_rows.append(
            {
                "observation_date": d,
                "value": r_val,
                "available_at": avail,
                "ingested_at": ing,
                "revision": "v1",
            }
        )
        if ust_val is not None:
            ust_rows.append(
                {
                    "observation_date": d,
                    "value": ust_val,
                    "available_at": avail,
                    "ingested_at": ing,
                    "revision": "v1",
                }
            )
        b_val = bm_vals[i] if bm_vals is not None else 100.0 + float(i) * 0.1
        bm_rows.append(
            {
                "date": d,
                "adj_close": b_val,
                "available_at": avail,
                "ingested_at": ing,
                "vintage_id": "v1",
            }
        )
    macro = {"VIX": vix_rows, "HYG_IEF_PRICE_RATIO": ratio_rows}
    if ust_val is not None:
        macro["UST_10Y_2Y"] = ust_rows
    return macro, bm_rows


def test_alpha_sleeve_spec_omits_defaults_and_preserves_plan1_hash():
    s1 = AlphaSleeveSpec(sleeve_id="mom_20", sleeve_type="momentum", base_weight=0.5)
    d1 = s1.to_dict()
    assert "neutralization_mode" not in d1
    for opt_none in (
        "model_name",
        "model_revision",
        "model_weight_cutoff_date",
        "model_revision_cutoffs",
        "params",
    ):
        assert opt_none not in d1

    # Simulated Plan 1 serialized payload without `neutralization_mode`
    plan1_payload = {
        "sleeve_id": "mom_20",
        "sleeve_type": "momentum",
        "base_weight": 0.5,
        "eval_horizon": 5,
        "min_weight": 0.0,
        "max_weight": 1.0,
    }
    restored = AlphaSleeveSpec.from_dict(plan1_payload)
    assert restored == s1
    assert compute_canonical_sha256(restored) == compute_canonical_sha256(plan1_payload)

    # Non-default neutralization_mode is included and round-trips
    s2 = AlphaSleeveSpec(
        sleeve_id="moirai_v2",
        sleeve_type="foundation_model",
        model_name="moirai",
        model_revision="2.0",
        model_weight_cutoff_date="2024-06-01",
        model_revision_cutoffs={"2.0": "2024-06-01"},
        neutralization_mode="sector",
        params={"horizon": 5},
        min_weight=0.1,
        max_weight=0.6,
    )
    d2 = s2.to_dict()
    assert d2["neutralization_mode"] == "sector"
    assert d2["model_weight_cutoff_date"] == "2024-06-01"
    assert AlphaSleeveSpec.from_dict(d2) == s2

    with pytest.raises(ValueError, match="unknown AlphaSleeveSpec keys"):
        AlphaSleeveSpec.from_dict({**plan1_payload, "extra_field": 123})
    with pytest.raises(ValueError, match="eval_horizon"):
        AlphaSleeveSpec(sleeve_id="bad", sleeve_type="momentum", eval_horizon=0)
    with pytest.raises(ValueError, match="invalid sleeve weight bounds"):
        AlphaSleeveSpec(sleeve_id="bad", sleeve_type="momentum", min_weight=0.7, max_weight=0.5)
    with pytest.raises(ValueError, match="unsupported sleeve_type"):
        AlphaSleeveSpec(sleeve_id="bad", sleeve_type="unknown_sleeve")


def test_regime_allocator_spec_and_sleeve_signal_result_roundtrip():
    alloc_default = RegimeAllocatorSpec()
    d_alloc = alloc_default.to_dict()
    assert "regime_exposure_map" not in d_alloc
    assert "regime_prior_weights" not in d_alloc
    assert RegimeAllocatorSpec.from_dict({}) == alloc_default
    assert RegimeAllocatorSpec.from_dict(d_alloc) == alloc_default

    alloc_custom = RegimeAllocatorSpec(
        mode="regime_ic_hybrid",
        regime_exposure_map={"credit_stress": 0.25},
        regime_prior_weights={"bull_low_vol": {"mom": 0.7, "lv": 0.3}},
    )
    assert RegimeAllocatorSpec.from_dict(alloc_custom.to_dict()) == alloc_custom

    with pytest.raises(ValueError, match="unknown RegimeAllocatorSpec keys"):
        RegimeAllocatorSpec.from_dict({"bogus": True})

    sig = SleeveSignalResult(
        sleeve_id="ma_pullback_20",
        sleeve_type="ma_pullback",
        decision_session=date(2025, 3, 10),
        scores={"2330.TW": 1.25, "2317.TW": -0.4},
        mu_daily={"2330.TW": 0.002, "2317.TW": -0.0005},
        coverage_ratio=0.95,
        metadata={"note": "ok"},
    )
    sig_dict = sig.to_dict()
    assert "cutoff_date" not in sig_dict
    assert "model_revision" not in sig_dict
    assert SleeveSignalResult.from_dict(sig_dict) == sig
    json.dumps(sig_dict, allow_nan=False)

    with pytest.raises(ValueError, match="unknown SleeveSignalResult keys"):
        SleeveSignalResult.from_dict({**sig_dict, "unexpected": 1})
    with pytest.raises(ValueError, match="non-finite"):
        SleeveSignalResult(
            sleeve_id="x",
            sleeve_type="momentum",
            decision_session=date(2025, 3, 10),
            scores={"A": float("nan")},
            mu_daily={"A": 0.0},
            coverage_ratio=1.0,
        )


def test_derive_adj_open_and_spearman_rank_ic():
    assert derive_adj_open({"adj_open": 102.5, "raw_open": 100.0}) == 102.5
    assert math.isclose(
        derive_adj_open({"raw_open": 100.0, "adj_close": 52.5, "raw_close": 105.0}) or 0.0,
        50.0,
        rel_tol=1e-12,
    )
    assert derive_adj_open({"adj_open": 0.0, "raw_open": 100.0, "adj_close": 50.0, "raw_close": 0.0}) is None
    assert derive_adj_open({"adj_open": float("nan")}) is None

    assert spearman_rank_ic([1.0, 2.0], [1.0, 2.0]) is None
    assert spearman_rank_ic([1.0, 2.0, float("nan"), 3.0], [1.0, 2.0, 3.0, 4.0]) == pytest.approx(1.0)
    assert spearman_rank_ic([1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0]) is None
    assert spearman_rank_ic([1.0, 1.0 + 1e-15, 1.0 + 2e-15], [1.0, 2.0, 3.0]) is None
    # With ties (average ranks)
    ic_ties = spearman_rank_ic([1.0, 2.0, 2.0, 4.0], [10.0, 20.0, 30.0, 40.0])
    assert ic_ties is not None and 0.9 < ic_ties < 1.0


def test_project_simplex_box_exact_water_filling():
    p1 = project_simplex_box([0.9, 0.1, 0.0], [0.2, 0.2, 0.2], [0.5, 0.5, 0.5], 1.0)
    assert p1 == pytest.approx([0.5, 0.3, 0.2], abs=1e-9)
    assert sum(p1) == pytest.approx(1.0, abs=1e-9)

    p2 = project_simplex_box([1.0], [0.0], [0.6], 0.6)
    assert p2 == pytest.approx([0.6], abs=1e-9)

    p3 = project_simplex_box([0.8, 0.8], [0.0, 0.0], [0.6, 0.6], 1.0)
    assert p3 == pytest.approx([0.5, 0.5], abs=1e-9)

    with pytest.raises(ValueError, match="outside feasible range"):
        project_simplex_box([0.5, 0.5], [0.0, 0.0], [0.4, 0.4], 1.0)


def test_classify_pit_regime_cross_timezone_tw_us_isolation():
    # Build healthy baseline through Friday 2025-03-07
    macro, bm_rows = _make_daily_macro_series(date(2025, 1, 1), 70, vix_val=15.0, ust_val=0.4)
    # Append US 2025-03-10 close (16:00 EDT = 20:00 UTC) showing severe VIX=40 spike
    us_close_mar10 = datetime(2025, 3, 10, 16, 0, tzinfo=TZ_NY)  # 20:00Z
    macro["VIX"].append(
        {
            "observation_date": date(2025, 3, 10),
            "value": 40.0,
            "available_at": us_close_mar10,
            "ingested_at": us_close_mar10,
            "revision": "v1",
        }
    )

    # TW decision at 2025-03-10 18:00 Asia/Taipei (= 10:00Z) MUST NOT see US 2025-03-10 close (20:00Z)
    tw_decision = datetime(2025, 3, 10, 18, 0, tzinfo=TZ_TAIPEI)
    res_tw = classify_pit_regime(tw_decision, "TW", macro, bm_rows)
    assert res_tw["regime_id"] == "bull_low_vol"
    assert res_tw["indicators"]["vix_latest"] == 15.0
    assert res_tw["exposure_cap"] == 1.0
    assert res_tw["no_lookahead_verified"] is True

    # US decision at 2025-03-10 17:00 America/New_York (= 21:00Z) DOES see US 2025-03-10 close
    us_decision = datetime(2025, 3, 10, 17, 0, tzinfo=TZ_NY)
    res_us = classify_pit_regime(us_decision, "US", macro, bm_rows)
    assert res_us["regime_id"] == "high_vol_stress"
    assert res_us["indicators"]["vix_latest"] == 40.0
    assert res_us["exposure_cap"] == 0.50
    json.dumps(res_tw, allow_nan=False)
    json.dumps(res_us, allow_nan=False)


def test_classify_pit_regime_rejects_naive_and_null_and_enforces_priority():
    macro, bm_rows = _make_daily_macro_series(date(2025, 1, 1), 65, vix_val=15.0, ust_val=0.4)
    decision = datetime(2025, 3, 15, 18, 0, tzinfo=TZ_TAIPEI)

    with pytest.raises(ValueError, match="timezone-aware"):
        classify_pit_regime(datetime(2025, 3, 15, 18, 0), "TW", macro, bm_rows)

    # Null or naive available_at rows are filtered out -> insufficient_macro_data (0.50), never bull_low_vol
    bad_macro = {
        "VIX": [
            {"observation_date": date(2025, 3, 10), "value": 12.0, "available_at": None, "ingested_at": decision},
            {
                "observation_date": date(2025, 3, 11),
                "value": 12.0,
                "available_at": datetime(2025, 3, 11, 16, 0),
                "ingested_at": decision,
            },
        ],
        "HYG_IEF_PRICE_RATIO": macro["HYG_IEF_PRICE_RATIO"],
    }
    res_missing = classify_pit_regime(decision, "TW", bad_macro, bm_rows)
    assert res_missing["regime_id"] == "insufficient_macro_data"
    assert res_missing["exposure_cap"] == 0.50
    assert "vix" in res_missing["indicators"]["missing_required"]

    # Priority 1: credit_stress (0.35) beats high_vol_stress (0.50) AND insufficient_macro_data (benchmark missing)
    ratios = [1.0] * 19 + [0.90]
    credit_macro, _ = _make_daily_macro_series(
        date(2025, 2, 1), 20, vix_val=28.0, hyg_ief_vals=ratios, ust_val=0.5
    )
    res_credit = classify_pit_regime(decision, "US", credit_macro, [])
    assert res_credit["regime_id"] == "credit_stress"
    assert res_credit["exposure_cap"] == 0.35

    # Priority 2: high_vol_stress (0.50) beats insufficient_macro_data when HYG/IEF & benchmark missing
    res_hvol = classify_pit_regime(decision, "US", {"VIX": credit_macro["VIX"]}, [])
    assert res_hvol["regime_id"] == "high_vol_stress"
    assert res_hvol["exposure_cap"] == 0.50

    # Priority 4: choppy_neutral (0.75) via inverted yield curve or benchmark < MA60
    choppy_macro, choppy_bm = _make_daily_macro_series(date(2025, 1, 1), 65, vix_val=15.0, ust_val=-0.15)
    res_choppy = classify_pit_regime(decision, "US", choppy_macro, choppy_bm)
    assert res_choppy["regime_id"] == "choppy_neutral"
    assert res_choppy["exposure_cap"] == 0.75

    # replay_vintage_id tracks no_lookahead_verified = False when ingested_at > decision_at
    late_macro = {
        **macro,
        "VIX": [
            {
                **macro["VIX"][-1],
                "ingested_at": decision + timedelta(days=2),
            }
        ],
    }
    res_replay = classify_pit_regime(decision, "US", late_macro, bm_rows, pit_mode="replay_vintage_id")
    assert res_replay["regime_id"] == "bull_low_vol"
    assert res_replay["no_lookahead_verified"] is False
    # Under live_pit that late-ingested row is excluded -> insufficient_macro_data
    res_live = classify_pit_regime(decision, "US", late_macro, bm_rows, pit_mode="live_pit")
    assert res_live["regime_id"] == "insufficient_macro_data"


def test_allocate_sleeve_weights_settlement_contamination_and_infeasible_caps():
    s_mom = AlphaSleeveSpec(sleeve_id="mom", sleeve_type="momentum", eval_horizon=5, base_weight=0.5, max_weight=0.6)
    s_moirai = AlphaSleeveSpec(
        sleeve_id="moirai", sleeve_type="foundation_model", eval_horizon=5, base_weight=0.25, max_weight=0.6
    )
    s_timesfm = AlphaSleeveSpec(
        sleeve_id="timesfm", sleeve_type="foundation_model", eval_horizon=5, base_weight=0.25, max_weight=0.6
    )
    sleeves = [s_mom, s_moirai, s_timesfm]
    spec = RegimeAllocatorSpec(
        mode="regime_ic_hybrid",
        rolling_window_sessions=30,
        min_settled_sessions=20,
        ic_temperature=0.05,
        ic_shrinkage_lambda=0.35,
        weight_smoothing_alpha=0.30,
    )
    regime_bull = {"regime_id": "bull_low_vol", "exposure_cap": 1.0}

    # Unsettled entries (s + 5 > t=24, i.e., s=20..24) must NOT count toward min_settled_sessions=20
    # s=0..18 (19 clean entries: 18+5=23 <= 24) + s=19 contaminated (19+5=24 <= 24) + s=20..24 unsettled
    history = {
        "mom": [(i, 0.08, False) for i in range(19)] + [(19, 0.50, True)] + [(i, 0.90, False) for i in range(20, 25)],
        "moirai": [(i, 0.01, False) for i in range(25)],
        "timesfm": [(i, 0.01, False) for i in range(25)],
    }
    res_warmup = allocate_sleeve_weights(
        sleeves, regime_bull, spec, session_index=24, settled_sleeve_ic_history=history
    )
    assert res_warmup["allocator_mode_active"] == "regime_prior_warmup"
    assert res_warmup["weights"]["mom"] == pytest.approx(0.5, abs=1e-9)

    # At t=25, s=20 settles (20+5 <= 25), so mom now has 20 clean settled entries (s=19 contaminated excluded!)
    res_active = allocate_sleeve_weights(
        sleeves,
        regime_bull,
        spec,
        session_index=25,
        settled_sleeve_ic_history=history,
        prev_weights={"mom": 0.5, "moirai": 0.25, "timesfm": 0.25},
    )
    assert res_active["allocator_mode_active"] == "regime_ic_hybrid"
    assert res_active["weights"]["mom"] > 0.5
    assert sum(res_active["weights"].values()) == pytest.approx(1.0, abs=1e-9)

    # Two foundation sleeves contaminated today -> only mom (max_w=0.6) remains -> cash fallback 0.4
    res_two_contam = allocate_sleeve_weights(
        sleeves,
        regime_bull,
        spec,
        session_index=25,
        settled_sleeve_ic_history=history,
        current_contaminated={"mom": False, "moirai": True, "timesfm": True},
    )
    assert res_two_contam["weights"] == pytest.approx({"mom": 0.6, "moirai": 0.0, "timesfm": 0.0}, abs=1e-9)
    assert res_two_contam["target_weight_sum"] == pytest.approx(0.6, abs=1e-9)
    assert res_two_contam["effective_max_total_weight"] == pytest.approx(0.6, abs=1e-9)
    assert res_two_contam["cash_buffer_from_caps"] == pytest.approx(0.4, abs=1e-9)
    assert res_two_contam["all_sleeves_contaminated"] is False
    assert res_two_contam["any_contaminated_contributing"] is False

    # k == 0 -> all weights 0.0, effective_max_total_weight == 0.0
    res_all_contam = allocate_sleeve_weights(
        sleeves,
        regime_bull,
        spec,
        session_index=25,
        settled_sleeve_ic_history=history,
        current_contaminated={"mom": True, "moirai": True, "timesfm": True},
    )
    assert res_all_contam["weights"] == {"mom": 0.0, "moirai": 0.0, "timesfm": 0.0}
    assert res_all_contam["effective_max_total_weight"] == 0.0
    assert res_all_contam["all_sleeves_contaminated"] is True
    assert res_all_contam["active_sleeves"] == []

    # min_eff fallback when min_weight > target_sum / k (e.g., 1 sleeve with min_weight=0.8, max_weight=0.6? No, 2 sleeves min_w=0.45, max_w=0.4)
    # Specifically: 1 clean sleeve with min_weight=0.7, max_weight=0.6? AlphaSleeveSpec forbids min>max,
    # so test min_weight=0.5, max_weight=0.5 with k=1 vs allocator min_sleeve_weight=0.7, sleeve max_weight=0.6:
    s_capped = AlphaSleeveSpec(sleeve_id="cap", sleeve_type="momentum", min_weight=0.4, max_weight=0.6)
    s_bad = AlphaSleeveSpec(sleeve_id="bad", sleeve_type="foundation_model", min_weight=0.4, max_weight=0.6)
    res_min_eff = allocate_sleeve_weights(
        [s_capped, s_bad],
        {"regime_id": "choppy_neutral", "exposure_cap": 0.75},
        RegimeAllocatorSpec(mode="regime_rule"),
        session_index=0,
        current_contaminated={"cap": False, "bad": True},
    )
    assert res_min_eff["weights"]["cap"] == pytest.approx(0.6, abs=1e-9)
    assert res_min_eff["effective_max_total_weight"] == pytest.approx(0.75 * 0.6, abs=1e-9)
    json.dumps(res_min_eff, allow_nan=False)


def test_compute_regime_performance_breakdown_disjoint_episodes_and_guards():
    # Two disjoint credit_stress episodes (6 + 6 = 12 sessions) separated by 180 bull_low_vol sessions
    # Ep 1 ends at +10% (zero DD), Ep 2 starts with -5% drop then +2% -> within-episode MDD is 0.05 (not 0.0975!)
    regimes = ["credit_stress"] * 6 + ["bull_low_vol"] * 180 + ["credit_stress"] * 6
    returns = [0.02] * 6 + [0.001 if i % 2 == 0 else -0.0005 for i in range(180)] + [-0.05, 0.02, 0.0, 0.0, 0.0, 0.0]
    dates = [(date(2024, 1, 1) + timedelta(days=i)).isoformat() for i in range(len(returns))]

    bd = compute_regime_performance_breakdown(returns, regimes, dates=dates)
    cs = bd["credit_stress"]
    assert cs["episode_count"] == 2
    assert cs["session_count"] == 12
    assert cs["max_drawdown"] == pytest.approx(0.05, abs=1e-12)
    assert cs["cumulative_return"] is not None
    assert cs["win_rate"] is not None
    assert cs["annualized_return"] is None
    assert cs["excess_sharpe"] is None
    assert cs["status"] == "insufficient_samples"

    bull = bd["bull_low_vol"]
    assert bull["session_count"] == 180
    assert bull["episode_count"] == 1
    assert bull["status"] == "ok"
    assert bull["annualized_return"] is not None
    assert bull["excess_sharpe"] is not None

    # N = 25 with zero variance -> zero_variance guard
    bd_zero = compute_regime_performance_breakdown([0.0] * 25, ["credit_stress"] * 25)
    assert bd_zero["credit_stress"]["annualized_return"] is None
    assert bd_zero["credit_stress"]["excess_sharpe"] is None
    assert bd_zero["credit_stress"]["status"] == "zero_variance"

    # N = 9 (< 10) -> cumulative_return and win_rate are None
    bd_tiny = compute_regime_performance_breakdown([0.01] * 9, ["choppy_neutral"] * 9)
    assert bd_tiny["choppy_neutral"]["cumulative_return"] is None
    assert bd_tiny["choppy_neutral"]["win_rate"] is None
    assert bd_tiny["choppy_neutral"]["status"] == "insufficient_samples"
    json.dumps(bd, allow_nan=False)


def test_compute_rolling_decay_windows():
    # Fewer than 79 sessions -> []
    dates_short = [(date(2024, 1, 1) + timedelta(days=i)).isoformat() for i in range(78)]
    assert (
        compute_rolling_decay_windows(
            [-0.01] * 78,
            dates_short,
            ["choppy_neutral"] * 78,
            entity_id="mom",
            metric_type="rolling_60d_benchmark_excess_return",
        )
        == []
    )

    # Exactly 79 sessions all negative -> 1 decay window from index 59 to 78 (20 sessions)
    dates_79 = [(date(2024, 1, 1) + timedelta(days=i)).isoformat() for i in range(79)]
    w_exact = compute_rolling_decay_windows(
        [-0.001] * 79,
        dates_79,
        ["choppy_neutral"] * 79,
        entity_id="mom",
        metric_type="rolling_60d_benchmark_excess_return",
    )
    assert len(w_exact) == 1
    assert w_exact[0]["start_date"] == dates_79[59]
    assert w_exact[0]["end_date"] == dates_79[78]
    assert w_exact[0]["duration_sessions"] == 20
    assert w_exact[0]["dominant_regime"] == "choppy_neutral"
    assert w_exact[0]["min_rolling_value"] == pytest.approx(-0.06, abs=1e-9)
    assert w_exact[0]["window_excess_return"] == pytest.approx(-0.02, abs=1e-9)

    # IC decay window check
    dates_90 = [(date(2024, 1, 1) + timedelta(days=i)).isoformat() for i in range(90)]
    ic_series = [-0.02] * 85 + [0.50] * 5
    w_ic = compute_rolling_decay_windows(
        ic_series,
        dates_90,
        ["bull_low_vol"] * 90,
        entity_id="moirai",
        metric_type="rolling_60d_rank_ic",
    )
    assert len(w_ic) == 1
    assert w_ic[0]["metric_type"] == "rolling_60d_rank_ic"
    assert w_ic[0]["min_rolling_value"] <= 0.0
    assert w_ic[0]["window_excess_return"] == 0.0
    json.dumps(w_ic, allow_nan=False)
