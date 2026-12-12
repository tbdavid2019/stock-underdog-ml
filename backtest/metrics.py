"""
backtest/metrics.py - 量化投組審核四大支柱指標與多重檢定校正 (Pure NumPy / Math)

提供符合嚴格 JSON (allow_nan=False) 與固定年化 252 交易日慣例之審核指標：
1. 無風險利率單位轉換: rf_annual_percent_to_daily_decimal(percent_per_annum)
2. Alpha 證明: OLS CAPM + Newey-West HAC 標準誤 (有界滯後 L < N - 2) + Information Ratio
3. Sharpe / Sortino 證明: 統一超額報酬口徑 + Circular Block Bootstrap 95% CI + 單尾 Rademacher 檢定
4. 風控證明: 非負 Max Drawdown、Calmar Ratio (N >= 252 守衛)、交易日水下最長天數 (含右設限標記)、年/月報酬矩陣
5. 多重檢定校正: 家族內 Bonferroni 與 Benjamini-Hochberg FDR (排除 None 但保留原始索引對齊)
"""

from __future__ import annotations

from datetime import date, datetime
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from backtest.statistical_validation import validate_returns_significance

TRADING_SESSIONS_PER_YEAR = 252
_EPS = 1e-12


def rf_annual_percent_to_daily_decimal(percent_per_annum: float) -> float:
    """將年化百分比利率 (如 FRED 4.0 代表 4%) 嚴格轉換為日小數報酬 (percent / 100 / 252)"""
    if percent_per_annum is None or isinstance(percent_per_annum, bool):
        raise ValueError("percent_per_annum must be a finite numeric value")
    try:
        val = float(percent_per_annum)
    except (TypeError, ValueError) as exc:
        raise ValueError("percent_per_annum must be a finite numeric value") from exc
    if not math.isfinite(val):
        raise ValueError("percent_per_annum must be finite")
    return val / 100.0 / float(TRADING_SESSIONS_PER_YEAR)


def _validate_finite_array(seq: Optional[Sequence[Any]]) -> Tuple[Optional[np.ndarray], bool]:
    """嚴格驗證序列中每個元素皆為有限數值，任一無效立即回傳 (None, False)"""
    if seq is None or isinstance(seq, (str, bytes)):
        return None, False
    values: List[float] = []
    for item in seq:
        if item is None or isinstance(item, bool):
            return None, False
        try:
            f = float(item)
        except (TypeError, ValueError):
            return None, False
        if not math.isfinite(f):
            return None, False
        values.append(f)
    return np.array(values, dtype=np.float64), True


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz 修正連分數法計算不完全 Beta 函數核心"""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """計算正規化不完全 Beta 函數 I_x(a, b)"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_two_sided_pvalue(t_stat: float, df: int) -> float:
    """純 Python 計算自由度 df 之 Student-t 雙尾檢定 p-value"""
    if df < 1:
        raise ValueError("df must be >= 1")
    if t_stat == 0.0:
        return 1.0
    x = float(df) / (float(df) + float(t_stat) * float(t_stat))
    p = _regularized_incomplete_beta(x, 0.5 * float(df), 0.5)
    return float(min(1.0, max(0.0, p)))


def _empty_capm_result(
    *,
    status: str,
    sample_count: int,
    risk_free_basis: str,
    portfolio_return: Optional[float] = None,
) -> Dict[str, Any]:
    res: Dict[str, Any] = {
        "status": status,
        "capm_status": status,
        "sample_count": sample_count,
        "annualization_sessions": TRADING_SESSIONS_PER_YEAR,
        "risk_free_basis": risk_free_basis,
        "portfolio_return": portfolio_return,
        "benchmark_return": None,
        "excess_return": None,
        "capm_alpha_daily": None,
        "capm_alpha_annualized": None,
        "capm_alpha_compounded": None,
        "beta": None,
        "alpha_se_hac": None,
        "alpha_se_ols": None,
        "alpha_t_stat_hac": None,
        "alpha_p_value_hac": None,
        "hac_lags_used": None,
        "information_ratio": None,
    }
    json.dumps(res, allow_nan=False)
    return res


def compute_capm_hac(
    portfolio_returns: Optional[Sequence[Any]],
    benchmark_returns: Optional[Sequence[Any]],
    risk_free_returns: Optional[Sequence[Any]] = None,
    max_holding_days: int = 1,
    risk_free_basis: str = "zero",
) -> Dict[str, Any]:
    """計算 OLS CAPM Alpha、Beta、有界 Newey-West HAC t-stat/p-value 與 Information Ratio"""
    if portfolio_returns is None:
        return _empty_capm_result(
            status="invalid_non_finite_input",
            sample_count=0,
            risk_free_basis=risk_free_basis,
        )

    p_arr, p_ok = _validate_finite_array(portfolio_returns)
    if not p_ok or p_arr is None:
        return _empty_capm_result(
            status="invalid_non_finite_input",
            sample_count=len(portfolio_returns) if not isinstance(portfolio_returns, (str, bytes)) else 0,
            risk_free_basis=risk_free_basis,
        )

    if risk_free_returns is not None:
        if len(risk_free_returns) != len(p_arr):
            raise ValueError("portfolio_returns and risk_free_returns must have the exact same length")
        rf_arr, rf_ok = _validate_finite_array(risk_free_returns)
        if not rf_ok or rf_arr is None:
            return _empty_capm_result(
                status="invalid_non_finite_input",
                sample_count=len(p_arr),
                risk_free_basis=risk_free_basis,
            )
    else:
        rf_arr = np.zeros(len(p_arr), dtype=np.float64)

    portfolio_total_ret = (
        float(np.prod(np.maximum(1.0 + p_arr, 0.0)) - 1.0) if len(p_arr) > 0 else None
    )

    if benchmark_returns is None:
        return _empty_capm_result(
            status="benchmark_unavailable",
            sample_count=len(p_arr),
            risk_free_basis=risk_free_basis,
            portfolio_return=portfolio_total_ret,
        )

    if len(benchmark_returns) != len(p_arr):
        raise ValueError("portfolio_returns and benchmark_returns must have the exact same length")

    b_arr, b_ok = _validate_finite_array(benchmark_returns)
    if not b_ok or b_arr is None:
        return _empty_capm_result(
            status="invalid_non_finite_input",
            sample_count=len(p_arr),
            risk_free_basis=risk_free_basis,
        )

    n = len(p_arr)
    y = p_arr - rf_arr
    x = b_arr - rf_arr

    x_var = float(np.var(x)) if n > 0 else 0.0
    if n < 30 or x_var <= _EPS:
        return _empty_capm_result(
            status="insufficient_samples",
            sample_count=n,
            risk_free_basis=risk_free_basis,
            portfolio_return=portfolio_total_ret,
        )

    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    x_centered = x - x_mean
    y_centered = y - y_mean
    sxx = float(np.dot(x_centered, x_centered))
    if sxx <= _EPS:
        return _empty_capm_result(
            status="insufficient_samples",
            sample_count=n,
            risk_free_basis=risk_free_basis,
            portfolio_return=portfolio_total_ret,
        )

    beta = float(np.dot(x_centered, y_centered) / sxx)
    alpha_daily = float(y_mean - beta * x_mean)
    capm_alpha_annualized = float(alpha_daily * float(TRADING_SESSIONS_PER_YEAR))
    capm_alpha_compounded = (
        float((1.0 + alpha_daily) ** float(TRADING_SESSIONS_PER_YEAR) - 1.0)
        if alpha_daily > -1.0
        else None
    )

    residuals = y - (alpha_daily + beta * x)
    design = np.column_stack([np.ones(n, dtype=np.float64), x])
    if np.linalg.matrix_rank(design) < 2:
        return _empty_capm_result(
            status="insufficient_samples",
            sample_count=n,
            risk_free_basis=risk_free_basis,
            portfolio_return=portfolio_total_ret,
        )

    xtx = design.T @ design
    cond = float(np.linalg.cond(xtx))
    xtx_ill_conditioned = False
    if not math.isfinite(cond) or cond > 1e12:
        xtx_inv = np.linalg.pinv(xtx)
        xtx_ill_conditioned = True
    else:
        try:
            xtx_inv = np.linalg.inv(xtx)
        except np.linalg.LinAlgError:
            xtx_inv = np.linalg.pinv(xtx)
            xtx_ill_conditioned = True

    # 有界 Newey-West 滯後階數: 0 <= L < N - 2
    nw_auto_lag = int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    lag_used = min(n - 3, max(0, nw_auto_lag, int(max_holding_days)))

    scores = design * residuals[:, None]
    omega = scores.T @ scores
    for lag in range(1, lag_used + 1):
        weight = 1.0 - float(lag) / float(lag_used + 1)
        gamma_l = scores[lag:].T @ scores[:-lag]
        omega = omega + weight * (gamma_l + gamma_l.T)

    cov_hac = xtx_inv @ omega @ xtx_inv
    var_alpha_hac = float(cov_hac[0, 0])

    sigma2_ols = float(np.dot(residuals, residuals) / float(n - 2))
    var_alpha_ols = max(0.0, sigma2_ols * float(xtx_inv[0, 0]))
    alpha_se_ols = float(math.sqrt(var_alpha_ols))

    if not math.isfinite(var_alpha_hac) or var_alpha_hac < -1e-24:
        alpha_se_hac: Optional[float] = None
        alpha_t_stat_hac: Optional[float] = None
        alpha_p_value_hac: Optional[float] = None
    elif var_alpha_hac <= 1e-24:
        alpha_se_hac = 0.0
        if abs(alpha_daily) <= _EPS:
            alpha_t_stat_hac = 0.0
            alpha_p_value_hac = 1.0
        else:
            alpha_t_stat_hac = None
            alpha_p_value_hac = None
    else:
        alpha_se_hac = float(math.sqrt(var_alpha_hac))
        alpha_t_stat_hac = float(alpha_daily / alpha_se_hac)
        alpha_p_value_hac = float(_student_t_two_sided_pvalue(alpha_t_stat_hac, n - 2))

    capm_status = "hac_unavailable" if (xtx_ill_conditioned or alpha_t_stat_hac is None) else "ok"

    active_returns = p_arr - b_arr
    ir_std = float(np.std(active_returns, ddof=1))
    information_ratio = (
        float(np.mean(active_returns) / ir_std * math.sqrt(float(TRADING_SESSIONS_PER_YEAR)))
        if ir_std > _EPS
        else None
    )

    benchmark_total_ret = float(np.prod(np.maximum(1.0 + b_arr, 0.0)) - 1.0)
    excess_total_ret = float((portfolio_total_ret or 0.0) - benchmark_total_ret)

    res: Dict[str, Any] = {
        "status": capm_status,
        "capm_status": capm_status,
        "sample_count": n,
        "annualization_sessions": TRADING_SESSIONS_PER_YEAR,
        "risk_free_basis": risk_free_basis,
        "portfolio_return": portfolio_total_ret,
        "benchmark_return": benchmark_total_ret,
        "excess_return": excess_total_ret,
        "capm_alpha_daily": alpha_daily,
        "capm_alpha_annualized": capm_alpha_annualized,
        "capm_alpha_compounded": capm_alpha_compounded,
        "beta": beta,
        "alpha_se_hac": alpha_se_hac,
        "alpha_se_ols": alpha_se_ols,
        "alpha_t_stat_hac": alpha_t_stat_hac,
        "alpha_p_value_hac": alpha_p_value_hac,
        "hac_lags_used": lag_used,
        "information_ratio": information_ratio,
    }
    json.dumps(res, allow_nan=False)
    return res


def _parse_year_month(raw_date: Any) -> Tuple[str, str]:
    """解析日期物件或 ISO 字串為 (YYYY, MM)"""
    if isinstance(raw_date, datetime):
        return f"{raw_date.year:04d}", f"{raw_date.month:02d}"
    if isinstance(raw_date, date):
        return f"{raw_date.year:04d}", f"{raw_date.month:02d}"
    text = str(raw_date).strip()
    if len(text) >= 7 and text[4] == "-":
        year_part = text[:4]
        month_part = text[5:7]
        if year_part.isdigit() and month_part.isdigit():
            return year_part, month_part
    parsed = date.fromisoformat(text[:10])
    return f"{parsed.year:04d}", f"{parsed.month:02d}"


def _build_yearly_monthly_matrix(
    returns: np.ndarray,
    session_dates: Optional[Sequence[Any]],
) -> Dict[str, Dict[str, Any]]:
    """建立年度與月度複利報酬矩陣"""
    if session_dates is None or len(returns) == 0:
        return {}
    grouped: Dict[str, Dict[str, List[float]]] = {}
    yearly_raw: Dict[str, List[float]] = {}
    for dt, ret in zip(session_dates, returns):
        year_str, month_str = _parse_year_month(dt)
        grouped.setdefault(year_str, {}).setdefault(month_str, []).append(float(ret))
        yearly_raw.setdefault(year_str, []).append(float(ret))

    matrix: Dict[str, Dict[str, Any]] = {}
    for year_str in sorted(grouped.keys()):
        months_out: Dict[str, float] = {}
        for month_str in sorted(grouped[year_str].keys()):
            m_arr = np.array(grouped[year_str][month_str], dtype=np.float64)
            months_out[month_str] = float(np.prod(np.maximum(1.0 + m_arr, 0.0)) - 1.0)
        y_arr = np.array(yearly_raw[year_str], dtype=np.float64)
        matrix[year_str] = {
            "months": months_out,
            "year_return": float(np.prod(np.maximum(1.0 + y_arr, 0.0)) - 1.0),
        }
    return matrix


def _compute_drawdown_profile(returns: np.ndarray) -> Tuple[float, int, bool, float, Optional[float]]:
    """計算非負 Max Drawdown、水下最長 session 數、右設限旗標、總報酬與 CAGR"""
    n = len(returns)
    if n == 0:
        return 0.0, 0, False, 0.0, None

    growth = np.maximum(1.0 + returns, 0.0)
    wealth = np.concatenate([np.array([1.0], dtype=np.float64), np.cumprod(growth)])
    peaks = np.maximum.accumulate(wealth)

    # 以每一 session 收盤對比包含期初資本 1.0 的歷史最高淨值
    drawdowns = np.where(peaks > 0.0, (peaks - wealth) / peaks, 0.0)
    max_dd = float(np.clip(np.max(drawdowns[1:]), 0.0, 1.0))

    max_streak = 0
    current_streak = 0
    for idx in range(1, len(wealth)):
        if wealth[idx] < peaks[idx] - _EPS:
            current_streak += 1
            if current_streak > max_streak:
                max_streak = current_streak
        else:
            current_streak = 0

    is_right_censored = current_streak > 0
    end_wealth = float(wealth[-1])
    total_return = end_wealth - 1.0
    cagr = (
        float(end_wealth ** (float(TRADING_SESSIONS_PER_YEAR) / float(n)) - 1.0)
        if end_wealth > 0.0
        else -1.0
    )
    return max_dd, max_streak, is_right_censored, total_return, cagr


def compute_four_pillar_metrics(
    portfolio_returns: Sequence[Any],
    *,
    session_dates: Optional[Sequence[Any]] = None,
    benchmark_returns: Optional[Sequence[Any]] = None,
    risk_free_returns: Optional[Sequence[Any]] = None,
    risk_free_basis: Optional[str] = None,
    max_holding_days: int = 1,
    trade_returns: Optional[Sequence[Any]] = None,
    random_seed: int = 42,
    b_bootstrap: int = 1000,
) -> Dict[str, Any]:
    """整合輸出回測審核四大支柱指標 (嚴格 JSON allow_nan=False 與 fail-closed 非有限檢查)"""
    if portfolio_returns is None or isinstance(portfolio_returns, (str, bytes)):
        res: Dict[str, Any] = {
            "status": "invalid_non_finite_input",
            "sample_count": 0,
            "annualization_sessions": TRADING_SESSIONS_PER_YEAR,
            "risk_free_basis": risk_free_basis or ("series" if risk_free_returns is not None else "zero"),
            "is_statistically_significant": False,
        }
        json.dumps(res, allow_nan=False)
        return res

    if risk_free_returns is not None and len(risk_free_returns) != len(portfolio_returns):
        raise ValueError("portfolio_returns and risk_free_returns must have the exact same length")
    if session_dates is not None and len(session_dates) != len(portfolio_returns):
        raise ValueError("portfolio_returns and session_dates must have the exact same length")
    if benchmark_returns is not None and len(benchmark_returns) > 0 and len(benchmark_returns) != len(portfolio_returns):
        raise ValueError("portfolio_returns and benchmark_returns must have the exact same length")

    resolved_rf_basis = risk_free_basis or ("series" if risk_free_returns is not None else "zero")

    p_arr, p_ok = _validate_finite_array(portfolio_returns)
    rf_arr: Optional[np.ndarray]
    if risk_free_returns is not None:
        rf_arr, rf_ok = _validate_finite_array(risk_free_returns)
    else:
        rf_arr, rf_ok = np.zeros(len(portfolio_returns), dtype=np.float64), True

    tr_ok = True
    if trade_returns is not None:
        _, tr_ok = _validate_finite_array(trade_returns)

    if not p_ok or p_arr is None or not rf_ok or rf_arr is None or not tr_ok:
        res = {
            "status": "invalid_non_finite_input",
            "sample_count": len(portfolio_returns),
            "annualization_sessions": TRADING_SESSIONS_PER_YEAR,
            "risk_free_basis": resolved_rf_basis,
            "benchmark_status": "invalid_non_finite_input",
            "capm_status": "invalid_non_finite_input",
            "benchmark_unavailable": True,
            "total_return": None,
            "cagr": None,
            "benchmark_return": None,
            "excess_return": None,
            "capm_alpha_annualized": None,
            "capm_alpha_compounded": None,
            "beta": None,
            "alpha_t_stat_hac": None,
            "alpha_p_value_hac": None,
            "hac_lags_used": None,
            "information_ratio": None,
            "sharpe_annualized": None,
            "sharpe_ci_low": None,
            "sharpe_ci_high": None,
            "p_value_return_one_sided_rademacher": None,
            "p_value_return": None,
            "rademacher_tail": "one_sided_upper",
            "sortino_annualized": None,
            "sortino_status": "invalid_non_finite_input",
            "max_drawdown": None,
            "calmar_ratio": None,
            "max_underwater_sessions": None,
            "max_underwater_is_right_censored": False,
            "yearly_monthly_returns": {},
            "is_statistically_significant": False,
        }
        json.dumps(res, allow_nan=False)
        return res

    n = len(p_arr)
    block_length = max(int(math.ceil(n ** (1.0 / 3.0))), int(max_holding_days)) if n > 0 else 1

    # 1. Alpha 證明 (CAPM + Newey-West HAC)
    effective_benchmark = benchmark_returns if (benchmark_returns is not None and len(benchmark_returns) > 0) else None
    capm = compute_capm_hac(
        portfolio_returns=p_arr,
        benchmark_returns=effective_benchmark,
        risk_free_returns=risk_free_returns,
        max_holding_days=max_holding_days,
        risk_free_basis=resolved_rf_basis,
    )
    benchmark_unavailable = capm["status"] != "ok"

    # 2. Sharpe & 統計顯著性證明 (統一超額報酬口徑 + strict_finite=True)
    sig = validate_returns_significance(
        daily_returns=p_arr,
        trade_returns=trade_returns,
        random_seed=random_seed,
        b_bootstrap=b_bootstrap,
        risk_free_returns=risk_free_returns,
        block_length=block_length,
        strict_finite=True,
    )

    excess_arr = p_arr - rf_arr
    if n >= 30:
        excess_std = float(np.std(excess_arr, ddof=1))
        sharpe_annualized: Optional[float] = (
            float(np.mean(excess_arr) / excess_std * math.sqrt(float(TRADING_SESSIONS_PER_YEAR)))
            if excess_std > _EPS
            else 0.0
        )
    else:
        sharpe_annualized = None

    # Sortino (MAR = r_f)
    if n == 0:
        sortino_annualized: Optional[float] = None
        sortino_status = "insufficient_samples"
    else:
        downside = np.minimum(0.0, excess_arr)
        downside_dev = float(np.sqrt(np.mean(downside ** 2)))
        if downside_dev <= _EPS:
            sortino_annualized = None
            sortino_status = "zero_downside_deviation"
        else:
            sortino_annualized = float(
                np.mean(excess_arr) / downside_dev * math.sqrt(float(TRADING_SESSIONS_PER_YEAR))
            )
            sortino_status = "ok"

    # 3. 風控證明 (非負 MDD、Calmar、水下天數與年/月報酬矩陣)
    max_dd, max_underwater, is_right_censored, total_return, cagr = _compute_drawdown_profile(p_arr)
    calmar_ratio: Optional[float] = (
        float(cagr / max_dd)
        if (n >= TRADING_SESSIONS_PER_YEAR and max_dd > _EPS and cagr is not None)
        else None
    )
    yearly_monthly_returns = _build_yearly_monthly_matrix(p_arr, session_dates)

    overall_status = "ok" if n >= 30 else "insufficient_samples"
    res = {
        "status": overall_status,
        "validation_status": sig["status"],
        "sample_count": n,
        "annualization_sessions": TRADING_SESSIONS_PER_YEAR,
        "risk_free_basis": resolved_rf_basis,
        "block_length_used": block_length,
        "benchmark_status": capm["status"],
        "capm_status": capm["status"],
        "benchmark_unavailable": benchmark_unavailable,
        "total_return": total_return if n > 0 else None,
        "cagr": cagr,
        "benchmark_return": capm["benchmark_return"],
        "excess_return": capm["excess_return"],
        "capm_alpha_daily": capm["capm_alpha_daily"],
        "capm_alpha_annualized": capm["capm_alpha_annualized"],
        "capm_alpha_compounded": capm["capm_alpha_compounded"],
        "beta": capm["beta"],
        "alpha_se_hac": capm["alpha_se_hac"],
        "alpha_t_stat_hac": capm["alpha_t_stat_hac"],
        "alpha_p_value_hac": capm["alpha_p_value_hac"],
        "hac_lags_used": capm["hac_lags_used"],
        "information_ratio": capm["information_ratio"],
        "sharpe_annualized": sharpe_annualized,
        "sharpe_ci_low": sig["sharpe_ci_low"],
        "sharpe_ci_high": sig["sharpe_ci_high"],
        "p_value_return_one_sided_rademacher": sig["p_value_return_one_sided_rademacher"],
        "p_value_return": sig["p_value_return"],
        "rademacher_tail": sig["rademacher_tail"],
        "sortino_annualized": sortino_annualized,
        "sortino_status": sortino_status,
        "max_drawdown": max_dd,
        "calmar_ratio": calmar_ratio,
        "max_underwater_sessions": max_underwater,
        "max_underwater_is_right_censored": is_right_censored,
        "yearly_monthly_returns": yearly_monthly_returns,
        "is_statistically_significant": sig["is_statistically_significant"],
    }
    json.dumps(res, allow_nan=False)
    return res


def adjust_multiple_testing(p_values: Sequence[Optional[float]]) -> Dict[str, Any]:
    """對單一檢定家族執行 Bonferroni 與 Benjamini-Hochberg FDR 校正 (排除 None 保留原索引)"""
    total = len(p_values)
    valid_entries: List[Tuple[int, float]] = []
    for idx, raw_p in enumerate(p_values):
        if raw_p is None:
            continue
        if isinstance(raw_p, bool):
            raise ValueError(f"Invalid p-value at index {idx}: bool")
        try:
            p = float(raw_p)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid p-value at index {idx}") from exc
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"p-value at index {idx} must be finite within [0, 1]")
        valid_entries.append((idx, p))

    m = len(valid_entries)
    bonferroni: List[Optional[float]] = [None] * total
    bh_fdr: List[Optional[float]] = [None] * total

    if m > 0:
        for idx, p in valid_entries:
            bonferroni[idx] = float(min(1.0, p * float(m)))

        sorted_entries = sorted(valid_entries, key=lambda item: item[1])
        raw_bh = [0.0] * m
        for rank_idx, (_, p) in enumerate(sorted_entries, start=1):
            raw_bh[rank_idx - 1] = min(1.0, p * float(m) / float(rank_idx))

        running_min = 1.0
        adjusted_sorted = [0.0] * m
        for pos in range(m - 1, -1, -1):
            running_min = min(running_min, raw_bh[pos])
            adjusted_sorted[pos] = float(running_min)

        for pos, (orig_idx, _) in enumerate(sorted_entries):
            bh_fdr[orig_idx] = adjusted_sorted[pos]

    res = {
        "trials_total": total,
        "valid_family_size": m,
        "bonferroni_p_values": bonferroni,
        "bh_fdr_p_values": bh_fdr,
    }
    json.dumps(res, allow_nan=False)
    return res


def compute_mean_hac_tstat(
    series: Sequence[float],
    max_lag: int = 0,
    *,
    session_indices: Sequence[int] | None = None,
) -> Dict[str, Any]:
    """計算單樣本均值之 Newey-West Bartlett 核 HAC t-stat 與雙尾常態 p-value (純 NumPy)。

    強制最小樣本門檻 ``N >= max(30, max_lag + 3)`` 與嚴格有限浮點數檢查，
    不足樣本或零變異時依規範 fail-closed 回傳且確保 ``json.dumps(..., allow_nan=False)``。
    當提供 ``session_indices``（與 ``series`` 等長且嚴格遞增的交易日整數索引）時，
    自共變異數 lag k 依實際交易日距離 ``session_indices[j] - session_indices[i] == k`` 配對計算。
    """
    if isinstance(max_lag, bool) or not isinstance(max_lag, int) or max_lag < 0:
        raise ValueError("max_lag must be an integer >= 0")

    arr, ok = _validate_finite_array(series)
    if not ok or arr is None:
        raise ValueError("series must be a sequence of finite numeric values")

    n = len(arr)
    idx_list: Optional[List[int]] = None
    if session_indices is not None:
        if isinstance(session_indices, (str, bytes)):
            raise ValueError("session_indices must be a sequence of strictly increasing integers")
        raw_indices = list(session_indices)
        if len(raw_indices) != n:
            raise ValueError("session_indices must have the same length as series")
        idx_list = []
        for idx_val in raw_indices:
            if isinstance(idx_val, bool) or not isinstance(idx_val, (int, np.integer)):
                raise ValueError("session_indices must contain only integers")
            int_val = int(idx_val)
            if idx_list and int_val <= idx_list[-1]:
                raise ValueError("session_indices must be strictly increasing")
            idx_list.append(int_val)

    min_required = max(30, max_lag + 3)
    mean_val: Optional[float] = float(np.mean(arr)) if n > 0 else None
    if n >= 2:
        std_val: Optional[float] = float(np.std(arr, ddof=1))
    elif n == 1:
        std_val = 0.0
    else:
        std_val = None

    if n < min_required:
        res: Dict[str, Any] = {
            "status": "insufficient_samples",
            "n_obs": n,
            "max_lag": max_lag,
            "min_samples_required": min_required,
            "mean": mean_val,
            "std": std_val,
            "se_hac": None,
            "t_stat": None,
            "p_value": None,
            "is_statistically_significant": False,
        }
        json.dumps(res, allow_nan=False)
        return res

    if std_val is None or std_val <= _EPS:
        res = {
            "status": "degenerate_zero_variance",
            "n_obs": n,
            "max_lag": max_lag,
            "min_samples_required": min_required,
            "mean": mean_val,
            "std": std_val,
            "se_hac": 0.0,
            "t_stat": None,
            "p_value": 1.0,
            "is_statistically_significant": False,
        }
        json.dumps(res, allow_nan=False)
        return res

    assert mean_val is not None
    u = arr - mean_val
    omega = float(np.dot(u, u))
    if idx_list is None:
        for lag in range(1, max_lag + 1):
            weight = 1.0 - float(lag) / float(max_lag + 1)
            gamma_l = float(np.dot(u[lag:], u[:-lag]))
            omega += 2.0 * weight * gamma_l
    else:
        pos_by_session = {s: pos for pos, s in enumerate(idx_list)}
        for lag in range(1, max_lag + 1):
            weight = 1.0 - float(lag) / float(max_lag + 1)
            gamma_sum = 0.0
            for i, s_i in enumerate(idx_list):
                j = pos_by_session.get(s_i + lag)
                if j is not None:
                    gamma_sum += float(u[i] * u[j])
            omega += 2.0 * weight * gamma_sum

    var_mean_hac = omega / float(n * n)
    if not math.isfinite(var_mean_hac) or var_mean_hac < -1e-24:
        status = "hac_unavailable"
        se_hac: Optional[float] = None
        t_stat: Optional[float] = None
        p_value: Optional[float] = None
        is_sig = False
    elif var_mean_hac <= 1e-24:
        se_hac = 0.0
        if abs(mean_val) <= _EPS:
            status = "ok"
            t_stat = 0.0
            p_value = 1.0
            is_sig = False
        else:
            status = "hac_unavailable"
            t_stat = None
            p_value = None
            is_sig = False
    else:
        se_hac = float(math.sqrt(var_mean_hac))
        t_stat = float(mean_val / se_hac)
        p_value = float(min(1.0, max(0.0, math.erfc(abs(t_stat) / math.sqrt(2.0)))))
        status = "ok"
        is_sig = bool(p_value < 0.05)

    res = {
        "status": status,
        "n_obs": n,
        "max_lag": max_lag,
        "min_samples_required": min_required,
        "mean": mean_val,
        "std": std_val,
        "se_hac": se_hac,
        "t_stat": t_stat,
        "p_value": p_value,
        "is_statistically_significant": is_sig,
    }
    json.dumps(res, allow_nan=False)
    return res
