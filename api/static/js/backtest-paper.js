/**
 * backtest-paper.js - Strictly Read-Only Client & Chart Helpers for
 * "Backtest Proof & Paper Portfolio" Dashboard Tab.
 *
 * Security & Read-Only Contract:
 * - ONLY executes HTTP GET requests. NEVER sends POST/PUT/DELETE/PATCH.
 * - NEVER hardcodes any API key; optional X-API-Key is read from sessionStorage
 *   or passed directly from the user input state.
 */

const API_KEY_STORAGE_KEY = 'sq_backtest_paper_api_key_v1';
const ACCOUNT_ID_STORAGE_KEY = 'sq_backtest_paper_account_id_v1';
const SAFE_ID_REGEX = /^[a-zA-Z0-9_-]{1,64}$/;

const chartInstances = {
    backtestEquity: null,
    paperEquity: null,
};

const chartPayloads = {
    backtestEquity: null,
    paperEquity: null,
};

function getSessionStorageSafe() {
    try {
        if (typeof window !== 'undefined' && window.sessionStorage) {
            return window.sessionStorage;
        }
    } catch (_) {}
    return null;
}

export function getStoredBacktestPaperApiKey() {
    const ss = getSessionStorageSafe();
    if (!ss) return '';
    try {
        return ss.getItem(API_KEY_STORAGE_KEY) || '';
    } catch (_) {
        return '';
    }
}

export function setStoredBacktestPaperApiKey(key) {
    const ss = getSessionStorageSafe();
    if (!ss) return;
    const clean = typeof key === 'string' ? key.trim() : '';
    try {
        if (clean) {
            ss.setItem(API_KEY_STORAGE_KEY, clean);
        } else {
            ss.removeItem(API_KEY_STORAGE_KEY);
        }
    } catch (_) {}
}

export function clearStoredBacktestPaperApiKey() {
    const ss = getSessionStorageSafe();
    if (!ss) return;
    try {
        ss.removeItem(API_KEY_STORAGE_KEY);
    } catch (_) {}
}

export function getStoredPaperAccountId() {
    const ss = getSessionStorageSafe();
    if (!ss) return 'tw_main';
    try {
        return ss.getItem(ACCOUNT_ID_STORAGE_KEY) || 'tw_main';
    } catch (_) {
        return 'tw_main';
    }
}

export function setStoredPaperAccountId(accountId) {
    const ss = getSessionStorageSafe();
    if (!ss) return;
    const clean = typeof accountId === 'string' ? accountId.trim() : '';
    try {
        if (clean) {
            ss.setItem(ACCOUNT_ID_STORAGE_KEY, clean);
        } else {
            ss.removeItem(ACCOUNT_ID_STORAGE_KEY);
        }
    } catch (_) {}
}

export function isValidSafeId(value) {
    return typeof value === 'string' && SAFE_ID_REGEX.test(value.trim());
}

export function buildReadOnlyHeaders(apiKey = null) {
    const headers = {
        Accept: 'application/json',
    };
    const resolvedKey = (typeof apiKey === 'string' && apiKey.trim())
        ? apiKey.trim()
        : getStoredBacktestPaperApiKey().trim();
    if (resolvedKey) {
        headers['X-API-Key'] = resolvedKey;
    }
    return headers;
}

export function mapHttpStatusMessage(status, fallbackDetail = '', locale = 'zh') {
    const isEn = locale === 'en';
    if (status === 401 || status === 403) {
        return isEn
            ? 'Please enter an authorized API Key to view private backtests and paper accounts.'
            : '請輸入授權 API Key 以檢視私有回測與模擬帳戶';
    }
    if (status === 404) {
        return isEn
            ? 'No backtest runs or paper accounts found yet.'
            : '尚無回測紀錄或模擬帳戶';
    }
    if (status === 422) {
        return isEn
            ? 'Invalid ID or pagination parameters.'
            : '查詢代碼或分頁參數格式不正確';
    }
    if (status === 429) {
        return isEn
            ? 'Rate limit reached. Please wait a moment and try again.'
            : '查詢過於頻繁，請稍候重試';
    }
    if (status === 503) {
        return isEn
            ? 'Database write lock is busy. Please retry shortly.'
            : '資料庫寫入忙線中，請稍候重試';
    }
    if (fallbackDetail) return fallbackDetail;
    return isEn ? `Request failed (HTTP ${status})` : `查詢失敗 (HTTP ${status})`;
}

async function readOnlyGetJson(url, { apiKey = null, signal = null, timeoutMs = 15000 } = {}) {
    const controller = new AbortController();
    let timedOut = false;
    const timer = setTimeout(() => {
        timedOut = true;
        controller.abort();
    }, timeoutMs);

    const onParentAbort = () => {
        controller.abort(signal ? signal.reason : undefined);
    };

    try {
        if (signal) {
            if (signal.aborted) {
                clearTimeout(timer);
                throw signal.reason || new DOMException('Aborted', 'AbortError');
            }
            signal.addEventListener('abort', onParentAbort, { once: true });
        }

        const response = await fetch(url, {
            method: 'GET',
            credentials: 'same-origin',
            headers: buildReadOnlyHeaders(apiKey),
            signal: controller.signal,
        });
        clearTimeout(timer);

        if (!response.ok) {
            let detail = '';
            try {
                const errPayload = await response.json();
                if (errPayload && errPayload.detail) {
                    detail = typeof errPayload.detail === 'string'
                        ? errPayload.detail
                        : JSON.stringify(errPayload.detail);
                }
            } catch (_) {}

            const err = new Error(mapHttpStatusMessage(response.status, detail));
            err.status = response.status;
            err.detail = detail;
            throw err;
        }

        return await response.json();
    } catch (err) {
        clearTimeout(timer);
        if (err && err.name === 'AbortError' && timedOut) {
            const timeoutErr = new Error(`請求逾時 (${timeoutMs}ms)`);
            timeoutErr.status = 408;
            throw timeoutErr;
        }
        throw err;
    } finally {
        if (signal) {
            try {
                signal.removeEventListener('abort', onParentAbort);
            } catch (_) {}
        }
    }
}

export async function fetchBacktestRuns({
    limit = 20,
    offset = 0,
    market = '',
    runType = '',
    apiKey = null,
    signal = null,
} = {}) {
    const safeLimit = Math.max(1, Math.min(100, Number(limit) || 20));
    const safeOffset = Math.max(0, Number(offset) || 0);
    const params = new URLSearchParams({
        limit: String(safeLimit),
        offset: String(safeOffset),
    });
    if (market && market !== 'ALL') {
        params.set('market', String(market).trim());
    }
    if (runType && runType !== 'ALL') {
        params.set('run_type', String(runType).trim());
    }
    return await readOnlyGetJson(`/api/v1/backtest/runs?${params.toString()}`, { apiKey, signal });
}

export async function fetchBacktestRunDetail(runId, { apiKey = null, signal = null } = {}) {
    const cleanId = String(runId || '').trim();
    if (!isValidSafeId(cleanId)) {
        const err = new Error(mapHttpStatusMessage(422));
        err.status = 422;
        throw err;
    }
    return await readOnlyGetJson(`/api/v1/backtest/runs/${encodeURIComponent(cleanId)}`, { apiKey, signal });
}

export async function fetchPaperAccountSummary(accountId, { apiKey = null, signal = null } = {}) {
    const cleanId = String(accountId || '').trim();
    if (!isValidSafeId(cleanId)) {
        const err = new Error(mapHttpStatusMessage(422));
        err.status = 422;
        throw err;
    }
    return await readOnlyGetJson(`/api/v1/paper/accounts/${encodeURIComponent(cleanId)}/summary`, { apiKey, signal });
}

export async function fetchPaperAccountTrades(accountId, {
    limit = 25,
    offset = 0,
    apiKey = null,
    signal = null,
} = {}) {
    const cleanId = String(accountId || '').trim();
    if (!isValidSafeId(cleanId)) {
        const err = new Error(mapHttpStatusMessage(422));
        err.status = 422;
        throw err;
    }
    const safeLimit = Math.max(1, Math.min(200, Number(limit) || 25));
    const safeOffset = Math.max(0, Number(offset) || 0);
    const params = new URLSearchParams({
        limit: String(safeLimit),
        offset: String(safeOffset),
    });
    return await readOnlyGetJson(
        `/api/v1/paper/accounts/${encodeURIComponent(cleanId)}/trades?${params.toString()}`,
        { apiKey, signal }
    );
}

export async function fetchPaperAccountEquityCurve(accountId, { apiKey = null, signal = null } = {}) {
    const cleanId = String(accountId || '').trim();
    if (!isValidSafeId(cleanId)) {
        const err = new Error(mapHttpStatusMessage(422));
        err.status = 422;
        throw err;
    }
    return await readOnlyGetJson(`/api/v1/paper/accounts/${encodeURIComponent(cleanId)}/equity-curve`, {
        apiKey,
        signal,
    });
}

// ==================== Null-Safe Formatting Utilities ====================

export function isFiniteNumber(value) {
    if (value === null || value === undefined || typeof value === 'boolean' || value === '') {
        return false;
    }
    const n = Number(value);
    return Number.isFinite(n);
}

export function formatPct(value, decimals = 2, naLabel = 'N/A (資料不足)', signed = false) {
    if (!isFiniteNumber(value)) return naLabel;
    const pct = Number(value) * 100;
    const prefix = signed && pct > 0 ? '+' : '';
    return `${prefix}${pct.toFixed(decimals)}%`;
}

export function formatRatio(value, decimals = 2, naLabel = 'N/A (資料不足)') {
    if (!isFiniteNumber(value)) return naLabel;
    return Number(value).toFixed(decimals);
}

export function formatPValue(value, naLabel = 'N/A (資料不足)') {
    if (!isFiniteNumber(value)) return naLabel;
    const p = Number(value);
    if (p < 0.0001) return '< 0.0001';
    return p.toFixed(4);
}

export function formatInteger(value, naLabel = 'N/A (資料不足)') {
    if (!isFiniteNumber(value)) return naLabel;
    return Math.round(Number(value)).toLocaleString();
}

export function formatFilledQuantity(value, naLabel = 'N/A') {
    if (!isFiniteNumber(value)) return naLabel;
    return Math.round(Number(value)).toLocaleString();
}

export function formatCurrency(value, currency = 'TWD', naLabel = 'N/A (資料不足)') {
    if (!isFiniteNumber(value)) return naLabel;
    const n = Number(value);
    const ccy = String(currency || 'TWD').toUpperCase();
    const decimals = ccy === 'TWD' || ccy === 'JPY' ? 0 : 2;
    return `${ccy} ${n.toLocaleString(undefined, {
        minimumFractionDigits: decimals,
        maximumFractionDigits: decimals,
    })}`;
}

export function formatShortSha(sha, len = 12) {
    if (!sha || typeof sha !== 'string') return 'N/A';
    const clean = sha.trim();
    if (clean.length <= len) return clean;
    return `${clean.slice(0, len)}…`;
}

// ==================== Payload Normalizers ====================

function parseMaybeJson(val, fallback = null) {
    if (val === null || val === undefined) return fallback;
    if (typeof val === 'object') return val;
    if (typeof val === 'string') {
        try {
            return JSON.parse(val);
        } catch (_) {
            return fallback;
        }
    }
    return fallback;
}

export function normalizeBacktestRunsList(payload) {
    const rawList = Array.isArray(payload)
        ? payload
        : (payload?.runs || payload?.items || payload?.data || []);
    const total = isFiniteNumber(payload?.total) ? Number(payload.total) : rawList.length;

    const runs = (Array.isArray(rawList) ? rawList : []).map((r) => {
        const summary = parseMaybeJson(r.summary ?? r.summary_json, {}) || {};
        const flags = r.anti_cheating_flags || {};
        return {
            run_id: r.run_id || '',
            parent_run_id: r.parent_run_id || null,
            sweep_id: r.sweep_id || null,
            fold_id: r.fold_id || null,
            trial_id: r.trial_id || null,
            market: r.market || summary.market || 'TW',
            currency: r.currency || summary.currency || (r.market === 'US' ? 'USD' : 'TWD'),
            strategy_name: r.strategy_name || summary.strategy_name || 'Unknown Strategy',
            run_type: r.run_type || 'single',
            report_tier: r.report_tier || 'exploratory_survivorship_biased_replay',
            status: r.status || summary.status || 'completed',
            start_date: r.start_date || summary.start_date || null,
            end_date: r.end_date || summary.end_date || null,
            created_at: r.created_at || null,
            no_pretraining_contamination: Boolean(
                r.no_pretraining_contamination ?? flags.no_pretraining_contamination
            ),
            no_oos_parameter_selection: Boolean(
                r.no_oos_parameter_selection ?? flags.no_oos_parameter_selection
            ),
            no_survivorship_bias: Boolean(
                r.no_survivorship_bias ?? flags.no_survivorship_bias
            ),
            no_lookahead_verified: Boolean(
                r.no_lookahead_verified ?? flags.no_lookahead_verified
            ),
            sharpe_annualized: isFiniteNumber(r.sharpe_annualized ?? summary.sharpe_annualized)
                ? Number(r.sharpe_annualized ?? summary.sharpe_annualized)
                : null,
            capm_alpha_annualized: isFiniteNumber(r.capm_alpha_annualized ?? summary.capm_alpha_annualized)
                ? Number(r.capm_alpha_annualized ?? summary.capm_alpha_annualized)
                : null,
            max_drawdown: isFiniteNumber(r.max_drawdown ?? summary.max_drawdown)
                ? Number(r.max_drawdown ?? summary.max_drawdown)
                : null,
        };
    });

    return {
        runs,
        total,
        limit: isFiniteNumber(payload?.limit) ? Number(payload.limit) : runs.length,
        offset: isFiniteNumber(payload?.offset) ? Number(payload.offset) : 0,
    };
}

export function rebaseSeriesTo100(series) {
    if (!Array.isArray(series) || series.length === 0) return [];
    let base = null;
    for (const val of series) {
        if (isFiniteNumber(val) && Number(val) > 0) {
            base = Number(val);
            break;
        }
    }
    if (base === null || base <= 0) {
        return series.map(v => (isFiniteNumber(v) ? Number(v) : null));
    }
    return series.map(v => (isFiniteNumber(v) ? (Number(v) / base) * 100.0 : null));
}

export function normalizeEquityCurveSeries(rawCurve, defaultBenchmarkSymbol = '0050.TW') {
    const parsed = parseMaybeJson(rawCurve, null);
    if (!parsed) {
        return { dates: [], strategyNav: [], benchmarkNav: [], benchmarkLabel: defaultBenchmarkSymbol };
    }

    if (Array.isArray(parsed)) {
        const dates = [];
        const rawStrategyNav = [];
        const rawBenchmarkNav = [];
        let benchLabel = defaultBenchmarkSymbol;

        for (const pt of parsed) {
            if (!pt || typeof pt !== 'object') continue;
            const d = pt.date || pt.session || pt.timestamp || '';
            if (!d) continue;
            dates.push(String(d).slice(0, 10));
            const sVal = pt.strategy_nav ?? pt.nav ?? pt.equity ?? pt.portfolio_nav ?? pt.portfolio_value;
            const bVal = pt.benchmark_nav ?? pt.benchmark_equity ?? pt.benchmark ?? pt.benchmark_value;
            rawStrategyNav.push(isFiniteNumber(sVal) ? Number(sVal) : null);
            rawBenchmarkNav.push(isFiniteNumber(bVal) ? Number(bVal) : null);
            if (pt.benchmark_symbol) benchLabel = String(pt.benchmark_symbol);
        }
        return {
            dates,
            strategyNav: rebaseSeriesTo100(rawStrategyNav),
            benchmarkNav: rebaseSeriesTo100(rawBenchmarkNav),
            benchmarkLabel: benchLabel,
        };
    }

    const dates = Array.isArray(parsed.dates)
        ? parsed.dates.map(d => String(d).slice(0, 10))
        : (Array.isArray(parsed.sessions) ? parsed.sessions.map(d => String(d).slice(0, 10)) : []);
    const rawStrat = parsed.strategy_nav || parsed.nav || parsed.equity || parsed.portfolio_nav || [];
    const rawBench = parsed.benchmark_nav || parsed.benchmark_equity || parsed.benchmark || [];
    const strategyNav = rebaseSeriesTo100(rawStrat.map(v => (isFiniteNumber(v) ? Number(v) : null)));
    const benchmarkNav = rebaseSeriesTo100(rawBench.map(v => (isFiniteNumber(v) ? Number(v) : null)));

    return {
        dates,
        strategyNav,
        benchmarkNav,
        benchmarkLabel: parsed.benchmark_symbol || defaultBenchmarkSymbol,
    };
}

export function normalizeBacktestRunDetail(payload) {
    if (!payload || typeof payload !== 'object') return null;
    const raw = payload.run && typeof payload.run === 'object' ? payload.run : payload;
    const summary = parseMaybeJson(
        payload.summary ?? raw.summary ?? raw.summary_json ?? payload.metrics ?? raw.metrics ?? payload.four_pillar_metrics ?? raw.four_pillar_metrics,
        {}
    ) || {};
    const configObj = parseMaybeJson(payload.config ?? raw.config ?? raw.config_json, {}) || {};
    const flagsObj = raw.anti_cheating_flags || payload.anti_cheating_flags || summary.anti_cheating_flags || {};

    const market = raw.market || summary.market || configObj.market || 'TW';
    const defaultBenchmark = market === 'US' ? 'SPY' : '0050.TW';

    const mergedMetrics = {
        ...summary,
        sample_count: summary.sample_count ?? raw.sample_count ?? null,
        annualization_sessions: summary.annualization_sessions ?? 252,
        risk_free_basis: raw.risk_free_basis ?? summary.risk_free_basis ?? null,
        capacity_basis: raw.capacity_basis ?? summary.capacity_basis ?? null,
        benchmark_symbol: summary.benchmark_symbol ?? raw.benchmark_symbol ?? defaultBenchmark,
        benchmark_unavailable: Boolean(summary.benchmark_unavailable ?? raw.benchmark_unavailable ?? (summary.benchmark_status && summary.benchmark_status !== 'ok')),
        benchmark_status: summary.benchmark_status ?? null,
        total_return: summary.total_return ?? null,
        cagr: summary.cagr ?? null,
        benchmark_return: summary.benchmark_return ?? null,
        excess_return: summary.excess_return ?? null,
        capm_alpha_annualized: summary.capm_alpha_annualized ?? null,
        capm_alpha_compounded: summary.capm_alpha_compounded ?? null,
        beta: summary.beta ?? null,
        alpha_t_stat_hac: summary.alpha_t_stat_hac ?? null,
        alpha_p_value_hac: summary.alpha_p_value_hac ?? null,
        hac_lags_used: summary.hac_lags_used ?? null,
        information_ratio: summary.information_ratio ?? null,
        sharpe_annualized: summary.sharpe_annualized ?? null,
        sharpe_ci_low: summary.sharpe_ci_low ?? null,
        sharpe_ci_high: summary.sharpe_ci_high ?? null,
        sortino_annualized: summary.sortino_annualized ?? null,
        sortino_status: summary.sortino_status ?? null,
        p_value_return_one_sided_rademacher:
            summary.p_value_return_one_sided_rademacher ?? summary.p_value_return ?? null,
        p_value_return: summary.p_value_return ?? summary.p_value_return_one_sided_rademacher ?? null,
        max_drawdown: summary.max_drawdown ?? null,
        calmar_ratio: summary.calmar_ratio ?? null,
        max_underwater_sessions: summary.max_underwater_sessions ?? null,
        max_underwater_is_right_censored: Boolean(summary.max_underwater_is_right_censored),
        is_statistically_significant: Boolean(summary.is_statistically_significant),
        trials_tested: raw.trials_tested ?? summary.trials_tested ?? 1,
        multiple_testing: summary.multiple_testing || raw.multiple_testing || null,
    };

    const rawSegments = Array.isArray(raw.segments)
        ? raw.segments
        : (Array.isArray(payload.segments) ? payload.segments : []);
    const segments = rawSegments.map((seg) => {
        const segSummary = parseMaybeJson(seg.summary ?? seg.summary_json, {}) || {};
        return {
            segment_name: seg.segment_name || 'segment',
            start_date: seg.start_date || segSummary.start_date || null,
            end_date: seg.end_date || segSummary.end_date || null,
            pretraining_contaminated: Boolean(seg.pretraining_contaminated),
            signal_coverage_ratio: isFiniteNumber(seg.signal_coverage_ratio ?? segSummary.signal_coverage_ratio)
                ? Number(seg.signal_coverage_ratio ?? segSummary.signal_coverage_ratio)
                : null,
            total_return: segSummary.total_return ?? null,
            capm_alpha_annualized: segSummary.capm_alpha_annualized ?? null,
            sharpe_annualized: segSummary.sharpe_annualized ?? null,
            max_drawdown: segSummary.max_drawdown ?? null,
            sample_count: segSummary.sample_count ?? null,
        };
    });

    const rawCapacity = parseMaybeJson(
        raw.capacity_sweep ?? summary.capacity_sweep ?? payload.capacity_sweep,
        []
    );
    const capacitySweep = Array.isArray(rawCapacity) ? rawCapacity : [];

    const rawArena = parseMaybeJson(
        raw.arena_comparison ?? summary.arena_comparison ?? raw.arena ?? summary.arena ?? payload.arena_comparison,
        []
    );
    const arenaComparison = Array.isArray(rawArena)
        ? rawArena.map((row) => ({
            strategy_name: row.strategy_name || row.model_name || row.name || 'Unknown',
            segment_label: row.segment_name || row.segment_type || (row.pretraining_contaminated ? 'contaminated' : 'clean_oos'),
            pretraining_contaminated: Boolean(row.pretraining_contaminated),
            common_window_start: row.common_window_start || row.start_date || null,
            common_window_end: row.common_window_end || row.end_date || null,
            signal_coverage_ratio: isFiniteNumber(row.signal_coverage_ratio) ? Number(row.signal_coverage_ratio) : null,
            total_return: row.total_return ?? row.net_return ?? null,
            capm_alpha_annualized: row.capm_alpha_annualized ?? row.alpha ?? null,
            sharpe_annualized: row.sharpe_annualized ?? row.sharpe ?? null,
            max_drawdown: row.max_drawdown ?? null,
            clean_oos_winner_eligible: row.clean_oos_winner_eligible !== undefined
                ? Boolean(row.clean_oos_winner_eligible)
                : !Boolean(row.pretraining_contaminated),
        }))
        : [];

    const rawCurve = raw.equity_curve ?? raw.equity_curve_json ?? payload.equity_curve ?? summary.equity_curve;
    const equityCurve = normalizeEquityCurveSeries(rawCurve, mergedMetrics.benchmark_symbol);

    return {
        run_id: raw.run_id || '',
        parent_run_id: raw.parent_run_id || null,
        sweep_id: raw.sweep_id || null,
        fold_id: raw.fold_id || null,
        trial_id: raw.trial_id || null,
        market,
        currency: raw.currency || summary.currency || (market === 'US' ? 'USD' : 'TWD'),
        strategy_name: raw.strategy_name || summary.strategy_name || 'Unknown Strategy',
        run_type: raw.run_type || 'single',
        report_tier: raw.report_tier || 'exploratory_survivorship_biased_replay',
        status: raw.status || summary.status || 'completed',
        vintage_id: raw.vintage_id || null,
        data_snapshot_sha256: raw.data_snapshot_sha256 || null,
        code_version: raw.code_version || null,
        cost_schedule_version: raw.cost_schedule_version || null,
        config_sha256: raw.config_sha256 || null,
        start_date: raw.start_date || summary.start_date || (equityCurve.dates[0] || null),
        end_date: raw.end_date || summary.end_date || (equityCurve.dates[equityCurve.dates.length - 1] || null),
        created_at: raw.created_at || null,
        flags: {
            no_pretraining_contamination: Boolean(
                raw.no_pretraining_contamination ?? flagsObj.no_pretraining_contamination
            ),
            no_oos_parameter_selection: Boolean(
                raw.no_oos_parameter_selection ?? flagsObj.no_oos_parameter_selection
            ),
            no_survivorship_bias: Boolean(
                raw.no_survivorship_bias ?? flagsObj.no_survivorship_bias
            ),
            no_lookahead_verified: Boolean(
                raw.no_lookahead_verified ?? flagsObj.no_lookahead_verified
            ),
        },
        metrics: mergedMetrics,
        equityCurve,
        capacitySweep,
        arenaComparison,
        segments,
    };
}

export function normalizePaperSummary(payload) {
    if (!payload || typeof payload !== 'object') return null;
    const raw = payload.account && typeof payload.account === 'object' ? payload.account : payload;
    const binding = raw.binding || payload.binding || {};
    const rawRiskState = raw.risk_state !== undefined
        ? raw.risk_state
        : (raw.account_risk_state !== undefined ? raw.account_risk_state : payload.account_risk_state);
    const hasExplicitKillSwitch =
        (raw.kill_switch_active !== undefined && raw.kill_switch_active !== null) ||
        (rawRiskState && typeof rawRiskState === 'object' &&
            rawRiskState.kill_switch_active !== undefined && rawRiskState.kill_switch_active !== null);
    const riskState = (rawRiskState && typeof rawRiskState === 'object') ? rawRiskState : null;

    let rawPositions = raw.positions ?? payload.positions ?? [];
    if (rawPositions && !Array.isArray(rawPositions) && typeof rawPositions === 'object') {
        rawPositions = Object.entries(rawPositions).map(([ticker, pos]) => ({
            ticker,
            ...(pos || {}),
        }));
    }

    const positions = (Array.isArray(rawPositions) ? rawPositions : []).map((pos) => {
        const qty = isFiniteNumber(pos.quantity) ? Number(pos.quantity) : 0;
        const totalCost = isFiniteNumber(pos.total_cost) ? Number(pos.total_cost) : null;
        const avgCost = isFiniteNumber(pos.avg_cost)
            ? Number(pos.avg_cost)
            : (totalCost !== null && qty > 0 ? totalCost / qty : null);
        const lastPrice = isFiniteNumber(pos.last_price ?? pos.price) ? Number(pos.last_price ?? pos.price) : null;
        const marketValue = isFiniteNumber(pos.market_value)
            ? Number(pos.market_value)
            : (lastPrice !== null ? qty * lastPrice : null);
        const unrealizedPnl = isFiniteNumber(pos.unrealized_pnl)
            ? Number(pos.unrealized_pnl)
            : (marketValue !== null && totalCost !== null ? marketValue - totalCost : null);

        return {
            ticker: pos.ticker || '',
            quantity: qty,
            total_cost: totalCost,
            avg_cost: avgCost,
            last_price: lastPrice,
            market_value: marketValue,
            unrealized_pnl: unrealizedPnl,
            realized_pnl: isFiniteNumber(pos.realized_pnl) ? Number(pos.realized_pnl) : null,
            entry_session: pos.entry_session || null,
            holding_sessions: isFiniteNumber(pos.holding_sessions) ? Number(pos.holding_sessions) : null,
            peak_adj_close: isFiniteNumber(pos.peak_adj_close) ? Number(pos.peak_adj_close) : null,
            atr_value: isFiniteNumber(pos.atr_value) ? Number(pos.atr_value) : null,
            pending_mandatory_exit: Boolean(pos.pending_mandatory_exit),
        };
    });

    const cash = isFiniteNumber(raw.cash) ? Number(raw.cash) : null;
    const initialCash = isFiniteNumber(raw.initial_cash) ? Number(raw.initial_cash) : null;
    const computedPositionsVal = positions.reduce((acc, p) => acc + (p.market_value || 0), 0);
    const positionsValue = isFiniteNumber(raw.positions_market_value ?? raw.positions_value ?? raw.market_value)
        ? Number(raw.positions_market_value ?? raw.positions_value ?? raw.market_value)
        : (positions.length === 0 ? 0 : (positions.some(p => p.market_value !== null) ? computedPositionsVal : null));
    const totalEquity = isFiniteNumber(raw.total_equity ?? raw.equity)
        ? Number(raw.total_equity ?? raw.equity)
        : (cash !== null && positionsValue !== null ? cash + positionsValue : null);
    const totalReturn = isFiniteNumber(raw.total_return)
        ? Number(raw.total_return)
        : (totalEquity !== null && initialCash !== null && initialCash > 0
            ? (totalEquity - initialCash) / initialCash
            : null);

    return {
        account_id: raw.account_id || '',
        market: raw.market || binding.market || 'TW',
        currency: raw.currency || binding.currency || (raw.market === 'US' ? 'USD' : 'TWD'),
        simulated: raw.simulated !== undefined ? Boolean(raw.simulated) : true,
        strategy_name: raw.strategy_name || binding.strategy_name || null,
        source_run_id: raw.source_run_id || binding.source_run_id || null,
        config_sha256: raw.config_sha256 || binding.config_sha256 || null,
        hash_verified: raw.hash_verified !== undefined
            ? Boolean(raw.hash_verified)
            : (binding.hash_verified !== undefined ? Boolean(binding.hash_verified) : null),
        initial_cash: initialCash,
        cash,
        positions_value: positionsValue,
        total_equity: totalEquity,
        total_return: totalReturn,
        realized_pnl: isFiniteNumber(raw.realized_pnl) ? Number(raw.realized_pnl) : null,
        unrealized_pnl: isFiniteNumber(raw.unrealized_pnl) ? Number(raw.unrealized_pnl) : null,
        peak_equity: isFiniteNumber(raw.peak_equity ?? riskState?.peak_equity)
            ? Number(raw.peak_equity ?? riskState?.peak_equity)
            : null,
        drawdown: isFiniteNumber(raw.drawdown) ? Number(raw.drawdown) : null,
        max_drawdown: isFiniteNumber(raw.max_drawdown) ? Number(raw.max_drawdown) : null,
        risk_state_available: Boolean(riskState || hasExplicitKillSwitch),
        kill_switch_active: hasExplicitKillSwitch
            ? Boolean(raw.kill_switch_active ?? riskState?.kill_switch_active)
            : null,
        trigger_reason: raw.trigger_reason ?? riskState?.trigger_reason ?? null,
        triggered_at: raw.triggered_at ?? riskState?.triggered_at ?? null,
        cooldown_until_session: raw.cooldown_until_session ?? riskState?.cooldown_until_session ?? null,
        positions,
    };
}

export function normalizePaperTrades(payload) {
    const rawItems = Array.isArray(payload)
        ? payload
        : (payload?.trades || payload?.items || payload?.orders || []);
    const total = isFiniteNumber(payload?.total) ? Number(payload.total) : rawItems.length;
    const limit = isFiniteNumber(payload?.limit) ? Number(payload.limit) : 25;
    const offset = isFiniteNumber(payload?.offset) ? Number(payload.offset) : 0;

    const trades = (Array.isArray(rawItems) ? rawItems : []).map((t) => ({
        order_id: t.order_id || '',
        decision_session: t.decision_session || t.session || t.date || null,
        ticker: t.ticker || '',
        side: String(t.side || '').toLowerCase(),
        quantity: isFiniteNumber(t.quantity) ? Number(t.quantity) : null,
        filled_quantity: isFiniteNumber(t.filled_quantity) ? Number(t.filled_quantity) : null,
        fill_price: isFiniteNumber(t.fill_price ?? t.price) ? Number(t.fill_price ?? t.price) : null,
        commission: isFiniteNumber(t.commission) ? Number(t.commission) : null,
        tax: isFiniteNumber(t.tax) ? Number(t.tax) : null,
        status: t.status || 'filled',
        signal_id: t.signal_id || null,
        capacity_basis: t.capacity_basis || t.fill?.capacity_basis || t.risk_decision?.capacity_basis || null,
    }));

    return { trades, total, limit, offset };
}

export function normalizePaperEquityCurve(payload) {
    const rawPoints = Array.isArray(payload)
        ? payload
        : (payload?.equity_curve || payload?.snapshots || payload?.items || []);
    const dates = [];
    const equity = [];
    const cash = [];
    const drawdown = [];
    const staleFlags = [];

    for (const pt of (Array.isArray(rawPoints) ? rawPoints : [])) {
        if (!pt || typeof pt !== 'object') continue;
        const d = pt.session || pt.date || '';
        if (!d) continue;
        dates.push(String(d).slice(0, 10));
        equity.push(isFiniteNumber(pt.equity ?? pt.total_equity) ? Number(pt.equity ?? pt.total_equity) : null);
        cash.push(isFiniteNumber(pt.cash) ? Number(pt.cash) : null);
        drawdown.push(isFiniteNumber(pt.drawdown) ? Number(pt.drawdown) : null);
        staleFlags.push(Boolean(pt.stale));
    }

    return { dates, equity, cash, drawdown, staleFlags };
}

// ==================== Chart.js Lifecycle & Rendering ====================

function getChartThemeTokens(isDark) {
    return {
        gridColor: isDark ? 'rgba(255, 255, 255, 0.08)' : 'rgba(43, 37, 26, 0.10)',
        textColor: isDark ? '#9CA3AF' : '#5C5038',
        tooltipBg: isDark ? '#0D0E11' : '#FFFDF7',
        tooltipTitle: isDark ? '#F9FAFB' : '#2B251A',
        tooltipBody: isDark ? '#E5E7EB' : '#3D3424',
        tooltipBorder: isDark ? '#374151' : '#DDC58B',
        strategyLine: isDark ? '#FFB010' : '#9A3412',
        strategyFill: isDark ? 'rgba(255, 176, 16, 0.10)' : 'rgba(255, 176, 16, 0.14)',
        benchmarkLine: isDark ? '#60A5FA' : '#17324D',
        paperLine: isDark ? '#24D97A' : '#065F46',
        paperFill: isDark ? 'rgba(36, 217, 122, 0.10)' : 'rgba(6, 95, 70, 0.08)',
    };
}

export function destroyBacktestPaperChart(key) {
    if (chartInstances[key]) {
        try {
            chartInstances[key].destroy();
        } catch (_) {}
        chartInstances[key] = null;
    }
}

export function destroyBacktestPaperCharts() {
    destroyBacktestPaperChart('backtestEquity');
    destroyBacktestPaperChart('paperEquity');
}

export function renderBacktestEquityChart(canvasOrId, curveData, isDark, locale = 'zh') {
    if (typeof Chart === 'undefined') return null;
    const el = typeof canvasOrId === 'string' ? document.getElementById(canvasOrId) : canvasOrId;
    if (!el || !curveData || !Array.isArray(curveData.dates) || curveData.dates.length === 0) {
        destroyBacktestPaperChart('backtestEquity');
        return null;
    }

    chartPayloads.backtestEquity = { el, curveData, locale };
    destroyBacktestPaperChart('backtestEquity');

    const theme = getChartThemeTokens(isDark);
    const isEn = locale === 'en';
    const strategySeries = rebaseSeriesTo100(curveData.strategyNav || []);
    const benchmarkSeries = rebaseSeriesTo100(curveData.benchmarkNav || []);
    const hasBenchmark = benchmarkSeries.some(v => v !== null);

    const datasets = [
        {
            label: isEn ? 'Strategy NAV (Base=100)' : '策略淨值指數 (Base=100)',
            data: strategySeries,
            borderColor: theme.strategyLine,
            backgroundColor: theme.strategyFill,
            borderWidth: 2.5,
            fill: true,
            tension: 0.2,
            pointRadius: curveData.dates.length > 90 ? 0 : 2,
            pointHoverRadius: 5,
            spanGaps: true,
        },
    ];

    if (hasBenchmark) {
        datasets.push({
            label: isEn
                ? `Benchmark (${curveData.benchmarkLabel || 'Benchmark'}, Base=100)`
                : `大盤基準 (${curveData.benchmarkLabel || 'Benchmark'}, Base=100)`,
            data: benchmarkSeries,
            borderColor: theme.benchmarkLine,
            backgroundColor: 'transparent',
            borderWidth: 2,
            borderDash: [5, 4],
            fill: false,
            tension: 0.2,
            pointRadius: curveData.dates.length > 90 ? 0 : 2,
            pointHoverRadius: 4,
            spanGaps: true,
        });
    }

    const chart = new Chart(el, {
        type: 'line',
        data: {
            labels: curveData.dates,
            datasets,
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: 'index', intersect: false },
            plugins: {
                legend: {
                    display: true,
                    position: 'bottom',
                    labels: {
                        color: theme.textColor,
                        boxWidth: 12,
                        font: { family: 'Noto Sans TC', size: 12 },
                    },
                },
                tooltip: {
                    backgroundColor: theme.tooltipBg,
                    titleColor: theme.tooltipTitle,
                    bodyColor: theme.tooltipBody,
                    borderColor: theme.tooltipBorder,
                    borderWidth: 1,
                    padding: 10,
                    titleFont: { family: 'JetBrains Mono', weight: 'bold' },
                    bodyFont: { family: 'JetBrains Mono' },
                    callbacks: {
                        label(ctx) {
                            const val = ctx.parsed.y;
                            if (val === null || val === undefined || !Number.isFinite(val)) {
                                return ` ${ctx.dataset.label}: N/A`;
                            }
                            return ` ${ctx.dataset.label}: ${val.toLocaleString(undefined, { maximumFractionDigits: 4 })}`;
                        },
                    },
                },
            },
            scales: {
                x: {
                    grid: { color: theme.gridColor },
                    ticks: {
                        color: theme.textColor,
                        font: { family: 'JetBrains Mono', size: 11 },
                        maxTicksLimit: 8,
                    },
                },
                y: {
                    grid: { color: theme.gridColor },
                    ticks: {
                        color: theme.textColor,
                        font: { family: 'JetBrains Mono', size: 11 },
                        callback: (v) => Number(v).toLocaleString(undefined, { maximumFractionDigits: 2 }),
                    },
                },
            },
        },
    });

    chartInstances.backtestEquity = chart;
    return chart;
}

export function renderPaperEquityChart(canvasOrId, curveData, currency = 'TWD', isDark, locale = 'zh') {
    if (typeof Chart === 'undefined') return null;
    const el = typeof canvasOrId === 'string' ? document.getElementById(canvasOrId) : canvasOrId;
    if (!el || !curveData || !Array.isArray(curveData.dates) || curveData.dates.length === 0) {
        destroyBacktestPaperChart('paperEquity');
        return null;
    }

    chartPayloads.paperEquity = { el, curveData, currency, locale };
    destroyBacktestPaperChart('paperEquity');

    const theme = getChartThemeTokens(isDark);
    const isEn = locale === 'en';
    const ccy = String(currency || 'TWD').toUpperCase();

    const chart = new Chart(el, {
        type: 'line',
        data: {
            labels: curveData.dates,
            datasets: [
                {
                    label: isEn ? `Simulated Equity (${ccy})` : `模擬帳戶總淨值 (${ccy})`,
                    data: curveData.equity,
                    borderColor: theme.paperLine,
                    backgroundColor: theme.paperFill,
                    borderWidth: 2.5,
                    fill: true,
                    tension: 0.2,
                    pointRadius: curveData.dates.length > 60 ? 0 : 3,
                    pointHoverRadius: 5,
                    spanGaps: true,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: 'index', intersect: false },
            plugins: {
                legend: {
                    display: true,
                    position: 'bottom',
                    labels: {
                        color: theme.textColor,
                        boxWidth: 12,
                        font: { family: 'Noto Sans TC', size: 12 },
                    },
                },
                tooltip: {
                    backgroundColor: theme.tooltipBg,
                    titleColor: theme.tooltipTitle,
                    bodyColor: theme.tooltipBody,
                    borderColor: theme.tooltipBorder,
                    borderWidth: 1,
                    padding: 10,
                    titleFont: { family: 'JetBrains Mono', weight: 'bold' },
                    bodyFont: { family: 'JetBrains Mono' },
                    callbacks: {
                        label(ctx) {
                            const val = ctx.parsed.y;
                            if (val === null || val === undefined || !Number.isFinite(val)) {
                                return ` ${ctx.dataset.label}: N/A`;
                            }
                            const isStale = curveData.staleFlags?.[ctx.dataIndex];
                            const staleTag = isStale ? (isEn ? ' [STALE]' : ' [待補價]') : '';
                            return ` ${ctx.dataset.label}: ${formatCurrency(val, ccy)}${staleTag}`;
                        },
                    },
                },
            },
            scales: {
                x: {
                    grid: { color: theme.gridColor },
                    ticks: {
                        color: theme.textColor,
                        font: { family: 'JetBrains Mono', size: 11 },
                        maxTicksLimit: 8,
                    },
                },
                y: {
                    grid: { color: theme.gridColor },
                    ticks: {
                        color: theme.textColor,
                        font: { family: 'JetBrains Mono', size: 11 },
                        callback: (v) => Number(v).toLocaleString(),
                    },
                },
            },
        },
    });

    chartInstances.paperEquity = chart;
    return chart;
}

export function updateBacktestPaperChartsTheme(isDark) {
    const theme = getChartThemeTokens(isDark);
    for (const [key, chart] of Object.entries(chartInstances)) {
        if (!chart) continue;
        if (chart.options?.scales?.x?.grid) chart.options.scales.x.grid.color = theme.gridColor;
        if (chart.options?.scales?.x?.ticks) chart.options.scales.x.ticks.color = theme.textColor;
        if (chart.options?.scales?.y?.grid) chart.options.scales.y.grid.color = theme.gridColor;
        if (chart.options?.scales?.y?.ticks) chart.options.scales.y.ticks.color = theme.textColor;
        if (chart.options?.plugins?.legend?.labels) chart.options.plugins.legend.labels.color = theme.textColor;
        if (chart.options?.plugins?.tooltip) {
            chart.options.plugins.tooltip.backgroundColor = theme.tooltipBg;
            chart.options.plugins.tooltip.titleColor = theme.tooltipTitle;
            chart.options.plugins.tooltip.bodyColor = theme.tooltipBody;
            chart.options.plugins.tooltip.borderColor = theme.tooltipBorder;
        }
        if (key === 'backtestEquity' && chart.data?.datasets) {
            if (chart.data.datasets[0]) {
                chart.data.datasets[0].borderColor = theme.strategyLine;
                chart.data.datasets[0].backgroundColor = theme.strategyFill;
            }
            if (chart.data.datasets[1]) {
                chart.data.datasets[1].borderColor = theme.benchmarkLine;
            }
        }
        if (key === 'paperEquity' && chart.data?.datasets?.[0]) {
            chart.data.datasets[0].borderColor = theme.paperLine;
            chart.data.datasets[0].backgroundColor = theme.paperFill;
        }
        try {
            chart.update();
        } catch (_) {}
    }
}
