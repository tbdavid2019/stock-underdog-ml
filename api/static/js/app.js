/**
 * app.js - Main Application Controller for 888 Stock Quant Platform
 * Powered by Vue 3, Tailwind CSS, Chart.js & FastAPI
 */

import { ApiClient } from '/static/js/api-client.js';
import { ChartManager } from '/static/js/chart-manager.js';
import { fetchPortfolioRiskXray, fetchOptimizedWeights, formatRiskPercent } from '/static/js/risk-xray.js';
import {
    getStoredBacktestPaperApiKey,
    setStoredBacktestPaperApiKey,
    clearStoredBacktestPaperApiKey,
    getStoredPaperAccountId,
    setStoredPaperAccountId,
    fetchBacktestRuns,
    fetchBacktestRunDetail,
    fetchPaperAccountSummary,
    fetchPaperAccountTrades,
    fetchPaperAccountEquityCurve,
    normalizeBacktestRunsList,
    normalizeBacktestRunDetail,
    normalizePaperSummary,
    normalizePaperTrades,
    normalizePaperEquityCurve,
    formatPct as btFormatPct,
    formatRatio as btFormatRatio,
    formatPValue as btFormatPValue,
    formatInteger as btFormatInteger,
    formatFilledQuantity as btFormatFilledQuantity,
    formatCurrency as btFormatCurrency,
    formatShortSha as btFormatShortSha,
    renderBacktestEquityChart,
    renderPaperEquityChart,
    updateBacktestPaperChartsTheme,
    destroyBacktestPaperCharts
} from '/static/js/backtest-paper.js';
import {
    isWebAuthnSupported,
    fetchPasskeyStatus,
    registerPasskeyDevice,
    loginWithPasskey,
    logoutPasskeySession,
    deletePasskeyCredential
} from '/static/js/passkey-auth.js';

const { createApp } = Vue;

const chartManager = new ChartManager();

const I18N_MESSAGES = {
    zh: {
        'nav.dashboard': '操盤看板',
        'nav.institutional': '法人籌碼',
        'nav.history': '個股歷史',
        'nav.industry_chain': '產業圖譜',
        'nav.discovery': '前沿發現',
        'nav.podcast': 'Podcast 雷達',
        'nav.backtest_paper': '回測模擬',
        'nav.alerts': '告警',
        'nav.workspace': '工作區:',
        'macro.risk_control': '大盤風控:',
        'macro.suggested_exposure': '建議曝險:',
        'macro.regime': '美股宏觀環境',
        'macro.vix': 'VIX 恐慌指數',
        'macro.benchmarks': '標普 / 費半均線狀態',
        'macro.tech_cap': '科技股上限:',
        'macro.history_db': '歷史報告資料',
        'macro.tickers': '標的檔數:',
        'macro.records_unit': '筆',
        'macro.tickers_unit': '檔',
        'dashboard.title': '今日量化訊號',
        'dashboard.subtitle': '先看總體大盤風險門檻，再依多維量化策略檢視每日計算出的候選標的與時序預測軌跡。',
        'screener.title': '多維量化自訂篩選器',
        'screener.subtitle': '自主多選模型與因子',
        'screener.view_table': '表格',
        'screener.view_card': '卡片',
        'screener.market': '1. 標的市場:',
        'screener.all_markets': '全部市場',
        'screener.watchlist': '我的自選',
        'screener.risk_xray': '組合風險 X 光',
        'screener.select_all': '全選',
        'screener.clear': '清空',
        'screener.direction': '2. 交易方向:',
        'screener.bullish': '多方看漲',
        'screener.bearish': '空方避險',
        'screener.models': '3. AI 預測模型:',
        'screener.pe': '4. 本益比估值:',
        'screener.potential': '5. 預期潛力空間:',
        'screener.factors': '6. 核心量化因子:',
        'screener.applied': '已套用條件:',
        'screener.reset': '重設條件',
        'table.ticker': '標的 / 名稱',
        'table.market': '市場',
        'table.strategy': '策略模型',
        'table.price': '現價',
        'table.target': '目標價 / 均線',
        'table.potential': '潛力',
        'table.valuation': 'PE / PB',
        'table.tags': '策略標籤',
        'table.actions': '操作',
        'table.detail': '詳情',
        'table.collapse': '收合',
        'modal.search_title': '全域指令與股票搜尋面板',
        'modal.search_placeholder': '搜尋股票代號、中文名稱 (如 2330, 台積電, NVDA, 7203)...',
        'modal.alerts_title': '量化到價告警中心',
        'modal.alerts_subtitle': '監控突破目標價、跌破 P10 支撐、季線均線回測等量化規則',
        'modal.alerts_create_header': '新增價位告警規則',
        'modal.alerts_trigger_push': '觸發後發送即時推播',
        'modal.alerts_ticker': '股票代號',
        'modal.alerts_rule': '觸發條件',
        'modal.alerts_threshold': '門檻價格',
        'modal.alerts_api_key': '管理金鑰 (WATCHLIST_API_KEY)',
        'modal.alerts_create_btn': '建立告警',
        'modal.alerts_creating': '建立中...',
        'modal.alerts_check_now': '立即巡檢測試',
        'modal.alerts_checking': '巡檢中...',
        'modal.risk_xray_title': '投資組合量化風險 X 光健檢',
        'modal.risk_xray_recompute': '重新診斷',
        'modal.risk_xray_computing': '運算中...',
        'modal.calendar_title': '全球跨市場法人說明會暨財報行事曆',
        'sessions.stale': '資料待同步',
        'sessions.offline': '跨市場即時狀態離線',
        'sessions.loading': '市場狀態載入中...',
        'common.close': '關閉',
        'common.refresh': '重新整理',
        'btp.eyebrow_note': '嚴格 Point-in-Time 防作弊稽核 × Newey-West HAC × 模擬盤唯讀觀測',
        'btp.title': '回測證明 & 模擬盤',
        'btp.subtitle': '本分頁嚴格遵守唯讀邊界（僅發起 GET 查詢，無任何開戶、重設資金、觸發調倉或真實下單控制項），以四大統計支柱與四項正交防作弊指標檢驗歷史回測與模擬帳戶。',
        'btp.api_key_label': '私有端點授權金鑰 (X-API-Key，選填・僅暫存於瀏覽器 sessionStorage)',
        'btp.api_key_active': '已設定金鑰 (sessionStorage)',
        'btp.api_key_guest': '訪客模式 (僅公開模擬帳戶)',
        'btp.api_key_placeholder': '輸入授權 API Key 以檢視私有回測與模擬帳戶（關閉分頁即自動清除）',
        'btp.api_key_apply': '套用並查詢',
        'btp.api_key_clear': '清除',
        'btp.passkey_login_btn': '使用 Passkey 登入 (Touch ID / Face ID)',
        'btp.passkey_register_btn': '綁定此裝置 Passkey (免密碼登入)',
        'btp.passkey_active': '已透過 Passkey 登入',
        'btp.passkey_logout': '登出 Passkey',
        'btp.passkey_toggle_key': '輸入／切換管理員 API Key（初次綁定 Passkey 用一次即可）',
        'btp.passkey_label_placeholder': '裝置名稱 (例：MacBook Touch ID)',
        'btp.passkey_devices': '已綁定 Passkey 裝置',
        'btp.passkey_remove': '移除',
        'btp.backtest_section_title': '一、歷史回測統計證明與防作弊稽核',
        'btp.filter_all_markets': '全部市場 (TW / US)',
        'btp.filter_all_types': '全部類型',
        'btp.hint_401': '回測端點採 Fail-Closed 保護，請於上方輸入授權 API Key 後點擊「套用並查詢」。',
        'btp.hint_503': '後端目前正在執行離線寫入，唯讀查詢將於鎖定釋放後恢復。',
        'btp.hint_404_bt': '請確認是否已透過 CLI 執行歷史回測並持久化至 DuckDB，或嘗試切換篩選條件。',
        'btp.retry': '重試查詢',
        'btp.empty_runs': '尚無回測紀錄或模擬帳戶',
        'btp.empty_runs_sub': '目前查詢條件下無可顯示的回測紀錄。',
        'btp.select_run': '選擇檢視回測紀錄 (Run ID / 策略 / 類型 / 報告分級)',
        'btp.prev': '上一頁',
        'btp.next': '下一頁',
        'btp.col_strategy': '策略',
        'btp.col_type': '類型',
        'btp.col_market': '市場',
        'btp.col_range': '區間',
        'btp.col_tier': '誠實分級 (Report Tier)',
        'btp.loading_detail': '載入完整四支柱證明與淨值曲線中...',
        'btp.tier_warning_title': '誠實分級警示：探索性含倖存者偏差重播',
        'btp.tier_warning_body': '本回測採用現存免費歷史名單且缺乏完整歷史下市成分股報酬（no_survivorship_bias = false），長期績效可能存在倖存者高估偏差，僅供研究驗證參考。',
        'btp.flag_pass': '通過',
        'btp.flag_warn': '警示',
        'btp.flag_pretrain_label': '無預訓練污染',
        'btp.flag_pretrain_desc': '僅使用模型預訓練截止日之後的純淨樣本外區段',
        'btp.flag_oos_label': '無樣本外選參',
        'btp.flag_oos_desc': '參數凍結或嚴格於 In-Sample 視窗決定',
        'btp.flag_surv_label': '無倖存者偏差',
        'btp.flag_surv_desc': '涵蓋歷史下市成分股與下市結算報酬',
        'btp.flag_lookahead_label': '嚴格 PIT 防前視',
        'btp.flag_lookahead_desc': '雙軌時間戳與開盤撮合禁止未來資訊洩漏',
        'btp.kpi_alpha': '1. CAPM 年化 Alpha (HAC)',
        'btp.kpi_sharpe': '2. 超額 Sharpe & 顯著性',
        'btp.sig_yes': '顯著',
        'btp.sig_no': '未達顯著',
        'btp.kpi_risk': '3. 最大回撤與水下期間',
        'btp.underwater': '最長水下:',
        'btp.right_censored': '右設限',
        'btp.kpi_basis': '4. 樣本與驗證基準',
        'btp.nav_chart_title': '策略淨值曲線 vs 同幣別大盤基準',
        'btp.nav_chart_sub': '未還原撮合與公司行動單計 NAV 對比含息總報酬基準',
        'btp.bench_na': '基準資料不足，僅繪製策略淨值',
        'btp.no_curve': '此回測紀錄尚無逐日淨值序列',
        'btp.capacity_title': '多資金規模容量壓力掃描 (Capacity Sweep)',
        'btp.capacity_note': '揭露閒置現金權重、訂單與名目受限比例及實測滑價',
        'btp.cap_capital': '初始資金規模',
        'btp.cap_ret': '淨報酬',
        'btp.no_capacity': '此回測未包含多資金容量掃描資料',
        'btp.arena_title': '多策略同台 PK 表 (Arena)',
        'btp.arena_sub': '嚴格區分預訓練污染區段與純淨 OOS 區段，污染段不計入純淨勝者排名',
        'btp.arena_strat': '策略 / 模型',
        'btp.arena_seg': '區段狀態',
        'btp.arena_cov': '訊號覆蓋率',
        'btp.seg_contaminated': '預訓練污染 (排除排名)',
        'btp.seg_clean': '純淨 OOS',
        'btp.no_arena': '此回測未包含多策略同台比較資料',
        'btp.segments_title': '區段級污染稽核表 (Segments Audit)',
        'btp.segments_sub': '依 model_weight_cutoff_date 拆切 contaminated 與 post_cutoff 區段統計',
        'btp.seg_name': '區段',
        'btp.seg_dates': '起迄日',
        'btp.seg_flag': '污染標記',
        'btp.no_segments': '此回測未額外拆切區段紀錄',
        'btp.paper_section_title': '二、模擬盤投資組合與崩潰恢復帳本',
        'btp.paper_section_sub': '唯讀查詢模擬帳戶淨值、持倉風控水位、凍結策略設定指紋與歷史成交明細（不含任何交易下單或重設功能）',
        'btp.account_id_label': '模擬帳戶代碼 (account_id)',
        'btp.load_account': '查詢帳戶',
        'btp.paper_hint_401': '此模擬帳戶未列於公開白名單，請輸入授權 API Key 後重新查詢。',
        'btp.paper_hint_404': '找不到此模擬帳戶，請確認 account_id 是否已建立或切換其他帳戶代碼。',
        'btp.loading_paper': '載入模擬帳戶總覽與交易帳本中...',
        'btp.paper_equity': '總淨值 (Total Equity)',
        'btp.paper_return': '累計報酬:',
        'btp.paper_allocation': '現金與持倉市值',
        'btp.paper_cash': '可用現金:',
        'btp.paper_pos_val': '持倉市值:',
        'btp.paper_pnl': '已實現 / 未實現:',
        'btp.paper_killswitch': '回撤與 Kill-Switch',
        'btp.ks_active': '熔斷觸發中',
        'btp.ks_normal': '風控正常',
        'btp.ks_unknown': '未啟用 / 未知',
        'btp.paper_binding': '凍結策略指紋',
        'btp.hash_ok': 'hash_verified',
        'btp.hash_fail': '指紋不符',
        'btp.paper_curve_title': '模擬帳戶歷史淨值走勢',
        'btp.no_paper_curve': '尚無日終估值快照',
        'btp.positions_title': '模擬持倉明細與風控狀態',
        'btp.pos_unit': '檔持倉',
        'btp.pos_ticker': '標的',
        'btp.pos_qty': '股數',
        'btp.pos_cost': '總成本 / 均價',
        'btp.pos_last': '最新價',
        'btp.pos_upnl': '未實現損益',
        'btp.pos_entry': '進場日',
        'btp.pos_hold': '持有 sessions',
        'btp.pos_status': '風控狀態',
        'btp.pending_exit': '待強制清倉',
        'btp.pos_normal': '持有監控中',
        'btp.no_positions': '目前無持有部位（100% 現金）',
        'btp.trades_title': '模擬成交與委託歷史 (唯讀分頁)',
        'btp.tr_session': '交易日',
        'btp.tr_ticker': '標的',
        'btp.tr_side': '方向',
        'btp.tr_qty': '成交股數',
        'btp.tr_price': '成交價',
        'btp.tr_fee': '手續費 / 稅',
        'btp.tr_status': '狀態',
        'btp.tr_basis': '容量口徑',
        'btp.no_trades': '尚無模擬成交紀錄',
        'btp.na_insufficient': 'N/A (資料不足)'
    },
    en: {
        'nav.dashboard': 'Dashboard',
        'nav.institutional': 'Flows',
        'nav.history': 'History',
        'nav.industry_chain': 'Supply Chain',
        'nav.discovery': 'Discovery',
        'nav.podcast': 'Podcasts',
        'nav.backtest_paper': 'Backtest & Paper',
        'nav.alerts': 'Alerts',
        'nav.workspace': 'Workspace:',
        'macro.risk_control': 'Macro Regime:',
        'macro.suggested_exposure': 'Exposure:',
        'macro.regime': 'US Macro Regime',
        'macro.vix': 'VIX Volatility Index',
        'macro.benchmarks': 'SPY / SOX MA60 Regime',
        'macro.tech_cap': 'Tech Cap:',
        'macro.history_db': 'Quant Signal Archive',
        'macro.tickers': 'Tracked Tickers:',
        'macro.records_unit': 'rows',
        'macro.tickers_unit': 'tickers',
        'dashboard.title': 'Daily Quant Signals',
        'dashboard.subtitle': 'Review macro exposure guardrails first, then screen daily multi-model candidates and time-series forecast trajectories.',
        'screener.title': 'Multi-Factor Quant Screener',
        'screener.subtitle': 'Filter across models & quant factors',
        'screener.view_table': 'Table',
        'screener.view_card': 'Cards',
        'screener.market': '1. Markets:',
        'screener.all_markets': 'All Markets',
        'screener.watchlist': 'Watchlist',
        'screener.risk_xray': 'Risk X-Ray',
        'screener.select_all': 'All',
        'screener.clear': 'Clear',
        'screener.direction': '2. Direction:',
        'screener.bullish': 'Bullish',
        'screener.bearish': 'Bearish',
        'screener.models': '3. AI Models:',
        'screener.pe': '4. P/E Valuation:',
        'screener.potential': '5. Min Potential:',
        'screener.factors': '6. Quant Factors:',
        'screener.applied': 'Active Filters:',
        'screener.reset': 'Reset',
        'table.ticker': 'Ticker / Name',
        'table.market': 'Market',
        'table.strategy': 'Model / Strategy',
        'table.price': 'Price',
        'table.target': 'Target / MA',
        'table.potential': 'Potential',
        'table.valuation': 'PE / PB',
        'table.tags': 'Signal Tags',
        'table.actions': 'Actions',
        'table.detail': 'Detail',
        'table.collapse': 'Hide',
        'modal.search_title': 'Global Command & Ticker Search',
        'modal.search_placeholder': 'Search ticker or name (e.g. 2330, TSMC, NVDA, 7203)...',
        'modal.alerts_title': 'Quant Price Alerts Center',
        'modal.alerts_subtitle': 'Monitor target breakouts, P10 floor breaches, and MA pullback rules',
        'modal.alerts_create_header': 'Create Price Alert Rule',
        'modal.alerts_trigger_push': 'Real-time push notification',
        'modal.alerts_ticker': 'Ticker',
        'modal.alerts_rule': 'Rule',
        'modal.alerts_threshold': 'Threshold',
        'modal.alerts_api_key': 'Admin Key (WATCHLIST_API_KEY)',
        'modal.alerts_create_btn': 'Create Alert',
        'modal.alerts_creating': 'Creating...',
        'modal.alerts_check_now': 'Check Now',
        'modal.alerts_checking': 'Checking...',
        'modal.risk_xray_title': 'Portfolio Quant Risk X-Ray',
        'modal.risk_xray_recompute': 'Recompute',
        'modal.risk_xray_computing': 'Computing...',
        'modal.calendar_title': 'Global Earnings Call & IR Calendar',
        'sessions.stale': 'Sync Pending',
        'sessions.offline': 'Market status offline',
        'sessions.loading': 'Loading market sessions...',
        'common.close': 'Close',
        'common.refresh': 'Refresh',
        'btp.eyebrow_note': 'Strict Point-in-Time Anti-Cheating Audit × Newey-West HAC × Read-Only Paper Ledger',
        'btp.title': 'Backtest Proof & Paper Portfolio',
        'btp.subtitle': 'Strictly read-only audit dashboard (GET requests only; zero account creation, cash reset, rebalance triggers, or broker order controls).',
        'btp.api_key_label': 'Private Endpoint API Key (X-API-Key, optional · stored in sessionStorage only)',
        'btp.api_key_active': 'API Key set (sessionStorage)',
        'btp.api_key_guest': 'Guest mode (public paper accounts only)',
        'btp.api_key_placeholder': 'Enter authorized API Key to view private backtests & paper accounts',
        'btp.api_key_apply': 'Apply & Load',
        'btp.api_key_clear': 'Clear',
        'btp.passkey_login_btn': 'Sign in with Passkey (Touch ID / Face ID)',
        'btp.passkey_register_btn': 'Bind This Device as Passkey',
        'btp.passkey_active': 'Signed in with Passkey',
        'btp.passkey_logout': 'Sign Out Passkey',
        'btp.passkey_toggle_key': 'Use / Bind via Admin API Key (only needed once)',
        'btp.passkey_label_placeholder': 'Device label (e.g. MacBook Touch ID)',
        'btp.passkey_devices': 'Registered Passkeys',
        'btp.passkey_remove': 'Remove',
        'btp.backtest_section_title': '1. Backtest Statistical Proof & Anti-Cheating Audit',
        'btp.filter_all_markets': 'All Markets (TW / US)',
        'btp.filter_all_types': 'All Run Types',
        'btp.hint_401': 'Backtest endpoints fail closed by default. Enter an authorized API Key above and click Apply & Load.',
        'btp.hint_503': 'Backend write lock is busy. Read-only queries will resume once the lock is released.',
        'btp.hint_404_bt': 'Run an offline backtest to persist results into DuckDB, or adjust filters.',
        'btp.retry': 'Retry',
        'btp.empty_runs': 'No Backtest Runs or Paper Accounts',
        'btp.empty_runs_sub': 'No backtest runs found matching the current filters.',
        'btp.select_run': 'Select Backtest Run (Run ID / Strategy / Type / Report Tier)',
        'btp.prev': 'Prev',
        'btp.next': 'Next',
        'btp.col_strategy': 'Strategy',
        'btp.col_type': 'Type',
        'btp.col_market': 'Market',
        'btp.col_range': 'Date Range',
        'btp.col_tier': 'Report Tier',
        'btp.loading_detail': 'Loading four-pillar proof metrics and equity curve...',
        'btp.tier_warning_title': 'Honest Tier Disclosure: Exploratory Survivorship-Biased Replay',
        'btp.tier_warning_body': 'This run uses surviving free-tier constituents without historical delisted returns (no_survivorship_bias = false). Long-horizon performance may be overstated.',
        'btp.flag_pass': 'PASS',
        'btp.flag_warn': 'WARN',
        'btp.flag_pretrain_label': 'No Pretraining Contamination',
        'btp.flag_pretrain_desc': 'Evaluated strictly on post-cutoff out-of-sample windows',
        'btp.flag_oos_label': 'No OOS Param Selection',
        'btp.flag_oos_desc': 'Parameters frozen or selected strictly inside In-Sample folds',
        'btp.flag_surv_label': 'No Survivorship Bias',
        'btp.flag_surv_desc': 'Includes historical delisted universe & delist returns',
        'btp.flag_lookahead_label': 'Strict PIT Verified',
        'btp.flag_lookahead_desc': 'Dual-track timestamps & open fills prevent lookahead',
        'btp.kpi_alpha': '1. CAPM Annualized Alpha (HAC)',
        'btp.kpi_sharpe': '2. Excess Sharpe & Significance',
        'btp.sig_yes': 'Significant',
        'btp.sig_no': 'Not Significant',
        'btp.kpi_risk': '3. Max Drawdown & Underwater',
        'btp.underwater': 'Max Underwater:',
        'btp.right_censored': 'Right-Censored',
        'btp.kpi_basis': '4. Sample & Audit Basis',
        'btp.nav_chart_title': 'Strategy NAV vs Same-Currency Benchmark',
        'btp.nav_chart_sub': 'Unadjusted execution NAV with single-counted corporate actions vs total-return benchmark',
        'btp.bench_na': 'Benchmark unavailable; showing strategy NAV only',
        'btp.no_curve': 'No daily equity curve series recorded for this run',
        'btp.capacity_title': 'Multi-Capital Capacity Sweep',
        'btp.capacity_note': 'Reports idle cash weight, order/notional constraint ratios, and realized slippage',
        'btp.cap_capital': 'Initial Capital',
        'btp.cap_ret': 'Net Return',
        'btp.no_capacity': 'No capacity sweep data attached to this run',
        'btp.arena_title': 'Multi-Strategy Arena Comparison',
        'btp.arena_sub': 'Separates pretraining-contaminated segments from clean OOS; contaminated segments excluded from winner ranking',
        'btp.arena_strat': 'Strategy / Model',
        'btp.arena_seg': 'Segment Status',
        'btp.arena_cov': 'Signal Coverage',
        'btp.seg_contaminated': 'Contaminated (Excluded)',
        'btp.seg_clean': 'Clean OOS',
        'btp.no_arena': 'No multi-strategy arena comparison data attached',
        'btp.segments_title': 'Segments Contamination Audit',
        'btp.segments_sub': 'Splits contaminated vs post_cutoff windows by model_weight_cutoff_date',
        'btp.seg_name': 'Segment',
        'btp.seg_dates': 'Window',
        'btp.seg_flag': 'Audit Flag',
        'btp.no_segments': 'No split segment records for this run',
        'btp.paper_section_title': '2. Simulated Paper Portfolio & Crash-Recovery Ledger',
        'btp.paper_section_sub': 'Read-only inspection of simulated account equity, position risk state, frozen config hash, and paginated trades',
        'btp.account_id_label': 'Paper Account ID (account_id)',
        'btp.load_account': 'Load Account',
        'btp.paper_hint_401': 'This account is not in the public whitelist. Enter an authorized API Key above and retry.',
        'btp.paper_hint_404': 'Account not found. Check the account_id or switch to another simulated account.',
        'btp.loading_paper': 'Loading simulated portfolio summary and ledger...',
        'btp.paper_equity': 'Total Equity',
        'btp.paper_return': 'Total Return:',
        'btp.paper_allocation': 'Cash & Market Value',
        'btp.paper_cash': 'Cash:',
        'btp.paper_pos_val': 'Positions:',
        'btp.paper_pnl': 'Realized / Unrealized:',
        'btp.paper_killswitch': 'Drawdown & Kill-Switch',
        'btp.ks_active': 'KILL-SWITCH ACTIVE',
        'btp.ks_normal': 'Normal',
        'btp.ks_unknown': 'Disabled / Unknown',
        'btp.paper_binding': 'Frozen Config Fingerprint',
        'btp.hash_ok': 'hash_verified',
        'btp.hash_fail': 'Hash Mismatch',
        'btp.paper_curve_title': 'Simulated Account Equity Curve',
        'btp.no_paper_curve': 'No end-of-session equity snapshots yet',
        'btp.positions_title': 'Simulated Positions & Risk State',
        'btp.pos_unit': 'positions',
        'btp.pos_ticker': 'Ticker',
        'btp.pos_qty': 'Qty',
        'btp.pos_cost': 'Cost / Avg',
        'btp.pos_last': 'Last Price',
        'btp.pos_upnl': 'Unrealized PnL',
        'btp.pos_entry': 'Entry Session',
        'btp.pos_hold': 'Holding Sessions',
        'btp.pos_status': 'Risk State',
        'btp.pending_exit': 'Pending Mandatory Exit',
        'btp.pos_normal': 'Monitored',
        'btp.no_positions': 'No open positions (100% Cash)',
        'btp.trades_title': 'Simulated Trades History (Read-Only Paginated)',
        'btp.tr_session': 'Session',
        'btp.tr_ticker': 'Ticker',
        'btp.tr_side': 'Side',
        'btp.tr_qty': 'Filled Qty',
        'btp.tr_price': 'Fill Price',
        'btp.tr_fee': 'Fee / Tax',
        'btp.tr_status': 'Status',
        'btp.tr_basis': 'Capacity Basis',
        'btp.no_trades': 'No simulated trades recorded yet',
        'btp.na_insufficient': 'N/A (資料不足)'
    }
};

const SESSION_STATUS_EN = {
    '開盤交易中': 'Open',
    '盤中交易': 'Open',
    '開盤中': 'Open',
    '午間休市': 'Lunch Break',
    '午休時間': 'Lunch Break',
    '盤前交易': 'Pre-Market',
    '盤後交易': 'After-Hours',
    '已收盤': 'Closed',
    '已休市': 'Closed',
    '休市': 'Closed',
    '休市 (週末)': 'Closed (Weekend)',
    '例假日休市': 'Holiday Closed'
};

export const app = createApp({
    data() {
        // Default theme is Light Mode unless explicitly set to 'dark' by user
        const savedTheme = localStorage.getItem('theme_v20261013') || localStorage.getItem('theme');
        const isDark = savedTheme === 'dark';
        const savedLocale = localStorage.getItem('stock_quant_locale') || 'zh';
        const savedViewMode = localStorage.getItem('stock_quant_view_mode') || (typeof window !== 'undefined' && window.innerWidth < 768 ? 'card' : 'table');
        return {
            isDark: isDark,
            currentLocale: savedLocale,
            activeTab: 'dashboard',
            selectedStrategy: 'resonance',
            strategyDirection: 'bullish', // 'bullish' | 'bearish'
            selectedFilterModels: [], // ['timesfm', 'timestral', 'moirai']
            filterModelOperator: 'AND', // 'AND' | 'OR'

            // 6-Dimension Quant Screener Reactive State
            availableModels: [
                { id: 'timesfm', name: 'timesfm', display_name: 'TimesFM (Google)' },
                { id: 'timestral', name: 'timestral', display_name: 'Timestral (Mistral)' },
                { id: 'moirai', name: 'moirai', display_name: 'MOIRAI-2 (Salesforce)' }
            ],
            selectedDirection: 'bullish', // 'bullish' | 'bearish'
            selectedModels: [],           // Array of model IDs e.g. ['timesfm', 'timestral']
            selectedPeRange: 'all',       // 'all' | 'low' | 'reasonable' | 'growth'
            selectedMinPotential: 0,      // 0 | 3 | 5 | 8
            selectedRiskRewardOnly: false,
            selectedMa60Only: false,
            selectedInstBuyOnly: false,

            selectedIndex: '',
            selectedMarkets: [],
            isMarketDropdownOpen: false,
            marketOptions: [
                { id: '台灣50', name: '台灣50', sub: 'TW0050' },
                { id: '台灣中型100', name: '台灣中型100', sub: 'TW0051' },
                { id: '台股活躍精選', name: '台股活躍精選', sub: 'TW-Active 850' },
                { id: '台股1000', name: '台股全市場1000', sub: 'TW1000' },
                { id: 'SP500', name: 'S&P 500', sub: '美股標普 500' },
                { id: '日經225', name: '日經225', sub: 'Nikkei 225' },
                { id: '太空概念 (SpaceX)', name: '太空概念', sub: 'SpaceX' }
            ],
            viewMode: savedViewMode, // 'table' | 'card'
            expandedDrawerTicker: null,
            expandedDrawerData: null,
            expandedDrawerLoading: false,

            // Command Palette (⌘K / Ctrl+K)
            showCommandPalette: false,
            commandQuery: '',
            commandResults: [],
            activeCommandIndex: 0,
            isSearchingCommand: false,
            commandSearchTimer: null,
            commandAbortController: null,

            // Workspace Bar & Recent Tickers (sq_recent_tickers_v1)
            recentTickers: [],

            // Main Table Dynamic Sorting & Sticky Header State
            tableSortKey: null,
            tableSortOrder: null,

            // Watchlist Dual-Track Reactive State (sq_local_watchlist_v1 + Cloud)
            watchlistTickers: [],
            filterWatchlistOnly: false,
            sharedWatchlistTickers: [],

            // Live Cross-Market Trading Sessions Clock
            marketSessions: null,
            marketSessionsTimer: null,
            marketSessionsError: false,

            // Quant Price Alerts & Alignment Drawer State (Phase 3)
            drawerSignalAlignment: null,
            drawerSignalLoading: false,
            drawerAlerts: [],
            newAlertTargetPrice: null,
            newAlertConditionType: 'above_price',
            newAlertDirection: 'bullish',

            // Global Alerts Center Modal State
            showAlertsModal: false,
            alertsModalList: [],
            alertsModalLoading: false,
            alertsModalCreating: false,
            alertsModalChecking: false,
            alertsModalNewTicker: '',
            alertsModalNewRule: 'above_price',
            alertsModalNewThreshold: null,
            alertsModalApiKey: (typeof localStorage !== 'undefined' ? (localStorage.getItem('sq_watchlist_api_key_v1') || '') : ''),
            alertsListError: '',

            // Quantitative Portfolio Risk X-Ray & Tax-Aware Allocation (Wave 2)
            showRiskXrayModal: false,
            riskXrayTickers: [],
            riskXrayWindow: 252,
            riskXrayLoading: false,
            riskXrayError: '',
            riskXrayData: null,
            optimizingWeights: false,
            optimizedResults: null,

            strategyOptions: [
                // 多方看漲策略
                {
                    id: 'resonance',
                    direction: 'bullish',
                    label: '綜合優選',
                    icon: 'military_tech',
                    description: '多模型同步看漲，且具備季線支撐或法人籌碼。'
                },
                {
                    id: 'tri_bullish',
                    direction: 'bullish',
                    label: '3 模型同步看漲',
                    icon: 'workspace_premium',
                    description: 'TimesFM ∩ Timestral ∩ MOIRAI-2 三大時序大模型同步看漲 (潛力 > 0)。'
                },
                {
                    id: 'dual_bullish',
                    direction: 'bullish',
                    label: '雙模型以上看漲',
                    icon: 'auto_awesome',
                    description: '任 2 個時序大模型預測漲幅同步 > 0。'
                },
                {
                    id: 'timestral_bullish',
                    direction: 'bullish',
                    label: 'Timestral 看漲',
                    icon: 'smart_toy',
                    description: 'Timestral-209M 預測隔日漲幅排行。'
                },
                {
                    id: 'timesfm_bullish',
                    direction: 'bullish',
                    label: 'TimesFM 看漲',
                    icon: 'trending_up',
                    description: 'Google TimesFM 預測隔日漲幅排行。'
                },
                {
                    id: 'moirai_bullish',
                    direction: 'bullish',
                    label: 'MOIRAI-2 看漲',
                    icon: 'psychology',
                    description: 'Salesforce MOIRAI-2 預測隔日漲幅排行。'
                },
                {
                    id: 'xuantie',
                    direction: 'bullish',
                    label: '季線支撐買點',
                    icon: 'show_chart',
                    description: '股價回測季線或半年線支撐。'
                },
                {
                    id: 'latest',
                    direction: 'bullish',
                    label: '全市場最新總表',
                    icon: 'dataset',
                    description: '【全市場快照】最新批次所有追蹤標的之現價、隔日目標價、估值與籌碼總覽。'
                },
                // 空方避險策略
                {
                    id: 'dual_bearish',
                    direction: 'bearish',
                    label: '綜合避險 (≥2模型看跌)',
                    icon: 'shield',
                    description: '至少 2 個時序大模型同步預測下跌，提防共振破底風險。'
                },
                {
                    id: 'timestral_bearish',
                    direction: 'bearish',
                    label: 'Timestral 看跌排行',
                    icon: 'smart_toy',
                    description: 'Timestral 模型預測隔日跌幅排行，注意避險防守。'
                },
                {
                    id: 'timesfm_bearish',
                    direction: 'bearish',
                    label: 'TimesFM 看跌排行',
                    icon: 'trending_down',
                    description: 'Google TimesFM 模型預測跌幅排行，防範破底走勢。'
                },
                {
                    id: 'moirai_bearish',
                    direction: 'bearish',
                    label: 'MOIRAI-2 看跌排行',
                    icon: 'psychology',
                    description: 'Salesforce MOIRAI-2 模型預測跌幅排行，防守觀望。'
                }
            ],

            macro: {},
            showMacroDetails: localStorage.getItem('stock_show_macro_details') !== 'false',
            macroRefreshing: false,
            stats: {},
            marketStats: {},
            records: [],
            batchDate: '',
            batchTimestamp: '',
            batchStale: false,
            loading: false,
            loadError: '',

            // Institutional Radar Data
            instSubTab: 'three_inst',
            institutionalFlows: [],
            instLoading: false,
            instOrderBy: 'total_net',
            instSortDir: 'desc',
            instMarket: 'ALL',
            availableDates: [],
            instSelectedDate: '',
            instSyncing: false,

            // Broker Radar Data
            brokerSearchTicker: '2330',
            brokerDays: 20,
            brokerLoading: false,
            brokerDates: [],
            brokerSeries: [],
            brokerSummary: {},

            // Industry Value Chain Knowledge Graph
            industryThemes: [],
            selectedTheme: 'ALL',
            selectedRelationType: 'ALL',
            industryGraphData: {
                summary: { upstream_count: 0, midstream_count: 0, downstream_count: 0, edge_count: 0 },
                upstream_nodes: [],
                midstream_nodes: [],
                downstream_nodes: [],
                edges: []
            },
            selectedNodeTicker: null,
            highlightedNodes: [],
            highlightedEdges: [],
            industryLoading: false,
            graphZoom: 1.0,
            hideUnconnectedNodes: false,
            focusConnectedOnly: true, // 聚焦模式時只顯示直連鏈路節點（精簡隱藏無關節點）
            bezierPaths: [],

            // Ticker Explorer
            performanceMarket: 'TW',
            performanceWindow: 60,
            performanceHorizon: 1,
            performanceRevision: '',
            performanceView: 'stocks',
            performanceLoading: false,
            performanceError: '',
            performanceRequestId: 0,
            performanceStocks: null,
            performanceModels: null,
            historyPerformance: null,
            historyPerformanceError: '',
            showPerformanceLeaderboard: false,
            searchTicker: '2330',
            historyRecords: [],
            historyLoading: false,
            priceChartVisibility: {
                price: true,
                timestral: true,
                timestralBands: true,
                timesfm: true,
                moirai: true,
                resonance: false,
                ma60: false
            },
            priceChartRange: 'ALL', // 'ALL' | '130' | '66' | '45' | '22'
            tickerInstHistory: [],
            tickerInstLoading: false,
            hasSearched: false,
            resolvedTicker: '',
            resolvedName: '',
            historyError: '',
            historyRequestId: 0,
            historyCompanyData: null,
            historyCompanyLoading: false,
            historyDetailSubTab: 'profile', // 'profile' | 'network' | 'earnings' | 'tender'
            historyEarningsList: [],
            historyDetailsCollapsed: false,
            historyDecisionVerdict: null,
            historyDecisionLoading: false,

            // Earnings Calls State (Task B)
            upcomingEarningsCalls: [],
            earningsLoading: false,
            earningsMarket: 'ALL', // 'ALL' | 'TW' | 'US' | 'JP' | 'KR'
            earningsTimeFilter: 'ALL', // 'ALL' | 'TODAY' | 'UPCOMING' | 'PAST'
            earningsTodayCount: 0,
            earningsUpcomingCount: 0,
            earningsPastCount: 0,
            earningsWeightOnly: false,
            drawerActiveSubTab: 'profile', // 'profile' | 'network' | 'earnings' | 'tender'
            companyTenderLoading: false,
            mopsIntelLoading: false,
            drawerEarningsMap: {},
            drawerEarningsLoading: false,
            showEarningsModal: false,
            calendarTodayStr: (() => {
                const d = new Date();
                return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
            })(),
            calendarYear: new Date().getFullYear(),
            calendarMonth: new Date().getMonth() + 1,
            calendarData: [],
            calendarLoading: false,
            calendarTimezone: 'CST', // 'CST' | 'EST'
            calendarSearch: '',
            calendarTimeFilter: 'ALL', // 'ALL' | 'TODAY' | 'UPCOMING' | 'PAST'

            // Podcast Radar State (Task C) - Persistent Cache Hydration (SWR)
            podcastEpisodes: (() => {
                try {
                    const cached = localStorage.getItem('stock_quant_podcast_episodes_cache');
                    return cached ? JSON.parse(cached) : [];
                } catch (e) {
                    return [];
                }
            })(),
            podcastChannels: (() => {
                try {
                    const cached = localStorage.getItem('stock_quant_podcast_channels_cache');
                    return cached ? JSON.parse(cached) : [];
                } catch (e) {
                    return [];
                }
            })(),
            podcastTopics: (() => {
                try {
                    const cached = localStorage.getItem('stock_quant_podcast_topics_cache');
                    return cached ? JSON.parse(cached) : [];
                } catch (e) {
                    return [];
                }
            })(),
            podcastLoading: false,
            podcastSelectedTopic: '',
            podcastSelectedChannel: 'ALL',
            podcastSelectedLang: 'ALL',
            podcastSelectedImportance: 'ALL', // 'ALL' | 'heavyweight' | 'important'
            podcastSearchQuery: '',
            podcastExpandedEpisodeId: null,
            podcastExpandedTicker: null,
            podcastDrawerData: null,
            podcastDrawerLoading: false,
            podcastActiveAudioId: null,
            podcastActiveVideoId: null,
            podcastSubView: 'episodes', // 'episodes' | 'channels'

            // Toast
            toastMessage: '',

            // Company Profile Hover Card (2md Powered)
            hoverVisible: false,
            hoverData: null,
            hoverLoading: false,
            hoverPos: { top: 0, left: 0 },
            hoverTimeout: null,
            companyProfileCache: {},
            prefetchSet: new Set(),

            // Snippets
            claudeMcpConfig: JSON.stringify({
                "mcpServers": {
                    "stock-quant": {
                        "command": "python",
                        "args": [
                            "/home/david/stock-underdog-ml/mcp_server.py"
                        ]
                    }
                }
            }, null, 2),

            // AI Tech Radar & Discovery State
            discoveryCandidates: (() => {
                try {
                    const cached = localStorage.getItem('stock_quant_discovery_candidates_cache');
                    return cached ? JSON.parse(cached) : [];
                } catch (e) {
                    return [];
                }
            })(),
            discoveryPapers: (() => {
                try {
                    const cached = localStorage.getItem('stock_quant_discovery_papers_cache');
                    return cached ? JSON.parse(cached) : [];
                } catch (e) {
                    return [];
                }
            })(),
            discoverySignals: (() => {
                try {
                    const cached = localStorage.getItem('stock_quant_discovery_signals_cache');
                    return cached ? JSON.parse(cached) : [];
                } catch (e) {
                    return [];
                }
            })(),
            discoveryHistory: [],
            discoveryStatus: {
                status: 'success',
                stale: false,
                as_of: '',
                candidate_count: 0,
                paper_count: 0,
                signal_count: 0
            },
            discoveryLoading: false,
            discoverySelectedTheme: 'ALL',
            discoveryExpandedDossiers: {},

            // Read-Only Backtest Proof & Paper Portfolio Tab State
            btpApiKey: getStoredBacktestPaperApiKey(),
            btpApiKeyInput: getStoredBacktestPaperApiKey(),
            btpShowApiKey: false,
            passkeySupported: isWebAuthnSupported(),
            passkeyAuthenticated: false,
            passkeyAuthMethod: 'none',
            passkeyHasDevices: false,
            passkeyDevices: [],
            passkeyLabelInput: 'My Mac / Phone',
            passkeyBusy: false,
            passkeyStatusMsg: '',
            passkeyErrorMsg: '',
            showApiKeyFallback: Boolean(getStoredBacktestPaperApiKey()),
            btMarketFilter: 'ALL',
            btRunTypeFilter: 'ALL',
            btRuns: [],
            btRunsTotal: 0,
            btRunsLimit: 20,
            btRunsOffset: 0,
            btRunsLoading: false,
            btRunsError: '',
            btRunsErrorStatus: null,
            btSelectedRunId: '',
            btDetail: null,
            btDetailLoading: false,
            btDetailError: '',
            paperAccountId: getStoredPaperAccountId(),
            paperAccountInput: getStoredPaperAccountId(),
            paperLoading: false,
            paperError: '',
            paperErrorStatus: null,
            paperSummary: null,
            paperEquityCurve: null,
            paperCurveError: '',
            paperTrades: [],
            paperTradesTotal: 0,
            paperTradesLimit: 25,
            paperTradesOffset: 0,
            paperTradesLoading: false,
            paperTradesError: '',
            _btRunsRequestSeq: 0,
            _btpDetailReqSeq: 0,
            _paperRequestSeq: 0,
            _btpTradesReqSeq: 0,

            pythonSnippet: `import requests\n\n# 取得多策略綜合優選推薦標的\nres = requests.get("${window.location.origin}/api/v1/predictions/resonance")\npicks = res.json().get("data", [])\nfor p in picks:\n    print(f"{p['ticker']} | 潛力:{p['potential']}% | 標籤:{p['tags']}")`
        };
    },
    computed: {
        availableMarketOptions() {
            return [
                { id: '台灣50', label: '台灣50', code: 'TW0050' },
                { id: '台灣中型100', label: '台灣中型100', code: 'TW0051' },
                { id: '台股活躍精選', label: '台股活躍精選', code: 'TW-Active 850' },
                { id: '台股1000', label: '台股全市場1000', code: 'TW1000' },
                { id: 'SP500', label: 'S&P 500 (美股)', code: '美股標普 500' },
                { id: '日經225', label: '日經225 (日股)', code: 'Nikkei 225' },
                { id: '太空概念 (SpaceX)', label: '太空概念 (SpaceX)', code: 'SpaceX' }
            ];
        },
        marketTriggerLabel() {
            if (!this.selectedMarkets || this.selectedMarkets.length === 0 || this.selectedMarkets.includes('ALL')) {
                return '全部市場 (All)';
            }
            if (this.selectedMarkets.length === 1) {
                const opt = this.availableMarketOptions.find(o => o.id === this.selectedMarkets[0]);
                return opt ? `${opt.label} (${opt.code})` : this.selectedMarkets[0];
            }
            return `已選 ${this.selectedMarkets.length} 個市場`;
        },
        currentStrategyMeta() {
            return this.strategyOptions.find(s => s.id === this.selectedStrategy) || this.strategyOptions[0];
        },
        currentStrategyOptions() {
            return this.strategyOptions.filter(s => s.direction === this.strategyDirection);
        },
        watchlistCount() {
            return (this.watchlistTickers || []).length;
        },
        displayRecords() {
            let list = this.records || [];
            const isBearish = this.selectedDirection === 'bearish';

            // 跨模型聚合：動態抽取各模型潛力指標
            const tickerModelMap = new Map();
            for (const r of list) {
                const tk = r.ticker;
                if (!tk) continue;
                if (!tickerModelMap.has(tk)) {
                    tickerModelMap.set(tk, {});
                }
                const tm = tickerModelMap.get(tk);
                for (const key of Object.keys(r)) {
                    if (key.endsWith('_potential')) {
                        const mId = key.replace('_potential', '').toLowerCase();
                        if (r[key] !== null && r[key] !== undefined && !isNaN(Number(r[key]))) {
                            tm[mId] = Number(r[key]);
                        }
                    }
                }
                const pot = Number(r.potential);
                if (!isNaN(pot) && r.model_name) {
                    const mId = String(r.model_name).toLowerCase().replace(/[^a-z0-9]/g, '');
                    tm[mId] = pot;
                }
            }

            const seenTickers = new Set();
            const filtered = list.filter(r => {
                const tk = r.ticker;
                if (!tk || seenTickers.has(tk)) return false;

                const tm = tickerModelMap.get(tk) || {};

                // 1. 方向篩選 (Direction)
                const rPot = Number(r.potential);
                if (isBearish) {
                    if (!isNaN(rPot) && rPot > 0) return false;
                } else {
                    if (!isNaN(rPot) && rPot < 0) return false;
                }

                // 2. 自選 AI 時序模型全數同向共識 (Models Multi-Select AND)
                if (this.selectedModels && this.selectedModels.length > 0) {
                    const allMatch = this.selectedModels.every(mId => {
                        const mClean = mId.toLowerCase().replace(/[^a-z0-9]/g, '');
                        const pot = tm[mClean];
                        if (pot === undefined || pot === null || isNaN(pot)) return false;
                        return isBearish ? pot < 0 : pot > 0;
                    });
                    if (!allMatch) return false;
                }

                // 3. 本益比估值區間 (PE Range)
                if (this.selectedPeRange && this.selectedPeRange !== 'all') {
                    const pe = Number(r.pe);
                    if (isNaN(pe) || pe <= 0) return false;
                    if (this.selectedPeRange === 'low' && pe >= 15) return false;
                    if (this.selectedPeRange === 'reasonable' && (pe < 15 || pe > 25)) return false;
                    if (this.selectedPeRange === 'growth' && pe <= 25) return false;
                }

                // 4. 預期潛力空間門檻 (Potential)
                if (this.selectedMinPotential > 0) {
                    const absPot = Math.abs(rPot || 0);
                    if (absPot < this.selectedMinPotential) return false;
                }

                // 5. 核心量化因子: 高盈虧比
                const tagsStr = Array.isArray(r.tags) ? r.tags.join(' ') : String(r.tags || '');
                if (this.selectedRiskRewardOnly) {
                    const hasRR = tagsStr.includes('盈虧比') || tagsStr.includes('風報比') || (Number(r.risk_reward_ratio) >= 1.5);
                    if (!hasRR) return false;
                }

                // 6. 核心量化因子: 季線 MA60 支撐
                if (this.selectedMa60Only) {
                    const hasMA = Boolean(r.pullback_type) || tagsStr.includes('季線') || tagsStr.includes('MA60');
                    if (!hasMA) return false;
                }

                // 7. 核心量化因子: 三大法人合買
                if (this.selectedInstBuyOnly) {
                    const instBuy = tagsStr.includes('合買') || tagsStr.includes('法人') || tagsStr.includes('投信') ||
                        ((Number(r.trust_net_5d) > 0) && (Number(r.foreign_net_5d) > 0));
                    if (!instBuy) return false;
                }

                // 8. 多選市場篩選 (Markets Multi-Select)
                if (this.selectedMarkets && this.selectedMarkets.length > 0 && !this.selectedMarkets.includes('ALL')) {
                    if (!this.selectedMarkets.includes(r.index_name)) return false;
                }

                // 9. 我的自選標的篩選 (Watchlist Only Filter)
                if (this.filterWatchlistOnly) {
                    if (!this.isWatchlisted(tk)) return false;
                }

                seenTickers.add(tk);
                return true;
            });

            // 10. 動態欄位排序 (Dynamic Table Sorting)
            if (this.tableSortKey && this.tableSortOrder) {
                const key = this.tableSortKey;
                const order = this.tableSortOrder === 'asc' ? 1 : -1;
                const parseSortableNumber = (val) => {
                    if (val === null || val === undefined || typeof val === 'boolean') return null;
                    if (typeof val === 'number') return Number.isFinite(val) ? val : null;
                    const s = String(val).replace(/[$,¥%\s,]/g, '').trim();
                    if (!s) return null;
                    const n = Number(s);
                    return Number.isFinite(n) ? n : null;
                };

                const sorted = [...filtered];
                sorted.sort((a, b) => {
                    if (key === 'ticker') {
                        const rawA = this.formatTicker ? this.formatTicker(a.ticker) : (a.ticker || '');
                        const rawB = this.formatTicker ? this.formatTicker(b.ticker) : (b.ticker || '');
                        const sa = (rawA || '').toString().trim();
                        const sb = (rawB || '').toString().trim();
                        if (!sa && !sb) return 0;
                        if (!sa) return 1;
                        if (!sb) return -1;
                        return sa.localeCompare(sb, undefined, { numeric: true, sensitivity: 'base' }) * order;
                    }
                    if (key === 'model_name') {
                        const sa = this.formatStrategyName ? this.formatStrategyName(a.strategy_type || a.model_name || '') : (a.model_name || '');
                        const sb = this.formatStrategyName ? this.formatStrategyName(b.strategy_type || b.model_name || '') : (b.model_name || '');
                        const ssa = (sa || '').toString().trim();
                        const ssb = (sb || '').toString().trim();
                        if (!ssa && !ssb) return 0;
                        if (!ssa) return 1;
                        if (!ssb) return -1;
                        return ssa.localeCompare(ssb) * order;
                    }
                    if (key === 'index_name') {
                        const sa = (a.index_name || '').toString().trim();
                        const sb = (b.index_name || '').toString().trim();
                        if (!sa && !sb) return 0;
                        if (!sa) return 1;
                        if (!sb) return -1;
                        return sa.localeCompare(sb) * order;
                    }
                    if (key === 'predicted_price') {
                        const na = parseSortableNumber(a.predicted_price) ?? parseSortableNumber(a.ma60) ?? parseSortableNumber(a.ma120);
                        const nb = parseSortableNumber(b.predicted_price) ?? parseSortableNumber(b.ma60) ?? parseSortableNumber(b.ma120);
                        if (na === null && nb === null) return 0;
                        if (na === null) return 1;
                        if (nb === null) return -1;
                        return (na - nb) * order;
                    }
                    if (key === 'pe') {
                        const na = parseSortableNumber(a.pe);
                        const nb = parseSortableNumber(b.pe);
                        const badA = (na === null || na <= 0);
                        const badB = (nb === null || nb <= 0);
                        if (badA && badB) return 0;
                        if (badA) return 1;
                        if (badB) return -1;
                        return (na - nb) * order;
                    }
                    const na = parseSortableNumber(a[key]);
                    const nb = parseSortableNumber(b[key]);
                    if (na === null && nb === null) return 0;
                    if (na === null) return 1;
                    if (nb === null) return -1;
                    return (na - nb) * order;
                });
                return sorted;
            }

            return filtered;
        },
        uniqueDiscoveryCandidates() {
            return this.deduplicateCandidates(this.discoveryCandidates || []);
        },
        discoveryUniqueCandidateCount() {
            return this.uniqueDiscoveryCandidates.length;
        },
        discoveryProposeAddCount() {
            return this.uniqueDiscoveryCandidates.filter(c => c.recommendation === 'propose_add').length;
        },
        discoveryObserveCount() {
            return this.uniqueDiscoveryCandidates.filter(c => c.recommendation === 'observe').length;
        },
        discoveryInPoolCount() {
            return this.uniqueDiscoveryCandidates.filter(c => c.recommendation === 'already_in_pool' || c.in_pool).length;
        },
        discoveryAvgScore() {
            const list = this.uniqueDiscoveryCandidates;
            if (!list.length) return 0;
            const sum = list.reduce((acc, c) => acc + (Number(c.total_score) || 0), 0);
            return sum / list.length;
        },
        discoverySparklinePath() {
            const hist = this.discoveryHistory || [];
            if (!hist.length) {
                return "M 0 16 Q 25 8, 50 14 T 100 10";
            }
            const points = hist.slice(-10).map((h, i, arr) => {
                const x = (i / Math.max(1, arr.length - 1)) * 100;
                const score = Number(h.avg_total_score) || 75;
                const y = Math.max(2, Math.min(22, 24 - (score / 100) * 22));
                return `${x.toFixed(1)},${y.toFixed(1)}`;
            });
            return "M " + points.map((p, idx) => (idx === 0 ? p : `L ${p}`)).join(" ");
        },
        filteredNewCandidates() {
            if (this.discoverySelectedTheme === 'ALL') {
                return this.uniqueDiscoveryCandidates.filter(c => c.recommendation === 'propose_add' || c.recommendation === 'observe');
            }
            const list = (this.discoveryCandidates || []).filter(
                c => c.theme_id === this.discoverySelectedTheme && (c.recommendation === 'propose_add' || c.recommendation === 'observe')
            );
            const deduped = this.deduplicateCandidates(list);
            const globalThemeMap = new Map(this.uniqueDiscoveryCandidates.map(u => [u.ticker, u.all_themes]));
            for (const c of deduped) {
                if (globalThemeMap.has(c.ticker)) {
                    c.all_themes = globalThemeMap.get(c.ticker);
                }
            }
            return deduped;
        },
        filteredInPoolCandidates() {
            if (this.discoverySelectedTheme === 'ALL') {
                return this.uniqueDiscoveryCandidates.filter(c => c.recommendation === 'already_in_pool' || c.in_pool);
            }
            const list = (this.discoveryCandidates || []).filter(
                c => c.theme_id === this.discoverySelectedTheme && (c.recommendation === 'already_in_pool' || c.in_pool)
            );
            const deduped = this.deduplicateCandidates(list);
            const globalThemeMap = new Map(this.uniqueDiscoveryCandidates.map(u => [u.ticker, u.all_themes]));
            for (const c of deduped) {
                if (globalThemeMap.has(c.ticker)) {
                    c.all_themes = globalThemeMap.get(c.ticker);
                }
            }
            return deduped;
        },
        filteredPapers() {
            let list = this.discoveryPapers || [];
            if (this.discoverySelectedTheme !== 'ALL') {
                list = list.filter(p => p.bottleneck_tag === this.discoverySelectedTheme);
            }
            return list;
        },
        filteredSignals() {
            let list = this.discoverySignals || [];
            if (this.discoverySelectedTheme !== 'ALL') {
                list = list.filter(s => s.theme_id === this.discoverySelectedTheme);
            }
            return list;
        },
        dailyHistoryRows() {
            if (!this.historyRecords || !this.historyRecords.length) return [];

            // 1. Group records by Date (YYYY-MM-DD)
            const dateMap = new Map();
            for (const r of this.historyRecords) {
                // Canonical date key uses the prediction issuance timestamp (YYYY-MM-DD)
                const rawTs = String(r.timestamp || r.forecast_session || '').trim();
                if (rawTs.length < 10) continue;
                const dateKey = rawTs.slice(0, 10);
                if (!dateMap.has(dateKey)) {
                    dateMap.set(dateKey, {
                        date: dateKey,
                        closePrice: null,
                        timesfmPred: null,
                        timestralPred: null,
                        moiraiPred: null,
                        timesfmActual: null,
                        timestralActual: null,
                        moiraiActual: null,
                        timesfmTarget: null,
                        timestralTarget: null,
                        moiraiTarget: null,
                        timesfmIssued: '',
                        timestralIssued: '',
                        moiraiIssued: '',
                        ma60: null,
                        pe: null,
                        pb: null,
                        pullback_type: null,
                        trust_net_5d: null,
                        foreign_net_5d: null
                    });
                }
                const item = dateMap.get(dateKey);
                const curP = Number(r.current_price);
                if (!isNaN(curP) && curP > 0 && (item.closePrice === null || !item.timesfmIssued)) item.closePrice = curP;

                const ma60 = Number(r.ma60);
                if (!isNaN(ma60) && ma60 > 0) item.ma60 = ma60;
                if (r.pe !== null && r.pe !== undefined && !isNaN(Number(r.pe))) item.pe = Number(r.pe);
                if (r.pb !== null && r.pb !== undefined && !isNaN(Number(r.pb))) item.pb = Number(r.pb);
                if (r.pullback_type) item.pullback_type = r.pullback_type;
                if (r.trust_net_5d !== null && r.trust_net_5d !== undefined && Number.isFinite(Number(r.trust_net_5d))) item.trust_net_5d = Number(r.trust_net_5d);
                if (r.foreign_net_5d !== null && r.foreign_net_5d !== undefined && Number.isFinite(Number(r.foreign_net_5d))) item.foreign_net_5d = Number(r.foreign_net_5d);

                if (r.timesfm_predicted_price && (!item.timesfmPred || !item.timesfmIssued)) {
                    const tfp = Number(r.timesfm_predicted_price);
                    if (!isNaN(tfp) && tfp > 0) item.timesfmPred = tfp;
                }
                if (r.timestral_predicted_price && (!item.timestralPred || !item.timestralIssued)) {
                    const tmp = Number(r.timestral_predicted_price);
                    if (!isNaN(tmp) && tmp > 0) item.timestralPred = tmp;
                }
                if (r.moirai_predicted_price && (!item.moiraiPred || !item.moiraiIssued)) {
                    const mrp = Number(r.moirai_predicted_price);
                    if (!isNaN(mrp) && mrp > 0) item.moiraiPred = mrp;
                }

                const predP = Number(r.predicted_price);
                const verified = r.verification_status === 'settled' &&
                    /^\d{4}-\d{2}-\d{2}$/.test(String(r.target_date || '').slice(0, 10)) &&
                    Number.isFinite(Number(r.actual_price)) && Number(r.actual_price) > 0;
                if (!isNaN(predP) && predP > 0 && Number(r.horizon || 1) === 1) {
                    const strat = ((r.strategy_type || '') + ' ' + (r.model_name || '')).toLowerCase();
                    const issued = String(r.timestamp || '').trim();
                    if (strat.includes('timesfm') && (!item.timesfmPred || issued >= item.timesfmIssued)) {
                        item.timesfmPred = predP;
                        item.timesfmIssued = issued;
                        item.timesfmActual = verified ? Number(r.actual_price) : null;
                        item.timesfmTarget = /^\d{4}-\d{2}-\d{2}$/.test(String(r.target_date || '').slice(0, 10)) ? String(r.target_date).slice(0, 10) : null;
                    } else if (strat.includes('timestral') && (!item.timestralPred || issued >= item.timestralIssued)) {
                        item.timestralPred = predP;
                        item.timestralIssued = issued;
                        item.timestralActual = verified ? Number(r.actual_price) : null;
                        item.timestralTarget = /^\d{4}-\d{2}-\d{2}$/.test(String(r.target_date || '').slice(0, 10)) ? String(r.target_date).slice(0, 10) : null;
                    } else if (strat.includes('moirai') && (!item.moiraiPred || issued >= item.moiraiIssued)) {
                        item.moiraiPred = predP;
                        item.moiraiIssued = issued;
                        item.moiraiActual = verified ? Number(r.actual_price) : null;
                        item.moiraiTarget = /^\d{4}-\d{2}-\d{2}$/.test(String(r.target_date || '').slice(0, 10)) ? String(r.target_date).slice(0, 10) : null;
                    }
                }
            }

            // Actuals only come from the corresponding verified forecast record.
            const sortedDates = Array.from(dateMap.keys()).sort();
            const n = sortedDates.length;
            const rows = [];

            for (let i = 0; i < n; i++) {
                const date = sortedDates[i];
                const item = dateMap.get(date);
                const closePrice = item.closePrice;
                const targets = [item.timesfmTarget, item.timestralTarget, item.moiraiTarget].filter(Boolean);
                const actuals = [item.timesfmActual, item.timestralActual, item.moiraiActual].filter(v => v !== null && v !== undefined);
                const allTargetsMatch = targets.length <= 1 || targets.every(t => t === targets[0]);
                const allActualsMatch = actuals.length <= 1 || actuals.every(a => Math.abs(a - actuals[0]) < 1e-4);
                const sameTarget = allTargetsMatch && allActualsMatch;
                let nextDate = sameTarget && targets.length > 0 ? targets[0] : null;
                let nextActualPrice = sameTarget && actuals.length > 0 ? actuals[0] : null;

                // 🌟 向下相容歷史資料：若無新版 verification 結算資料，則 fallback 使用連續交易日次日真實收盤開獎
                if (nextActualPrice === null && i < n - 1) {
                    const fallbackNextDate = sortedDates[i + 1];
                    const nextItem = dateMap.get(fallbackNextDate);
                    if (nextItem && nextItem.closePrice !== null && nextItem.closePrice > 0) {
                        nextDate = fallbackNextDate;
                        nextActualPrice = nextItem.closePrice;
                    }
                }

                const actualReturnPct = (nextActualPrice !== null && nextActualPrice > 0 && closePrice !== null && closePrice > 0)
                    ? ((nextActualPrice - closePrice) / closePrice) * 100
                    : null;

                // TimesFM metrics
                let timesfmPot = null;
                let timesfmHit = null;
                let timesfmErrorPct = null;
                if (item.timesfmPred !== null && closePrice !== null && closePrice > 0) {
                    timesfmPot = ((item.timesfmPred - closePrice) / closePrice) * 100;
                }
                const tfActual = item.timesfmActual !== null ? item.timesfmActual : nextActualPrice;
                if (tfActual !== null && item.timesfmPred !== null && tfActual > 0) {
                    timesfmErrorPct = Math.abs(item.timesfmPred - tfActual) / tfActual * 100;
                    if (closePrice !== null && timesfmPot !== null) {
                        timesfmHit = Math.sign(item.timesfmPred - closePrice) === Math.sign(tfActual - closePrice);
                    }
                }

                // Timestral metrics
                let timestralPot = null;
                let timestralHit = null;
                let timestralErrorPct = null;
                if (item.timestralPred !== null && closePrice !== null && closePrice > 0) {
                    timestralPot = ((item.timestralPred - closePrice) / closePrice) * 100;
                }
                const tmActual = item.timestralActual !== null ? item.timestralActual : nextActualPrice;
                if (tmActual !== null && item.timestralPred !== null && tmActual > 0) {
                    timestralErrorPct = Math.abs(item.timestralPred - tmActual) / tmActual * 100;
                    if (closePrice !== null && timestralPot !== null) {
                        timestralHit = Math.sign(item.timestralPred - closePrice) === Math.sign(tmActual - closePrice);
                    }
                }

                // MOIRAI-2 metrics
                let moiraiPot = null;
                let moiraiHit = null;
                let moiraiErrorPct = null;
                if (item.moiraiPred !== null && closePrice !== null && closePrice > 0) {
                    moiraiPot = ((item.moiraiPred - closePrice) / closePrice) * 100;
                }
                const mrActual = item.moiraiActual !== null ? item.moiraiActual : nextActualPrice;
                if (mrActual !== null && item.moiraiPred !== null && mrActual > 0) {
                    moiraiErrorPct = Math.abs(item.moiraiPred - mrActual) / mrActual * 100;
                    if (closePrice !== null && moiraiPot !== null) {
                        moiraiHit = Math.sign(item.moiraiPred - closePrice) === Math.sign(mrActual - closePrice);
                    }
                }

                // Daily winner among active predictions
                let winner = null;
                if (nextActualPrice !== null) {
                    const validErrors = [];
                    if (timesfmErrorPct !== null) validErrors.push({ name: 'TimesFM', err: timesfmErrorPct });
                    if (timestralErrorPct !== null) validErrors.push({ name: 'Timestral', err: timestralErrorPct });
                    if (moiraiErrorPct !== null) validErrors.push({ name: 'MOIRAI-2', err: moiraiErrorPct });

                    if (validErrors.length > 1) {
                        validErrors.sort((a, b) => a.err - b.err);
                        if (Math.abs(validErrors[0].err - validErrors[1].err) < 0.05) {
                            winner = '平手';
                        } else {
                            winner = validErrors[0].name + ' 勝';
                        }
                    } else if (validErrors.length === 1) {
                        winner = validErrors[0].name;
                    }
                }

                rows.push({
                    date,
                    closePrice,
                    nextDate,
                    nextActualPrice,
                    actualReturnPct,
                    timesfmPred: item.timesfmPred,
                    timesfmPot,
                    timesfmHit,
                    timesfmErrorPct,
                    timestralPred: item.timestralPred,
                    timestralPot,
                    timestralHit,
                    timestralErrorPct,
                    moiraiPred: item.moiraiPred,
                    moiraiPot,
                    moiraiHit,
                    moiraiErrorPct,
                    winner,
                    ma60: item.ma60,
                    pullback_type: item.pullback_type,
                    pe: item.pe,
                    pb: item.pb,
                    trust_net_5d: item.trust_net_5d,
                    foreign_net_5d: item.foreign_net_5d
                });
            }

            // Return sorted descending (newest first for table display)
            return rows.reverse();
        },
        btAuditBadges() {
            const flags = (this.btDetail && this.btDetail.flags) || {};
            return [
                {
                    key: 'no_pretraining_contamination',
                    label: this.t('btp.flag_pretrain_label', '無預訓練污染'),
                    desc: this.t('btp.flag_pretrain_desc', '僅使用模型預訓練截止日之後的純淨樣本外區段'),
                    passed: Boolean(flags.no_pretraining_contamination)
                },
                {
                    key: 'no_oos_parameter_selection',
                    label: this.t('btp.flag_oos_label', '無樣本外選參'),
                    desc: this.t('btp.flag_oos_desc', '參數凍結或嚴格於 In-Sample 視窗決定'),
                    passed: Boolean(flags.no_oos_parameter_selection)
                },
                {
                    key: 'no_survivorship_bias',
                    label: this.t('btp.flag_surv_label', '無倖存者偏差'),
                    desc: this.t('btp.flag_surv_desc', '涵蓋歷史下市成分股與下市結算報酬'),
                    passed: Boolean(flags.no_survivorship_bias)
                },
                {
                    key: 'no_lookahead_verified',
                    label: this.t('btp.flag_lookahead_label', '嚴格 PIT 防前視'),
                    desc: this.t('btp.flag_lookahead_desc', '雙軌時間戳與開盤撮合禁止未來資訊洩漏'),
                    passed: Boolean(flags.no_lookahead_verified)
                }
            ];
        },
        modelScorecard() {
            const rows = this.dailyHistoryRows;
            if (!rows || !rows.length) return null;

            let tfCount = 0, tfHitCount = 0, tfErrorSum = 0, tfH2HCount = 0;
            let tmCount = 0, tmHitCount = 0, tmErrorSum = 0, tmH2HCount = 0;
            let mrCount = 0, mrHitCount = 0, mrErrorSum = 0, mrH2HCount = 0;
            let headToHeadCount = 0, tfWins = 0, tmWins = 0, mrWins = 0, ties = 0;

            for (const r of rows) {
                if (r.nextActualPrice === null) continue;

                const hasTf = r.timesfmErrorPct !== null;
                const hasTm = r.timestralErrorPct !== null;
                const hasMr = r.moiraiErrorPct !== null;

                if (hasTf) {
                    tfCount++;
                    tfErrorSum += r.timesfmErrorPct;
                    if (r.timesfmHit === true) tfHitCount++;
                }

                if (hasTm) {
                    tmCount++;
                    tmErrorSum += r.timestralErrorPct;
                    if (r.timestralHit === true) tmHitCount++;
                }

                if (hasMr) {
                    mrCount++;
                    mrErrorSum += r.moiraiErrorPct;
                    if (r.moiraiHit === true) mrHitCount++;
                }

                const activeInDay = (hasTf ? 1 : 0) + (hasTm ? 1 : 0) + (hasMr ? 1 : 0);
                if (activeInDay >= 2) {
                    headToHeadCount++;
                    if (hasTf) tfH2HCount++;
                    if (hasTm) tmH2HCount++;
                    if (hasMr) mrH2HCount++;

                    if (r.winner === 'TimesFM 勝') tfWins++;
                    else if (r.winner === 'Timestral 勝') tmWins++;
                    else if (r.winner === 'MOIRAI-2 勝') mrWins++;
                    else if (r.winner === '平手') ties++;
                }
            }

            if (tfCount === 0 && tmCount === 0 && mrCount === 0) return null;

            const tfHitRate = tfCount > 0 ? (tfHitCount / tfCount) * 100 : null;
            const tfMape = tfCount > 0 ? (tfErrorSum / tfCount) : null;

            const tmHitRate = tmCount > 0 ? (tmHitCount / tmCount) * 100 : null;
            const tmMape = tmCount > 0 ? (tmErrorSum / tmCount) : null;

            const mrHitRate = mrCount > 0 ? (mrHitCount / mrCount) * 100 : null;
            const mrMape = mrCount > 0 ? (mrErrorSum / mrCount) : null;

            const candidates = [
                { name: 'TimesFM', count: tfCount, hitRate: tfHitRate, mape: tfMape, wins: tfWins },
                { name: 'Timestral', count: tmCount, hitRate: tmHitRate, mape: tmMape, wins: tmWins },
                { name: 'MOIRAI-2', count: mrCount, hitRate: mrHitRate, mape: mrMape, wins: mrWins }
            ];

            const eligible = candidates.filter(c => c.count >= 2 && c.hitRate !== null && c.hitRate >= 50.0);

            let overallWinner = '模型表現均衡';
            let winningModel = null;

            if (eligible.length === 0) {
                winningModel = null;
                const active = candidates.filter(c => c.count >= 2 && c.hitRate !== null);
                if (active.length > 0 && active.every(c => c.hitRate < 50.0)) {
                    overallWinner = '各模型於該股方向勝率皆低於 50%，建議以均線支撐與籌碼為主';
                } else {
                    overallWinner = '驗證樣本累積中（需至少 2 日開獎紀錄且方向勝率 ≥ 50%）';
                }
            } else {
                eligible.sort((a, b) => {
                    if (Math.abs(a.hitRate - b.hitRate) >= 5.0) {
                        return b.hitRate - a.hitRate;
                    }
                    if (a.wins !== b.wins) {
                        return b.wins - a.wins;
                    }
                    return (a.mape || 999) - (b.mape || 999);
                });

                if (eligible.length > 1 && Math.abs(eligible[0].hitRate - eligible[1].hitRate) < 5.0 && eligible[0].wins === eligible[1].wins && Math.abs((eligible[0].mape || 0) - (eligible[1].mape || 0)) < 0.01) {
                    winningModel = null;
                    overallWinner = `該股歷史表現：模型實力相當（方向勝率 ${eligible[0].hitRate.toFixed(1)}% · 平均誤差 ±${eligible[0].mape.toFixed(2)}%）`;
                } else {
                    winningModel = eligible[0].name;
                    overallWinner = `該股表現較佳：${winningModel}（方向勝率 ${eligible[0].hitRate.toFixed(1)}% · 平均誤差 ±${eligible[0].mape.toFixed(2)}%）`;
                }
            }

            return {
                headToHeadCount,
                ties,
                timesfm: {
                    count: tfCount,
                    hitCount: tfHitCount,
                    hitRate: tfHitRate !== null ? tfHitRate.toFixed(1) : '-',
                    mape: tfMape !== null ? tfMape.toFixed(2) : '-',
                    wins: tfWins,
                    h2hCount: tfH2HCount,
                    isLeader: winningModel === 'TimesFM',
                    lowHitWarning: tfCount >= 2 && tfHitRate !== null && tfHitRate < 50
                },
                timestral: {
                    count: tmCount,
                    hitCount: tmHitCount,
                    hitRate: tmHitRate !== null ? tmHitRate.toFixed(1) : '-',
                    mape: tmMape !== null ? tmMape.toFixed(2) : '-',
                    wins: tmWins,
                    h2hCount: tmH2HCount,
                    isLeader: winningModel === 'Timestral',
                    lowHitWarning: tmCount >= 2 && tmHitRate !== null && tmHitRate < 50
                },
                moirai: {
                    count: mrCount,
                    hitCount: mrHitCount,
                    hitRate: mrHitRate !== null ? mrHitRate.toFixed(1) : '-',
                    mape: mrMape !== null ? mrMape.toFixed(2) : '-',
                    wins: mrWins,
                    h2hCount: mrH2HCount,
                    isLeader: winningModel === 'MOIRAI-2',
                    lowHitWarning: mrCount >= 2 && mrHitRate !== null && mrHitRate < 50
                },
                overallWinner
            };
        }
    },
    methods: {
        formatPerformancePercent(value, digits = 1) {
            const number = Number(value);
            return value === null || value === undefined || !Number.isFinite(number)
                ? '—' : `${(number * 100).toFixed(digits)}%`;
        },
        performanceParams(market = this.performanceMarket) {
            const params = new URLSearchParams({ market, window: String(this.performanceWindow),
                horizon: String(this.performanceHorizon), target_type: 'price', limit: '100' });
            if (this.performanceRevision.trim()) params.set('model_revision', this.performanceRevision.trim());
            return params;
        },
        async loadPerformance(retryOn503 = true) {
            const requestId = ++this.performanceRequestId;
            this.performanceLoading = true;
            this.performanceError = '';
            const params = this.performanceParams().toString();
            try {
                const [stocks, models] = await Promise.all([
                    fetch(`/api/v1/performance/stocks?${params}`),
                    fetch(`/api/v1/performance/models?${params}`)
                ]);
                if (retryOn503 && (stocks.status === 503 || models.status === 503)) {
                    await new Promise(r => setTimeout(r, 600));
                    if (requestId !== this.performanceRequestId) return;
                    return await this.loadPerformance(false);
                }
                if (!stocks.ok || !models.ok) throw new Error('目前無法讀取已驗證的預測資料');
                const [stockData, modelData] = await Promise.all([stocks.json(), models.json()]);
                if (requestId !== this.performanceRequestId) return;
                this.performanceStocks = stockData;
                this.performanceModels = modelData;
                if (this.resolvedTicker) this.loadHistoryPerformance(this.resolvedTicker, this.historyRequestId);
            } catch (error) {
                if (requestId !== this.performanceRequestId) return;
                this.performanceStocks = null;
                this.performanceModels = null;
                this.performanceError = '目前無法取得預測成績，請稍後重試。';
            } finally {
                if (requestId === this.performanceRequestId) this.performanceLoading = false;
            }
        },
        async loadHistoryPerformance(ticker, requestId, retryOn503 = true) {
            this.historyPerformance = null;
            this.historyPerformanceError = '';
            const market = /\.(TW|TWO)$/i.test(ticker) || /^\d+$/.test(ticker) ? 'TW'
                : (/\.T$/i.test(ticker) ? 'JP' : 'US');
            try {
                let response = await fetch(`/api/v1/performance/tickers/${encodeURIComponent(ticker)}?${this.performanceParams(market)}`);
                if (retryOn503 && response.status === 503) {
                    await new Promise(r => setTimeout(r, 600));
                    if (requestId !== this.historyRequestId) return;
                    response = await fetch(`/api/v1/performance/tickers/${encodeURIComponent(ticker)}?${this.performanceParams(market)}`);
                }
                if (!response.ok) throw new Error('performance unavailable');
                const data = await response.json();
                if (requestId === this.historyRequestId) this.historyPerformance = data;
            } catch (error) {
                if (requestId === this.historyRequestId) this.historyPerformanceError = '成績暫時無法取得，請稍後重試。';
            }
        },
        toggleTheme() {
            this.isDark = !this.isDark;
            const themeStr = this.isDark ? 'dark' : 'light';
            localStorage.setItem('theme_v20261013', themeStr);
            localStorage.setItem('theme', themeStr);
            this.applyTheme();
            chartManager.updateTheme(this.isDark);
            updateBacktestPaperChartsTheme(this.isDark);
        },
        applyTheme() {
            const scheme = this.isDark ? 'dark' : 'light';
            if (this.isDark) {
                document.documentElement.classList.add('dark');
            } else {
                document.documentElement.classList.remove('dark');
            }
            document.documentElement.style.colorScheme = scheme;
            document.querySelector('meta[name="color-scheme"]')?.setAttribute('content', scheme);
        },
        toggleLocale() {
            this.currentLocale = this.currentLocale === 'zh' ? 'en' : 'zh';
            localStorage.setItem('stock_quant_locale', this.currentLocale);
            this.applyLocale();
            this.showToast(this.currentLocale === 'zh' ? '已切換為繁體中文' : 'Language switched to English');
        },
        applyLocale() {
            if (typeof document !== 'undefined' && document.documentElement) {
                document.documentElement.lang = this.currentLocale === 'en' ? 'en' : 'zh-TW';
            }
        },
        t(key, fallback = '') {
            const loc = this.currentLocale === 'en' ? 'en' : 'zh';
            return I18N_MESSAGES[loc]?.[key] ?? I18N_MESSAGES.zh?.[key] ?? fallback ?? key;
        },
        translateSessionStatus(statusLabel) {
            if (!statusLabel || this.currentLocale !== 'en') return statusLabel || '';
            return SESSION_STATUS_EN[statusLabel] || statusLabel;
        },
        async loadMacro() {
            try {
                this.macro = await ApiClient.getMacroLatest();
            } catch (e) {
                console.error("Failed to load macro", e);
            }
        },
        async refreshMacro() {
            this.macroRefreshing = true;
            try {
                const { summary, polymarket } = await ApiClient.refreshMacro();
                if (summary) {
                    this.macro = {
                        ...this.macro,
                        fed_rate: summary.fed_rate,
                        earnings_calendar: summary.earnings_calendar,
                        commodities: summary.commodities,
                        economic_calendar: summary.economic_calendar,
                        catalyst_alerts: summary.catalyst_alerts,
                        polymarket: polymarket || this.macro.polymarket
                    };
                    this.showToast('總經與行事曆已即時同步！');
                } else {
                    this.showToast('更新失敗，請稍後再試');
                }
            } catch (e) {
                console.error("Failed to refresh macro", e);
                this.showToast('更新發生錯誤');
            } finally {
                this.macroRefreshing = false;
            }
        },
        toggleMacroDetails() {
            this.showMacroDetails = !this.showMacroDetails;
            localStorage.setItem('stock_show_macro_details', this.showMacroDetails);
        },
        async loadStats() {
            try {
                const data = await ApiClient.getStatsSummary();
                if (data.success) {
                    this.stats = data;
                }
            } catch (e) {
                console.error("Failed to load stats", e);
            }
        },
        async loadMarketStats() {
            try {
                this.marketStats = await ApiClient.getMarketStats();
            } catch (e) {
                console.error("Failed to load market stats", e);
            }
        },
        async loadAvailableDates() {
            try {
                const data = await ApiClient.getInstitutionalDates();
                if (Array.isArray(data)) {
                    this.availableDates = data;
                }
            } catch (e) {
                console.error("Failed to load available dates", e);
            }
        },
        async loadInstitutionalFlows() {
            this.instLoading = true;
            try {
                this.institutionalFlows = await ApiClient.getInstitutionalFlows({
                    orderBy: this.instOrderBy,
                    sortDir: this.instSortDir,
                    market: this.instMarket,
                    date: this.instSelectedDate,
                    limit: 30
                });
                this.prefetchVisibleProfiles(this.institutionalFlows.map(i => i.ticker));
            } catch (e) {
                console.error("Failed to load institutional flows", e);
            } finally {
                this.instLoading = false;
            }
        },
        async syncInstitutionalNow() {
            if (this.instSyncing) return;
            this.instSyncing = true;
            try {
                await ApiClient.syncInstitutionalFlows();
                this.showToast('已在背景啟動三大法人歷史籌碼增量同步，正在更新至最新交易日！', 'success');
                setTimeout(async () => {
                    await Promise.all([
                        this.loadMarketStats(),
                        this.loadAvailableDates()
                    ]);
                    if (this.availableDates.length > 0) {
                        this.instSelectedDate = this.availableDates[0];
                    }
                    await this.loadInstitutionalFlows();
                    this.instSyncing = false;
                }, 3500);
            } catch (e) {
                this.showToast('法人籌碼同步啟動失敗: ' + (e.message || e), 'error');
                this.instSyncing = false;
            }
        },
        async loadData(retryCount = 0) {
            this.loading = true;
            this.loadError = '';
            try {
                const targetIndex = (this.selectedMarkets && this.selectedMarkets.length > 0)
                    ? this.selectedMarkets.filter(m => m !== 'ALL').join(',')
                    : this.selectedIndex;
                const data = await ApiClient.getPredictions({
                    strategy: this.selectedStrategy,
                    indexName: targetIndex,
                    limit: 60
                });
                this.records = data.data || [];
                this.prefetchVisibleProfiles(this.records.map(r => r.ticker));
                // 計算候選標的之最新批次時間戳記 (優先使用 API 回傳，備援計算所有記錄之 MAX 時間戳，避免被單一歷史記錄誤導)
                const maxRecordTs = this.records.reduce((max, r) => {
                    const ts = r.data_as_of || r.timestamp || '';
                    return ts > max ? ts : max;
                }, '');
                const effectiveTs = data.latest_batch_timestamp || maxRecordTs || '';
                this.batchTimestamp = effectiveTs ? effectiveTs.replace('T', ' ').substring(0, 19) : '';
                this.batchDate = data.batch_date || (effectiveTs ? effectiveTs.substring(0, 10) : '');
                this.batchStale = Boolean(data.is_stale || this.records.some(r => r.is_stale));
            } catch (e) {
                if (retryCount < 2) {
                    console.warn(`[loadData] 遇到暫時性連線異常，將於 600ms 後進行第 ${retryCount + 1}/2 次自動重試...`, e);
                    await new Promise(r => setTimeout(r, 600));
                    return await this.loadData(retryCount + 1);
                }
                this.records = [];
                this.batchDate = '';
                this.batchTimestamp = '';
                this.batchStale = false;
                this.loadError = '暫時無法取得日報，請重新整理。';
                console.error("Failed to load strategy data", e);
            } finally {
                this.loading = false;
            }
        },
        async loadHistory() {
            const query = this.searchTicker.trim();
            if (!query) return;
            const requestId = ++this.historyRequestId;
            this.historyLoading = true;
            this.hasSearched = true;
            this.historyError = '';
            this.historyRecords = [];
            this.historyPerformance = null;
            this.historyPerformanceError = '';
            this.tickerInstHistory = [];
            chartManager.destroy('pricePredictChart');
            chartManager.destroy('instChart');
            this.resolvedTicker = '';
            this.resolvedName = '';
            this.historyCompanyData = null;
            this.historyEarningsList = [];
            this.historyDetailsCollapsed = false;
            this.historyDecisionVerdict = null;
            this.historyDecisionLoading = false;
            this.updateUrl();

            try {
                const resolution = await ApiClient.resolveTicker(query);
                if (requestId !== this.historyRequestId) return;
                this.resolvedTicker = resolution.ticker;
                this.resolvedName = resolution.name || '';
                this.searchTicker = this.formatTicker(resolution.ticker);
                this.updateUrl(true);
                this.loadHistoryPerformance(resolution.ticker, requestId);

                // 若非台股標的且當前子頁籤為標案或股權網絡，自動重設為基本面與新聞
                if (!this.isTwStock(resolution.ticker) && (this.historyDetailSubTab === 'tender' || this.historyDetailSubTab === 'network')) {
                    this.historyDetailSubTab = 'profile';
                }

                // 並行啟動個股情報中心與綜合決策裁判查詢
                this.loadHistoryCompanyData(resolution.ticker, requestId);
                this.loadHistoryDecision(resolution.ticker, requestId);

                const [historyData, instData] = await Promise.all([
                    ApiClient.getPredictionHistory(resolution.ticker, 240).catch(() => []),
                    ApiClient.getInstitutionalHistory(resolution.ticker, 60).catch(() => [])
                ]);

                if (requestId !== this.historyRequestId) return;
                this.historyRecords = historyData;
                this.tickerInstHistory = instData;

                this.$nextTick(() => {
                    if (this.historyRecords.length > 0) {
                        this.renderPricePredictChart();
                    }
                    if (this.tickerInstHistory.length > 0) {
                        this.renderInstChart();
                    }
                });
            } catch (e) {
                if (requestId !== this.historyRequestId) return;
                this.historyError = e.message || '查詢服務暫時無法使用，請稍後再試。';
                console.error("Failed to load ticker history", e);
            } finally {
                if (requestId === this.historyRequestId) {
                    this.historyLoading = false;
                }
            }
        },
        async loadHistoryDecision(ticker, requestId = null, forceRefresh = false) {
            if (!ticker) return;
            this.historyDecisionLoading = true;
            try {
                const res = await ApiClient.getStockDecision(ticker, forceRefresh);
                if (requestId !== null && requestId !== this.historyRequestId) return;
                if (res && res.verdict) {
                    this.historyDecisionVerdict = res.verdict;
                }
            } catch (e) {
                console.warn("Failed to load stock decision verdict:", e);
                if (requestId !== null && requestId !== this.historyRequestId) return;
            } finally {
                if (!requestId || requestId === this.historyRequestId) {
                    this.historyDecisionLoading = false;
                }
            }
        },
        async loadHistoryCompanyData(ticker, requestId) {
            if (!ticker) return;
            this.historyCompanyLoading = true;

            // Fast-path: SWR 快取即時預先水合
            if (this.companyProfileCache[ticker]) {
                this.historyCompanyData = { ...this.companyProfileCache[ticker] };
            } else {
                this.historyCompanyData = {
                    ticker: ticker,
                    name: this.resolvedName || ticker,
                    industry: '載入中...',
                    business_summary: '正在檢索基本資料與即時新聞...',
                    recent_news: []
                };
            }

            if (this.drawerEarningsMap[ticker]) {
                this.historyEarningsList = this.drawerEarningsMap[ticker];
            } else {
                this.historyEarningsList = [];
            }

            try {
                const isTw = this.isTwStock(ticker);
                const [profRes, netRes, earnRes, tenderRes, mopsRes] = await Promise.allSettled([
                    ApiClient.getCompanyProfile(ticker),
                    isTw ? ApiClient.getCompanyNetwork(ticker) : Promise.resolve(null),
                    ApiClient.getTickerEarningsCalls(ticker),
                    isTw ? ApiClient.getCompanyTender(ticker) : Promise.resolve(null),
                    isTw ? ApiClient.getMopsIntel(ticker) : Promise.resolve(null)
                ]);

                if (requestId !== this.historyRequestId) return;

                const prof = (profRes.status === 'fulfilled' && profRes.value) ? profRes.value : (this.companyProfileCache[ticker] || {});
                let net = (netRes.status === 'fulfilled') ? netRes.value : (prof.company_network || null);
                if (net && net.data) net = net.data;
                const earnVal = (earnRes.status === 'fulfilled' && earnRes.value) ? earnRes.value : null;
                const earnList = earnVal ? (earnVal.data || earnVal.items || (Array.isArray(earnVal) ? earnVal : [])) : [];
                let tender = (tenderRes.status === 'fulfilled') ? tenderRes.value : (prof.company_tender || null);
                if (tender && tender.data) tender = tender.data;
                const mopsVal = (mopsRes.status === 'fulfilled' && mopsRes.value && mopsRes.value.success) ? mopsRes.value : (prof.mops_intel || null);

                this.historyEarningsList = Array.isArray(earnList) ? earnList : [];
                this.drawerEarningsMap[ticker] = this.historyEarningsList;

                const fullData = {
                    ...prof,
                    ticker: ticker,
                    name: prof.name || this.resolvedName || ticker,
                    company_network: net,
                    company_tender: tender,
                    mops_intel: mopsVal
                };

                if (net) {
                    if (!fullData.links) fullData.links = {};
                    if (net.web_url) fullData.links.network_graph = net.web_url;
                    if (net.image_url) fullData.links.network_image = net.image_url;
                }

                this.historyCompanyData = fullData;
                this.companyProfileCache[ticker] = fullData;
            } catch (e) {
                console.warn(`Failed to load history company data for ${ticker}:`, e);
            } finally {
                if (requestId === this.historyRequestId) {
                    this.historyCompanyLoading = false;
                }
            }
        },
        toggleHistoryDetails() {
            this.historyDetailsCollapsed = !this.historyDetailsCollapsed;
        },
        setHistoryDetailSubTab(tab) {
            this.historyDetailSubTab = tab;
            const ticker = this.resolvedTicker || this.searchTicker;
            if (!ticker) return;
            if (tab === 'tender' && (!this.historyCompanyData || !this.historyCompanyData.company_tender)) {
                this.ensureCompanyTenderLoaded(ticker);
            } else if (tab === 'network' && (!this.historyCompanyData || !this.historyCompanyData.company_network)) {
                this.ensureCompanyNetworkLoaded(ticker);
            } else if (tab === 'mops' && (!this.historyCompanyData || !this.historyCompanyData.mops_intel)) {
                this.ensureMopsIntelLoaded(ticker);
            }
        },
        togglePriceChartSeries(seriesKey) {
            if (this.priceChartVisibility[seriesKey] === undefined) return;
            this.priceChartVisibility[seriesKey] = !this.priceChartVisibility[seriesKey];
            const updated = typeof chartManager.setDatasetVisibility === 'function' &&
                chartManager.setDatasetVisibility('pricePredictChart', seriesKey, this.priceChartVisibility[seriesKey]);
            if (!updated && typeof chartManager.renderPricePredictChart === 'function') {
                this.renderPricePredictChart();
            }
        },
        setPriceChartRange(range) {
            this.priceChartRange = String(range);
            const ok = typeof chartManager.setPriceChartRange === 'function' &&
                chartManager.setPriceChartRange(range === 'ALL' ? 0 : Number(range));
            if (!ok) {
                this.renderPricePredictChart();
            }
        },
        zoomPriceChartIn() {
            this.priceChartRange = 'CUSTOM';
            if (typeof chartManager.zoomPriceChart === 'function') {
                chartManager.zoomPriceChart(1.3);
            }
        },
        zoomPriceChartOut() {
            this.priceChartRange = 'CUSTOM';
            if (typeof chartManager.zoomPriceChart === 'function') {
                chartManager.zoomPriceChart(0.75);
            }
        },
        panPriceChartLeft() {
            this.priceChartRange = 'CUSTOM';
            if (typeof chartManager.panPriceChart === 'function') {
                chartManager.panPriceChart(-0.35);
            }
        },
        panPriceChartRight() {
            this.priceChartRange = 'CUSTOM';
            if (typeof chartManager.panPriceChart === 'function') {
                chartManager.panPriceChart(0.35);
            }
        },
        resetPriceChartZoom() {
            this.priceChartRange = 'ALL';
            if (typeof chartManager.resetPriceChartZoom === 'function') {
                chartManager.resetPriceChartZoom();
            }
        },
        renderPricePredictChart() {
            this.$nextTick(() => {
                if (typeof chartManager.renderPricePredictChart === 'function') {
                    const rangeDays = (this.priceChartRange === 'ALL' || this.priceChartRange === 'CUSTOM') ? 0 : Number(this.priceChartRange);
                    chartManager.renderPricePredictChart('pricePredictChartCanvas', this.historyRecords, this.isDark, this.priceChartVisibility, rangeDays);
                } else {
                    console.warn("chartManager.renderPricePredictChart is not available on active instance");
                }
            });
        },
        renderInstChart() {
            this.$nextTick(() => {
                if (typeof chartManager.renderInstChart === 'function') {
                    chartManager.renderInstChart('instChartCanvas', this.tickerInstHistory, this.isDark);
                }
            });
        },
        async loadBrokerTrend() {
            if (!this.brokerSearchTicker.trim()) return;
            this.brokerLoading = true;
            try {
                const ticker = this.brokerSearchTicker.trim().toUpperCase();
                const [dataTrend, dataSummary] = await Promise.all([
                    ApiClient.getBrokerTrend(ticker, this.brokerDays, 8).catch(() => ({ dates: [], series: [] })),
                    ApiClient.getBrokerSummary(ticker, this.brokerDays).catch(() => ({}))
                ]);

                this.brokerDates = dataTrend.dates || [];
                this.brokerSeries = dataTrend.series || [];
                this.brokerSummary = dataSummary || {};

                if (this.brokerSeries.length > 0) {
                    this.renderBrokerChart();
                }
            } catch (e) {
                console.error("Failed to load broker trend", e);
            } finally {
                this.brokerLoading = false;
            }
        },
        renderBrokerChart() {
            this.$nextTick(() => {
                chartManager.renderBrokerChart('brokerChartCanvas', this.brokerDates, this.brokerSeries, this.isDark);
            });
        },
        async toggleRowDrawer(ticker, targetTab = null) {
            this.hideCompanyHover(true);
            if (this.expandedDrawerTicker === ticker) {
                if (targetTab && this.drawerActiveSubTab !== targetTab) {
                    this.drawerActiveSubTab = targetTab;
                    if (targetTab === 'network' && (!this.expandedDrawerData || !this.expandedDrawerData.company_network)) {
                        this.ensureCompanyNetworkLoaded(ticker);
                    } else if (targetTab === 'tender' && (!this.expandedDrawerData || !this.expandedDrawerData.company_tender)) {
                        this.ensureCompanyTenderLoaded(ticker);
                    } else if (targetTab === 'mops' && (!this.expandedDrawerData || !this.expandedDrawerData.mops_intel)) {
                        this.ensureMopsIntelLoaded(ticker);
                    }
                    return;
                }
                this.expandedDrawerTicker = null;
                this.expandedDrawerData = null;
                return;
            }

            this.expandedDrawerTicker = ticker;
            this.drawerActiveSubTab = targetTab || 'profile';

            // Also load earnings call history for this ticker
            this.loadTickerEarnings(ticker);

            if (this.isTwStock(ticker)) {
                this.ensureCompanyNetworkLoaded(ticker);
                this.ensureCompanyTenderLoaded(ticker);
                if (targetTab === 'mops') {
                    this.ensureMopsIntelLoaded(ticker);
                }
            }

            if (this.companyProfileCache[ticker]) {
                this.expandedDrawerData = this.companyProfileCache[ticker];
                this.expandedDrawerLoading = false;
                if (targetTab === 'network' && !this.expandedDrawerData.company_network) {
                    this.ensureCompanyNetworkLoaded(ticker);
                } else if (targetTab === 'tender' && !this.expandedDrawerData.company_tender) {
                    this.ensureCompanyTenderLoaded(ticker);
                } else if (targetTab === 'mops' && !this.expandedDrawerData.mops_intel) {
                    this.ensureMopsIntelLoaded(ticker);
                }
                return;
            }

            this.expandedDrawerLoading = true;
            this.expandedDrawerData = {
                ticker: ticker,
                name: ticker,
                industry: '載入中...',
                business_summary: '正在連線 2md 即時爬取公司基本資料與新聞...',
                recent_news: []
            };

            try {
                const data = await ApiClient.getCompanyProfile(ticker);
                if (data && data.ticker) {
                    const prevActive = (this.expandedDrawerTicker === ticker && this.expandedDrawerData) ? this.expandedDrawerData : {};
                    const prevCached = this.companyProfileCache[ticker] || {};
                    const merged = {
                        ...prevCached,
                        ...prevActive,
                        ...data,
                        company_network: data.company_network || prevActive.company_network || prevCached.company_network,
                        company_tender: data.company_tender || prevActive.company_tender || prevCached.company_tender,
                        mops_intel: data.mops_intel || prevActive.mops_intel || prevCached.mops_intel,
                    };
                    this.companyProfileCache[ticker] = merged;
                    if (this.expandedDrawerTicker === ticker) {
                        this.expandedDrawerData = merged;
                    }
                }
            } catch (e) {
                console.debug("Failed to load company profile drawer:", e);
            } finally {
                if (this.expandedDrawerTicker === ticker) {
                    this.expandedDrawerLoading = false;
                }
            }
        },
        async ensureCompanyNetworkLoaded(ticker) {
            if (!ticker) return;
            try {
                let net = await ApiClient.getCompanyNetwork(ticker);
                if (net && net.data) net = net.data;
                if (net && (net.name || net.relationships)) {
                    if (this.companyProfileCache[ticker]) {
                        this.companyProfileCache[ticker].company_network = net;
                        if (!this.companyProfileCache[ticker].links) this.companyProfileCache[ticker].links = {};
                        if (net.web_url) this.companyProfileCache[ticker].links.network_graph = net.web_url;
                        if (net.image_url) this.companyProfileCache[ticker].links.network_image = net.image_url;
                    }
                    if (this.hoverVisible && this.hoverData?.ticker === ticker) {
                        this.hoverData.company_network = net;
                    }
                    // 僅在當前展開抽屜仍是該股票時才寫入抽屜狀態，防止切換標的造成串台 (Codex P2)
                    if (this.expandedDrawerTicker === ticker) {
                        if (!this.expandedDrawerData) this.expandedDrawerData = { ticker };
                        this.expandedDrawerData.company_network = net;
                        if (!this.expandedDrawerData.links) this.expandedDrawerData.links = {};
                        if (net.web_url) this.expandedDrawerData.links.network_graph = net.web_url;
                        if (net.image_url) this.expandedDrawerData.links.network_image = net.image_url;
                    }
                    if (this.historyCompanyData && (this.historyCompanyData.ticker === ticker || this.resolvedTicker === ticker || this.searchTicker === ticker)) {
                        this.historyCompanyData.company_network = net;
                        if (!this.historyCompanyData.links) this.historyCompanyData.links = {};
                        if (net.web_url) this.historyCompanyData.links.network_graph = net.web_url;
                        if (net.image_url) this.historyCompanyData.links.network_image = net.image_url;
                    }
                }
            } catch (e) {
                console.debug("Failed to lazily load company network:", e);
            }
        },
        async ensureCompanyTenderLoaded(ticker) {
            if (!ticker || !this.isTwStock(ticker)) return;
            if (this.expandedDrawerData?.ticker === ticker && this.expandedDrawerData?.company_tender) return;
            this.companyTenderLoading = true;
            try {
                let tender = await ApiClient.getCompanyTender(ticker);
                if (tender && tender.data) tender = tender.data;
                if (tender) {
                    if (this.companyProfileCache[ticker]) {
                        this.companyProfileCache[ticker].company_tender = tender;
                    }
                    if (this.hoverVisible && this.hoverData?.ticker === ticker) {
                        this.hoverData.company_tender = tender;
                    }
                    // 僅在當前展開抽屜仍是該股票時才寫入抽屜狀態，防止切換標的造成串台 (Codex P2)
                    if (this.expandedDrawerTicker === ticker) {
                        if (!this.expandedDrawerData) this.expandedDrawerData = { ticker };
                        this.expandedDrawerData.company_tender = tender;
                    }
                    if (this.historyCompanyData && (this.historyCompanyData.ticker === ticker || this.resolvedTicker === ticker || this.searchTicker === ticker)) {
                        this.historyCompanyData.company_tender = tender;
                    }
                }
            } catch (e) {
                console.debug("Failed to lazily load company tender:", e);
            } finally {
                if (this.expandedDrawerTicker === ticker) {
                    this.companyTenderLoading = false;
                }
            }
        },
        async ensureMopsIntelLoaded(ticker) {
            if (!ticker || !this.isTwStock(ticker)) return;
            const hasDrawer = this.expandedDrawerData?.ticker === ticker && this.expandedDrawerData?.mops_intel;
            const hasHistory = this.historyCompanyData?.ticker === ticker && this.historyCompanyData?.mops_intel;
            if (hasDrawer && hasHistory) return;
            this.mopsIntelLoading = true;
            try {
                const mops = await ApiClient.getMopsIntel(ticker);
                if (mops && mops.success) {
                    if (this.companyProfileCache[ticker]) {
                        this.companyProfileCache[ticker].mops_intel = mops;
                    }
                    if (this.expandedDrawerTicker === ticker) {
                        if (!this.expandedDrawerData) this.expandedDrawerData = { ticker };
                        this.expandedDrawerData.mops_intel = mops;
                    }
                    if (this.historyCompanyData && (this.historyCompanyData.ticker === ticker || this.resolvedTicker === ticker || this.searchTicker === ticker)) {
                        this.historyCompanyData.mops_intel = mops;
                    }
                }
            } catch (e) {
                console.debug("Failed to lazily load MOPS intel:", e);
            } finally {
                if (this.expandedDrawerTicker === ticker || this.resolvedTicker === ticker || this.searchTicker === ticker) {
                    this.mopsIntelLoading = false;
                }
            }
        },
        async loadUpcomingEarnings() {
            this.earningsLoading = true;
            try {
                const res = await ApiClient.getUpcomingEarningsCalls({
                    market: this.earningsMarket,
                    days: 30,
                    isWeightStock: this.earningsWeightOnly ? true : null,
                    timeFilter: this.earningsTimeFilter,
                    limit: 50
                });
                if (res && res.data) {
                    this.upcomingEarningsCalls = res.data;
                    this.earningsTodayCount = res.today_count || 0;
                    this.earningsUpcomingCount = res.upcoming_count || 0;
                    this.earningsPastCount = res.past_count || 0;
                }
            } catch (e) {
                console.warn("Failed to load upcoming earnings calls:", e);
            } finally {
                this.earningsLoading = false;
            }
        },
        setEarningsTimeFilter(tf) {
            this.earningsTimeFilter = tf;
            this.loadUpcomingEarnings();
        },
        setCalendarTimeFilter(tf) {
            this.calendarTimeFilter = tf;
        },
        setEarningsMarket(m) {
            this.earningsMarket = m;
            this.loadUpcomingEarnings();
            if (this.showEarningsModal) {
                this.loadCalendarData();
            }
        },
        toggleEarningsWeightOnly() {
            this.earningsWeightOnly = !this.earningsWeightOnly;
            this.loadUpcomingEarnings();
        },
        async loadTickerEarnings(ticker) {
            if (!ticker) return;
            if (this.drawerEarningsMap[ticker]) return;
            this.drawerEarningsLoading = true;
            try {
                const res = await ApiClient.getTickerEarningsCalls(ticker);
                if (res && res.data) {
                    this.drawerEarningsMap[ticker] = res.data;
                } else {
                    this.drawerEarningsMap[ticker] = [];
                }
            } catch (e) {
                console.warn(`Failed to load earnings for ${ticker}:`, e);
                this.drawerEarningsMap[ticker] = [];
            } finally {
                this.drawerEarningsLoading = false;
            }
        },
        async openEarningsCalendar() {
            const d = new Date();
            this.calendarTodayStr = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
            this.showEarningsModal = true;
            this.openNativeDialog('earningsCalendar', 'earningsCalendarDialog');
            await this.loadCalendarData();
        },
        closeEarningsCalendar() {
            this.closeNativeDialog('earningsCalendar', 'earningsCalendarDialog');
        },
        toggleCalendarTimezone() {
            this.calendarTimezone = this.calendarTimezone === 'CST' ? 'EST' : 'CST';
        },
        async changeCalendarMonth(delta) {
            let m = this.calendarMonth + delta;
            let y = this.calendarYear;
            if (m > 12) {
                m = 1;
                y++;
            } else if (m < 1) {
                m = 12;
                y--;
            }
            this.calendarMonth = m;
            this.calendarYear = y;
            await this.loadCalendarData();
        },
        async loadCalendarData() {
            this.calendarLoading = true;
            try {
                const res = await ApiClient.getEarningsCalendar(
                    this.calendarYear,
                    this.calendarMonth,
                    this.earningsMarket
                );
                if (res && res.data) {
                    this.calendarData = res.data;
                }
            } catch (e) {
                console.warn("Failed to load earnings calendar:", e);
            } finally {
                this.calendarLoading = false;
            }
        },
        isCallMatchingSearch(call, query) {
            if (!query) return true;
            const q = query.trim().toLowerCase();
            if (!q) return true;
            return !!(
                (call.ticker && call.ticker.toLowerCase().includes(q)) ||
                (call.name && call.name.toLowerCase().includes(q)) ||
                (call.remarks && call.remarks.toLowerCase().includes(q)) ||
                (call.financial_period && call.financial_period.toLowerCase().includes(q)) ||
                (call.guidance_summary && call.guidance_summary.toLowerCase().includes(q)) ||
                (call.guidance_outlook && call.guidance_outlook.toLowerCase().includes(q)) ||
                (call.guidance_margin && call.guidance_margin.toLowerCase().includes(q)) ||
                (call.guidance_capex && call.guidance_capex.toLowerCase().includes(q)) ||
                (call.guidance_qa && call.guidance_qa.toLowerCase().includes(q))
            );
        },
        isDayMatchingCalendarSearch(day, query) {
            if (!query) return true;
            const q = query.trim().toLowerCase();
            if (!q) return true;
            if (day.summary_companies && day.summary_companies.toLowerCase().includes(q)) return true;
            if (day.calls && day.calls.some(c => this.isCallMatchingSearch(c, q))) return true;
            return false;
        },
        async syncEarningsNow() {
            try {
                this.showToast("正在背景觸發台美股法說會資料全量同步...");
                const res = await fetch('/api/v1/earnings-call/sync', { method: 'POST' });
                const json = await res.json();
                if (json.success) {
                    this.showToast("法說會同步任務已派發！");
                    setTimeout(() => {
                        this.loadUpcomingEarnings();
                        if (this.showEarningsModal) this.loadCalendarData();
                    }, 2500);
                }
            } catch (e) {
                this.showToast("同步失敗：" + e.message);
            }
        },
        searchTickerHistory(ticker) {
            this.searchTicker = this.formatTicker(ticker);
            this.activeTab = 'history';
            this.updateUrl();
            this.loadHistory();
            window.scrollTo({ top: 0, behavior: 'smooth' });
        },
        setTab(tab) {
            this.hideCompanyHover(true);
            if (this.activeTab !== tab) {
                chartManager.destroyAll();
                destroyBacktestPaperCharts();
            }
            this.activeTab = tab;
            this.updateUrl();
            if (tab === 'institutional') {
                if (this.instSubTab === 'three_inst') {
                    this.loadInstitutionalFlows();
                } else {
                    this.loadBrokerTrend();
                }
            } else if (tab === 'dashboard') {
                this.loadData();
            } else if (tab === 'history') {
                this.loadPerformance();
                if (this.searchTicker && !this.historyRecords.length) {
                    this.loadHistory();
                } else {
                    this.$nextTick(() => {
                        if (this.historyRecords.length > 0) this.renderPricePredictChart();
                        if (this.tickerInstHistory.length > 0) this.renderInstChart();
                    });
                }
            } else if (tab === 'podcast') {
                this.loadPodcastEpisodes();
                this.loadPodcastChannels();
                this.loadPodcastTopics();
            } else if (tab === 'industry_chain') {
                this.loadIndustryChainData();
            } else if (tab === 'discovery') {
                this.loadDiscoveryData();
            } else if (tab === 'backtest_paper') {
                this.loadBacktestAndPaperTab();
            }
        },
        formatBtPct(val, signed = false) {
            return btFormatPct(val, 2, this.t('btp.na_insufficient', 'N/A (資料不足)'), signed);
        },
        formatBtRatio(val) {
            return btFormatRatio(val, 2, this.t('btp.na_insufficient', 'N/A (資料不足)'));
        },
        formatBtPVal(val) {
            return btFormatPValue(val, this.t('btp.na_insufficient', 'N/A (資料不足)'));
        },
        formatBtInt(val) {
            return btFormatInteger(val, this.t('btp.na_insufficient', 'N/A (資料不足)'));
        },
        formatBtFilledQty(val) {
            return btFormatFilledQuantity(val, 'N/A');
        },
        formatBtCurrency(val, ccy) {
            return btFormatCurrency(val, ccy, this.t('btp.na_insufficient', 'N/A (資料不足)'));
        },
        btFormatSha(sha, len = 12) {
            return btFormatShortSha(sha, len);
        },
        formatBtRunType(rt) {
            const labels = {
                single: this.lang === 'en' ? 'Single Run' : '單次回測',
                walk_forward: 'Walk-Forward',
                capacity_sweep: this.lang === 'en' ? 'Capacity Sweep' : '容量壓力掃描',
                capacity_trial: this.lang === 'en' ? 'Capacity Trial' : '容量子試算',
                arena_compare: this.lang === 'en' ? 'Arena Compare' : '多策略同台',
                arena_contender: this.lang === 'en' ? 'Arena Contender' : '參賽策略',
                grid_sweep: this.lang === 'en' ? 'Grid Sweep' : '參數掃描',
            };
            return labels[String(rt || '')] || String(rt || '—');
        },
        formatBtReportTier(tier) {
            if (tier === 'exploratory_survivorship_biased_replay') {
                return this.lang === 'en' ? 'Exploratory (Survivors Only)' : '探索重播（僅現存股）';
            }
            return String(tier || '—');
        },
        async loadPasskeyStatus() {
            try {
                const st = await fetchPasskeyStatus(this.btpApiKey);
                this.passkeyAuthenticated = Boolean(st.authenticated);
                this.passkeyAuthMethod = st.auth_method || 'none';
                this.passkeyHasDevices = Boolean(st.has_passkeys);
                this.passkeyDevices = Array.isArray(st.passkeys) ? st.passkeys : [];
                if (this.passkeyHasDevices && !this.passkeyAuthenticated && !this.btpApiKey) {
                    this.showApiKeyFallback = false;
                }
            } catch (_) {
                // Do not block UI if status check fails cleanly
            }
        },
        async handlePasskeyLogin() {
            this.passkeyBusy = true;
            this.passkeyErrorMsg = '';
            this.passkeyStatusMsg = '';
            try {
                await loginWithPasskey();
                this.passkeyStatusMsg = this.lang === 'en'
                    ? 'Passkey login succeeded! Loading private reports...'
                    : 'Passkey 登入成功！正在載入回測與模擬帳戶資料...';
                await this.loadPasskeyStatus();
                this.refreshBacktestAndPaper();
            } catch (err) {
                this.passkeyErrorMsg = err.message || 'Passkey 登入失敗';
            } finally {
                this.passkeyBusy = false;
            }
        },
        async handleRegisterPasskey() {
            this.passkeyBusy = true;
            this.passkeyErrorMsg = '';
            this.passkeyStatusMsg = '';
            try {
                const res = await registerPasskeyDevice({
                    apiKey: this.btpApiKey || this.btpApiKeyInput,
                    label: this.passkeyLabelInput || 'My Passkey',
                });
                const credLabel = res?.credential?.label || 'Passkey';
                this.passkeyStatusMsg = this.lang === 'en'
                    ? `Passkey "${credLabel}" saved! You no longer need the API key on this device.`
                    : `已綁定 Passkey「${credLabel}」！以後在此裝置直接按「使用 Passkey 登入」即可，免再記住金鑰。`;
                // Clear API key input/storage once upgraded to Passkey session cookie
                clearStoredBacktestPaperApiKey();
                this.btpApiKey = '';
                this.btpApiKeyInput = '';
                this.showApiKeyFallback = false;
                await this.loadPasskeyStatus();
                this.refreshBacktestAndPaper();
            } catch (err) {
                this.passkeyErrorMsg = err.message || 'Passkey 綁定失敗';
            } finally {
                this.passkeyBusy = false;
            }
        },
        async handlePasskeyLogout() {
            this.passkeyBusy = true;
            this.passkeyErrorMsg = '';
            this.passkeyStatusMsg = '';
            try {
                await logoutPasskeySession();
                clearStoredBacktestPaperApiKey();
                this.btpApiKey = '';
                this.btpApiKeyInput = '';
                await this.loadPasskeyStatus();
                this.refreshBacktestAndPaper();
            } catch (err) {
                this.passkeyErrorMsg = err.message || '登出失敗';
            } finally {
                this.passkeyBusy = false;
            }
        },
        async handleDeletePasskey(credId) {
            this.passkeyBusy = true;
            this.passkeyErrorMsg = '';
            this.passkeyStatusMsg = '';
            try {
                await deletePasskeyCredential(credId, this.btpApiKey);
                await this.loadPasskeyStatus();
            } catch (err) {
                this.passkeyErrorMsg = err.message || '移除裝置失敗';
            } finally {
                this.passkeyBusy = false;
            }
        },
        applyBacktestPaperApiKey() {
            const clean = String(this.btpApiKeyInput || '').trim();
            setStoredBacktestPaperApiKey(clean);
            this.btpApiKey = clean;
            this.loadPasskeyStatus();
            this.refreshBacktestAndPaper();
        },
        clearBacktestPaperApiKey() {
            clearStoredBacktestPaperApiKey();
            this.btpApiKey = '';
            this.btpApiKeyInput = '';
            this.loadPasskeyStatus();
            this.refreshBacktestAndPaper();
        },
        loadBacktestAndPaperTab() {
            this.loadPasskeyStatus();
            this.loadBacktestRunsList(this.btRunsOffset || 0);
            this.loadPaperPortfolioData();
        },
        refreshBacktestAndPaper() {
            this.loadPasskeyStatus();
            this.loadBacktestRunsList(this.btRunsOffset || 0);
            this.loadPaperPortfolioData();
        },
        async loadBacktestRunsList(offset = 0) {
            const reqId = ++this._btRunsRequestSeq;
            this.btRunsLoading = true;
            this.btRunsError = '';
            this.btRunsErrorStatus = null;
            this.btRunsOffset = Math.max(0, Number(offset) || 0);

            try {
                const payload = await fetchBacktestRuns({
                    limit: this.btRunsLimit,
                    offset: this.btRunsOffset,
                    market: this.btMarketFilter,
                    runType: this.btRunTypeFilter,
                    apiKey: this.btpApiKey
                });
                if (reqId !== this._btRunsRequestSeq) return;
                const normalized = normalizeBacktestRunsList(payload);
                this.btRuns = normalized.runs;
                this.btRunsTotal = normalized.total;

                if (this.btRuns.length > 0) {
                    const hasSelected = this.btSelectedRunId && this.btRuns.some(r => r.run_id === this.btSelectedRunId);
                    const nextId = hasSelected ? this.btSelectedRunId : this.btRuns[0].run_id;
                    this.selectBacktestRun(nextId);
                } else {
                    ++this._btpDetailReqSeq;
                    this.btSelectedRunId = '';
                    this.btDetail = null;
                    destroyBacktestPaperCharts();
                }
            } catch (err) {
                if (reqId !== this._btRunsRequestSeq) return;
                ++this._btpDetailReqSeq;
                this.btRuns = [];
                this.btRunsTotal = 0;
                this.btDetail = null;
                this.btRunsErrorStatus = err?.status || null;
                this.btRunsError = err?.message || '尚無回測紀錄或模擬帳戶';
            } finally {
                if (reqId === this._btRunsRequestSeq) {
                    this.btRunsLoading = false;
                }
            }
        },
        async selectBacktestRun(runId) {
            const cleanId = String(runId || '').trim();
            if (!cleanId) return;
            const reqId = ++this._btpDetailReqSeq;
            this.btSelectedRunId = cleanId;
            this.updateUrl(true);
            this.btDetailLoading = true;
            this.btDetailError = '';

            try {
                const payload = await fetchBacktestRunDetail(cleanId, { apiKey: this.btpApiKey });
                if (reqId !== this._btpDetailReqSeq) return;
                this.btDetail = normalizeBacktestRunDetail(payload);
                this.$nextTick(() => {
                    if (this.activeTab === 'backtest_paper' && this.btDetail?.equityCurve) {
                        renderBacktestEquityChart(
                            'btEquityChartCanvas',
                            this.btDetail.equityCurve,
                            this.isDark,
                            this.currentLocale
                        );
                    }
                });
            } catch (err) {
                if (reqId !== this._btpDetailReqSeq) return;
                this.btDetail = null;
                this.btDetailError = err?.message || '載入回測詳情失敗';
            } finally {
                if (reqId === this._btpDetailReqSeq) {
                    this.btDetailLoading = false;
                }
            }
        },
        selectPaperAccount(accountId) {
            const clean = String(accountId || '').trim() || 'tw_main';
            this.paperAccountId = clean;
            this.paperAccountInput = clean;
            this.paperTradesOffset = 0;
            setStoredPaperAccountId(clean);
            this.updateUrl(true);
            this.loadPaperPortfolioData();
        },
        async loadPaperPortfolioData() {
            const accId = String(this.paperAccountId || 'tw_main').trim();
            const reqId = ++this._paperRequestSeq;
            const tradesReqId = ++this._btpTradesReqSeq;
            this.paperLoading = true;
            this.paperError = '';
            this.paperErrorStatus = null;
            this.paperCurveError = '';
            this.paperTradesError = '';

            try {
                const [summaryRes, curveRes, tradesRes] = await Promise.allSettled([
                    fetchPaperAccountSummary(accId, { apiKey: this.btpApiKey }),
                    fetchPaperAccountEquityCurve(accId, { apiKey: this.btpApiKey }),
                    fetchPaperAccountTrades(accId, {
                        limit: this.paperTradesLimit,
                        offset: this.paperTradesOffset,
                        apiKey: this.btpApiKey
                    })
                ]);
                if (reqId !== this._paperRequestSeq) return;

                if (summaryRes.status === 'rejected') {
                    throw summaryRes.reason;
                }

                this.paperSummary = normalizePaperSummary(summaryRes.value);

                if (curveRes.status === 'fulfilled') {
                    this.paperEquityCurve = normalizePaperEquityCurve(curveRes.value);
                    this.paperCurveError = '';
                } else {
                    this.paperEquityCurve = null;
                    this.paperCurveError = curveRes.reason?.message || '載入淨值曲線失敗';
                    if (curveRes.reason?.status === 503 || (curveRes.reason?.status && curveRes.reason.status >= 500)) {
                        this.showToast(this.paperCurveError, 'error');
                    }
                }

                if (tradesReqId === this._btpTradesReqSeq) {
                    if (tradesRes.status === 'fulfilled') {
                        const normTrades = normalizePaperTrades(tradesRes.value);
                        this.paperTrades = normTrades.trades;
                        this.paperTradesTotal = normTrades.total;
                        this.paperTradesError = '';
                    } else {
                        this.paperTrades = [];
                        this.paperTradesTotal = 0;
                        this.paperTradesError = tradesRes.reason?.message || '讀取交易明細失敗';
                        if (tradesRes.reason?.status === 503 || (tradesRes.reason?.status && tradesRes.reason.status >= 500)) {
                            this.showToast(this.paperTradesError, 'error');
                        }
                    }
                }

                this.$nextTick(() => {
                    if (this.activeTab === 'backtest_paper' && this.paperEquityCurve) {
                        renderPaperEquityChart(
                            'paperEquityChartCanvas',
                            this.paperEquityCurve,
                            this.paperSummary?.currency || 'TWD',
                            this.isDark,
                            this.currentLocale
                        );
                    }
                });
            } catch (err) {
                if (reqId !== this._paperRequestSeq) return;
                this.paperSummary = null;
                this.paperEquityCurve = null;
                this.paperCurveError = '';
                this.paperTrades = [];
                this.paperTradesTotal = 0;
                this.paperTradesError = '';
                this.paperErrorStatus = err?.status || null;
                this.paperError = err?.message || '尚無回測紀錄或模擬帳戶';
            } finally {
                if (reqId === this._paperRequestSeq) {
                    this.paperLoading = false;
                }
            }
        },
        async loadPaperTradesPage(offset = 0) {
            const accId = String(this.paperAccountId || 'tw_main').trim();
            const reqId = ++this._btpTradesReqSeq;
            const paperReqId = this._paperRequestSeq;
            this.paperTradesOffset = Math.max(0, Number(offset) || 0);
            this.paperTradesLoading = true;
            this.paperTradesError = '';
            try {
                const payload = await fetchPaperAccountTrades(accId, {
                    limit: this.paperTradesLimit,
                    offset: this.paperTradesOffset,
                    apiKey: this.btpApiKey
                });
                if (reqId !== this._btpTradesReqSeq || paperReqId !== this._paperRequestSeq) return;
                const normTrades = normalizePaperTrades(payload);
                this.paperTrades = normTrades.trades;
                this.paperTradesTotal = normTrades.total;
            } catch (err) {
                if (reqId !== this._btpTradesReqSeq || paperReqId !== this._paperRequestSeq) return;
                this.paperTradesError = err?.message || '讀取交易明細失敗';
                this.showToast(this.paperTradesError, 'error');
            } finally {
                if (reqId === this._btpTradesReqSeq) {
                    this.paperTradesLoading = false;
                }
            }
        },
        async loadPodcastEpisodes() {
            // 若本地已具有快取資料，則不進入全螢幕空白 loading 阻斷，改在背景靜默更新 (SWR)
            if (!this.podcastEpisodes || !this.podcastEpisodes.length) {
                this.podcastLoading = true;
            }
            try {
                const res = await ApiClient.getPodcastEpisodes({
                    topic: this.podcastSelectedTopic || null,
                    channelId: this.podcastSelectedChannel,
                    lang: this.podcastSelectedLang,
                    limit: 100
                });
                if (res && res.data) {
                    this.podcastEpisodes = res.data;
                    // 當為首頁預設篩選時，自動存入 localStorage 提供下次瞬間 0ms 冷啟動
                    if (!this.podcastSelectedTopic && (!this.podcastSelectedChannel || this.podcastSelectedChannel === 'ALL') && (!this.podcastSelectedLang || this.podcastSelectedLang === 'ALL')) {
                        try {
                            localStorage.setItem('stock_quant_podcast_episodes_cache', JSON.stringify(res.data.slice(0, 100)));
                        } catch (e) {}
                    }
                }
            } catch (e) {
                console.warn("Failed to load podcast episodes:", e);
            } finally {
                this.podcastLoading = false;
            }
        },
        async loadPodcastChannels() {
            try {
                const res = await ApiClient.getPodcastChannels(150);
                if (res && res.data) {
                    this.podcastChannels = res.data;
                    try {
                        localStorage.setItem('stock_quant_podcast_channels_cache', JSON.stringify(res.data));
                    } catch (e) {}
                }
            } catch (e) {
                console.warn("Failed to load podcast channels:", e);
            }
        },
        async loadPodcastTopics() {
            try {
                const res = await ApiClient.getPodcastTopics(25);
                if (res && res.data) {
                    this.podcastTopics = res.data;
                    try {
                        localStorage.setItem('stock_quant_podcast_topics_cache', JSON.stringify(res.data));
                    } catch (e) {}
                }
            } catch (e) {
                console.warn("Failed to load podcast topics:", e);
            }
        },
        togglePodcastSubView(view) {
            this.podcastSubView = view;
        },
        setPodcastImportance(level) {
            this.podcastSelectedImportance = level;
        },
        formatFollowers(count) {
            if (count === null || count === undefined) return '資料不足';
            if (!count) return '0';
            if (count >= 1000000) {
                return (count / 1000000).toFixed(1).replace(/\.0$/, '') + 'M';
            }
            if (count >= 1000) {
                return (count / 1000).toFixed(0) + 'K';
            }
            return count.toString();
        },
        formatLots(val) {
            if (val === null || val === undefined) return '—';
            const n = Number(val);
            if (isNaN(n)) return String(val);
            return (n > 0 ? '+' : '') + n.toLocaleString();
        },
        formatPrice(val, ticker = null) {
            if (val === null || val === undefined || val === '') return '—';
            const num = Number(val);
            if (isNaN(num)) return String(val);
            if (ticker && (String(ticker).endsWith('.T') || String(ticker).endsWith('.JP'))) {
                return '¥' + num.toLocaleString('en-US', { minimumFractionDigits: 0, maximumFractionDigits: 1 });
            }
            return '$' + num.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
        },
        formatNumber(val, decimals = 2) {
            if (val === null || val === undefined || val === '') return '—';
            const num = Number(val);
            if (isNaN(num) || !isFinite(num)) return String(val);
            const maxDec = Math.max(0, Math.min(20, Math.floor(Number(decimals) || 0)));
            const minDec = Math.min(Number.isInteger(num) ? 0 : 2, maxDec);
            try {
                return num.toLocaleString('en-US', {
                    minimumFractionDigits: minDec,
                    maximumFractionDigits: maxDec,
                });
            } catch (e) {
                return num.toFixed(maxDec);
            }
        },
        selectChannelAndFilter(channelId) {
            this.podcastSelectedChannel = channelId;
            this.podcastSubView = 'episodes';
            this.updateUrl();
            this.loadPodcastEpisodes();
        },
        setPodcastTopic(topic) {
            if (this.podcastSelectedTopic === topic) {
                this.podcastSelectedTopic = '';
            } else {
                this.podcastSelectedTopic = topic;
            }
            this.updateUrl();
            this.loadPodcastEpisodes();
        },
        setPodcastChannel(channelId) {
            this.podcastSelectedChannel = channelId;
            this.updateUrl();
            this.loadPodcastEpisodes();
        },
        setPodcastLang(lang) {
            this.podcastSelectedLang = lang;
            this.updateUrl();
            this.loadPodcastEpisodes();
        },
        async syncPodcastNow() {
            try {
                this.showToast("正在背景觸發 Podcast 情報雷達全量同步...");
                const res = await ApiClient.syncPodcast();
                if (res && res.success) {
                    this.showToast("Podcast 同步任務已派發！");
                    setTimeout(() => {
                        this.loadPodcastEpisodes();
                        this.loadPodcastTopics();
                        this.loadPodcastChannels();
                    }, 2500);
                }
            } catch (e) {
                this.showToast("同步失敗：" + e.message);
            }
        },
        togglePodcastTicker(episodeId, ticker) {
            if (this.podcastExpandedEpisodeId === episodeId && this.podcastExpandedTicker === ticker) {
                this.podcastExpandedEpisodeId = null;
                this.podcastExpandedTicker = null;
                this.podcastDrawerData = null;
                return;
            }

            this.podcastExpandedEpisodeId = episodeId;
            this.podcastExpandedTicker = ticker;

            if (this.companyProfileCache[ticker]) {
                this.podcastDrawerData = this.companyProfileCache[ticker];
                this.podcastDrawerLoading = false;
                return;
            }

            this.podcastDrawerLoading = true;
            this.podcastDrawerData = {
                ticker: ticker,
                name: ticker,
                industry: '查詢中...',
                business_summary: '正在查詢公司基本面資料與最新產業資訊...',
                recent_news: []
            };

            ApiClient.getCompanyProfile(ticker)
                .then(data => {
                    if (data && data.ticker) {
                        this.companyProfileCache[ticker] = data;
                        if (this.podcastExpandedTicker === ticker && this.podcastExpandedEpisodeId === episodeId) {
                            this.podcastDrawerData = data;
                        }
                    }
                })
                .catch(e => console.debug("Podcast drawer profile fetch failed:", e))
                .finally(() => {
                    if (this.podcastExpandedTicker === ticker && this.podcastExpandedEpisodeId === episodeId) {
                        this.podcastDrawerLoading = false;
                    }
                });
        },
        closePodcastDrawer() {
            this.podcastExpandedEpisodeId = null;
            this.podcastExpandedTicker = null;
            this.podcastDrawerData = null;
        },
        togglePodcastAudio(episodeId) {
            if (this.podcastActiveAudioId === episodeId) {
                this.podcastActiveAudioId = null;
            } else {
                this.podcastActiveAudioId = episodeId;
                this.podcastActiveVideoId = null; // 關閉影片避免雙重音訊衝突
            }
        },
        togglePodcastVideo(episodeId) {
            if (this.podcastActiveVideoId === episodeId) {
                this.podcastActiveVideoId = null;
            } else {
                this.podcastActiveVideoId = episodeId;
                this.podcastActiveAudioId = null; // 關閉音訊避免雙重音訊衝突
            }
        },
        getYouTubeEmbedUrl(url) {
            if (!url) return '';
            const match = url.match(/(?:youtu\.be\/|youtube\.com\/(?:watch\?v=|embed\/|shorts\/))([\w-]{11})/);
            return match ? `https://www.youtube-nocookie.com/embed/${match[1]}?autoplay=1` : '';
        },
        deduplicateCandidates(rawList) {
            if (!rawList || !rawList.length) return [];
            const map = new Map();
            for (const item of rawList) {
                const key = item.ticker;
                if (!map.has(key)) {
                    map.set(key, {
                        ...item,
                        all_themes: item.theme_name ? [item.theme_name] : [],
                        all_theme_ids: item.theme_id ? [item.theme_id] : [],
                        combined_paper_count: item.paper_count || 0,
                        combined_signal_count: item.signal_count || 0,
                    });
                } else {
                    const existing = map.get(key);
                    if (item.theme_name && !existing.all_themes.includes(item.theme_name)) {
                        existing.all_themes.push(item.theme_name);
                    }
                    if (item.theme_id && !existing.all_theme_ids.includes(item.theme_id)) {
                        existing.all_theme_ids.push(item.theme_id);
                    }
                    existing.combined_paper_count += (item.paper_count || 0);
                    existing.combined_signal_count += (item.signal_count || 0);
                    existing.paper_count = existing.combined_paper_count;
                    existing.signal_count = existing.combined_signal_count;
                    // 當標的跨主題時，若分數更高則覆蓋主要推薦欄位
                    if (Number(item.total_score || 0) > Number(existing.total_score || 0)) {
                        existing.total_score = item.total_score;
                        existing.recommendation = item.recommendation;
                        existing.theme_id = item.theme_id;
                        existing.theme_name = item.theme_name;
                        existing.catalyst_summary = item.catalyst_summary;
                        existing.source_score = item.source_score;
                        existing.purity_score = item.purity_score;
                        existing.paper_score = item.paper_score;
                        existing.novelty_score = item.novelty_score;
                        existing.sentiment_score = item.sentiment_score;
                        existing.setup_score = item.setup_score;
                        existing.risk_score = item.risk_score;
                        existing.us_anchor = item.us_anchor;
                    }
                }
            }
            return Array.from(map.values()).sort((a, b) => (Number(b.total_score) || 0) - (Number(a.total_score) || 0));
        },
        toggleCandidateDossier(id) {
            this.discoveryExpandedDossiers[id] = !this.discoveryExpandedDossiers[id];
        },
        isDossierExpanded(id) {
            return !!this.discoveryExpandedDossiers[id];
        },
        async loadDiscoveryData(force = false) {
            if (!this.discoveryCandidates || !this.discoveryCandidates.length || force) {
                this.discoveryLoading = true;
            }
            if (force) {
                try {
                    this.showToast('正在向 arXiv 即時同步最新學術論文與前沿題材...');
                    await ApiClient.triggerDiscoverySync();
                    // 等待 2.5 秒讓後台拉取與 DuckDB 快照完成
                    await new Promise(r => setTimeout(r, 2500));
                } catch (e) {
                    console.warn("觸發前沿同步失敗:", e);
                }
            }
            try {
                const [candRes, paperRes, sigRes, statRes, histRes] = await Promise.all([
                    ApiClient.getDiscoveryCandidates({ limit: 100 }).catch(() => null),
                    ApiClient.getDiscoveryPapers({ limit: 40 }).catch(() => null),
                    ApiClient.getDiscoverySignals({ limit: 60 }).catch(() => null),
                    ApiClient.getDiscoveryStatus().catch(() => null),
                    ApiClient.getDiscoveryHistory(30).catch(() => null)
                ]);

                if (candRes && candRes.data && Array.isArray(candRes.data) && candRes.data.length > 0) {
                    this.discoveryCandidates = candRes.data;
                    try {
                        localStorage.setItem('stock_quant_discovery_candidates_cache', JSON.stringify(candRes.data));
                    } catch (e) {}
                } else if (!this.discoveryCandidates || !this.discoveryCandidates.length) {
                    try {
                        const local = localStorage.getItem('stock_quant_discovery_candidates_cache');
                        if (local) this.discoveryCandidates = JSON.parse(local);
                    } catch (e) {}
                }

                if (paperRes && paperRes.data && Array.isArray(paperRes.data) && paperRes.data.length > 0) {
                    this.discoveryPapers = paperRes.data;
                    try {
                        localStorage.setItem('stock_quant_discovery_papers_cache', JSON.stringify(paperRes.data));
                    } catch (e) {}
                } else if (!this.discoveryPapers || !this.discoveryPapers.length) {
                    try {
                        const local = localStorage.getItem('stock_quant_discovery_papers_cache');
                        if (local) this.discoveryPapers = JSON.parse(local);
                    } catch (e) {}
                }

                if (sigRes && sigRes.data && Array.isArray(sigRes.data) && sigRes.data.length > 0) {
                    this.discoverySignals = sigRes.data;
                    try {
                        localStorage.setItem('stock_quant_discovery_signals_cache', JSON.stringify(sigRes.data));
                    } catch (e) {}
                } else if (!this.discoverySignals || !this.discoverySignals.length) {
                    try {
                        const local = localStorage.getItem('stock_quant_discovery_signals_cache');
                        if (local) this.discoverySignals = JSON.parse(local);
                    } catch (e) {}
                }

                if (statRes && statRes.data) {
                    this.discoveryStatus = statRes.data;
                }
                if (histRes && histRes.data) {
                    this.discoveryHistory = histRes.data;
                }
            } catch (err) {
                console.warn("載入 Discovery 資料異常:", err);
            } finally {
                this.discoveryLoading = false;
            }
        },
        setDirection(dir) {
            if (this.strategyDirection === dir) return;
            this.strategyDirection = dir;
            if (dir === 'bearish') {
                if (!['dual_bearish', 'timestral_bearish', 'timesfm_bearish', 'moirai_bearish', 'bearish'].includes(this.selectedStrategy)) {
                    this.selectedStrategy = 'dual_bearish';
                }
            } else {
                if (!['resonance', 'tri_bullish', 'dual_bullish', 'timestral_bullish', 'timesfm_bullish', 'moirai_bullish', 'xuantie', 'latest'].includes(this.selectedStrategy)) {
                    this.selectedStrategy = 'resonance';
                }
            }
            this.updateUrl();
            this.loadData();
        },
        setStrategy(stratId) {
            this.selectedStrategy = stratId;
            const isBearish = ['dual_bearish', 'timestral_bearish', 'timesfm_bearish', 'moirai_bearish', 'bearish'].includes(stratId);
            this.strategyDirection = isBearish ? 'bearish' : 'bullish';
            this.updateUrl();
            this.loadData();
        },
        toggleFilterModel(modelKey) {
            const idx = this.selectedFilterModels.indexOf(modelKey);
            if (idx >= 0) {
                this.selectedFilterModels.splice(idx, 1);
            } else {
                this.selectedFilterModels.push(modelKey);
            }
        },
        setFilterOperator(op) {
            this.filterModelOperator = op;
        },
        clearFilterModels() {
            this.selectedFilterModels = [];
        },
        toggleModelFilter(mId) {
            const idx = this.selectedModels.indexOf(mId);
            if (idx > -1) {
                this.selectedModels.splice(idx, 1);
            } else {
                this.selectedModels.push(mId);
            }
        },
        resetFilters() {
            this.selectedDirection = 'bullish';
            this.selectedModels = [];
            this.selectedPeRange = 'all';
            this.selectedMinPotential = 0;
            this.selectedRiskRewardOnly = false;
            this.selectedMa60Only = false;
            this.selectedInstBuyOnly = false;
            this.selectedMarkets = [];
            this.selectedIndex = '';
            this.updateUrl();
            this.loadData();
        },
        getMarketDisplayLabel(mId) {
            const opt = this.availableMarketOptions.find(o => o.id === mId);
            return opt ? `${opt.label} (${opt.code})` : mId;
        },
        removeMarketTag(mId) {
            this.toggleMarket(mId);
        },
        isMarketSelected(mId) {
            if (mId === 'ALL') {
                return !this.selectedMarkets || this.selectedMarkets.length === 0 || this.selectedMarkets.includes('ALL');
            }
            return this.selectedMarkets && this.selectedMarkets.includes(mId);
        },
        toggleMarket(marketId) {
            if (marketId === 'ALL') {
                this.selectedMarkets = [];
                this.selectedIndex = '';
                this.setIndex();
                return;
            }
            this.selectedMarkets = (this.selectedMarkets || []).filter(m => m !== 'ALL');
            const idx = this.selectedMarkets.indexOf(marketId);
            if (idx > -1) {
                this.selectedMarkets.splice(idx, 1);
            } else {
                this.selectedMarkets.push(marketId);
            }
            this.selectedIndex = this.selectedMarkets.join(',');
            this.setIndex();
        },
        selectAllMarkets() {
            this.selectedMarkets = this.availableMarketOptions.map(o => o.id);
            this.selectedIndex = this.selectedMarkets.join(',');
            this.setIndex();
        },
        clearSelectedMarkets() {
            this.selectedMarkets = [];
            this.selectedIndex = '';
            this.setIndex();
        },
        clearMarkets() {
            this.selectedMarkets = [];
            this.selectedIndex = '';
            this.setIndex();
        },
        closeMarketDropdown() {
            this.isMarketDropdownOpen = false;
        },
        async fetchAvailableModels() {
            try {
                const data = await ApiClient.getActiveModels();
                if (Array.isArray(data) && data.length > 0) {
                    this.availableModels = data;
                }
            } catch (e) {
                console.warn('Failed to load active models:', e);
            }
        },
        setViewMode(mode) {
            this.viewMode = mode;
            try {
                localStorage.setItem('stock_quant_view_mode', mode);
            } catch (e) {}
        },
        setIndex() {
            this.updateUrl();
            this.loadData();
        },
        updateUrl(replace = false) {
            try {
                const params = new URLSearchParams();
                if (this.activeTab && this.activeTab !== 'dashboard') {
                    params.set('tab', this.activeTab);
                }
                if (this.activeTab === 'dashboard') {
                    if (this.selectedStrategy && this.selectedStrategy !== 'resonance') {
                        params.set('strategy', this.selectedStrategy);
                    }
                    const validMarkets = (this.selectedMarkets || []).filter(m => m && m !== 'ALL');
                    if (validMarkets.length > 0) {
                        params.set('index', validMarkets.join(','));
                    } else if (this.selectedIndex && this.selectedIndex !== 'ALL') {
                        params.set('index', this.selectedIndex);
                    }
                } else if (this.activeTab === 'institutional') {
                    if (this.instSubTab && this.instSubTab !== 'three_inst') {
                        params.set('sub', this.instSubTab);
                    }
                    if (this.instMarket && this.instMarket !== 'ALL') {
                        params.set('market', this.instMarket);
                    }
                    if (this.instOrderBy && this.instOrderBy !== 'total_net') {
                        params.set('order', this.instOrderBy);
                    }
                    if (this.instSelectedDate) {
                        params.set('date', this.instSelectedDate);
                    }
                    if (this.instSubTab === 'broker' && this.brokerSearchTicker) {
                        params.set('broker_ticker', this.brokerSearchTicker);
                    }
                } else if (this.activeTab === 'history') {
                    if (this.searchTicker) {
                        params.set('ticker', this.formatTicker(this.searchTicker));
                    }
                } else if (this.activeTab === 'podcast') {
                    if (this.podcastSelectedTopic) {
                        params.set('topic', this.podcastSelectedTopic);
                    }
                    if (this.podcastSelectedChannel && this.podcastSelectedChannel !== 'ALL') {
                        params.set('channel', this.podcastSelectedChannel);
                    }
                    if (this.podcastSelectedLang && this.podcastSelectedLang !== 'ALL') {
                        params.set('lang', this.podcastSelectedLang);
                    }
                } else if (this.activeTab === 'discovery') {
                    if (this.discoverySelectedTheme && this.discoverySelectedTheme !== 'ALL') {
                        params.set('theme', this.discoverySelectedTheme);
                    }
                } else if (this.activeTab === 'industry_chain') {
                    if (this.selectedTheme && this.selectedTheme !== 'ALL') {
                        params.set('theme', this.selectedTheme);
                    }
                    if (this.selectedRelationType && this.selectedRelationType !== 'ALL') {
                        params.set('rel', this.selectedRelationType);
                    }
                    if (this.selectedNodeTicker) {
                        params.set('ticker', this.selectedNodeTicker);
                    }
                } else if (this.activeTab === 'backtest_paper') {
                    if (this.btSelectedRunId) {
                        params.set('run_id', this.btSelectedRunId);
                    }
                    if (this.paperAccountId) {
                        params.set('account_id', this.paperAccountId);
                    }
                }
                const queryStr = params.toString();
                const newUrl = queryStr ? `${window.location.pathname}?${queryStr}` : window.location.pathname;
                if (window.location.search !== (queryStr ? `?${queryStr}` : '')) {
                    if (replace) {
                        window.history.replaceState({ tab: this.activeTab }, '', newUrl);
                    } else {
                        window.history.pushState({ tab: this.activeTab }, '', newUrl);
                    }
                }
            } catch (e) {
                console.debug("History pushState error:", e);
            }
        },
        parseUrlParams() {
            try {
                const params = new URLSearchParams(window.location.search);
                const tab = params.get('tab');
                const tickerParam = params.get('ticker');
                if (!tab && tickerParam) {
                    this.activeTab = 'history';
                } else {
                    this.activeTab = (tab && ['dashboard', 'institutional', 'history', 'industry_chain', 'agent_hub', 'podcast', 'discovery', 'backtest_paper'].includes(tab)) ? tab : 'dashboard';
                }

                const strat = params.get('strategy');
                const validStrats = [
                    'resonance', 'tri_bullish', 'dual_bullish', 'timestral_bullish', 'timesfm_bullish', 'moirai_bullish', 'xuantie', 'latest',
                    'dual_bearish', 'timestral_bearish', 'timesfm_bearish', 'moirai_bearish', 'bullish', 'bearish'
                ];
                if (strat && validStrats.includes(strat)) {
                    this.selectedStrategy = strat;
                    this.strategyDirection = ['dual_bearish', 'timestral_bearish', 'timesfm_bearish', 'moirai_bearish', 'bearish'].includes(strat) ? 'bearish' : 'bullish';
                } else {
                    this.selectedStrategy = 'resonance';
                    this.strategyDirection = 'bullish';
                }

                const idx = params.get('index');
                if (idx && idx !== 'ALL') {
                    this.selectedIndex = idx;
                    this.selectedMarkets = idx.split(',').map(s => s.trim()).filter(Boolean);
                } else {
                    this.selectedIndex = '';
                    this.selectedMarkets = [];
                }

                const sub = params.get('sub');
                this.instSubTab = (sub && ['three_inst', 'broker'].includes(sub)) ? sub : 'three_inst';

                this.instMarket = params.get('market') || 'ALL';
                this.instOrderBy = params.get('order') || 'total_net';
                this.instSelectedDate = params.get('date') || '';
                this.brokerSearchTicker = params.get('broker_ticker') || '';
                this.searchTicker = params.get('ticker') || '';

                this.podcastSelectedTopic = params.get('topic') || '';
                this.podcastSelectedChannel = params.get('channel') || 'ALL';
                this.podcastSelectedLang = params.get('lang') || 'ALL';
                this.discoverySelectedTheme = params.get('theme') || 'ALL';
                if (tab === 'industry_chain') {
                    if (params.get('theme')) this.selectedTheme = params.get('theme');
                    if (params.get('rel')) this.selectedRelationType = params.get('rel');
                    const indTicker = params.get('ticker') || params.get('focus') || params.get('node');
                    this.selectedNodeTicker = indTicker ? indTicker.trim().toUpperCase() : null;
                } else if (tab === 'backtest_paper') {
                    const urlRunId = params.get('run_id');
                    const urlAccId = params.get('account_id');
                    if (urlRunId) this.btSelectedRunId = urlRunId.trim();
                    if (urlAccId) {
                        this.paperAccountId = urlAccId.trim();
                        this.paperAccountInput = urlAccId.trim();
                    }
                }

                const wlShare = params.get('watchlist_share');
                if (wlShare) {
                    const tickerRegex = /^[A-Za-z0-9.\-^]{1,12}$/;
                    const rawList = wlShare.split(',')
                        .map(s => s.trim().toUpperCase())
                        .filter(s => tickerRegex.test(s));
                    const deduped = Array.from(new Set(rawList)).slice(0, 100);
                    if (deduped.length > 0) {
                        this.sharedWatchlistTickers = deduped;
                    }
                }
            } catch (e) {
                console.debug("Parse URL params error:", e);
            }
        },
        syncStateFromUrl() {
            this.parseUrlParams();
            if (this.activeTab === 'dashboard') {
                this.loadData();
            } else if (this.activeTab === 'institutional') {
                if (this.instSubTab === 'three_inst') {
                    this.loadInstitutionalFlows();
                } else {
                    this.loadBrokerTrend();
                }
            } else if (this.activeTab === 'history') {
                if (this.searchTicker) {
                    this.loadHistory();
                }
            } else if (this.activeTab === 'industry_chain') {
                if (this.industryGraphData && this.industryGraphData.upstream_nodes && this.industryGraphData.upstream_nodes.length) {
                    if (this.selectedNodeTicker) {
                        const allNodes = [
                            ...(this.industryGraphData.upstream_nodes || []),
                            ...(this.industryGraphData.midstream_nodes || []),
                            ...(this.industryGraphData.downstream_nodes || []),
                        ];
                        const targetTicker = this.selectedNodeTicker;
                        const matched = allNodes.find(n => 
                            n.ticker === targetTicker || 
                            n.ticker === targetTicker.split('.')[0] ||
                            (targetTicker.includes('.') && n.ticker.split('.')[0] === targetTicker.split('.')[0])
                        );
                        if (matched) {
                            this.selectedNodeTicker = matched.ticker;
                            this.selectNode(matched.ticker, false);
                        } else {
                            this.clearNodeSelection(false);
                        }
                    } else {
                        this.clearNodeSelection(false);
                    }
                } else {
                    this.loadIndustryChainData();
                }
            } else if (this.activeTab === 'podcast') {
                this.loadPodcastEpisodes();
                this.loadPodcastChannels();
                this.loadPodcastTopics();
            } else if (this.activeTab === 'discovery') {
                this.loadDiscoveryData();
            } else if (this.activeTab === 'backtest_paper') {
                this.loadBacktestAndPaperTab();
            }
        },
        copyShareLink() {
            this.updateUrl(true);
            const fullUrl = window.location.href;
            this.copyText(fullUrl, '已複製目前頁面專屬分享連結！');
        },

        // --- Company Profile Hover Popover (2md Powered) ---
        showCompanyHover(event, ticker) {
            if (!ticker) return;
            if (typeof window !== 'undefined' && window.matchMedia && !window.matchMedia('(hover: hover) and (pointer: fine)').matches) {
                return;
            }
            if (this.hoverTimeout) {
                clearTimeout(this.hoverTimeout);
                this.hoverTimeout = null;
            }

            const rect = event.currentTarget.getBoundingClientRect();
            const popoverWidth = Math.min(window.innerWidth - 24, 384);
            const popoverHeight = 280;

            let left = rect.left;
            if (left + popoverWidth > window.innerWidth - 12) {
                left = window.innerWidth - popoverWidth - 12;
            }
            if (left < 12) left = 12;

            let top = rect.bottom + 8;
            if (top + popoverHeight > window.innerHeight - 12) {
                top = rect.top - popoverHeight - 8;
            }
            if (top < 12) top = 12;

            this.hoverPos = { top: Math.round(top), left: Math.round(left) };
            this.hoverVisible = true;

            if (this.companyProfileCache[ticker]) {
                this.hoverData = this.companyProfileCache[ticker];
                this.hoverLoading = false;
                return;
            }

            this.hoverLoading = true;
            this.hoverData = { ticker: ticker, name: ticker, industry: '載入中...', business_summary: '正在連線 2md 即時爬取公司基本資料與新聞...', recent_news: [] };

            this.fetchCompanyProfile(ticker);
        },
        hideCompanyHover(immediate = false) {
            if (immediate) {
                this.hoverVisible = false;
                if (this.hoverTimeout) {
                    clearTimeout(this.hoverTimeout);
                    this.hoverTimeout = null;
                }
                return;
            }
            this.hoverTimeout = setTimeout(() => {
                this.hoverVisible = false;
            }, 250);
        },
        clearHoverTimeout() {
            if (this.hoverTimeout) {
                clearTimeout(this.hoverTimeout);
                this.hoverTimeout = null;
            }
        },
        async fetchCompanyProfile(ticker) {
            const abortController = new AbortController();
            const timeoutId = setTimeout(() => {
                abortController.abort();
                if (this.hoverLoading && this.hoverData?.ticker === ticker) {
                    this.hoverLoading = false;
                }
            }, 6500);

            try {
                const data = await ApiClient.getCompanyProfile(ticker, abortController.signal);
                clearTimeout(timeoutId);
                if (data && data.ticker) {
                    this.companyProfileCache[ticker] = data;
                    if (this.hoverVisible && (this.hoverData?.ticker === ticker || !this.hoverData)) {
                        this.hoverData = data;
                    }
                }
            } catch (e) {
                // Silent abort/timeout fallback
            } finally {
                clearTimeout(timeoutId);
                if (this.hoverData?.ticker === ticker) {
                    this.hoverLoading = false;
                }
            }
        },
        prefetchVisibleProfiles(tickers) {
            if (!tickers || !Array.isArray(tickers) || tickers.length === 0) return;
            const pending = tickers
                .map(t => String(t || '').trim())
                .filter(t => t && !this.companyProfileCache[t] && !this.prefetchSet.has(t));

            if (pending.length === 0) return;

            pending.forEach(t => this.prefetchSet.add(t));

            const chunkSize = 20;
            for (let i = 0; i < pending.length; i += chunkSize) {
                const chunk = pending.slice(i, i + chunkSize);
                setTimeout(() => {
                    ApiClient.getCompanyProfilesBatch(chunk)
                        .then(res => {
                            if (res && res.success && res.data) {
                                Object.entries(res.data).forEach(([ticker, prof]) => {
                                    this.companyProfileCache[ticker] = prof;
                                    if (prof && prof.name) {
                                        this.records.forEach(r => {
                                            if (r.ticker === ticker && !r.name) r.name = prof.name;
                                        });
                                        if (this.institutionalFlows) {
                                            this.institutionalFlows.forEach(item => {
                                                if (item.ticker === ticker && !item.name) item.name = prof.name;
                                            });
                                        }
                                    }
                                    if (this.hoverVisible && this.hoverData?.ticker === ticker) {
                                        this.hoverData = prof;
                                        this.hoverLoading = false;
                                    }
                                });
                            }
                        })
                        .catch(e => console.debug("Prefetch batch skipped:", e));
                }, (i / chunkSize) * 300);
            }
        },
        formatTicker(ticker) {
            if (!ticker) return '';
            return String(ticker).replace(/\.(TW|TWO)$/i, '');
        },
        getMarketLabel(ticker) {
            if (!ticker) return '';
            const t = String(ticker).toUpperCase();
            if (t === '^TWII' || t === 'WTX') return '台股大盤指數';
            if (t === '^N225') return '日經指數';
            if (t.startsWith('^')) return '美股大盤指數';
            if (t.endsWith('.T') || t.endsWith('.JP')) return '日經225 / 日股';
            if (t.endsWith('.TW') || t.endsWith('.TWO') || /^\d{4,5}$/.test(t)) return '台股';
            if (t.endsWith('.HK')) return '港股';
            return '美股';
        },
        isTwStock(ticker) {
            if (!ticker) return false;
            const t = String(ticker).toUpperCase();
            return t.endsWith('.TW') || t.endsWith('.TWO') || /^\d{4,6}$/.test(t);
        },
        isTaiwanStock(item) {
            if (!item) return false;
            const ticker = (typeof item === 'string' ? item : (item.ticker || '')).toUpperCase();
            const indexName = item.index_name || '';
            if (indexName === 'SP500' || indexName.includes('日經') || indexName.includes('美股') || indexName.includes('日股')) return false;
            if (indexName.includes('台灣') || indexName.includes('台股')) return true;
            if (ticker.endsWith('.TW') || ticker.endsWith('.TWO')) return true;
            if (/^\d{4,6}$/.test(ticker)) return true;
            return false;
        },
        stripEmojis(str) {
            if (!str) return '';
            return String(str)
                .replace(/[\u{1F300}-\u{1F9FF}\u{2600}-\u{26FF}\u{2700}-\u{27BF}\u{2B50}-\u{2B55}\u{FE00}-\u{FE0F}\u{1FA00}-\u{1FAFF}\p{Extended_Pictographic}]/gu, '')
                .replace(/[⚡⚖📈📊💡👑🏆🔮⭐👀🚀🛡🤖]/gu, '')
                .trim();
        },
        cleanRegimeName(str) {
            if (!str) return this.currentLocale === 'en' ? 'Evaluating…' : '評估中…';
            let s = this.stripEmojis(str);
            if (this.currentLocale === 'en') {
                const match = s.match(/\(([A-Za-z\s_-]+)\)/);
                if (match) return match[1].trim();
                if (s.includes('全面多頭') || s.includes('台股全面多頭')) return 'Strong Bull';
                if (s.includes('多頭回調') || s.includes('台股多頭回調')) return 'Bull Pullback';
                if (s.includes('弱勢整理') || s.includes('加權弱勢整理')) return 'Weak Consolidation';
                if (s.includes('溫和空頭')) return 'Mild Bear';
                if (s.includes('輕微震盪')) return 'Mild Volatility';
                if (s.includes('極度恐慌') || s.includes('全球恐慌避險')) return 'Extreme Panic';
                if (s.includes('劇烈震盪')) return 'High Volatility';
                if (s.includes('空頭恐慌') || s.includes('台美雙破季線')) return 'Bearish Defense';
                if (s.includes('資料不足')) return 'Unavailable';
                return s.replace(/\s*\([A-Za-z\s_-]+\)/g, '').trim();
            }
            // Traditional Chinese: strip all redundant English in parentheses
            return s.replace(/\s*\([A-Za-z\s_-]+\)/g, '').trim();
        },
        formatStrategyName(str) {
            if (!str) return '-';
            let s = this.stripEmojis(str);
            if (s.includes('玄鐵重劍') || s.includes('玄鐵買點') || s.includes('玄鐵')) {
                return '季線支撐';
            }
            if (s.includes('四重共振') || s.includes('三重共振') || s.includes('多維共振') || s.includes('雙重共振') || s.includes('多模型共振')) {
                return '綜合優選';
            }
            if (/(?:[23二三兩]大?模型|雙(?:大?模型|ML|時序|AI|維))(?:看漲|共振)/.test(s)) {
                return '多模型看漲';
            }
            if (s.toLowerCase().includes('moirai')) {
                return 'MOIRAI-2';
            }
            return s;
        },
        parseTags(tags) {
            if (!tags) return [];
            const list = Array.isArray(tags) ? tags : String(tags).split('|').map(t => t.trim()).filter(t => t.length > 0);
            const seen = new Set();
            const familySeen = new Set();
            const result = [];
            for (const rawTag of list) {
                let cleanLabel = this.stripEmojis(rawTag)
                    .replace(/\((?:Google|Mistral|Salesforce|888|本地規則)\)/gi, '')
                    .replace(/Google\s+|Mistral\s+|Salesforce\s+/gi, '')
                    .trim();
                cleanLabel = cleanLabel.replace(/^[🤖\s]+/, '').trim();
                if (cleanLabel.startsWith('AI強買')) cleanLabel = cleanLabel.replace(/^AI強買/, '強勢買進');
                else if (cleanLabel.startsWith('AI看好')) cleanLabel = cleanLabel.replace(/^AI看好/, '偏多看好');
                else if (cleanLabel.startsWith('AI建議觀察')) cleanLabel = cleanLabel.replace(/^AI建議觀察/, '建議觀察');
                else if (cleanLabel.startsWith('AI建議避開')) cleanLabel = cleanLabel.replace(/^AI建議避開/, '建議避開');
                else if (cleanLabel.startsWith('AI做多')) cleanLabel = cleanLabel.replace(/^AI做多/, '偏多佈局');
                else if (cleanLabel.startsWith('AI中立')) cleanLabel = cleanLabel.replace(/^AI中立/, '中立觀望');
                cleanLabel = cleanLabel.replace(/^AI\s*/, '').trim();

                if (cleanLabel.includes('玄鐵重劍') || cleanLabel.includes('玄鐵買點') || cleanLabel.includes('玄鐵')) {
                    cleanLabel = cleanLabel.replace(/玄鐵重劍|玄鐵買點|玄鐵/g, '季線支撐');
                }

                // 徹底排除「三模型看漲 / 雙模型共識 / 多模型共振 / 全共振」等假大空硬編碼分類
                if (/三模型|三大模型|雙大模型|雙ML|雙時序|雙模型|雙AI|雙維|四重共振|三重共振|多維共振|雙重共振|多模型共振|3重符合|2重符合|全共振|共振/.test(cleanLabel)) {
                    continue;
                }

                // 統一模型名稱大小寫與關鍵詞語意
                cleanLabel = cleanLabel
                    .replace(/MOIRAI(?:-?2)?/gi, 'MOIRAI-2')
                    .replace(/timesfm/gi, 'TimesFM')
                    .replace(/timestral/gi, 'Timestral')
                    .replace(/看漲/g, '看多')
                    .replace(/看跌/g, '看空')
                    .replace(/高風報比|風報比優/g, '高盈虧比');

                if (!cleanLabel) continue;
                if (seen.has(cleanLabel)) continue;

                // 語意家族去重（每個家族最多 1 個）
                let family = null;
                if (/TimesFM/i.test(cleanLabel)) family = 'family_timesfm';
                else if (/Timestral/i.test(cleanLabel)) family = 'family_timestral';
                else if (/MOIRAI-2/i.test(cleanLabel)) family = 'family_moirai';
                else if (/主流板塊/.test(cleanLabel)) family = 'family_sector';
                else if (/偏多看好|偏多佈局|強勢買進|偏空保守|建議觀察|建議避開|中立觀望/.test(cleanLabel)) family = 'family_stance';
                else if (/高盈虧比/.test(cleanLabel)) family = 'family_risk_reward';
                else if (/土洋合買|外資投信合買|法人合買/.test(cleanLabel)) family = 'family_inst_both';

                if (family) {
                    if (familySeen.has(family)) continue;
                    familySeen.add(family);
                }

                seen.add(cleanLabel);

                let icon = null;
                let badgeType = 'default';
                let tooltip = cleanLabel;

                if (cleanLabel.includes('土洋合買') || cleanLabel.includes('外資投信合買') || cleanLabel.includes('法人合買')) {
                    icon = 'handshake';
                    badgeType = 'institutional';
                    tooltip = '外資投信同步買超';
                } else if (cleanLabel.includes('連買')) {
                    icon = 'handshake';
                    badgeType = 'institutional';
                    tooltip = '投信連續買超';
                } else if (cleanLabel.includes('買超') || cleanLabel.includes('鎖碼')) {
                    icon = 'handshake';
                    badgeType = 'institutional';
                    tooltip = '法人買超';
                } else if (cleanLabel.includes('季線支撐') || cleanLabel.includes('均線') || cleanLabel.includes('MA60') || cleanLabel.includes('MA120') || cleanLabel.includes('MA20')) {
                    icon = 'show_chart';
                    badgeType = 'technical';
                    tooltip = '均線支撐買點';
                } else if (cleanLabel.endsWith('看多') || cleanLabel.endsWith('看漲')) {
                    icon = 'trending_up';
                    badgeType = 'ai_bullish';
                    tooltip = cleanLabel;
                } else if (cleanLabel.endsWith('看空') || cleanLabel.endsWith('看跌')) {
                    icon = 'trending_down';
                    badgeType = 'ai_bearish';
                    tooltip = cleanLabel;
                } else if (cleanLabel.endsWith('強')) {
                    icon = 'bolt';
                    badgeType = 'ai_strong';
                    tooltip = cleanLabel;
                } else if (cleanLabel.includes('高盈虧比') || cleanLabel.includes('高風報比')) {
                    icon = 'balance';
                    badgeType = 'risk_reward';
                    tooltip = '高盈虧比';
                } else if (cleanLabel.includes('低PE') || cleanLabel.includes('低PB')) {
                    icon = 'equalizer';
                    badgeType = 'fundamental';
                    tooltip = '低估值';
                } else if (cleanLabel.includes('防守') || cleanLabel.includes('避險')) {
                    icon = 'shield';
                    badgeType = 'defense';
                    tooltip = '避險防守';
                } else if (cleanLabel.includes('主流板塊')) {
                    icon = 'hub';
                    badgeType = 'technical';
                    tooltip = '強勢主流板塊';
                }

                result.push({
                    raw: rawTag,
                    label: cleanLabel,
                    icon: icon,
                    type: badgeType,
                    tooltip: tooltip
                });
            }

            // Semantic post-filtering:
            // 1. If specific model bullish tag exists, filter out generic '看多' / '多方看漲'
            const hasModelBullish = result.some(item => /(?:TimesFM|Timestral|MOIRAI-2)看多/i.test(item.label));
            // 2. If '土洋合買' / '法人合買' / '外資投信合買' exists, filter out generic '法人籌碼'
            const hasInstBoth = result.some(item => /土洋合買|法人合買|外資投信合買/.test(item.label));

            return result.filter(item => {
                if (hasModelBullish && (item.label === '看多' || item.label === '多方看漲')) {
                    return false;
                }
                if (hasInstBoth && (item.label === '法人籌碼' || item.label === '法人買超')) {
                    return false;
                }
                return true;
            });
        },
        getTagClass(tag) {
            if (!tag) return '';
            const t = tag.type || 'default';
            if (this.isDark) {
                switch (t) {
                    case 'ai_bullish':
                        return 'bg-emerald-950/40 text-emerald-300 border-emerald-800/40 font-bold';
                    case 'ai_bearish':
                        return 'bg-rose-950/40 text-rose-300 border-rose-800/40 font-bold';
                    case 'ai_strong':
                        return 'bg-amber-950/40 text-amber-300 border-amber-800/40 font-bold';
                    case 'fundamental':
                        return 'bg-indigo-950/40 text-indigo-300 border-indigo-800/40 font-medium';
                    case 'institutional':
                        return 'bg-emerald-950/50 text-emerald-300 border-emerald-800/40 font-semibold';
                    case 'technical':
                        return 'bg-sky-950/40 text-sky-300 border-sky-800/40 font-medium';
                    case 'ai_timestral':
                        return 'bg-cyan-950/40 text-cyan-300 border-cyan-800/40 font-medium';
                    case 'ai_timesfm':
                        return 'bg-purple-950/40 text-purple-300 border-purple-800/40 font-medium';
                    case 'ai_moirai':
                        return 'bg-sky-950/40 text-sky-300 border-sky-800/40 font-medium';
                    case 'risk_reward':
                        return 'bg-teal-950/40 text-teal-300 border-teal-800/40 font-semibold';
                    case 'defense':
                        return 'bg-rose-950/40 text-rose-300 border-rose-800/40 font-medium';
                    default:
                        return 'bg-[#16181D] text-slate-300 border-[#262626] font-medium';
                }
            } else {
                switch (t) {
                    case 'ai_bullish':
                        return 'bg-emerald-50 text-emerald-800 border-emerald-200 font-bold';
                    case 'ai_bearish':
                        return 'bg-rose-50 text-rose-800 border-rose-200 font-bold';
                    case 'ai_strong':
                        return 'bg-amber-100 text-amber-900 border-amber-300 font-bold';
                    case 'fundamental':
                        return 'bg-indigo-50 text-indigo-800 border-indigo-200 font-medium';
                    case 'institutional':
                        return 'bg-emerald-50 text-emerald-800 border-emerald-200 font-semibold';
                    case 'technical':
                        return 'bg-sky-50 text-sky-800 border-sky-200 font-medium';
                    case 'ai_timestral':
                        return 'bg-cyan-50 text-cyan-800 border-cyan-200 font-medium';
                    case 'ai_timesfm':
                        return 'bg-purple-50 text-purple-800 border-purple-200 font-medium';
                    case 'ai_moirai':
                        return 'bg-sky-50 text-sky-800 border-sky-200 font-medium';
                    case 'risk_reward':
                        return 'bg-teal-50 text-teal-800 border-teal-200 font-semibold';
                    case 'defense':
                        return 'bg-rose-50 text-rose-800 border-rose-200 font-medium';
                    default:
                        return 'bg-slate-100 text-slate-700 border-slate-200 font-medium';
                }
            }
        },
        showToast(msg) {
            this.toastMessage = msg || '';
            setTimeout(() => {
                this.toastMessage = '';
            }, 2500);
        },
        copyText(text, msg) {
            navigator.clipboard.writeText(text).then(() => {
                this.showToast(msg || '已複製到剪貼簿！');
            });
        },
        async registerChromeWebMCP() {
            const modelCtx = window.document?.modelContext || window.navigator?.modelContext;
            if (!modelCtx || typeof modelCtx.registerTool !== 'function') return;

            try {
                await modelCtx.registerTool({
                    name: 'get_market_macro_regime',
                    description: '查詢最新美股宏觀風控狀態（SPY季線、VIX恐慌指數、SOX費半趨勢）與建議投資曝險比例。',
                    inputSchema: { type: 'object', properties: {} },
                    execute: async () => JSON.stringify(await ApiClient.getMacroLatest())
                });

                await modelCtx.registerTool({
                    name: 'get_triple_resonance_stocks',
                    description: '篩選多策略綜合優選股（技術均線 ∩ 已啟用時序大模型池 ∩ 法人籌碼 ∩ 估值合理）。',
                    inputSchema: {
                        type: 'object',
                        properties: {
                            index_name: { type: 'string', description: '指數名稱（台灣50、台灣中型100、SP500）' },
                            limit: { type: 'integer', description: '回傳最大筆數，預設 20' }
                        }
                    },
                    execute: async ({ index_name, limit }) => JSON.stringify(await ApiClient.getPredictions({ strategy: 'resonance', indexName: index_name, limit: limit || 20 }))
                });

                await modelCtx.registerTool({
                    name: 'get_xuantie_pullback_stocks',
                    description: '查詢玄鐵重劍策略回調買點標的（回踩 MA60 季線或 MA120 半年線不破之波段買點）。',
                    inputSchema: {
                        type: 'object',
                        properties: {
                            index_name: { type: 'string', description: '指數名稱' },
                            limit: { type: 'integer', description: '回傳筆數' }
                        }
                    },
                    execute: async ({ index_name, limit }) => JSON.stringify(await ApiClient.getPredictions({ strategy: 'xuantie', indexName: index_name, limit: limit || 20 }))
                });

                await modelCtx.registerTool({
                    name: 'get_timestral_top_predictions',
                    description: '取得 Timestral 時序大模型 5 日預測漲跌幅排行與蒙地卡羅區間。',
                    inputSchema: {
                        type: 'object',
                        properties: {
                            direction: { type: 'string', enum: ['bullish', 'bearish'], description: 'bullish 看漲 / bearish 看跌' },
                            index_name: { type: 'string', description: '指數名稱' },
                            limit: { type: 'integer', description: '回傳筆數' }
                        },
                        required: ['direction']
                    },
                    execute: async ({ direction, index_name, limit }) => JSON.stringify(await ApiClient.getPredictions({ strategy: direction === 'bearish' ? 'timestral_bearish' : 'timestral_bullish', indexName: index_name, limit: limit || 20 }))
                });

                await modelCtx.registerTool({
                    name: 'get_timesfm_top_predictions',
                    description: '取得 TimesFM 時序大模型 5 日預測漲跌幅排行榜與盈虧比。',
                    inputSchema: {
                        type: 'object',
                        properties: {
                            direction: { type: 'string', enum: ['bullish', 'bearish'], description: 'bullish 看漲 / bearish 看跌' },
                            index_name: { type: 'string', description: '指數名稱' },
                            limit: { type: 'integer', description: '回傳筆數' }
                        },
                        required: ['direction']
                    },
                    execute: async ({ direction, index_name, limit }) => JSON.stringify(await ApiClient.getPredictions({ strategy: direction === 'bearish' ? 'timesfm_bearish' : 'timesfm_bullish', indexName: index_name, limit: limit || 20 }))
                });

                await modelCtx.registerTool({
                    name: 'get_moirai_top_predictions',
                    description: '取得 Salesforce MOIRAI-2 時序大模型隔日目標價與 P10/P90 蒙地卡羅風控區間。',
                    inputSchema: {
                        type: 'object',
                        properties: {
                            direction: { type: 'string', enum: ['bullish', 'bearish'], description: 'bullish 看漲 / bearish 看跌' },
                            index_name: { type: 'string', description: '指數名稱' },
                            limit: { type: 'integer', description: '回傳筆數' }
                        },
                        required: ['direction']
                    },
                    execute: async ({ direction, index_name, limit }) => JSON.stringify(await ApiClient.getPredictions({ strategy: direction === 'bearish' ? 'moirai_bearish' : 'moirai_bullish', indexName: index_name, limit: limit || 20 }))
                });

                await modelCtx.registerTool({
                    name: 'get_stock_history',
                    description: '查詢特定股票（如 2330.TW, NVDA）在 DuckDB 中的歷史時序預測軌跡與法人籌碼。',
                    inputSchema: {
                        type: 'object',
                        properties: {
                            ticker: { type: 'string', description: '股票代號（例如 2330.TW, NVDA）' },
                            limit: { type: 'integer', description: '回傳筆數，預設 30' }
                        },
                        required: ['ticker']
                    },
                    execute: async ({ ticker, limit }) => JSON.stringify(await ApiClient.getPredictionHistory(ticker, limit || 30))
                });

                await modelCtx.registerTool({
                    name: 'get_top_institutional_flows',
                    description: '查詢最新台股三大法人（外資、投信、自營商）淨買超或淨賣超排行焦點股。',
                    inputSchema: {
                        type: 'object',
                        properties: {
                            order_by: { type: 'string', enum: ['total_net', 'foreign_net', 'trust_net', 'dealer_net'], description: '排序欄位' },
                            sort_dir: { type: 'string', enum: ['desc', 'asc'], description: 'desc 買超榜 / asc 賣超榜' },
                            market: { type: 'string', enum: ['ALL', 'TWSE', 'TPEX'], description: '市場篩選' },
                            limit: { type: 'integer', description: '回傳筆數' }
                        }
                    },
                    execute: async ({ order_by, sort_dir, market, limit }) => JSON.stringify(await ApiClient.getInstitutionalFlows({ orderBy: order_by, sortDir: sort_dir, market: market, limit: limit || 20 }))
                });

                await modelCtx.registerTool({
                    name: 'get_broker_trades_for_stock',
                    description: '查詢特定股票（如 2330.TW, 2454.TW）各關鍵券商分點（高盛、摩根士丹利、元大台北等）主力買賣超明細與累計趨勢。',
                    inputSchema: {
                        type: 'object',
                        properties: {
                            ticker: { type: 'string', description: '股票代號（例如 2330.TW）' },
                            days: { type: 'integer', description: '統計天數，預設 20' }
                        },
                        required: ['ticker']
                    },
                    execute: async ({ ticker, days }) => JSON.stringify(await ApiClient.getBrokerSummary(ticker, days || 20))
                });

                await modelCtx.registerTool({
                    name: 'get_company_profile',
                    description: '透過 2md 查詢特定股票之繁體中文公司簡介、核心營運業務與最新新聞。',
                    inputSchema: {
                        type: 'object',
                        properties: {
                            ticker: { type: 'string', description: '股票代號（例如 9945.TW, 2330.TW, AAPL）' }
                        },
                        required: ['ticker']
                    },
                    execute: async ({ ticker }) => JSON.stringify(await ApiClient.getCompanyProfile(ticker))
                });

                await modelCtx.registerTool({
                    name: 'get_company_network',
                    description: '查詢台股企業之經濟部統編、資本額、董事長、上游控股、下游轉投資企業與股權關係網絡圖。',
                    inputSchema: {
                        type: 'object',
                        properties: {
                            ticker: { type: 'string', description: '股票代號或公司名稱（例如 2330.TW, 2454, 台積電）' }
                        },
                        required: ['ticker']
                    },
                    execute: async ({ ticker }) => JSON.stringify(await ApiClient.getCompanyNetwork(ticker))
                });

                await modelCtx.registerTool({
                    name: 'open_company_network',
                    description: '在瀏覽器中開啟特定台股企業之視覺化股權拓撲關係圖譜或於看盤抽屜中檢視。',
                    inputSchema: {
                        type: 'object',
                        properties: {
                            company: { type: 'string', description: '公司正式全名、股票代號或別名（例如 2330, 台積電）' },
                            direction: { type: 'string', enum: ['both', 'upstream', 'downstream'], description: '關係展開方向，預設 both' }
                        },
                        required: ['company']
                    },
                    execute: async ({ company, direction }) => {
                        try {
                            const res = await ApiClient.getCompanyNetwork(company);
                            const net = res?.data || res;
                            const url = net?.web_url || `https://taiwan-company-network.david888.com/graph?company=${encodeURIComponent(company)}`;
                            window.open(url, '_blank');
                            return JSON.stringify({ navigated: true, company, url, direction: direction || 'both', message: `已在瀏覽器新分頁中開啟「${company}」之集團股權關係圖譜。` });
                        } catch (e) {
                            return JSON.stringify({ navigated: false, error: e.message });
                        }
                    }
                });

                await modelCtx.registerTool({
                    name: 'get_company_tenders',
                    description: '透過 ToBid 查詢台股企業之政府採購得標統計、得標率、累計金額、主要機關金主與競標對手情報。',
                    inputSchema: {
                        type: 'object',
                        properties: {
                            ticker: { type: 'string', description: '股票代號或公司名稱（例如 2634.TW, 1519, 漢翔）' }
                        },
                        required: ['ticker']
                    },
                    execute: async ({ ticker }) => JSON.stringify(await ApiClient.getCompanyTender(ticker))
                });

                console.log('[Chrome WebMCP] Registered native tools to document.modelContext');
            } catch (e) {
                console.warn('[Chrome WebMCP] Registration warning:', e);
            }
        },

        // =========================================================================
        // AI 產業價值鏈與供應鏈傳導圖譜 (Industry Value Chain Knowledge Graph)
        // =========================================================================

        async loadIndustryChainData() {
            await this.fetchIndustryThemes();
            await this.fetchIndustryGraph();
        },

        async fetchIndustryThemes() {
            try {
                const res = await ApiClient.getIndustryThemes();
                if (res && res.data) {
                    this.industryThemes = res.data;
                }
            } catch (e) {
                console.warn("fetchIndustryThemes error:", e);
            }
        },

        async fetchIndustryGraph() {
            if (!this.industryGraphData || !this.industryGraphData.upstream_nodes || !this.industryGraphData.upstream_nodes.length) {
                this.industryLoading = true;
            }
            if (this._industryGraphReqId === undefined) this._industryGraphReqId = 0;
            const reqId = ++this._industryGraphReqId;

            try {
                const res = await ApiClient.getIndustryGraph(this.selectedTheme, this.selectedRelationType);
                if (reqId !== this._industryGraphReqId) {
                    return; // 忽略被後續篩選請求覆蓋的過期回應
                }
                if (res && res.success) {
                    this.industryGraphData = res;
                    if (this.selectedNodeTicker) {
                        const allNodes = [
                            ...(res.upstream_nodes || []),
                            ...(res.midstream_nodes || []),
                            ...(res.downstream_nodes || []),
                        ];
                        const targetTicker = this.selectedNodeTicker;
                        const matched = allNodes.find(n => 
                            n.ticker === targetTicker || 
                            n.ticker === targetTicker.split('.')[0] ||
                            (targetTicker.includes('.') && n.ticker.split('.')[0] === targetTicker.split('.')[0])
                        );
                        if (matched) {
                            this.selectedNodeTicker = matched.ticker;
                            this.selectNode(matched.ticker, false);
                        } else {
                            this.clearNodeSelection(false);
                        }
                    } else if (this.highlightedNodes && this.highlightedNodes.length) {
                        this.clearNodeSelection(false);
                    }
                    this.$nextTick(() => {
                        this.renderIndustryBeziers();
                    });
                }
            } catch (e) {
                if (reqId !== this._industryGraphReqId) return;
                console.warn("fetchIndustryGraph error:", e);
                this.showToast("載入產業鏈圖譜失敗：" + e.message);
            } finally {
                if (reqId === this._industryGraphReqId) {
                    this.industryLoading = false;
                }
            }
        },

        selectTheme(themeId) {
            if (this.selectedTheme === themeId) return;
            this.selectedTheme = themeId;
            this.clearNodeSelection();
            this.fetchIndustryGraph();
            this.updateUrl();
        },

        selectRelationType(relType) {
            if (this.selectedRelationType === relType) return;
            this.selectedRelationType = relType;
            this.fetchIndustryGraph();
            this.updateUrl();
        },

        selectNode(ticker, shouldUpdateUrl = true) {
            if (this.selectedNodeTicker === ticker && this.highlightedNodes && this.highlightedNodes.length > 0) {
                // 若已經選中同一節點，再次點選切換精簡/展開模式
                this.toggleFocusConnectedOnly();
                return;
            }
            this.selectedNodeTicker = ticker;
            // 點選節點時，預設啟用聚焦精簡模式，只保留關聯鏈路，免去上下滑動困擾
            this.focusConnectedOnly = true;

            const connected = new Set([ticker]);
            const connEdges = [];
            const edges = this.industryGraphData.edges || [];
            for (const e of edges) {
                if (e.source === ticker) {
                    connected.add(e.target);
                    connEdges.push(e);
                }
                if (e.target === ticker) {
                    connected.add(e.source);
                    connEdges.push(e);
                }
            }
            this.highlightedNodes = Array.from(connected);
            this.highlightedEdges = connEdges;

            // 即時同步至網址列，方便一鍵直達與分享他人
            if (shouldUpdateUrl) {
                this.updateUrl();
            }

            // 平滑滾動置頂，讓聚焦卡片立即進入視野
            const wrapperEl = document.getElementById('industry-canvas-wrapper');
            if (wrapperEl && wrapperEl.scrollTop > 50) {
                wrapperEl.scrollTo({ top: 0, behavior: 'smooth' });
            }

            if (connEdges.length === 0) {
                const themeObj = (this.industryThemes || []).find(t => t.id === this.selectedTheme);
                const themeLabel = themeObj ? themeObj.name : this.selectedTheme;
                this.showToast(`提示：${ticker} 在「${themeLabel}」主題下暫無直連邊，可切換至「全部主題」查看完整網絡`);
            }
            this.$nextTick(() => {
                this.renderIndustryBeziers();
                setTimeout(() => this.renderIndustryBeziers(), 60);
                setTimeout(() => this.renderIndustryBeziers(), 200);
            });
        },

        clearNodeSelection(shouldUpdateUrl = true) {
            if (!this.selectedNodeTicker && (!this.highlightedNodes || !this.highlightedNodes.length)) return;
            this.selectedNodeTicker = null;
            this.highlightedNodes = [];
            this.highlightedEdges = [];
            if (shouldUpdateUrl) {
                this.updateUrl();
            }
            this.$nextTick(() => {
                this.renderIndustryBeziers();
                setTimeout(() => this.renderIndustryBeziers(), 60);
                setTimeout(() => this.renderIndustryBeziers(), 200);
            });
        },

        copyIndustryShareUrl() {
            this.updateUrl(true);
            const fullUrl = window.location.href;
            if (!this.selectedNodeTicker) {
                this.copyText(fullUrl, '已複製產業鏈圖譜連結！');
                return;
            }
            const comp = this.getSelectedNodeCompany();
            const label = comp ? `${this.selectedNodeTicker} (${comp})` : this.selectedNodeTicker;
            this.copyText(fullUrl, `已複製「${label}」產業鏈直達連結！可直接分享給他人`);
        },

        toggleFocusConnectedOnly() {
            this.focusConnectedOnly = !this.focusConnectedOnly;
            this.$nextTick(() => {
                this.renderIndustryBeziers();
                setTimeout(() => this.renderIndustryBeziers(), 60);
                setTimeout(() => this.renderIndustryBeziers(), 200);
            });
        },

        isNodeVisible(ticker) {
            // 1. 若處於「聚焦模式」
            if (this.selectedNodeTicker) {
                if (this.focusConnectedOnly) {
                    return ticker === this.selectedNodeTicker || this.highlightedNodes.includes(ticker);
                }
            }
            // 2. 若開啟「隱藏未連線節點」
            if (this.hideUnconnectedNodes) {
                if (this.selectedNodeTicker) {
                    return ticker === this.selectedNodeTicker || this.highlightedNodes.includes(ticker);
                }
                return this.hasNodeConnections(ticker);
            }
            return true;
        },

        visibleCount(nodes) {
            if (!nodes || !Array.isArray(nodes)) return 0;
            return nodes.filter(n => this.isNodeVisible(n.ticker)).length;
        },

        getSelectedNodeCompany() {
            if (!this.selectedNodeTicker) return '';
            const all = [
                ...(this.industryGraphData.upstream_nodes || []),
                ...(this.industryGraphData.midstream_nodes || []),
                ...(this.industryGraphData.downstream_nodes || [])
            ];
            const found = all.find(n => n.ticker === this.selectedNodeTicker);
            return found ? found.company : '';
        },

        onCanvasBackgroundClick(event) {
            const target = event.target;
            if (target && !target.closest('[data-ticker]')) {
                this.clearNodeSelection();
            }
        },

        hasNodeConnections(ticker) {
            const edges = this.industryGraphData.edges || [];
            return edges.some(e => e.source === ticker || e.target === ticker);
        },

        getNodeCardClasses(ticker) {
            const isDark = this.isDark;
            if (!this.selectedNodeTicker) {
                return isDark
                    ? 'bg-[#0D0E11] border-[#262626] hover:border-slate-500 hover:shadow-md'
                    : 'bg-[#FFF9E8] border-[#DDC58B] hover:border-[#6B5B38] hover:shadow-md';
            }

            if (ticker === this.selectedNodeTicker) {
                return (isDark ? 'bg-[#16181D] ' : 'bg-white ') +
                    'ring-3 ring-amber-500 border-amber-500 shadow-xl shadow-amber-500/25 scale-[1.02] z-30';
            }

            if (this.highlightedNodes.includes(ticker)) {
                return (isDark ? 'bg-[#16181D] ' : 'bg-white ') +
                    'ring-2 ring-sky-600 border-sky-600 shadow-md shadow-sky-600/20 opacity-100 z-20';
            }

            return (isDark ? 'bg-[#0D0E11] border-[#262626] ' : 'bg-[#FFF9E8]/90 border-[#E5D7B7] ') +
                'opacity-65 grayscale-[30%] hover:opacity-100 hover:grayscale-0 transition-opacity';
        },

        zoomIn() {
            if (this.graphZoom < 1.6) {
                this.graphZoom = Math.round((this.graphZoom + 0.1) * 10) / 10;
                this.$nextTick(() => this.renderIndustryBeziers());
                setTimeout(() => this.renderIndustryBeziers(), 160);
            }
        },

        zoomOut() {
            if (this.graphZoom > 0.6) {
                this.graphZoom = Math.round((this.graphZoom - 0.1) * 10) / 10;
                this.$nextTick(() => this.renderIndustryBeziers());
                setTimeout(() => this.renderIndustryBeziers(), 160);
            }
        },

        resetZoom() {
            this.graphZoom = 1.0;
            this.$nextTick(() => this.renderIndustryBeziers());
            setTimeout(() => this.renderIndustryBeziers(), 160);
        },

        renderIndustryBeziers() {
            if (this.activeTab !== 'industry_chain') return;
            const svgEl = document.getElementById('industry-chain-svg');
            const wrapperEl = document.getElementById('industry-canvas-wrapper');
            if (!svgEl || !wrapperEl) return;

            const wrapperRect = wrapperEl.getBoundingClientRect();
            const scrollLeft = wrapperEl.scrollLeft || 0;
            const scrollTop = wrapperEl.scrollTop || 0;

            const edges = this.industryGraphData.edges || [];
            const paths = [];

            for (const edge of edges) {
                const srcEl = document.getElementById('ind-card-' + edge.source);
                const tgtEl = document.getElementById('ind-card-' + edge.target);
                if (!srcEl || !tgtEl) continue;

                // 檢查是否被隱藏
                if (srcEl.offsetParent === null || tgtEl.offsetParent === null) continue;

                const srcRect = srcEl.getBoundingClientRect();
                const tgtRect = tgtEl.getBoundingClientRect();

                // 相對於 canvas wrapper 之錨點坐標
                const x1 = (srcRect.right - wrapperRect.left) + scrollLeft;
                const y1 = (srcRect.top + srcRect.height / 2 - wrapperRect.top) + scrollTop;
                const x2 = (tgtRect.left - wrapperRect.left) + scrollLeft;
                const y2 = (tgtRect.top + tgtRect.height / 2 - wrapperRect.top) + scrollTop;

                // 若源卡片在目標卡片右側 (例如回流反向邊) 或同行
                const isForward = x2 > x1 + 40;
                const dx = isForward ? Math.max(40, (x2 - x1) * 0.5) : 60;
                const cx1 = isForward ? x1 + dx : x1 + dx;
                const cy1 = y1;
                const cx2 = isForward ? x2 - dx : x2 - dx;
                const cy2 = y2;
                const d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${cx1.toFixed(1)} ${cy1.toFixed(1)}, ${cx2.toFixed(1)} ${cy2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;

                // WCAG 2.2 AA / AAA 色弱友善高對比雙重編碼配色 (高對比色彩 + 拓撲線型 Pattern)
                const isDark = this.isDark;
                let color = isDark ? '#38BDF8' : '#0284C7'; // 產業鏈: Deep Sky Blue
                let dashArray = 'none'; // 實線 (Solid)
                let strokeWidth = 2.4;

                if (edge.relation_type === '資本開支') {
                    color = isDark ? '#34D399' : '#047857'; // 資本開支: Deep Forest Teal
                    dashArray = '8 5'; // 長虛線 (Dashed)
                    strokeWidth = 2.2;
                } else if (edge.relation_type === '大客戶依賴') {
                    color = isDark ? '#FBBF24' : '#B45309'; // 大客戶依賴: Deep Amber-Orange
                    dashArray = '8 3 2 3'; // 點劃線 (Dash-Dot)
                    strokeWidth = 2.6;
                } else if (edge.relation_type === '主題關聯') {
                    color = isDark ? '#C084FC' : '#7E22CE'; // 主題關聯: Deep Royal Purple
                    dashArray = '3 3'; // 密點線 (Dotted)
                    strokeWidth = 2.4;
                }

                let opacity = isDark ? 0.65 : 0.80;
                let width = strokeWidth;
                let isHighlighted = false;

                if (this.selectedNodeTicker) {
                    if (edge.source === this.selectedNodeTicker || edge.target === this.selectedNodeTicker) {
                        opacity = 1.0;
                        width = strokeWidth + 1.4; // 3.6px - 4.0px
                        isHighlighted = true;
                    } else {
                        opacity = isDark ? 0.10 : 0.16;
                        width = 1.2;
                    }
                }

                paths.push({
                    d,
                    color,
                    width,
                    opacity,
                    isHighlighted,
                    dashArray
                });
            }

            this.bezierPaths = paths;
        },

        // ==================== WORKSPACE & WATCHLIST METHODS ====================
        initWorkspaceAndWatchlist() {
            try {
                const savedRecent = localStorage.getItem('sq_recent_tickers_v1');
                if (savedRecent) {
                    this.recentTickers = JSON.parse(savedRecent);
                }
            } catch (e) {
                console.warn('Failed to parse recent tickers:', e);
                this.recentTickers = [];
            }

            try {
                const savedWatchlist = localStorage.getItem('sq_local_watchlist_v1');
                if (savedWatchlist) {
                    this.watchlistTickers = JSON.parse(savedWatchlist);
                }
            } catch (e) {
                console.warn('Failed to parse local watchlist:', e);
                this.watchlistTickers = [];
            }

            this.syncCloudWatchlist();
        },

        async syncCloudWatchlist() {
            try {
                const res = await ApiClient.getWatchlist();
                if (res && res.items && Array.isArray(res.items)) {
                    let deleted = [];
                    try {
                        deleted = JSON.parse(localStorage.getItem('sq_local_deleted_watchlist_v1') || '[]');
                    } catch (_) {}
                    const cloudTickers = res.items
                        .map(item => this.normalizeTicker(item.ticker))
                        .filter(t => !deleted.includes(t));
                    const merged = Array.from(new Set([...this.watchlistTickers, ...cloudTickers]));
                    this.watchlistTickers = merged;
                    localStorage.setItem('sq_local_watchlist_v1', JSON.stringify(this.watchlistTickers));
                }
            } catch (e) {
                console.debug('Cloud watchlist sync skipped or unauthorized:', e.message);
            }
        },

        normalizeTicker(t) {
            if (!t) return '';
            let s = String(t).trim().toUpperCase();
            if (/^\d{4,6}$/.test(s)) {
                s = `${s}.TW`;
            }
            return s;
        },

        isWatchlisted(ticker) {
            if (!ticker) return false;
            const norm = this.normalizeTicker(ticker);
            return (this.watchlistTickers || []).some(t => this.normalizeTicker(t) === norm);
        },

        async toggleWatchlist(ticker) {
            if (!ticker) return;
            const norm = this.normalizeTicker(ticker);
            const exists = this.isWatchlisted(norm);
            if (exists) {
                this.watchlistTickers = this.watchlistTickers.filter(t => this.normalizeTicker(t) !== norm);
                let deleted = [];
                try {
                    deleted = JSON.parse(localStorage.getItem('sq_local_deleted_watchlist_v1') || '[]');
                } catch (_) {}
                if (!deleted.includes(norm)) deleted.push(norm);
                localStorage.setItem('sq_local_deleted_watchlist_v1', JSON.stringify(deleted));

                this.showToast(`已從自選清單移除 ${formatTicker(ticker)}`);
                try {
                    await ApiClient.removeWatchlist(norm);
                } catch (e) {
                    console.debug('Cloud remove failed, preserved in local tombstones:', e.message);
                }
            } else {
                let deleted = [];
                try {
                    deleted = JSON.parse(localStorage.getItem('sq_local_deleted_watchlist_v1') || '[]');
                } catch (_) {}
                deleted = deleted.filter(t => t !== norm);
                localStorage.setItem('sq_local_deleted_watchlist_v1', JSON.stringify(deleted));

                if (this.watchlistTickers.length >= 100) {
                    this.showToast('自選清單已達上限（100 檔）');
                    return;
                }
                this.watchlistTickers.unshift(norm);
                this.showToast(`已加入自選清單 ${formatTicker(ticker)}`);
                try {
                    await ApiClient.addWatchlist(norm);
                } catch (e) {
                    console.debug('Cloud add failed, preserved in local:', e.message);
                }
            }
            localStorage.setItem('sq_local_watchlist_v1', JSON.stringify(this.watchlistTickers));
        },

        toggleWatchlistFilter() {
            this.filterWatchlistOnly = !this.filterWatchlistOnly;
        },

        async importSharedWatchlist() {
            if (!this.sharedWatchlistTickers || this.sharedWatchlistTickers.length === 0) return;
            const incoming = this.sharedWatchlistTickers.map(t => this.normalizeTicker(t));
            const merged = Array.from(new Set([...this.watchlistTickers, ...incoming])).slice(0, 100);
            const addedCount = merged.length - this.watchlistTickers.length;
            this.watchlistTickers = merged;
            localStorage.setItem('sq_local_watchlist_v1', JSON.stringify(this.watchlistTickers));

            try {
                await ApiClient.batchImportWatchlist(incoming);
            } catch (e) {
                console.debug('Cloud batch import failed, saved locally:', e.message);
            }

            this.showToast(`已成功匯入 ${addedCount} 檔自選標的！`);
            this.dismissSharedWatchlist();
        },

        dismissSharedWatchlist() {
            this.sharedWatchlistTickers = [];
            try {
                const url = new URL(window.location.href);
                url.searchParams.delete('watchlist_share');
                window.history.replaceState({}, '', url.toString());
            } catch (e) {
                console.debug("Failed to clean URL search param:", e);
            }
        },

        copyWatchlistShareLink() {
            if (!this.watchlistTickers || this.watchlistTickers.length === 0) {
                this.showToast('目前自選清單為空，無法產生分享連結');
                return;
            }
            try {
                const url = new URL(window.location.origin + window.location.pathname);
                url.searchParams.set('watchlist_share', this.watchlistTickers.join(','));
                navigator.clipboard.writeText(url.toString()).then(() => {
                    this.showToast('自選清單分享連結已複製至剪貼簿！');
                }).catch(() => {
                    prompt('請複製以下自選分享連結：', url.toString());
                });
            } catch (e) {
                console.error('Failed to copy share link:', e);
            }
        },

        // ==================== RECENT & PINNED TICKERS ====================
        addRecentTicker(ticker, name = '', market = '') {
            if (!ticker) return;
            const norm = this.normalizeTicker(ticker);
            const m = market || (norm.endsWith('.TW') || norm.endsWith('.TWO') ? 'TW' : (norm.endsWith('.T') ? 'JP' : 'US'));
            const existingIdx = this.recentTickers.findIndex(item => this.normalizeTicker(item.ticker) === norm);
            let isPinned = false;
            if (existingIdx !== -1) {
                isPinned = !!this.recentTickers[existingIdx].pinned;
                this.recentTickers.splice(existingIdx, 1);
            }
            this.recentTickers.unshift({
                ticker: norm,
                name: name || '',
                market: m,
                pinned: isPinned,
                visited_at: new Date().toISOString()
            });
            this.recentTickers.sort((a, b) => (b.pinned ? 1 : 0) - (a.pinned ? 1 : 0));
            if (this.recentTickers.length > 10) {
                this.recentTickers = this.recentTickers.slice(0, 10);
            }
            localStorage.setItem('sq_recent_tickers_v1', JSON.stringify(this.recentTickers));
        },

        togglePinRecentTicker(ticker) {
            const norm = this.normalizeTicker(ticker);
            const item = this.recentTickers.find(i => this.normalizeTicker(i.ticker) === norm);
            if (item) {
                item.pinned = !item.pinned;
                this.recentTickers.sort((a, b) => (b.pinned ? 1 : 0) - (a.pinned ? 1 : 0));
                localStorage.setItem('sq_recent_tickers_v1', JSON.stringify(this.recentTickers));
            }
        },

        removeRecentTicker(ticker) {
            const norm = this.normalizeTicker(ticker);
            this.recentTickers = this.recentTickers.filter(i => this.normalizeTicker(i.ticker) !== norm);
            localStorage.setItem('sq_recent_tickers_v1', JSON.stringify(this.recentTickers));
        },

        openStockDrawer(ticker) {
            if (!ticker) return;
            this.addRecentTicker(ticker);
            const norm = this.normalizeTicker(ticker);
            const inCurrentBatch = (this.displayRecords || []).some(r => this.normalizeTicker(r.ticker) === norm);

            if (inCurrentBatch) {
                if (this.activeTab !== 'dashboard') {
                    this.activeTab = 'dashboard';
                    this.updateUrl();
                }
                this.$nextTick(() => {
                    this.toggleRowDrawer(ticker);
                    const rowEl = document.getElementById(`row-${norm}`);
                    if (rowEl) {
                        const reducedMotion = typeof window !== 'undefined' &&
                            window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches;
                        rowEl.scrollIntoView({ behavior: reducedMotion ? 'auto' : 'smooth', block: 'center' });
                    }
                });
            } else {
                this.searchTickerHistory(ticker);
            }
        },

        // ==================== MARKET LIVE SESSIONS CLOCK ====================
        async loadMarketSessions() {
            try {
                const res = await ApiClient.getMarketLiveSessions();
                const payload = (res && res.data && res.data.sessions) ? res.data : res;
                if (payload && payload.sessions) {
                    this.marketSessions = payload;
                    this.marketSessionsError = false;
                } else {
                    this.marketSessionsError = true;
                }
            } catch (e) {
                this.marketSessionsError = true;
                console.debug('Failed to load market live sessions:', e.message);
            }
        },

        // ==================== NATIVE <dialog> MODAL COORDINATOR ====================
        _ensureDialogMaps() {
            if (!this._dialogReturnFocus) this._dialogReturnFocus = {};
            if (!this._dialogPointerBackdrop) this._dialogPointerBackdrop = {};
            if (!this._dialogRequestSeq) this._dialogRequestSeq = {};
            if (!this._dialogInertEls) this._dialogInertEls = {};
        },

        _isPointOutsideRect(event, rect) {
            if (!rect || (rect.width === 0 && rect.height === 0)) return false;
            return (
                event.clientX < rect.left ||
                event.clientX > rect.right ||
                event.clientY < rect.top ||
                event.clientY > rect.bottom
            );
        },

        _setFallbackModalInert(dialogKey, dlg, enable) {
            this._ensureDialogMaps();
            if (enable) {
                const siblings = [];
                for (const tag of ['header', 'main', 'footer', 'nav']) {
                    const el = document.querySelector(tag);
                    if (el && !el.contains(dlg) && !el.hasAttribute('inert')) {
                        el.setAttribute('inert', '');
                        siblings.push(el);
                    }
                }
                this._dialogInertEls[dialogKey] = siblings;
            } else {
                const siblings = this._dialogInertEls[dialogKey] || [];
                for (const el of siblings) {
                    el.removeAttribute('inert');
                }
                delete this._dialogInertEls[dialogKey];
            }
        },

        openNativeDialog(dialogKey, refName, onOpened) {
            this._ensureDialogMaps();
            const seq = (this._dialogRequestSeq[dialogKey] || 0) + 1;
            this._dialogRequestSeq[dialogKey] = seq;
            const dlg = this.$refs?.[refName];
            const activeEl = document.activeElement;
            if (activeEl instanceof HTMLElement && (!dlg || !dlg.contains(activeEl))) {
                this._dialogReturnFocus[dialogKey] = activeEl;
            }
            this._dialogPointerBackdrop[dialogKey] = null;
            this.$nextTick(() => {
                if (this._dialogRequestSeq[dialogKey] !== seq) return;
                const targetDlg = this.$refs?.[refName];
                if (!targetDlg) return;
                if (!targetDlg.open) {
                    if (typeof targetDlg.showModal === 'function') {
                        targetDlg.showModal();
                    } else {
                        targetDlg.setAttribute('role', 'dialog');
                        targetDlg.setAttribute('aria-modal', 'true');
                        targetDlg.setAttribute('open', '');
                        targetDlg.dataset.fallbackModal = '1';
                        targetDlg.style.position = 'fixed';
                        targetDlg.style.inset = '0';
                        targetDlg.style.margin = 'auto';
                        targetDlg.style.zIndex = '60';
                        this._setFallbackModalInert(dialogKey, targetDlg, true);
                    }
                }
                if (typeof onOpened === 'function') {
                    onOpened(targetDlg);
                }
                requestAnimationFrame(() => chartManager.resizeAll?.());
            });
        },

        handleDialogPointerDown(dialogKey, event, refName) {
            this._ensureDialogMaps();
            const dlg = this.$refs?.[refName];
            const isOutside = Boolean(dlg && event.target === dlg && this._isPointOutsideRect(event, dlg.getBoundingClientRect()));
            this._dialogPointerBackdrop[dialogKey] = {
                isBackdrop: isOutside,
                pointerId: event.pointerId
            };
        },

        handleDialogPointerCancel(dialogKey, event) {
            this._ensureDialogMaps();
            const start = this._dialogPointerBackdrop[dialogKey];
            if (start && (!event || start.pointerId === event.pointerId)) {
                this._dialogPointerBackdrop[dialogKey] = null;
            }
        },

        handleDialogPointerUp(dialogKey, event, refName, closeMethodName) {
            this._ensureDialogMaps();
            const dlg = this.$refs?.[refName];
            const start = this._dialogPointerBackdrop[dialogKey];
            this._dialogPointerBackdrop[dialogKey] = null;
            const isOutside = Boolean(dlg && event.target === dlg && this._isPointOutsideRect(event, dlg.getBoundingClientRect()));
            if (
                isOutside &&
                start &&
                start.isBackdrop &&
                start.pointerId === event.pointerId
            ) {
                if (typeof this[closeMethodName] === 'function') {
                    this[closeMethodName]();
                }
            }
        },

        closeNativeDialog(dialogKey, refName) {
            this._ensureDialogMaps();
            this._dialogRequestSeq[dialogKey] = (this._dialogRequestSeq[dialogKey] || 0) + 1;
            const dlg = this.$refs?.[refName];
            if (dlg && dlg.open && typeof dlg.close === 'function' && !dlg.dataset.fallbackModal) {
                dlg.close();
            } else {
                if (dlg) {
                    dlg.removeAttribute('open');
                    if (dlg.dataset.fallbackModal) {
                        delete dlg.dataset.fallbackModal;
                        dlg.style.position = '';
                        dlg.style.inset = '';
                        dlg.style.margin = '';
                        dlg.style.zIndex = '';
                        this._setFallbackModalInert(dialogKey, dlg, false);
                    }
                }
                this.syncDialogClosed(dialogKey);
            }
        },

        syncDialogClosed(dialogKey) {
            this._ensureDialogMaps();
            this._dialogRequestSeq[dialogKey] = (this._dialogRequestSeq[dialogKey] || 0) + 1;
            this._dialogPointerBackdrop[dialogKey] = null;
            this._setFallbackModalInert(dialogKey, null, false);
            if (dialogKey === 'commandPalette') {
                this.showCommandPalette = false;
                this.commandQuery = '';
                this.commandResults = [];
            } else if (dialogKey === 'alertsModal') {
                this.showAlertsModal = false;
            } else if (dialogKey === 'riskXray') {
                this.showRiskXrayModal = false;
            } else if (dialogKey === 'earningsCalendar') {
                this.showEarningsModal = false;
            }

            const returnEl = this._dialogReturnFocus[dialogKey];
            this._dialogReturnFocus[dialogKey] = null;
            this.$nextTick(() => {
                if (returnEl && returnEl.isConnected && typeof returnEl.focus === 'function') {
                    try {
                        returnEl.focus({ preventScroll: true });
                        return;
                    } catch (_) {}
                }
                const mainEl = document.querySelector('main');
                if (mainEl) {
                    if (!mainEl.hasAttribute('tabindex')) {
                        mainEl.setAttribute('tabindex', '-1');
                    }
                    try {
                        mainEl.focus({ preventScroll: true });
                    } catch (_) {}
                }
            });
        },

        // ==================== COMMAND PALETTE (⌘K) ====================
        openCommandPalette() {
            this.showCommandPalette = true;
            this.commandQuery = '';
            this.activeCommandIndex = 0;
            this.populateDefaultCommandResults();
            this.openNativeDialog('commandPalette', 'commandPaletteDialog', () => {
                this.$refs.commandInput?.focus();
            });
        },

        closeCommandPalette() {
            this.closeNativeDialog('commandPalette', 'commandPaletteDialog');
        },

        toggleCommandPalette() {
            if (this.showCommandPalette) {
                this.closeCommandPalette();
            } else {
                this.openCommandPalette();
            }
        },

        populateDefaultCommandResults() {
            if (this.recentTickers && this.recentTickers.length > 0) {
                this.commandResults = this.recentTickers.map(r => ({
                    ticker: r.ticker,
                    name: r.name,
                    market: r.market,
                    potential: null
                }));
            } else if (this.displayRecords && this.displayRecords.length > 0) {
                this.commandResults = this.displayRecords.slice(0, 8).map(r => ({
                    ticker: r.ticker,
                    name: r.name,
                    market: r.index_name || 'TW',
                    potential: r.potential
                }));
            } else {
                this.commandResults = [
                    { ticker: '2330.TW', name: '台積電', market: 'TW', potential: 12.5 },
                    { ticker: 'NVDA', name: 'NVIDIA Corp', market: 'US', potential: 15.2 },
                    { ticker: '2454.TW', name: '聯發科', market: 'TW', potential: 8.4 },
                    { ticker: '7203.T', name: 'Toyota Motor', market: 'JP', potential: 6.1 }
                ];
            }
        },

        onCommandSearch() {
            if (this.commandSearchTimer) {
                clearTimeout(this.commandSearchTimer);
            }
            if (this.commandAbortController) {
                this.commandAbortController.abort();
                this.commandAbortController = null;
            }
            const q = this.commandQuery.trim();
            if (!q) {
                this.isSearchingCommand = false;
                this.populateDefaultCommandResults();
                return;
            }

            this.commandSearchTimer = setTimeout(async () => {
                this.isSearchingCommand = true;
                const controller = new AbortController();
                this.commandAbortController = controller;
                try {
                    const matched = [];
                    const qUpper = q.toUpperCase();
                    const seen = new Set();

                    // 1. In-memory dashboard records match
                    if (this.records && this.records.length > 0) {
                        for (const r of this.records) {
                            if (!r.ticker) continue;
                            const tUpper = r.ticker.toUpperCase();
                            const nUpper = String(r.name || '').toUpperCase();
                            if (tUpper.includes(qUpper) || nUpper.includes(qUpper)) {
                                seen.add(r.ticker);
                                matched.push({
                                    ticker: r.ticker,
                                    name: r.name || '',
                                    market: r.index_name || 'TW',
                                    potential: r.potential
                                });
                            }
                        }
                    }

                    // 2. Query DuckDB backend autocomplete
                    try {
                        const autoRes = await ApiClient.autocompleteTickers(q, 15, controller.signal);
                        if (autoRes && Array.isArray(autoRes.results)) {
                            for (const item of autoRes.results) {
                                if (!item.ticker) continue;
                                if (!seen.has(item.ticker)) {
                                    seen.add(item.ticker);
                                    matched.push({
                                        ticker: item.ticker,
                                        name: item.name || '',
                                        market: item.market || 'TW',
                                        potential: item.potential !== undefined ? item.potential : null
                                    });
                                } else {
                                    const existing = matched.find(m => m.ticker === item.ticker);
                                    if (existing) {
                                        if (!existing.name && item.name) existing.name = item.name;
                                        if (existing.potential === null && item.potential !== undefined) existing.potential = item.potential;
                                    }
                                }
                            }
                        }
                    } catch (e) {
                        if (e.name !== 'AbortError') {
                            console.debug('Autocomplete search error:', e);
                        }
                    }

                    // Fallback to resolveTicker if still empty and length >= 2
                    if (matched.length === 0 && q.length >= 2) {
                        try {
                            const res = await ApiClient.resolveTicker(q);
                            if (res && res.ticker && !seen.has(res.ticker)) {
                                matched.push({
                                    ticker: res.ticker,
                                    name: res.name || res.company_name || '',
                                    market: res.market || 'TW',
                                    potential: null
                                });
                            }
                        } catch (e) {
                            // ignore
                        }
                    }

                    // Relevance scoring: exact > ticker prefix > name prefix > ticker contains > name contains
                    const getScore = (item) => {
                        const tUpper = (item.ticker || '').toUpperCase();
                        const tBase = tUpper.split('.')[0];
                        const nUpper = String(item.name || '').toUpperCase();
                        if (tUpper === qUpper || tBase === qUpper || nUpper === qUpper) return 1;
                        if (tUpper.startsWith(qUpper)) return 2;
                        if (nUpper.startsWith(qUpper)) return 3;
                        if (tUpper.includes(qUpper)) return 4;
                        if (nUpper.includes(qUpper)) return 5;
                        return 6;
                    };
                    matched.sort((a, b) => getScore(a) - getScore(b));

                    if (!controller.signal.aborted) {
                        this.commandResults = matched.slice(0, 12);
                        this.activeCommandIndex = 0;
                    }
                } finally {
                    if (this.commandAbortController === controller) {
                        this.isSearchingCommand = false;
                        this.commandAbortController = null;
                    }
                }
            }, 120);
        },

        selectNextCommand() {
            if (this.commandResults.length === 0) return;
            if (this.activeCommandIndex < this.commandResults.length - 1) {
                this.activeCommandIndex++;
            } else {
                this.activeCommandIndex = 0;
            }
        },

        selectPrevCommand() {
            if (this.commandResults.length === 0) return;
            if (this.activeCommandIndex > 0) {
                this.activeCommandIndex--;
            } else {
                this.activeCommandIndex = this.commandResults.length - 1;
            }
        },

        executeActiveCommand() {
            if (this.commandResults.length === 0) return;
            const item = this.commandResults[this.activeCommandIndex];
            if (item) {
                this.handleCommandClick(item);
            }
        },

        handleCommandClick(item) {
            if (!item || !item.ticker) return;
            this.closeCommandPalette();
            this.openStockDrawer(item.ticker);
        },

        // ==================== DRAWER QUANT ALERTS & SIGNAL ALIGNMENT ====================
        async loadDrawerSignalAlignment(ticker) {
            if (!ticker) return;
            this.drawerSignalLoading = true;
            this.drawerSignalAlignment = null;
            try {
                const res = await ApiClient.getSignalAlignment(ticker);
                if (res && res.ticker) {
                    this.drawerSignalAlignment = res;
                }
            } catch (e) {
                console.debug('Failed to load signal alignment:', e.message);
            } finally {
                this.drawerSignalLoading = false;
            }
        },

        async loadDrawerAlerts(ticker) {
            if (!ticker) return;
            try {
                const res = await ApiClient.getAlerts();
                if (res && res.alerts && Array.isArray(res.alerts)) {
                    const norm = this.normalizeTicker(ticker);
                    this.drawerAlerts = res.alerts.filter(a => this.normalizeTicker(a.canonical_ticker || a.ticker) === norm);
                }
            } catch (e) {
                console.debug('Failed to load price alerts:', e.message);
                this.drawerAlerts = [];
            }
        },

        async createDrawerAlert(ticker) {
            if (!ticker) return;
            const cond = this.newAlertConditionType || 'above_price';
            const isStatic = (cond === 'above_price' || cond === 'below_price');
            if (isStatic && (!this.newAlertTargetPrice || isNaN(this.newAlertTargetPrice))) {
                this.showToast('靜態價位告警請輸入目標價格');
                return;
            }
            try {
                const payload = {
                    ticker: this.normalizeTicker(ticker),
                    rule_type: cond,
                    threshold_value: this.newAlertTargetPrice ? Number(this.newAlertTargetPrice) : null,
                    reference_model: 'auto',
                    cooldown_minutes: 720
                };
                await ApiClient.createAlert(payload);
                this.showToast(`已建立 ${formatTicker(ticker)} 價位告警！`);
                this.newAlertTargetPrice = null;
                await this.loadDrawerAlerts(ticker);
            } catch (e) {
                this.showToast(`建立告警失敗：${e.message}`);
            }
        },

        async deleteDrawerAlert(alertId, ticker) {
            if (!alertId) return;
            try {
                await ApiClient.deleteAlert(alertId);
                this.showToast('已取消該筆價位告警');
                await this.loadDrawerAlerts(ticker);
            } catch (e) {
                this.showToast(`刪除告警失敗：${e.message}`);
            }
        },

        // ==================== TABLE DYNAMIC SORTING ====================
        toggleTableSort(key) {
            const defaultOrder = (key === 'ticker' || key === 'index_name' || key === 'model_name' || key === 'pe') ? 'asc' : 'desc';
            if (this.tableSortKey !== key) {
                this.tableSortKey = key;
                this.tableSortOrder = defaultOrder;
            } else {
                this.tableSortOrder = (this.tableSortOrder === 'desc') ? 'asc' : 'desc';
            }
        },

        resetTableSort() {
            this.tableSortKey = null;
            this.tableSortOrder = null;
        },

        getSortColumnLabel(key) {
            switch (key) {
                case 'ticker': return '標的';
                case 'index_name': return '市場';
                case 'model_name': return '策略模型';
                case 'current_price': return '現價';
                case 'predicted_price': return '目標價';
                case 'potential': return '潛力';
                case 'pe': return 'PE';
                default: return key || '';
            }
        },

        openRowAlerts(ticker) {
            if (!ticker) return;
            if (this.expandedDrawerTicker !== ticker) {
                this.toggleRowDrawer(ticker, 'alerts');
            } else {
                this.drawerActiveSubTab = 'alerts';
            }
            this.loadDrawerAlerts(ticker);
        },

        // ==================== GLOBAL ALERTS CENTER MODAL ====================
        openAlertsCenterModal() {
            this.showAlertsModal = true;
            this.alertsModalApiKey = localStorage.getItem('sq_watchlist_api_key_v1') || '';
            this.openNativeDialog('alertsModal', 'alertsModalDialog');
            this.loadAlertsModalList();
        },

        closeAlertsCenterModal() {
            this.closeNativeDialog('alertsModal', 'alertsModalDialog');
        },

        onAlertsApiKeyChange() {
            const val = (this.alertsModalApiKey || '').trim();
            if (val) {
                localStorage.setItem('sq_watchlist_api_key_v1', val);
            } else {
                localStorage.removeItem('sq_watchlist_api_key_v1');
            }
        },

        getAlertRuleLabel(rule) {
            switch (rule) {
                case 'above_price': return '突破目標價';
                case 'below_price': return '跌破警戒價';
                case 'below_p10': return '跌破 P10 支撐';
                case 'above_p50': return '突破 P50 目標價';
                case 'pullback_ma60': return '回測季線支撐';
                case 'pullback_ma120': return '回測半年線支撐';
                default: return rule || '自訂規則';
            }
        },

        formatAlertTime(ts) {
            if (!ts) return '';
            try {
                const d = new Date(ts);
                return `${d.getMonth() + 1}/${d.getDate()} ${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
            } catch (_) {
                return String(ts);
            }
        },

        async loadAlertsModalList(silent = false) {
            if (!silent) this.alertsModalLoading = true;
            try {
                const res = await ApiClient.getAlerts(this.alertsModalApiKey || null);
                if (res && res.alerts && Array.isArray(res.alerts)) {
                    this.alertsModalList = res.alerts;
                    this.alertsListError = '';
                } else {
                    this.alertsModalList = [];
                    this.alertsListError = '';
                }
            } catch (e) {
                this.alertsModalList = [];
                if (e.status === 401) {
                    this.alertsListError = '查詢與管理告警需先於上方輸入有效的管理金鑰 (WATCHLIST_API_KEY)';
                } else {
                    this.alertsListError = '載入告警失敗：' + (e.message || '未知錯誤');
                    if (!silent) {
                        this.showToast(this.alertsListError);
                    }
                }
            } finally {
                if (!silent) this.alertsModalLoading = false;
            }
        },

        async createAlertFromModal() {
            const ticker = (this.alertsModalNewTicker || '').trim().toUpperCase();
            if (!ticker) {
                this.showToast('請輸入股票代號 (如 2330.TW)');
                return;
            }
            const rule = this.alertsModalNewRule || 'above_price';
            const isStatic = (rule === 'above_price' || rule === 'below_price');
            if (isStatic && (!this.alertsModalNewThreshold || isNaN(this.alertsModalNewThreshold))) {
                this.showToast('突破或跌破靜態價位告警請輸入門檻價格');
                return;
            }
            if (this.alertsModalApiKey) {
                localStorage.setItem('sq_watchlist_api_key_v1', this.alertsModalApiKey.trim());
            }
            this.alertsModalCreating = true;
            try {
                const payload = {
                    ticker: this.normalizeTicker(ticker),
                    rule_type: rule,
                    threshold_value: this.alertsModalNewThreshold ? Number(this.alertsModalNewThreshold) : null,
                    reference_model: 'auto',
                    cooldown_minutes: 720
                };
                await ApiClient.createAlert(payload, this.alertsModalApiKey || null);
                this.showToast(`已建立 ${ticker} 到價告警！`);
                this.alertsModalNewTicker = '';
                this.alertsModalNewThreshold = null;
                await this.loadAlertsModalList();
            } catch (e) {
                this.showToast(`建立告警失敗：${e.message}`);
            } finally {
                this.alertsModalCreating = false;
            }
        },

        async deleteAlertFromModal(alertId) {
            if (!alertId) return;
            try {
                await ApiClient.deleteAlert(alertId, this.alertsModalApiKey || null);
                this.showToast('已刪除到價告警');
                await this.loadAlertsModalList();
            } catch (e) {
                this.showToast(`刪除告警失敗：${e.message}`);
            }
        },

        async triggerAlertsCheckNow() {
            this.alertsModalChecking = true;
            try {
                const res = await ApiClient.checkAlerts(this.alertsModalApiKey || null);
                const count = res?.result?.triggered ?? res?.result?.triggered_count ?? 0;
                this.showToast(`巡檢完成！共檢查告警並觸發 ${count} 筆通知`);
                await this.loadAlertsModalList();
            } catch (e) {
                this.showToast(`告警巡檢失敗：${e.message}`);
            } finally {
                this.alertsModalChecking = false;
            }
        },

        // ==================== QUANT PORTFOLIO RISK X-RAY MODAL ====================
        openRiskXrayModal(customTickers = null) {
            this.showRiskXrayModal = true;
            this.riskXrayError = '';
            this.optimizedResults = null;

            if (Array.isArray(customTickers) && customTickers.length > 0) {
                this.riskXrayTickers = [...new Set(customTickers.map(t => String(t).trim().toUpperCase()))];
            } else if (Array.isArray(this.watchlistTickers) && this.watchlistTickers.length > 0) {
                this.riskXrayTickers = [...new Set(this.watchlistTickers.map(t => String(t).trim().toUpperCase()))];
            } else {
                // If watchlist empty, default to core sample basket
                this.riskXrayTickers = ['2330.TW', '2317.TW', '2454.TW', '2308.TW', '2382.TW'];
            }

            this.openNativeDialog('riskXray', 'riskXrayDialog');
            this.loadRiskXrayData();
        },

        closeRiskXrayModal() {
            this.closeNativeDialog('riskXray', 'riskXrayDialog');
        },

        changeRiskXrayWindow(w) {
            if (this.riskXrayWindow !== w) {
                this.riskXrayWindow = w;
                this.optimizedResults = null;
                this.loadRiskXrayData();
            }
        },

        loadDefaultBasketForRiskXray() {
            this.riskXrayTickers = ['2330.TW', '2317.TW', '2454.TW', '2308.TW', '2382.TW'];
            this.loadRiskXrayData();
        },

        async loadRiskXrayData() {
            if (!this.riskXrayTickers || this.riskXrayTickers.length === 0) {
                this.riskXrayData = null;
                return;
            }

            this.riskXrayLoading = true;
            this.riskXrayError = '';

            try {
                const res = await fetchPortfolioRiskXray({
                    tickers: this.riskXrayTickers,
                    window: this.riskXrayWindow,
                });
                this.riskXrayData = res;
            } catch (err) {
                this.riskXrayError = err.message || '投資組合風險運算異常，請稍後重試';
                this.riskXrayData = null;
            } finally {
                this.riskXrayLoading = false;
            }
        },

        async runWeightOptimization() {
            if (!this.riskXrayData || !this.riskXrayData.available_tickers || this.riskXrayData.available_tickers.length === 0) {
                this.showToast('無可用標的進行權重優化');
                return;
            }

            this.optimizingWeights = true;
            try {
                const currentWeights = {};
                const n = this.riskXrayData.available_tickers.length;
                for (const tk of this.riskXrayData.available_tickers) {
                    currentWeights[tk] = (this.riskXrayData.weights && this.riskXrayData.weights[tk] !== undefined)
                        ? this.riskXrayData.weights[tk]
                        : (1.0 / n);
                }

                const adaptiveMaxSingle = Math.min(1.0, Math.max(0.15, Number((1.8 / Math.max(1, n)).toFixed(2))));
                const res = await fetchOptimizedWeights({
                    tickers: this.riskXrayData.available_tickers,
                    currentWeights: currentWeights,
                    gammaBuy: 0.001425,
                    gammaSell: 0.004425,
                    riskAversion: 1.0,
                    maxSingleWeight: adaptiveMaxSingle,
                    window: this.riskXrayWindow,
                });
                this.optimizedResults = res;
            } catch (err) {
                this.showToast('權重優化運算失敗: ' + (err.message || ''));
            } finally {
                this.optimizingWeights = false;
            }
        },

        getWeightDelta(tk) {
            if (!this.optimizedResults || !this.optimizedResults.optimal_weights || !this.riskXrayData) return 0;
            const target = this.optimizedResults.optimal_weights[tk] || 0;
            const current = (this.riskXrayData.weights && this.riskXrayData.weights[tk] !== undefined)
                ? this.riskXrayData.weights[tk]
                : (1.0 / (this.riskXrayData.available_tickers?.length || 1));
            return target - current;
        },

        formatRiskPercent(val, decimals = 2) {
            return formatRiskPercent(val, decimals);
        }
    },
    mounted() {
        // Dynamic Header Height calculation for Sticky Table Header
        const updateHeaderHeight = () => {
            const headerEl = document.querySelector('header');
            if (headerEl) {
                const h = headerEl.offsetHeight || 80;
                document.documentElement.style.setProperty('--app-header-height', `${h}px`);
            }
        };
        updateHeaderHeight();
        window.addEventListener('resize', updateHeaderHeight);
        const headerEl = document.querySelector('header');
        if (headerEl && window.ResizeObserver) {
            new ResizeObserver(() => updateHeaderHeight()).observe(headerEl);
        }

        // Preload alerts count silently
        this.loadAlertsModalList(true);

        this.applyTheme();
        this.applyLocale();
        this.parseUrlParams();
        this.fetchAvailableModels();
        this.loadPerformance();
        this.loadMacro();
        this.loadStats();
        this.loadMarketStats();
        this.loadAvailableDates();
        this.loadUpcomingEarnings();

        if (this.activeTab === 'institutional') {
            if (this.instSubTab === 'three_inst') {
                this.loadInstitutionalFlows();
            } else {
                this.loadBrokerTrend();
            }
        } else if (this.activeTab === 'history') {
            this.loadPerformance();
            if (this.searchTicker) {
                this.loadHistory();
            }
        } else if (this.activeTab === 'podcast') {
            this.loadPodcastEpisodes();
            this.loadPodcastChannels();
            this.loadPodcastTopics();
        } else if (this.activeTab === 'industry_chain') {
            this.loadIndustryChainData();
        } else if (this.activeTab === 'discovery') {
            this.loadDiscoveryData();
        } else if (this.activeTab === 'backtest_paper') {
            this.loadBacktestAndPaperTab();
        } else {
            this.loadData();
        }

        window.addEventListener('popstate', () => {
            this.syncStateFromUrl();
        });

        window.addEventListener('resize', () => {
            if (this.activeTab === 'industry_chain') {
                this.renderIndustryBeziers();
            }
        });

        window.addEventListener('scroll', () => {
            if (this.hoverVisible) {
                this.hideCompanyHover(true);
            }
            if (this.activeTab === 'industry_chain') {
                this.renderIndustryBeziers();
            }
        }, { passive: true });

        this.registerChromeWebMCP();

        // 1. Initialize recent tickers & watchlist
        this.initWorkspaceAndWatchlist();

        // 2. Load market live sessions & set up periodic poll (30s)
        this.loadMarketSessions();
        this.marketSessionsTimer = setInterval(() => {
            this.loadMarketSessions();
        }, 30000);

        // 3. Register global keyboard shortcuts (⌘K / Ctrl+K)
        this._handleGlobalKeydown = (e) => {
            if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
                e.preventDefault();
                this.toggleCommandPalette();
            }
        };
        window.addEventListener('keydown', this._handleGlobalKeydown);
    },
    beforeUnmount() {
        if (this.marketSessionsTimer) {
            clearInterval(this.marketSessionsTimer);
        }
        if (this._handleGlobalKeydown) {
            window.removeEventListener('keydown', this._handleGlobalKeydown);
        }
        if (this._clickOutsideDropdown) {
            document.removeEventListener('click', this._clickOutsideDropdown);
        }
    }
});

// Global helper registration to prevent any template rendering exceptions
const globalFormatTicker = (ticker) => {
    if (!ticker) return '';
    return String(ticker).replace(/\.(TW|TWO)$/i, '');
};
app.config.globalProperties.formatTicker = globalFormatTicker;
window.formatTicker = globalFormatTicker;

const globalGetMarketLabel = (ticker) => {
    if (!ticker) return '';
    const t = String(ticker).toUpperCase();
    if (t === '^TWII' || t === 'WTX') return '台股大盤指數';
    if (t === '^N225') return '日經指數';
    if (t.startsWith('^')) return '美股大盤指數';
    if (t.endsWith('.T') || t.endsWith('.JP')) return '日經225 / 日股';
    if (t.endsWith('.TW') || t.endsWith('.TWO') || /^\d{4,5}$/.test(t)) return '台股';
    if (t.endsWith('.HK')) return '港股';
    return '美股';
};
app.config.globalProperties.getMarketLabel = globalGetMarketLabel;
window.getMarketLabel = globalGetMarketLabel;

const globalStripEmojis = (str) => {
    if (!str) return '';
    return String(str)
        .replace(/[\u{1F300}-\u{1F9FF}\u{2600}-\u{26FF}\u{2700}-\u{27BF}\u{2B50}-\u{2B55}\u{FE00}-\u{FE0F}\u{1FA00}-\u{1FAFF}\p{Extended_Pictographic}]/gu, '')
        .replace(/[⚡⚖📈📊💡👑🏆🔮⭐👀🚀🛡🤖]/gu, '')
        .trim();
};
app.config.globalProperties.stripEmojis = globalStripEmojis;
window.stripEmojis = globalStripEmojis;

const globalCleanRegimeName = (str) => {
    const locale = localStorage.getItem('stock_quant_locale') || 'zh';
    if (!str) return locale === 'en' ? 'Evaluating…' : '評估中…';
    let s = globalStripEmojis(str);
    if (locale === 'en') {
        const match = s.match(/\(([A-Za-z\s_-]+)\)/);
        if (match) return match[1].trim();
        if (s.includes('全面多頭') || s.includes('台股全面多頭')) return 'Strong Bull';
        if (s.includes('多頭回調') || s.includes('台股多頭回調')) return 'Bull Pullback';
        if (s.includes('弱勢整理') || s.includes('加權弱勢整理')) return 'Weak Consolidation';
        if (s.includes('溫和空頭')) return 'Mild Bear';
        if (s.includes('輕微震盪')) return 'Mild Volatility';
        if (s.includes('極度恐慌') || s.includes('全球恐慌避險')) return 'Extreme Panic';
        if (s.includes('劇烈震盪')) return 'High Volatility';
        if (s.includes('空頭恐慌') || s.includes('台美雙破季線')) return 'Bearish Defense';
        if (s.includes('資料不足')) return 'Unavailable';
        return s.replace(/\s*\([A-Za-z\s_-]+\)/g, '').trim();
    }
    return s.replace(/\s*\([A-Za-z\s_-]+\)/g, '').trim();
};
app.config.globalProperties.cleanRegimeName = globalCleanRegimeName;
window.cleanRegimeName = globalCleanRegimeName;

const globalFormatStrategyName = (str) => {
    if (!str) return '-';
    let s = globalStripEmojis(str);
    if (s.includes('玄鐵重劍') || s.includes('玄鐵買點') || s.includes('玄鐵')) {
        return '季線支撐';
    }
    if (s.includes('四重共振') || s.includes('三重共振') || s.includes('多維共振') || s.includes('雙重共振') || s.includes('多模型共振')) {
        return '綜合優選';
    }
    if (/(?:[23二三兩]大?模型|雙(?:大?模型|ML|時序|AI|維))(?:看漲|共振)/.test(s)) {
        return '多模型看漲';
    }
    if (s.toLowerCase().includes('moirai')) {
        return 'MOIRAI-2';
    }
    return s;
};
app.config.globalProperties.formatStrategyName = globalFormatStrategyName;
window.formatStrategyName = globalFormatStrategyName;

const globalFormatFollowers = (count) => {
    if (count === null || count === undefined) return '資料不足';
    if (!count) return '0';
    const num = Number(count);
    if (isNaN(num)) return String(count);
    if (num >= 1000000) {
        return (num / 1000000).toFixed(1).replace(/\.0$/, '') + 'M';
    }
    if (num >= 1000) {
        return (num / 1000).toFixed(0) + 'K';
    }
    return num.toString();
};
app.config.globalProperties.formatFollowers = globalFormatFollowers;
window.formatFollowers = globalFormatFollowers;

const globalFormatLots = (val) => {
    if (val === null || val === undefined) return '—';
    const n = Number(val);
    if (isNaN(n)) return String(val);
    return (n > 0 ? '+' : '') + n.toLocaleString();
};
app.config.globalProperties.formatLots = globalFormatLots;
window.formatLots = globalFormatLots;

const globalFormatPrice = (val, ticker = null) => {
    if (val === null || val === undefined || val === '') return '—';
    const num = Number(val);
    if (isNaN(num)) return String(val);
    if (ticker && (String(ticker).endsWith('.T') || String(ticker).endsWith('.JP'))) {
        return '¥' + num.toLocaleString('en-US', { minimumFractionDigits: 0, maximumFractionDigits: 1 });
    }
    return '$' + num.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
};
app.config.globalProperties.formatPrice = globalFormatPrice;
window.formatPrice = globalFormatPrice;

const globalFormatNumber = (val, decimals = 2) => {
    if (val === null || val === undefined || val === '') return '—';
    const num = Number(val);
    if (isNaN(num) || !isFinite(num)) return String(val);
    const maxDec = Math.max(0, Math.min(20, Math.floor(Number(decimals) || 0)));
    const minDec = Math.min(Number.isInteger(num) ? 0 : 2, maxDec);
    try {
        return num.toLocaleString('en-US', {
            minimumFractionDigits: minDec,
            maximumFractionDigits: maxDec,
        });
    } catch (e) {
        return num.toFixed(maxDec);
    }
};
app.config.globalProperties.formatNumber = globalFormatNumber;
window.formatNumber = globalFormatNumber;

const globalFormatRiskPercent = (val, decimals = 2) => {
    return formatRiskPercent(val, decimals);
};
app.config.globalProperties.formatRiskPercent = globalFormatRiskPercent;
window.formatRiskPercent = globalFormatRiskPercent;

// Auto-mount on load
app.mount('#app');
