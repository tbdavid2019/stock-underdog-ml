"""
UI, Static Security, Read-Only Boundary & i18n Tests for the
Read-Only "Backtest Proof & Paper Portfolio" Tab (Wave 2 Track G).
"""

import json
import re
import subprocess
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app


PARTIAL_PATH = Path("api/templates/partials/tab_backtest_paper.html")
HEADER_PATH = Path("api/templates/partials/header.html")
INDEX_PATH = Path("api/templates/index.html")
BP_JS_PATH = Path("api/static/js/backtest-paper.js")
APP_JS_PATH = Path("api/static/js/app.js")


class TestBacktestPaperUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.partial_html = PARTIAL_PATH.read_text(encoding="utf-8")
        cls.header_html = HEADER_PATH.read_text(encoding="utf-8")
        cls.index_html = INDEX_PATH.read_text(encoding="utf-8")
        cls.bp_js = BP_JS_PATH.read_text(encoding="utf-8")
        cls.app_js = APP_JS_PATH.read_text(encoding="utf-8")

    def test_ssr_renders_tab_nav_importmap_and_markers(self):
        """GET / renders tab_backtest_paper container, desktop/mobile nav, importmap, and SIMULATED/READ-ONLY markers."""
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.text

        # Importmap entry
        self.assertIn('"/static/js/backtest-paper.js": "/static/js/backtest-paper.js?v=', html)

        # Tab container & nav entries
        self.assertIn('id="tab-backtest-paper"', html)
        self.assertIn("activeTab === 'backtest_paper'", html)
        self.assertEqual(self.header_html.count("setTab('backtest_paper')"), 2, "Must exist in both desktop and mobile nav")

        # Read-only & Simulated markers
        self.assertIn("READ-ONLY AUDIT", html)
        self.assertIn("SIMULATED · NO LIVE ORDERS", html)
        self.assertIn("SIMULATED", html)

        # 4 Orthogonal Anti-Cheating Flags (rendered via btAuditBadges in app.js & bound in template)
        self.assertIn("btAuditBadges", html)
        for flag in (
            "no_pretraining_contamination",
            "no_oos_parameter_selection",
            "no_survivorship_bias",
            "no_lookahead_verified",
        ):
            self.assertIn(flag, self.app_js)

        # Honest report_tier disclosure banner & arena_compare filter option
        self.assertIn("exploratory_survivorship_biased_replay", html)
        self.assertIn('value="arena_compare"', self.partial_html)
        self.assertNotIn('value="arena"', self.partial_html)
        self.assertIn("formatBtFilledQty(tr.filled_quantity)", self.partial_html)
        self.assertIn("paperCurveError", self.partial_html)
        self.assertIn("paperTradesError", self.partial_html)
        self.assertIn("_btpTradesReqSeq", self.app_js)
        self.assertIn("_btpDetailReqSeq", self.app_js)

        # 4 Proof KPI & Chart canvases & Audit tables
        for marker in (
            "capm_alpha_annualized",
            "alpha_t_stat_hac",
            "alpha_p_value_hac",
            "sharpe_annualized",
            "sharpe_ci_low",
            "sharpe_ci_high",
            "p_value_return_one_sided_rademacher",
            "max_drawdown",
            "max_underwater_sessions",
            "max_underwater_is_right_censored",
            "capacity_basis",
            "risk_free_basis",
            'id="btEquityChartCanvas"',
            'id="paperEquityChartCanvas"',
            "btDetail.capacitySweep",
            "btDetail.arenaComparison",
            "btDetail.segments",
            "paperSummary.kill_switch_active",
            "paperSummary.config_sha256",
            "paperSummary.hash_verified",
            "paperSummary.positions",
            "pending_mandatory_exit",
            "paperTrades",
        ):
            self.assertIn(marker, html, f"Missing expected UI binding: {marker}")

    def test_static_security_no_hardcoded_keys_and_strict_readonly(self):
        """Audit backtest-paper.js and tab_backtest_paper.html: no hardcoded keys, no write methods, no write controls."""
        # 1. No write HTTP methods in backtest-paper.js
        for forbidden_method in ("POST", "PUT", "DELETE", "PATCH"):
            self.assertNotRegex(
                self.bp_js,
                rf"method\s*:\s*['\"]{forbidden_method}['\"]",
                f"Forbidden HTTP write method {forbidden_method} found in backtest-paper.js",
            )
        self.assertIn("method: 'GET'", self.bp_js)

        # 2. All 5 read-only endpoints present
        for endpoint in (
            "/api/v1/backtest/runs",
            "/api/v1/backtest/runs/${encodeURIComponent(cleanId)}",
            "/api/v1/paper/accounts/${encodeURIComponent(cleanId)}/summary",
            "/api/v1/paper/accounts/${encodeURIComponent(cleanId)}/trades",
            "/api/v1/paper/accounts/${encodeURIComponent(cleanId)}/equity-curve",
        ):
            self.assertIn(endpoint, self.bp_js)

        # 3. API Key uses sessionStorage only (never hardcoded)
        self.assertIn("sessionStorage", self.bp_js)
        self.assertNotIn("localStorage", self.bp_js)
        self.assertNotRegex(
            self.bp_js,
            r"['\"]X-API-Key['\"]\s*:\s*['\"][A-Za-z0-9_\-]{6,}['\"]",
            "Hardcoded X-API-Key value must never exist",
        )
        self.assertNotRegex(self.bp_js, r"sk-[A-Za-z0-9]{10,}")

        # 4. Zero write/order/create/reset/rebalance buttons, click handlers, or <form> in tab_backtest_paper.html
        lower_html = self.partial_html.lower()
        self.assertNotIn("<form", lower_html)
        click_handlers = re.findall(r'@click="([^"]+)"', self.partial_html)
        button_texts = re.findall(r'<button\b[^>]*>([\s\S]*?)</button>', self.partial_html)
        interactive_surface = "\n".join(click_handlers + button_texts).lower()
        for forbidden_action in (
            "createaccount",
            "create_account",
            "resetcash",
            "reset_cash",
            "triggerrebalance",
            "trigger_rebalance",
            "placeorder",
            "place_order",
            "submitorder",
            "建立帳戶",
            "重設資金",
            "觸發調倉",
            "真實下單",
            "送出委託",
        ):
            self.assertNotIn(
                forbidden_action,
                interactive_surface,
                f"Forbidden write control '{forbidden_action}' found in interactive elements",
            )

    def test_graceful_status_messages_and_null_safety(self):
        """Verify 401/404/503 localized messages and N/A null-safe fallback strings exist."""
        self.assertIn("請輸入授權 API Key 以檢視私有回測與模擬帳戶", self.bp_js)
        self.assertIn("尚無回測紀錄或模擬帳戶", self.bp_js)
        self.assertIn("資料庫寫入忙線中，請稍候重試", self.bp_js)
        self.assertIn("N/A (資料不足)", self.bp_js)
        self.assertIn("N/A (資料不足)", self.partial_html)
        self.assertNotIn("NaN%", self.partial_html)
        self.assertNotIn("undefined%", self.partial_html)

    def test_all_i18n_keys_exist_in_zh_and_en(self):
        """Every t('...') key referenced in tab_backtest_paper.html and nav.backtest_paper must exist in both zh & en."""
        node_script = """
        const fs = require('fs');
        const src = fs.readFileSync('api/static/js/app.js', 'utf8');
        const m = src.match(/const I18N_MESSAGES = (\\{[\\s\\S]*?\\n\\});/);
        if (!m) throw new Error('I18N_MESSAGES not found');
        const dict = (new Function('return ' + m[1]))();
        console.log(JSON.stringify({ zh: Object.keys(dict.zh), en: Object.keys(dict.en), zhVals: dict.zh, enVals: dict.en }));
        """
        proc = subprocess.run(["node", "-e", node_script], capture_output=True, text=True, check=True)
        parsed = json.loads(proc.stdout)
        zh_keys = set(parsed["zh"])
        en_keys = set(parsed["en"])

        referenced_keys = set(re.findall(r"t\('([^']+)'", self.partial_html))
        referenced_keys.add("nav.backtest_paper")

        self.assertGreater(len(referenced_keys), 20)
        for key in sorted(referenced_keys):
            self.assertIn(key, zh_keys, f"Missing zh i18n key in app.js: {key}")
            self.assertIn(key, en_keys, f"Missing en i18n key in app.js: {key}")
            self.assertTrue(str(parsed["zhVals"][key]).strip(), f"Empty zh translation for {key}")
            self.assertTrue(str(parsed["enVals"][key]).strip(), f"Empty en translation for {key}")

    def test_a11y_typography_and_wcag_compliance(self):
        """Verify single <h1>, no transition-all, no sub-12px font classes, explicit label[for], and no white-on-amber."""
        self.assertEqual(self.partial_html.count("<h1"), 1)
        self.assertIn("<h2", self.partial_html)
        self.assertNotIn("transition-all", self.partial_html)
        self.assertNotIn("transition-all", self.header_html)
        self.assertNotIn("bg-amber-500 text-white", self.partial_html)
        self.assertNotRegex(self.partial_html, r"text-\[(?:[0-9]|10|11)px\]")

        for fid in (
            "btp-api-key-input",
            "btp-market-filter",
            "btp-runtype-filter",
            "btp-run-select",
            "btp-account-id-input",
        ):
            self.assertIn(f'for="{fid}"', self.partial_html)
            self.assertIn(f'id="{fid}"', self.partial_html)

    def test_js_normalizers_and_null_safe_formatters_via_node(self):
        """Execute backtest-paper.js ES module functions in Node to verify null-safe formatting & payload normalization."""
        node_script = """
        import('./api/static/js/backtest-paper.js').then((mod) => {
            const nullPct = mod.formatPct(null);
            const nanRatio = mod.formatRatio(NaN);
            const tinyP = mod.formatPValue(0.00001);
            const msg401 = mod.mapHttpStatusMessage(401);
            const msg404 = mod.mapHttpStatusMessage(404);
            const msg503 = mod.mapHttpStatusMessage(503);

            const detail = mod.normalizeBacktestRunDetail({
                run_id: 'run_001',
                market: 'TW',
                currency: 'TWD',
                strategy_name: 'DynamicFactors',
                run_type: 'single',
                report_tier: 'exploratory_survivorship_biased_replay',
                no_pretraining_contamination: true,
                no_oos_parameter_selection: true,
                no_survivorship_bias: false,
                no_lookahead_verified: true,
                summary_json: JSON.stringify({
                    sample_count: 252,
                    capm_alpha_annualized: null,
                    sharpe_annualized: 1.45,
                    max_drawdown: 0.12,
                    max_underwater_sessions: 40,
                    max_underwater_is_right_censored: true,
                    benchmark_unavailable: true
                }),
                equity_curve_json: JSON.stringify([
                    { date: '2025-01-02', strategy_nav: 1000000, benchmark_nav: null },
                    { date: '2025-01-03', strategy_nav: 1020000, benchmark_nav: null }
                ])
            });

            const rebasedDetail = mod.normalizeBacktestRunDetail({
                run_id: 'run_rebase',
                market: 'TW',
                equity_curve: [
                    { date: '2025-01-02', nav: 1000000, benchmark_nav: 1.0 },
                    { date: '2025-01-03', nav: 1050000, benchmark_nav: 1.02 }
                ]
            });

            const nullRiskPaper = mod.normalizePaperSummary({
                account_id: 'priv_no_risk',
                market: 'TW',
                currency: 'TWD',
                cash: 1000000,
                risk_state: null,
                positions: []
            });

            const tradesNormalized = mod.normalizePaperTrades({
                total: 2,
                trades: [
                    { order_id: 'o1', ticker: '2330.TW', side: 'buy', quantity: 1000, filled_quantity: null, status: 'cancelled', capacity_basis: 'adv_proxy' },
                    { order_id: 'o2', ticker: '2317.TW', side: 'buy', quantity: 500, filled_quantity: 500, status: 'filled', fill_price: 100 }
                ]
            });
            const unfilledDisplay = mod.formatFilledQuantity(tradesNormalized.trades[0].filled_quantity);

            const paper = mod.normalizePaperSummary({
                account_id: 'tw_main',
                market: 'TW',
                currency: 'TWD',
                simulated: true,
                initial_cash: 1000000,
                cash: 400000,
                config_sha256: 'abcdef0123456789abcdef',
                hash_verified: true,
                kill_switch_active: false,
                positions: {
                    '2330.TW': { quantity: 1000, total_cost: 600000, last_price: 650, pending_mandatory_exit: true }
                }
            });

            const routeEnvelopeDetail = mod.normalizeBacktestRunDetail({
                success: true,
                run: {
                    run_id: 'run_env_002',
                    market: 'US',
                    currency: 'USD',
                    strategy_name: 'ArenaModel',
                    run_type: 'arena',
                    report_tier: 'exploratory_survivorship_biased_replay',
                    anti_cheating_flags: {
                        no_pretraining_contamination: false,
                        no_oos_parameter_selection: true,
                        no_survivorship_bias: false,
                        no_lookahead_verified: true
                    }
                },
                summary: {
                    sample_count: 120,
                    capm_alpha_annualized: 0.08,
                    sharpe_annualized: 1.25
                },
                config: { market: 'US' },
                equity_curve: [{ date: '2025-02-01', nav: 1.0, benchmark_nav: 1.0 }],
                segments: [{ segment_name: 'post_cutoff', pretraining_contaminated: false, summary: { sharpe_annualized: 1.3 } }]
            });

            const routeEnvelopePaper = mod.normalizePaperSummary({
                success: true,
                simulated: true,
                account_id: 'us_main',
                market: 'US',
                currency: 'USD',
                initial_cash: 100000,
                cash: 50000,
                positions_market_value: 55000,
                equity: 105000,
                binding: { strategy_name: 'US_Mom', config_sha256: '123456', hash_verified: true },
                risk_state: { kill_switch_active: true, trigger_reason: 'max_dd' },
                positions: [{ ticker: 'NVDA', quantity: 100, total_cost: 50000, last_price: 550, market_value: 55000 }]
            });

            console.log(JSON.stringify({
                nullPct, nanRatio, tinyP, msg401, msg404, msg503, detail, paper,
                rebasedDetail, nullRiskPaper, tradesNormalized, unfilledDisplay,
                routeEnvelopeDetail, routeEnvelopePaper,
                validId: mod.isValidSafeId('run_001-abc'),
                badId: mod.isValidSafeId('../etc/passwd')
            }));
        }).catch(err => { console.error(err); process.exit(1); });
        """
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", node_script],
            capture_output=True,
            text=True,
            check=True,
        )
        out = json.loads(proc.stdout)
        self.assertEqual(out["nullPct"], "N/A (資料不足)")
        self.assertEqual(out["nanRatio"], "N/A (資料不足)")
        self.assertEqual(out["tinyP"], "< 0.0001")
        self.assertIn("API Key", out["msg401"])
        self.assertIn("尚無回測紀錄或模擬帳戶", out["msg404"])
        self.assertIn("資料庫寫入忙線中", out["msg503"])
        self.assertTrue(out["validId"])
        self.assertFalse(out["badId"])

        self.assertEqual(out["detail"]["run_id"], "run_001")
        self.assertIsNone(out["detail"]["metrics"]["capm_alpha_annualized"])
        self.assertTrue(out["detail"]["metrics"]["max_underwater_is_right_censored"])
        self.assertTrue(out["detail"]["flags"]["no_lookahead_verified"])
        self.assertFalse(out["detail"]["flags"]["no_survivorship_bias"])
        self.assertEqual(len(out["detail"]["equityCurve"]["dates"]), 2)

        self.assertTrue(out["paper"]["simulated"])
        self.assertTrue(out["paper"]["hash_verified"])
        self.assertEqual(out["paper"]["total_equity"], 1050000)
        self.assertEqual(len(out["paper"]["positions"]), 1)
        self.assertTrue(out["paper"]["positions"][0]["pending_mandatory_exit"])

        self.assertEqual(out["routeEnvelopeDetail"]["metrics"]["sample_count"], 120)
        self.assertAlmostEqual(out["routeEnvelopeDetail"]["metrics"]["capm_alpha_annualized"], 0.08)
        self.assertEqual(len(out["routeEnvelopeDetail"]["segments"]), 1)
        self.assertEqual(out["routeEnvelopePaper"]["positions_value"], 55000)
        self.assertTrue(out["routeEnvelopePaper"]["kill_switch_active"])
        self.assertTrue(out["routeEnvelopePaper"]["hash_verified"])

        # Rebased to 100.0
        self.assertAlmostEqual(out["rebasedDetail"]["equityCurve"]["strategyNav"][0], 100.0)
        self.assertAlmostEqual(out["rebasedDetail"]["equityCurve"]["strategyNav"][1], 105.0)
        self.assertAlmostEqual(out["rebasedDetail"]["equityCurve"]["benchmarkNav"][0], 100.0)
        self.assertAlmostEqual(out["rebasedDetail"]["equityCurve"]["benchmarkNav"][1], 102.0)

        # risk_state === null stays null (not false green)
        self.assertFalse(out["nullRiskPaper"]["risk_state_available"])
        self.assertIsNone(out["nullRiskPaper"]["kill_switch_active"])

        # filled_quantity stays null when unfilled and renders N/A
        self.assertIsNone(out["tradesNormalized"]["trades"][0]["filled_quantity"])
        self.assertEqual(out["tradesNormalized"]["trades"][0]["quantity"], 1000)
        self.assertEqual(out["tradesNormalized"]["trades"][0]["capacity_basis"], "adv_proxy")
        self.assertEqual(out["unfilledDisplay"], "N/A")
        self.assertEqual(out["tradesNormalized"]["trades"][1]["filled_quantity"], 500)


if __name__ == "__main__":
    unittest.main()
