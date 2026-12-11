from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from orchestration.paper_cycle import PaperCycleRunner
from orchestration.supervisor import OlympusSupervisor


NOW = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
TIMEFRAMES = {"regime": "H4", "directional_bias": "H1", "setup": "M15", "entry_confirmation": "M5"}


def profile():
    return {"broker": {"symbol_mapping": {"EURUSD": "EURUSDm"}}, "timeframes": TIMEFRAMES}


class FakeMarketData:
    def __init__(self):
        self.quote_calls = []
        self.candle_calls = []
        self.fail_once = False
        self.order_calls = []

    def quote(self, symbol):
        self.quote_calls.append(symbol)
        if self.fail_once:
            self.fail_once = False
            raise RuntimeError("temporary MT5 read failure")
        return {"symbol": symbol, "bid": 1.1, "ask": 1.1001, "spread_price": .0001,
                "broker_company": "Exness Technologies Ltd",
                "timestamp": datetime.fromtimestamp(NOW.timestamp()-1, timezone.utc).isoformat(),
                "retrieved_at": NOW.isoformat(), "max_quote_age_seconds": 15,
                "is_fresh": True, "quote_status": "fresh", "research_eligible": True,
                "source": "metatrader5_local_terminal", "read_only": True,
                "live_execution_enabled": False, "orders_submitted": 0}

    def candles(self, symbol, timeframe, count):
        self.candle_calls.append((symbol, timeframe))
        interval = {"M5": 300, "M15": 900, "H1": 3600, "H4": 14400}[timeframe]
        timestamps = [int(NOW.timestamp()) - (count-i)*interval for i in range(count)]
        # Reliability validates a recent, monotonic, completed capture.
        payload_bars = [{"time_unix": stamp, "timestamp": datetime.fromtimestamp(stamp, timezone.utc).isoformat(),
                         "open": 1.1, "high": 1.101, "low": 1.099,
                         "close": 1.1001+i*.000001, "tick_volume": 10, "spread_points": 2}
                        for i, stamp in enumerate(timestamps)]
        return {"symbol": symbol, "timeframe": timeframe, "source": "metatrader5_local_terminal",
                "broker_company": "Exness Technologies Ltd",
                "read_only": True, "closed_candles_only": True, "history_fresh": True,
                "data_quality": "valid", "validation_errors": [], "requested_count": count,
                "returned_count": count, "bars": payload_bars, "interval_seconds": interval,
                "captured_at": NOW.isoformat(), "live_execution_enabled": False, "orders_submitted": 0}


class FakeInstruments:
    def inspect_symbol(self, symbol):
        return {"symbol": symbol, "research_eligible": True, "live_execution_enabled": False,
                "orders_submitted": 0, "pip_size": .0001, "trade_tick_size": .0001,
                "trade_tick_value_loss": 1.0, "volume_min": .01, "volume_max": 100,
                "volume_step": .01, "currency_base": "EUR", "currency_profit": "USD",
                "trade_contract_size": 100000, "digits": 5}


class FakePortfolio:
    def snapshot(self):
        return {"read_only": True, "portfolio_evidence_verified": True,
                "terminal": {"company": "Exness Technologies Ltd", "server": "Exness-MT5Trial"},
                "positions": [], "position_risk_complete": True, "open_risk_fraction": 0.0,
                "account": {"equity": 1000.0, "currency": "USD"},
                "drawdown_history": {"daily_drawdown_since_first_observation": 0.0,
                                     "weekly_drawdown_since_first_observation": 0.0},
                "live_execution_enabled": False, "orders_submitted": 0}


def complete_risk(*args, **kwargs):
    return {"market_risk_diagnostics": {"status": "complete_diagnostic_only", "components": {
                "native_currency_exposure": True, "gross_currency_concentration": True,
                "statistical_correlation": True, "historical_stress": True}},
            "statistical_correlation": {"pairs": []},
            "historical_stress": {"worst_historical_scenario": None,
                                  "worst_historical_loss_fraction_of_equity": 0.0},
            "approval_ready": False, "live_execution_enabled": False, "orders_submitted": 0}


def make_runner(tmp_path, *, portfolio=None, market_data=None, supervisor=None, risk_analyzer=complete_risk,
                kill_switch=lambda: False):
    import orchestration.paper_cycle as module
    import orchestration.supervisor as supervisor_module
    module.analyze_market = lambda closes, **kwargs: {"decision": "long", "confidence": 1.0,
        "agents": {"market_intelligence": {"state": "long"}, "risk": {"state": "approved"}},
        "execution": {"mode": "research_only", "live_orders_sent": False}}
    supervisor_module.analyze_market = module.analyze_market
    return PaperCycleRunner(database_path=str(tmp_path / "paper.sqlite"),
        market_data=market_data or FakeMarketData(), instrument_provider=FakeInstruments(),
        portfolio_provider=portfolio or FakePortfolio(), supervisor=supervisor or OlympusSupervisor(),
        model_router=lambda context: asyncio.sleep(0, result={"decision": "long", "status": "research_consensus"}),
        risk_analyzer=risk_analyzer, profile=profile(), clock=lambda: NOW, max_capture_age_seconds=300,
        kill_switch=kill_switch)


def proposal():
    return {"stop_price": 1.099, "target_price": 1.102,
            "commission_per_lot": 0.0, "estimated_cost_per_lot": 0.0}


def test_full_supervised_paper_cycle_persists_one_position_and_zero_broker_orders(tmp_path):
    runner = make_runner(tmp_path)
    result = asyncio.run(runner.run_cycle(cycle_key="cycle-0001", canonical_symbol="EURUSD",
                                          count=100, proposal=proposal()))
    assert result["proposal_status"] == "accepted"
    assert result["paper_position"]["side"] == "long"
    assert result["orders_submitted"] == 0
    assert result["live_execution_enabled"] is False
    assert len(runner.ledger.list_positions("open")) == 1
    assert runner.market_data.order_calls == []
    assert not hasattr(runner.market_data, "order_send")
    assert len(runner.journal.get("cycle-0001")["payload"]["multi_timeframe_research"]["timeframes"]) == 4


def test_cycle_is_idempotent_and_replayed_request_cannot_create_another_position(tmp_path):
    market = FakeMarketData()
    runner = make_runner(tmp_path, market_data=market)
    first = asyncio.run(runner.run_cycle(cycle_key="cycle-0002", canonical_symbol="EURUSD", count=100, proposal=proposal()))
    fetches = len(market.candle_calls)
    second = asyncio.run(runner.run_cycle(cycle_key="cycle-0002", canonical_symbol="EURUSD", count=100, proposal=proposal()))
    assert first["paper_position"]["id"] == second["paper_position"]["id"]
    assert second["idempotent_replay"] is True
    assert len(market.candle_calls) == fetches
    assert len(runner.ledger.list_positions("open")) == 1
    restarted = make_runner(tmp_path)
    after_restart = asyncio.run(restarted.run_cycle(cycle_key="cycle-0002", canonical_symbol="EURUSD",
                                                    count=100, proposal=proposal()))
    assert after_restart["idempotent_replay"] is True
    assert after_restart["paper_position"]["id"] == first["paper_position"]["id"]
    changed = asyncio.run(runner.run_cycle(cycle_key="cycle-0002", canonical_symbol="EURUSD", count=100, proposal=None))
    assert changed["reason"] == "cycle_key_reused_with_different_request"


def test_stale_quote_blocks_before_agents_or_model(tmp_path):
    market = FakeMarketData()
    market.quote = lambda symbol: {"symbol": symbol, "bid": 1.1, "ask": 1.1001,
        "broker_company": "Exness Technologies Ltd",
        "timestamp": datetime.fromtimestamp(NOW.timestamp()-1, timezone.utc).isoformat(),
        "retrieved_at": NOW.isoformat(), "max_quote_age_seconds": 15,
        "is_fresh": False, "quote_status": "stale", "research_eligible": False,
        "source": "metatrader5_local_terminal", "read_only": True,
        "live_execution_enabled": False, "orders_submitted": 0}
    runner = make_runner(tmp_path, market_data=market)
    result = asyncio.run(runner.run_cycle(cycle_key="cycle-0003", canonical_symbol="EURUSD", count=100, proposal=proposal()))
    assert result["reason"] == "quote_stale_or_ineligible"
    assert result["orders_submitted"] == 0
    assert runner.metrics()["blocked_proposals"] == 1


def test_incomplete_candle_capture_and_timeframe_disagreement_block_cycle(tmp_path):
    market = FakeMarketData()
    original = market.candles
    def short_capture(symbol, timeframe, count):
        payload = original(symbol, timeframe, count)
        if timeframe == "M15":
            payload["bars"] = payload["bars"][:-1]
            payload["returned_count"] -= 1
        return payload
    market.candles = short_capture
    runner = make_runner(tmp_path, market_data=market)
    incomplete = asyncio.run(runner.run_cycle(cycle_key="cycle-0013", canonical_symbol="EURUSD", count=100, proposal=proposal()))
    assert incomplete["reason"] == "candle_history_incomplete"

    runner2 = make_runner(tmp_path / "disagree")
    import orchestration.paper_cycle as module
    import orchestration.supervisor as supervisor_module
    prior_supervisor_analysis = supervisor_module.analyze_market
    calls = {"count": 0}
    def mixed(closes, **kwargs):
        calls["count"] += 1
        side = "no_trade" if calls["count"] == 2 else "long"
        return {"decision": side, "confidence": 1.0, "agents": {},
                "execution": {"mode": "research_only", "live_orders_sent": False}}
    module.analyze_market = mixed
    supervisor_module.analyze_market = prior_supervisor_analysis
    result = asyncio.run(runner2.run_cycle(cycle_key="cycle-0014", canonical_symbol="EURUSD", count=100, proposal=proposal()))
    assert result["reason"] == "multi_timeframe_research_incomplete_or_disagreeing"
    assert result["orders_submitted"] == 0


def test_unverified_portfolio_provenance_and_incomplete_diagnostics_fail_closed(tmp_path):
    portfolio = FakePortfolio()
    original = portfolio.snapshot
    portfolio.snapshot = lambda: {**original(), "portfolio_evidence_verified": False}
    runner = make_runner(tmp_path, portfolio=portfolio)
    result = asyncio.run(runner.run_cycle(cycle_key="cycle-0004", canonical_symbol="EURUSD", count=100, proposal=proposal()))
    assert result["status"] == "blocked"
    assert result["supervisor"]["risk_evaluation"]["checks"]["portfolio_evidence_verified"] is False
    assert result["orders_submitted"] == 0

    runner2 = make_runner(tmp_path / "second", risk_analyzer=lambda *a, **k: {
        "market_risk_diagnostics": {"status": "partially_available_or_blocked",
                                    "components": {"historical_stress": False}},
        "statistical_correlation": {}, "historical_stress": {}})
    blocked = asyncio.run(runner2.run_cycle(cycle_key="cycle-0005", canonical_symbol="EURUSD", count=100, proposal=proposal()))
    assert blocked["status"] == "blocked"
    assert blocked["supervisor"]["status"] == "hold_for_review"


def test_supervisor_daily_drawdown_and_open_risk_caps_block_proposals(tmp_path):
    for cycle_key, updates, expected in [
        ("cycle-0015", {"daily_drawdown_since_first_observation": .04}, "daily_drawdown"),
        ("cycle-0016", {"open_risk_fraction": .031}, "open_portfolio_risk"),
    ]:
        portfolio = FakePortfolio()
        original = portfolio.snapshot
        def changed(updates=updates, original=original):
            payload = original()
            if "open_risk_fraction" in updates:
                payload["open_risk_fraction"] = updates["open_risk_fraction"]
            if "daily_drawdown_since_first_observation" in updates:
                payload["drawdown_history"]["daily_drawdown_since_first_observation"] = updates["daily_drawdown_since_first_observation"]
            return payload
        portfolio.snapshot = changed
        runner = make_runner(tmp_path / cycle_key, portfolio=portfolio)
        result = asyncio.run(runner.run_cycle(cycle_key=cycle_key, canonical_symbol="EURUSD",
            count=100, proposal=proposal()))
        assert result["supervisor"]["status"] == "blocked"
        assert expected in result["supervisor"]["risk_evaluation"]["checks_failed"]
        assert result["orders_submitted"] == 0
        assert not runner.ledger.list_positions()


def test_kill_switch_and_exact_mapping_are_fail_closed(tmp_path):
    runner = make_runner(tmp_path, kill_switch=lambda: True)
    result = asyncio.run(runner.run_cycle(cycle_key="cycle-0006", canonical_symbol="EURUSD", count=100, proposal=proposal()))
    assert result["reason"] == "kill_switch_active"
    assert runner.metrics()["accepted_proposals"] == 0

    runner2 = make_runner(tmp_path / "missing")
    runner2.profile["broker"]["symbol_mapping"] = {}
    missing = asyncio.run(runner2.run_cycle(cycle_key="cycle-0007", canonical_symbol="EURUSD", count=100, proposal=proposal()))
    assert missing["reason"] == "exact_symbol_mapping_missing"


def test_transient_read_failure_can_retry_and_interrupted_commit_recovers(tmp_path, monkeypatch):
    market = FakeMarketData()
    market.fail_once = True
    runner = make_runner(tmp_path, market_data=market)
    failed = asyncio.run(runner.run_cycle(cycle_key="cycle-0008", canonical_symbol="EURUSD", count=100, proposal=proposal()))
    assert failed["status"] == "retryable"
    recovered = asyncio.run(runner.run_cycle(cycle_key="cycle-0008", canonical_symbol="EURUSD", count=100, proposal=proposal()))
    assert recovered["proposal_status"] == "accepted"

    # Simulate a process crash after the durable position insert but before journal finalization.
    runner2 = make_runner(tmp_path / "crash")
    original_complete = runner2.journal.complete
    calls = {"n": 0}
    def crash_once(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated process interruption")
        return original_complete(*args, **kwargs)
    monkeypatch.setattr(runner2.journal, "complete", crash_once)
    interrupted = asyncio.run(runner2.run_cycle(cycle_key="cycle-0009", canonical_symbol="EURUSD", count=100, proposal=proposal()))
    assert interrupted["status"] == "retryable"
    assert len(runner2.ledger.list_positions("open")) == 1
    resumed = asyncio.run(runner2.run_cycle(cycle_key="cycle-0009", canonical_symbol="EURUSD", count=100, proposal=proposal()))
    assert resumed["recovered_after_interruption"] is True
    assert len(runner2.ledger.list_positions("open")) == 1
    assert runner2.metrics()["ledger_integrity"]["status"] == "valid"


def test_missing_explicit_stop_and_risk_breaches_do_not_open_positions(tmp_path):
    runner = make_runner(tmp_path)
    missing = asyncio.run(runner.run_cycle(cycle_key="cycle-0010", canonical_symbol="EURUSD", count=100, proposal=None))
    assert missing["reason"] == "explicit_stop_required_for_paper_position"
    assert not runner.ledger.list_positions()

    too_large = asyncio.run(runner.run_cycle(cycle_key="cycle-0011", canonical_symbol="EURUSD", count=100,
        proposal=proposal(), risk_fraction=.011))
    assert too_large["reason"] == "per_trade_risk_cap_exceeded"
    assert not runner.ledger.list_positions()


def test_cycle_journal_persists_metrics_and_outcomes_only_after_explicit_paper_close(tmp_path):
    runner = make_runner(tmp_path)
    result = asyncio.run(runner.run_cycle(cycle_key="cycle-0012", canonical_symbol="EURUSD", count=100, proposal=proposal()))
    assert runner.metrics()["paper_outcomes"] is None
    runner.ledger.close_position(result["paper_position"]["id"], 1.101)
    metrics = runner.metrics()
    assert metrics["cycle_volume"] == 1
    assert metrics["accepted_proposals"] == 1
    assert metrics["paper_outcomes"]["closed_positions_with_realized_pnl"] == 1
    assert metrics["paper_outcomes"]["evidence"] == "explicit_paper_closes_only"
