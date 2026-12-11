"""Fail-closed supervised research and paper-ledger cycle integration."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from typing import Any, Callable

from agents.engine import analyze_market
from config.operating_profile import load_operating_profile
from core.paper_ledger import PaperLedger
from core.risk import size_position
from orchestration.supervisor import OlympusSupervisor
from services.market_data_reliability import analyze_candle_reliability
from services.portfolio_intelligence import PortfolioIntelligence


def _fingerprint(value: dict) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class PaperCycleJournal:
    """SQLite cycle journal with idempotent claims and crash-resumable commits."""

    FINAL_STATUSES = {"completed", "blocked"}

    def __init__(self, database_path: str):
        self.database_path = str(database_path)
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS paper_cycles (
                    cycle_key TEXT PRIMARY KEY,
                    request_fingerprint TEXT NOT NULL,
                    status TEXT NOT NULL,
                    proposal_status TEXT NOT NULL,
                    reason TEXT,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    position_json TEXT,
                    paper_position_id TEXT,
                    attempts INTEGER NOT NULL DEFAULT 1,
                    latency_ms REAL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS idx_paper_cycles_created ON paper_cycles(created_at)")
            db.execute("CREATE INDEX IF NOT EXISTS idx_paper_cycles_status ON paper_cycles(status)")

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.database_path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=10000")
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _decode(row):
        if row is None:
            return None
        result = dict(row)
        result["payload"] = json.loads(result.pop("payload_json"))
        result["position"] = json.loads(result.pop("position_json")) if result.get("position_json") else None
        result.pop("request_fingerprint", None)
        return result

    def claim(self, cycle_key: str, fingerprint: str, *, lease_seconds: float = 300) -> tuple[str, dict | None]:
        now = datetime.now(timezone.utc)
        stamp = now.isoformat()
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM paper_cycles WHERE cycle_key=?", (cycle_key,)).fetchone()
            if row is None:
                db.execute("""INSERT INTO paper_cycles
                    (cycle_key,request_fingerprint,status,proposal_status,payload_json,attempts,created_at,updated_at)
                    VALUES(?,?, 'processing','pending','{}',1,?,?)""",
                    (cycle_key, fingerprint, stamp, stamp))
                return "new", None
            if row["request_fingerprint"] != fingerprint:
                return "conflict", self._decode(row)
            if row["status"] in self.FINAL_STATUSES:
                return "cached", self._decode(row)
            if row["status"] == "prepared":
                return "resume", self._decode(row)
            if row["status"] == "processing":
                try:
                    age = (now - datetime.fromisoformat(row["updated_at"])).total_seconds()
                except (ValueError, TypeError):
                    age = lease_seconds + 1
                if age <= lease_seconds:
                    return "in_progress", self._decode(row)
            db.execute("UPDATE paper_cycles SET status='processing',attempts=attempts+1,updated_at=? WHERE cycle_key=?",
                       (stamp, cycle_key))
            return "new", None

    def block(self, cycle_key: str, result: dict, *, reason: str, latency_ms: float):
        stamp = datetime.now(timezone.utc).isoformat()
        with self._db() as db:
            db.execute("""UPDATE paper_cycles SET status='blocked',proposal_status='blocked',reason=?,
                payload_json=?,latency_ms=?,updated_at=? WHERE cycle_key=?""",
                (reason, json.dumps(result, sort_keys=True, separators=(",", ":")), latency_ms, stamp, cycle_key))

    def prepare(self, cycle_key: str, result: dict, position: dict, *, latency_ms: float):
        stamp = datetime.now(timezone.utc).isoformat()
        with self._db() as db:
            db.execute("""UPDATE paper_cycles SET status='prepared',proposal_status='pending',reason=NULL,
                payload_json=?,position_json=?,latency_ms=?,updated_at=? WHERE cycle_key=?""",
                (json.dumps(result, sort_keys=True, separators=(",", ":")),
                 json.dumps(position, sort_keys=True, separators=(",", ":")), latency_ms, stamp, cycle_key))

    def complete(self, cycle_key: str, result: dict, position: dict, position_id: str, *, latency_ms: float):
        stamp = datetime.now(timezone.utc).isoformat()
        with self._db() as db:
            db.execute("""UPDATE paper_cycles SET status='completed',proposal_status='accepted',reason=NULL,
                payload_json=?,paper_position_id=?,latency_ms=?,updated_at=? WHERE cycle_key=?""",
                (json.dumps(result, sort_keys=True, separators=(",", ":")), position_id, latency_ms, stamp, cycle_key))

    def retryable(self, cycle_key: str, reason: str):
        stamp = datetime.now(timezone.utc).isoformat()
        with self._db() as db:
            db.execute("UPDATE paper_cycles SET status='retryable',reason=?,updated_at=? WHERE cycle_key=?",
                       (reason, stamp, cycle_key))

    def recover_interrupted(self, *, stale_after_seconds: float = 300) -> int:
        """Make only expired processing claims retryable; prepared commits resume idempotently."""
        with self._db() as db:
            rows = db.execute("SELECT cycle_key,updated_at FROM paper_cycles WHERE status='processing'").fetchall()
            stale = []
            for row in rows:
                try:
                    age = datetime.now(timezone.utc).timestamp() - datetime.fromisoformat(row["updated_at"]).timestamp()
                except (ValueError, TypeError):
                    age = stale_after_seconds + 1
                if age >= stale_after_seconds:
                    stale.append(row["cycle_key"])
            for key in stale:
                db.execute("UPDATE paper_cycles SET status='retryable',reason='interrupted_cycle_recovered' WHERE cycle_key=?", (key,))
            return len(stale)

    def get(self, cycle_key: str) -> dict | None:
        with self._db() as db:
            return self._decode(db.execute("SELECT * FROM paper_cycles WHERE cycle_key=?", (cycle_key,)).fetchone())

    def metrics(self, ledger: PaperLedger) -> dict:
        with self._db() as db:
            total = db.execute("SELECT COUNT(*) FROM paper_cycles").fetchone()[0]
            accepted = db.execute("SELECT COUNT(*) FROM paper_cycles WHERE proposal_status='accepted'").fetchone()[0]
            blocked = db.execute("SELECT COUNT(*) FROM paper_cycles WHERE proposal_status='blocked'").fetchone()[0]
            reasons = db.execute("""SELECT reason,COUNT(*) AS n FROM paper_cycles
                WHERE proposal_status='blocked' AND reason IS NOT NULL GROUP BY reason ORDER BY reason""").fetchall()
            latency = db.execute("SELECT latency_ms FROM paper_cycles WHERE latency_ms IS NOT NULL ORDER BY latency_ms").fetchall()
        values = [float(row[0]) for row in latency]
        positions = ledger.list_positions("closed")
        outcomes = None
        if positions:
            pnl_values = [float(p["realized_pnl"]) for p in positions if p.get("realized_pnl") is not None]
            if pnl_values:
                outcomes = {"closed_positions_with_realized_pnl": len(pnl_values),
                            "realized_pnl_total": sum(pnl_values),
                            "evidence": "explicit_paper_closes_only"}
        return {
            "cycle_volume": total,
            "accepted_proposals": accepted,
            "blocked_proposals": blocked,
            "blocked_reasons": {row["reason"]: row["n"] for row in reasons},
            "latency_ms": {"count": len(values), "mean": sum(values) / len(values) if values else None,
                           "p50": values[(len(values)-1)//2] if values else None,
                           "p95": values[min(len(values)-1, int(len(values)*.95))] if values else None},
            "ledger_integrity": ledger.integrity_report(),
            "paper_outcomes": outcomes,
            "live_execution_enabled": False,
            "orders_submitted": 0,
        }


class PaperCycleRunner:
    """Join exact-symbol MT5 research, portfolio gates, the supervisor, and paper storage."""

    def __init__(self, *, database_path: str, market_data: Any, instrument_provider: Any,
                 portfolio_provider: Any, supervisor: OlympusSupervisor,
                 model_router: Callable | None = None, risk_analyzer: Callable | None = None,
                 profile: dict | None = None, kill_switch: Callable[[], bool] | None = None,
                 clock: Callable[[], datetime] | None = None, closed_intervals_utc: list[dict] | None = None,
                 max_capture_age_seconds: float = 300, max_per_trade_risk: float = 0.01,
                 risk_limits: dict[str, float] | None = None):
        self.ledger = PaperLedger(database_path)
        self.journal = PaperCycleJournal(database_path)
        self.market_data = market_data
        self.instrument_provider = instrument_provider
        self.portfolio_provider = portfolio_provider
        self.supervisor = supervisor
        self.model_router = model_router
        self.risk_analyzer = risk_analyzer or PortfolioIntelligence.analyze_with_market_risk
        self.profile = profile or load_operating_profile()
        self.kill_switch = kill_switch or (lambda: False)
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.closed_intervals_utc = closed_intervals_utc or []
        self.max_capture_age_seconds = max_capture_age_seconds
        self.max_per_trade_risk = min(0.01, float(max_per_trade_risk))
        self.risk_limits = dict(risk_limits or {})
        self.timeframes = [self.profile["timeframes"][key] for key in
                           ("regime", "directional_bias", "setup", "entry_confirmation")]
        self.timeframes = list(dict.fromkeys(self.timeframes))

    @staticmethod
    def _blocked(reason: str, *, detail: str | None = None) -> dict:
        result = {"status": "blocked", "decision": "no_trade", "reason": reason,
                  "mode": "research_only", "proposal_status": "blocked",
                  "approval_ready": False, "live_execution_enabled": False,
                  "orders_submitted": 0}
        if detail:
            result["detail"] = detail
        return result

    def _validate_quote(self, quote: dict, symbol: str) -> tuple[bool, str | None]:
        if not isinstance(quote, dict) or quote.get("symbol") != symbol:
            return False, "quote_symbol_mismatch"
        if quote.get("source") != "metatrader5_local_terminal" or quote.get("read_only") is not True:
            return False, "quote_source_unverified"
        identity = f"{quote.get('broker_company', '')} {quote.get('broker_server', '')}".lower()
        if "exness" not in identity:
            return False, "broker_identity_unverified"
        if quote.get("live_execution_enabled") is not False or quote.get("orders_submitted") != 0:
            return False, "quote_safety_flags_invalid"
        if quote.get("is_fresh") is not True or quote.get("research_eligible") is not True:
            return False, "quote_stale_or_ineligible"
        if quote.get("quote_status", "fresh") != "fresh":
            return False, "quote_stale_or_ineligible"
        try:
            quote_time = datetime.fromisoformat(quote["timestamp"].replace("Z", "+00:00"))
            retrieved_at = datetime.fromisoformat(quote["retrieved_at"].replace("Z", "+00:00"))
            now = self.clock()
            if quote_time.tzinfo is None or retrieved_at.tzinfo is None or now.tzinfo is None:
                return False, "quote_timestamp_unverified"
            age = (retrieved_at - quote_time).total_seconds()
            age_at_cycle = (now - quote_time).total_seconds()
            max_age = quote.get("max_quote_age_seconds", 15)
            if (age < 0 or age_at_cycle < 0 or not isinstance(max_age, (int, float))
                    or isinstance(max_age, bool) or not isfinite(float(max_age))
                    or (now - retrieved_at).total_seconds() < 0
                    or (now - retrieved_at).total_seconds() > 15
                    or age_at_cycle > max_age or age_at_cycle > 15):
                return False, "quote_stale_or_future"
        except (KeyError, TypeError, ValueError, AttributeError):
            return False, "quote_timestamp_unverified"
        bid, ask = quote.get("bid"), quote.get("ask")
        if (not all(isinstance(x, (int, float)) and not isinstance(x, bool) and isfinite(float(x)) for x in (bid, ask))
                or bid <= 0 or ask < bid):
            return False, "quote_invalid"
        spread = quote.get("spread_price")
        if (not isinstance(spread, (int, float)) or isinstance(spread, bool)
                or not isfinite(float(spread)) or abs(float(spread) - (ask - bid)) > 1e-12):
            return False, "quote_spread_inconsistent"
        return True, None

    def _validate_candles(self, capture: dict, exact_symbol: str, timeframe: str, count: int) -> tuple[bool, str | None, dict | None]:
        if not isinstance(capture, dict) or capture.get("symbol") != exact_symbol or capture.get("timeframe") != timeframe:
            return False, "candle_identity_mismatch", None
        if capture.get("source") != "metatrader5_local_terminal" or capture.get("read_only") is not True:
            return False, "candle_source_unverified", None
        identity = f"{capture.get('broker_company', '')} {capture.get('broker_server', '')}".lower()
        if "exness" not in identity:
            return False, "broker_identity_unverified", None
        if capture.get("closed_candles_only") is not True or capture.get("live_execution_enabled") is not False or capture.get("orders_submitted") != 0:
            return False, "candle_safety_flags_invalid", None
        bars = capture.get("bars")
        interval = capture.get("interval_seconds")
        if isinstance(interval, bool) or not isinstance(interval, int) or interval <= 0:
            return False, "candle_interval_unverified", None
        if not isinstance(bars, list) or len(bars) != count or capture.get("returned_count") != count:
            return False, "candle_history_incomplete", None
        if capture.get("requested_count") != count or capture.get("validation_errors") != []:
            return False, "candle_validation_failed", None
        if capture.get("history_fresh") is not True or capture.get("data_quality") not in {"valid", "valid_with_time_gaps"}:
            return False, "candle_history_stale_or_degraded", None
        try:
            current = self.clock()
            quality = analyze_candle_reliability(
                capture, closed_intervals_utc=self.closed_intervals_utc,
                now=current, max_capture_age_seconds=self.max_capture_age_seconds,
            )
        except (ValueError, TypeError) as exc:
            return False, "candle_reliability_check_failed", {"detail": str(exc)}
        if quality.get("status") not in {"reliable", "reliable_with_configured_closures"}:
            return False, "candle_reliability_review_required", quality
        now_ts = current.timestamp()
        for bar in bars:
            if (not isinstance(bar, dict) or isinstance(bar.get("time_unix"), bool)
                    or not isinstance(bar.get("time_unix"), int)
                    or bar["time_unix"] + interval > now_ts):
                return False, "incomplete_or_future_candle", quality
            values = [bar.get(k) for k in ("open", "high", "low", "close")]
            if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not isfinite(float(v)) or v <= 0 for v in values):
                return False, "invalid_candle_values", quality
            opened, high, low, closed = values
            if high < max(opened, closed) or low > min(opened, closed) or high < low:
                return False, "invalid_candle_range", quality
        return True, None, quality

    def _commit_prepared(self, cycle_key: str, record: dict, started: float) -> dict:
        position = record["position"]
        now = self.clock()
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        day_equity = self.ledger.get_or_set_day_start_equity(day_start.strftime("%Y-%m-%d"), position["equity"])
        stored = self.ledger.create_position_guarded(
            cycle_key=cycle_key,
            day_start_iso=day_start.isoformat(),
            daily_loss_limit=day_equity * min(0.03, self.risk_limits.get("max_daily_drawdown", 0.03)),
            portfolio_risk_limit=position["equity"] * min(0.02, self.risk_limits.get("max_open_risk", 0.03)),
            max_mark_age_seconds=60,
            **{key: value for key, value in position.items() if key != "equity"},
        )
        result = {**record["payload"], "paper_position": stored,
                  "proposal_status": "accepted", "orders_submitted": 0,
                  "live_execution_enabled": False}
        latency_ms = (time.perf_counter() - started) * 1000
        self.journal.complete(cycle_key, result, position, stored["id"], latency_ms=latency_ms)
        return result

    async def run_cycle(self, *, cycle_key: str, canonical_symbol: str, count: int = 300,
                        proposal: dict | None = None, risk_fraction: float = 0.01) -> dict:
        started = time.perf_counter()
        if (not isinstance(cycle_key, str) or not re.fullmatch(r"[A-Za-z0-9._:-]{8,128}", cycle_key)
                or not isinstance(canonical_symbol, str) or not re.fullmatch(r"[A-Z]{6}", canonical_symbol)
                or isinstance(count, bool) or not isinstance(count, int) or not 100 <= count <= 5000
                or not isinstance(risk_fraction, (int, float)) or isinstance(risk_fraction, bool)
                or not isfinite(float(risk_fraction)) or risk_fraction <= 0):
            return self._blocked("invalid_cycle_request")
        if risk_fraction > min(0.01, self.max_per_trade_risk):
            return self._blocked("per_trade_risk_cap_exceeded")
        try:
            request_fingerprint = _fingerprint({"canonical_symbol": canonical_symbol,
                "count": count, "proposal": proposal, "risk_fraction": risk_fraction})
        except (TypeError, ValueError):
            return self._blocked("invalid_cycle_request")
        action, prior = self.journal.claim(cycle_key, request_fingerprint)
        if action == "cached":
            return {**prior["payload"], "idempotent_replay": True}
        if action == "conflict":
            return self._blocked("cycle_key_reused_with_different_request")
        if action == "in_progress":
            return {**self._blocked("cycle_already_in_progress"), "status": "in_progress"}
        if action == "resume":
            try:
                result = self._commit_prepared(cycle_key, prior, started)
                return {**result, "recovered_after_interruption": True}
            except Exception as exc:
                self.journal.retryable(cycle_key, "paper_ledger_commit_retryable")
                return {**self._blocked("paper_ledger_commit_retryable", detail=type(exc).__name__), "status": "retryable"}

        def block(reason: str, detail: str | None = None):
            result = self._blocked(reason, detail=detail)
            result["cycle_key"] = cycle_key
            self.journal.block(cycle_key, result, reason=reason, latency_ms=(time.perf_counter()-started)*1000)
            return result

        try:
            if self.kill_switch() or self.supervisor.paused:
                return block("kill_switch_active")
            mapping = self.profile.get("broker", {}).get("symbol_mapping", {})
            if not isinstance(mapping, dict) or canonical_symbol not in mapping:
                return block("exact_symbol_mapping_missing")
            exact_symbol = mapping[canonical_symbol]
            if not isinstance(exact_symbol, str) or not exact_symbol.strip():
                return block("exact_symbol_mapping_missing")
            instrument = self.instrument_provider.inspect_symbol(exact_symbol)
            if instrument.get("symbol") != exact_symbol or instrument.get("research_eligible") is not True:
                return block("instrument_metadata_unverified")
            if (instrument.get("currency_base") != canonical_symbol[:3]
                    or instrument.get("currency_profit") != canonical_symbol[3:]):
                return block("instrument_currency_mapping_mismatch")
            if instrument.get("live_execution_enabled") is not False or instrument.get("orders_submitted") != 0:
                return block("instrument_safety_flags_invalid")
            quote = self.market_data.quote(exact_symbol)
            quote_ok, quote_reason = self._validate_quote(quote, exact_symbol)
            if not quote_ok:
                return block(quote_reason or "quote_invalid")

            captures, candle_quality, timeframe_outputs = {}, {}, {}
            for timeframe in self.timeframes:
                capture = self.market_data.candles(exact_symbol, timeframe, count)
                ok, reason, quality = self._validate_candles(capture, exact_symbol, timeframe, count)
                if not ok:
                    return block(reason or "candle_validation_failed")
                closes = [float(bar["close"]) for bar in capture["bars"]]
                if len(closes) < 30:
                    return block("insufficient_completed_candles")
                captures[timeframe] = capture
                candle_quality[timeframe] = quality
                timeframe_outputs[timeframe] = analyze_market(closes, risk_fraction=risk_fraction)

            directions = [result["decision"] for result in timeframe_outputs.values()]
            directional = [side for side in directions if side in {"long", "short"}]
            agreement = bool(directional) and len(directional) == len(directions) and len(set(directional)) == 1
            mtf = {"status": "complete", "agreement": agreement,
                   "decision": directional[0] if agreement else "no_trade",
                   "timeframes": timeframe_outputs,
                   "required_timeframes": self.timeframes,
                   "research_only": True, "live_execution_enabled": False, "orders_submitted": 0}

            portfolio = self.portfolio_provider.snapshot()
            if not isinstance(portfolio, dict) or portfolio.get("read_only") is not True:
                return block("portfolio_snapshot_unverified")
            terminal = portfolio.get("terminal") if isinstance(portfolio.get("terminal"), dict) else {}
            if "exness" not in f"{terminal.get('company', '')} {terminal.get('server', '')}".lower():
                return block("broker_identity_unverified")
            if portfolio.get("position_risk_complete") is not True:
                return block("portfolio_position_risk_incomplete")
            portfolio_positions = portfolio.get("positions")
            if not isinstance(portfolio_positions, list):
                return block("portfolio_positions_unavailable")
            instruments, quotes, portfolio_candles = {exact_symbol: instrument}, {exact_symbol: quote}, {}
            for position_row in portfolio_positions:
                held_symbol = position_row.get("symbol") if isinstance(position_row, dict) else None
                if not isinstance(held_symbol, str) or not held_symbol:
                    return block("portfolio_position_identity_incomplete")
                if held_symbol not in instruments:
                    instruments[held_symbol] = self.instrument_provider.inspect_symbol(held_symbol)
                if instruments[held_symbol].get("symbol") != held_symbol or instruments[held_symbol].get("research_eligible") is not True:
                    return block("held_instrument_metadata_unverified")
                if held_symbol not in quotes:
                    quotes[held_symbol] = self.market_data.quote(held_symbol)
                    ok, quote_reason = self._validate_quote(quotes[held_symbol], held_symbol)
                    if not ok:
                        return block(quote_reason or "held_quote_unverified")
                if held_symbol == exact_symbol:
                    portfolio_candles[held_symbol] = captures[self.timeframes[-1]]
                else:
                    portfolio_candles[held_symbol] = self.market_data.candles(held_symbol, self.timeframes[-1], count)
                    ok, candle_reason, _ = self._validate_candles(
                        portfolio_candles[held_symbol], held_symbol, self.timeframes[-1], count
                    )
                    if not ok:
                        return block(candle_reason or "held_candle_evidence_unverified")

            try:
                portfolio_analysis = self.risk_analyzer(
                    portfolio, instruments, quotes, portfolio_candles, timeframe=self.timeframes[-1]
                )
            except (ValueError, TypeError, KeyError):
                return block("portfolio_market_risk_diagnostics_invalid")
            market_risk = portfolio_analysis.get("market_risk_diagnostics") if isinstance(portfolio_analysis, dict) else None
            account = portfolio.get("account") if isinstance(portfolio.get("account"), dict) else {}
            drawdown = portfolio.get("drawdown_history") if isinstance(portfolio.get("drawdown_history"), dict) else {}
            ledger_risk = self.ledger.risk_snapshot(self.clock().replace(hour=0, minute=0, second=0, microsecond=0).isoformat())
            equity = account.get("equity")
            if not isinstance(equity, (int, float)) or isinstance(equity, bool) or not isfinite(float(equity)) or equity <= 0:
                return block("portfolio_equity_unverified")
            pip_size = instrument.get("pip_size")
            spread_pips = quote["spread_price"] / pip_size if isinstance(pip_size, (int, float)) and pip_size > 0 else None
            daily_drawdown = drawdown.get("daily_drawdown_since_first_observation")
            if ledger_risk["mark_data_valid"] and isinstance(equity, (int, float)) and equity > 0:
                paper_loss_dd = max(0.0, -float(ledger_risk["total_pnl"] or 0) / equity)
                daily_drawdown = max(daily_drawdown, paper_loss_dd) if isinstance(daily_drawdown, (int, float)) else paper_loss_dd
            risk_evidence = {
                "daily_drawdown": daily_drawdown,
                "weekly_drawdown": drawdown.get("weekly_drawdown_since_first_observation"),
                "open_risk_fraction": max(
                    portfolio.get("open_risk_fraction") if isinstance(portfolio.get("open_risk_fraction"), (int, float)) else 1.0,
                    float(ledger_risk["open_risk"]) / float(equity) if isinstance(equity, (int, float)) and equity > 0 else 1.0,
                ),
                "spread_pips": spread_pips,
                "market_feed_fresh": True,
                "portfolio_evidence_verified": portfolio.get("portfolio_evidence_verified") is True,
                "kill_switch_active": bool(self.kill_switch() or self.supervisor.paused),
            }
            snapshot = {
                "symbol": exact_symbol, "canonical_symbol": canonical_symbol,
                "timeframe": self.timeframes[-1], "candles": captures[self.timeframes[-1]]["bars"],
                "quote": quote, "multi_timeframe_research": mtf,
                "market_data_fresh": True, "quote_fresh": True,
                "history_fresh": all(c["history_fresh"] for c in captures.values()),
                "market_data_quality": {"fresh": all(q["capture_fresh"] for q in candle_quality.values()),
                                         "timeframes": candle_quality},
                "portfolio_market_risk_diagnostics": market_risk,
                "portfolio_evidence_verified": risk_evidence["portfolio_evidence_verified"],
                "read_only": True, "live_execution_enabled": False, "orders_submitted": 0,
            }
            gate = await self.supervisor.run_cycle(
                snapshot, closes=[b["close"] for b in captures[self.timeframes[-1]]["bars"]],
                risk_fraction=risk_fraction,
                current_drawdown=daily_drawdown if isinstance(daily_drawdown, (int, float)) else 0.0,
                risk_evidence=risk_evidence,
                market_risk_diagnostics=market_risk if isinstance(market_risk, dict) else {},
                risk_limits=self.risk_limits,
                model_router=self.model_router if self.model_router is not None else __import__(
                    "integrations.model_router", fromlist=["route_analysis"]).route_analysis,
            )
            result = {"status": "completed" if gate.get("status") == "completed" else "blocked",
                "cycle_key": cycle_key, "decision": gate.get("decision", "no_trade"),
                "supervisor": gate, "multi_timeframe_research": mtf,
                "portfolio_market_risk": portfolio_analysis,
                "risk_evidence": risk_evidence, "proposal_status": "blocked",
                "reason": gate.get("reason") or ("no_directional_consensus" if gate.get("decision") == "no_trade" else None),
                "mode": "research_only", "approval_ready": False,
                "live_execution_enabled": False, "orders_submitted": 0}
            if gate.get("status") != "completed" or gate.get("decision") not in {"long", "short"}:
                reason = result["reason"] or "supervisor_blocked"
                self.journal.block(cycle_key, result, reason=reason, latency_ms=(time.perf_counter()-started)*1000)
                return result
            if not isinstance(proposal, dict) or proposal.get("stop_price") is None:
                result["reason"] = "explicit_stop_required_for_paper_position"
                self.journal.block(cycle_key, result, reason=result["reason"], latency_ms=(time.perf_counter()-started)*1000)
                return result

            side = gate["decision"]
            entry = float(quote["ask"] if side == "long" else quote["bid"])
            stop = proposal.get("stop_price")
            target = proposal.get("target_price")
            if not isinstance(stop, (int, float)) or isinstance(stop, bool) or stop <= 0 or (side == "long" and stop >= entry) or (side == "short" and stop <= entry):
                result["reason"] = "proposal_stop_invalid_or_on_wrong_side"
                self.journal.block(cycle_key, result, reason=result["reason"], latency_ms=(time.perf_counter()-started)*1000)
                return result
            if target is not None and (not isinstance(target, (int, float)) or isinstance(target, bool) or
                    (side == "long" and target <= entry) or (side == "short" and target >= entry)):
                result["reason"] = "proposal_target_invalid_or_on_wrong_side"
                self.journal.block(cycle_key, result, reason=result["reason"], latency_ms=(time.perf_counter()-started)*1000)
                return result
            commission = proposal.get("commission_per_lot")
            extra_cost = proposal.get("estimated_cost_per_lot")
            if any(not isinstance(x, (int, float)) or isinstance(x, bool) or x < 0 for x in (commission, extra_cost)):
                result["reason"] = "explicit_cost_assumptions_required"
                self.journal.block(cycle_key, result, reason=result["reason"], latency_ms=(time.perf_counter()-started)*1000)
                return result
            if risk_fraction > 0.01:
                result["reason"] = "per_trade_risk_cap_exceeded"
                self.journal.block(cycle_key, result, reason=result["reason"], latency_ms=(time.perf_counter()-started)*1000)
                return result
            sizing = size_position(equity=float(equity), risk_fraction=risk_fraction,
                entry_price=entry, stop_price=float(stop),
                tick_size=float(instrument["trade_tick_size"]),
                tick_value_per_lot=float(instrument["trade_tick_value_loss"]),
                volume_min=float(instrument["volume_min"]), volume_max=float(instrument["volume_max"]),
                volume_step=float(instrument["volume_step"]),
                estimated_cost_per_lot=float(commission) + float(extra_cost))
            if not sizing.approved:
                result["reason"] = "risk_sizing_blocked"
                result["sizing"] = sizing.__dict__
                self.journal.block(cycle_key, result, reason=result["reason"], latency_ms=(time.perf_counter()-started)*1000)
                return result
            position = {"symbol": exact_symbol, "side": side,
                "volume_lots": sizing.volume_lots, "entry_price": entry, "stop_price": float(stop),
                "target_price": float(target) if target is not None else None,
                "tick_size": float(instrument["trade_tick_size"]),
                "tick_value_per_lot": float(instrument["trade_tick_value_loss"]),
                "commission_per_lot": float(commission), "risk_budget": sizing.risk_budget,
                "estimated_loss": sizing.estimated_loss, "equity": float(equity)}
            result.update({"proposal_status": "pending", "sizing": sizing.__dict__})
            self.journal.prepare(cycle_key, result, position, latency_ms=(time.perf_counter()-started)*1000)
            prepared = self.journal.get(cycle_key)
            try:
                return self._commit_prepared(cycle_key, prepared, started)
            except Exception as exc:
                return {**self._blocked("paper_ledger_commit_retryable", detail=type(exc).__name__),
                        "status": "retryable", "cycle_key": cycle_key}
        except Exception as exc:
            self.journal.retryable(cycle_key, "cycle_dependency_retryable")
            return {**self._blocked("cycle_dependency_retryable", detail=type(exc).__name__),
                    "status": "retryable", "cycle_key": cycle_key}

    def metrics(self) -> dict:
        return self.journal.metrics(self.ledger)
