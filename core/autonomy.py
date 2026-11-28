"""Polymorphic adaptive agent orchestration for research-only operation.

Agents may propose and evaluate strategies. This module cannot send broker orders,
modify production code, or override deterministic risk controls.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class StrategyProposal:
    agent: str
    strategy: str
    direction: str
    confidence: float
    rationale: str

    def __post_init__(self):
        if self.direction not in {"long", "short", "no_trade"}:
            raise ValueError("Invalid proposal direction")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Confidence must be between 0 and 1")


class StrategyAgent(Protocol):
    name: str
    def propose(self, context: dict) -> StrategyProposal: ...


class TrendContinuationAgent:
    name = "trend_continuation"

    def propose(self, context: dict) -> StrategyProposal:
        bias = context.get("h1_bias")
        aligned = context.get("h4_bias") == bias and bias in {"bullish", "bearish"}
        if context.get("regime") != "trend" or not aligned:
            return StrategyProposal(self.name, self.name, "no_trade", 0.0,
                                    "Higher-timeframe trend alignment absent")
        return StrategyProposal(self.name, self.name,
                                "long" if bias == "bullish" else "short", 0.70,
                                "H1 and H4 directional bias agree")


class MeanReversionAgent:
    name = "range_mean_reversion"

    def propose(self, context: dict) -> StrategyProposal:
        if context.get("regime") not in {"range", "ranging"}:
            return StrategyProposal(self.name, self.name, "no_trade", 0.0,
                                    "Market is not classified as a range")
        rsi = context.get("rsi")
        if not isinstance(rsi, (int, float)):
            return StrategyProposal(self.name, self.name, "no_trade", 0.0,
                                    "RSI evidence unavailable")
        if rsi <= 30:
            return StrategyProposal(self.name, self.name, "long", 0.66,
                                    "Range regime with oversold momentum")
        if rsi >= 70:
            return StrategyProposal(self.name, self.name, "short", 0.66,
                                    "Range regime with overbought momentum")
        return StrategyProposal(self.name, self.name, "no_trade", 0.0,
                                "No mean-reversion extreme")


class BreakoutAgent:
    name = "breakout_volatility_expansion"

    def propose(self, context: dict) -> StrategyProposal:
        direction = context.get("breakout_direction")
        if context.get("regime") != "volatility_expansion" or direction not in {"long", "short"}:
            return StrategyProposal(self.name, self.name, "no_trade", 0.0,
                                    "Confirmed volatility expansion breakout absent")
        if not context.get("breakout_confirmed", False):
            return StrategyProposal(self.name, self.name, "no_trade", 0.0,
                                    "Breakout confirmation absent")
        return StrategyProposal(self.name, self.name, direction, 0.68,
                                "Volatility expansion with confirmed directional break")


class RiskGovernor:
    """Hard veto layer. Inputs are fractions, never inferred from agent confidence."""
    def __init__(self, max_trade_risk: float = 0.0025,
                 max_aggregate_risk: float = 0.01,
                 max_daily_loss: float = 0.015,
                 max_weekly_loss: float = 0.04,
                 max_spread_pips: float = 2.0):
        self.max_trade_risk = max_trade_risk
        self.max_aggregate_risk = max_aggregate_risk
        self.max_daily_loss = max_daily_loss
        self.max_weekly_loss = max_weekly_loss
        self.max_spread_pips = max_spread_pips

    def veto_reasons(self, context: dict) -> list[str]:
        reasons = []
        if context.get("data_valid") is not True: reasons.append("market_data_invalid")
        if context.get("data_stale") is not False: reasons.append("market_data_stale_or_unknown")
        if context.get("event_risk") is not False: reasons.append("event_risk_active_or_unknown")
        spread = context.get("spread_pips")
        if not isinstance(spread, (int, float)) or spread < 0 or spread > self.max_spread_pips:
            reasons.append("spread_outside_policy")
        trade = context.get("proposed_risk_fraction")
        aggregate = context.get("aggregate_open_risk_fraction")
        daily = context.get("daily_loss_fraction")
        weekly = context.get("weekly_loss_fraction")
        if not isinstance(trade, (int, float)) or not 0 <= trade <= self.max_trade_risk:
            reasons.append("per_trade_risk_missing_or_limit")
        if not isinstance(aggregate, (int, float)) or not 0 <= aggregate <= self.max_aggregate_risk:
            reasons.append("aggregate_risk_missing_or_limit")
        if not isinstance(daily, (int, float)) or not 0 <= daily < self.max_daily_loss:
            reasons.append("daily_loss_missing_or_halt")
        if not isinstance(weekly, (int, float)) or not 0 <= weekly < self.max_weekly_loss:
            reasons.append("weekly_loss_missing_or_halt")
        return reasons


class PolymorphicCoordinator:
    """Selects specialists by regime; disagreement and uncertainty mean no-trade."""
    def __init__(self, agents=None, governor: RiskGovernor | None = None,
                 min_confidence: float = 0.65):
        self.agents = agents or [TrendContinuationAgent(), MeanReversionAgent(), BreakoutAgent()]
        self.governor = governor or RiskGovernor()
        self.min_confidence = min_confidence

    def evaluate(self, context: dict) -> dict:
        vetoes = self.governor.veto_reasons(context)
        proposals = [agent.propose(context) for agent in self.agents]
        active = [p for p in proposals if p.direction != "no_trade"]
        directions = {p.direction for p in active}
        if vetoes:
            decision, confidence, reason = "no_trade", 0.0, "Risk governor veto"
        elif len(directions) != 1:
            decision, confidence, reason = "no_trade", 0.0, "No consensus or conflicting specialists"
        else:
            chosen = [p for p in active if p.direction in directions]
            confidence = sum(p.confidence for p in chosen) / len(chosen)
            if confidence < self.min_confidence:
                decision, reason = "no_trade", "Consensus confidence below threshold"
            else:
                decision, reason = next(iter(directions)), "Regime-selected specialist consensus"
        return {
            "decision": decision, "confidence": confidence, "reason": reason,
            "regime": context.get("regime", "unknown"),
            "proposals": [asdict(p) for p in proposals],
            "risk_vetoes": vetoes,
            "execution": {"mode": "research_only", "execution_authorized": False,
                          "broker_order_sent": False, "live_execution_enabled": False},
        }


@dataclass(frozen=True)
class Evaluation:
    candidate_id: str
    trade_count: int
    out_of_sample_trades: int
    expectancy_r: float
    profit_factor: float
    max_drawdown_fraction: float
    walk_forward_pass: bool
    bootstrap_expectancy_lower_bound_r: float


def evaluate_candidate(e: Evaluation) -> dict:
    """Conservative research gate; returns a recommendation, never auto-promotes."""
    checks = {
        "minimum_total_sample": e.trade_count >= 200,
        "minimum_oos_sample": e.out_of_sample_trades >= 100,
        "positive_oos_expectancy": e.expectancy_r > 0,
        "profit_factor_floor": e.profit_factor >= 1.2,
        "drawdown_ceiling": 0 <= e.max_drawdown_fraction <= 0.08,
        "walk_forward_stability": e.walk_forward_pass is True,
        "positive_bootstrap_lower_bound": e.bootstrap_expectancy_lower_bound_r > 0,
    }
    return {"candidate_id": e.candidate_id, "checks": checks,
            "eligible_for_human_review": all(checks.values()),
            "automatic_promotion": False, "production_code_mutation": False}


class LearningJournal:
    """Append-only SQLite journal for experiment results and agent feedback."""
    def __init__(self, path: str = ".data/olympus_learning.sqlite3"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with sqlite3.connect(path) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                candidate_id TEXT NOT NULL, payload TEXT NOT NULL,
                recorded_at TEXT NOT NULL)""")

    def record(self, evaluation: Evaluation) -> int:
        payload = json.dumps(asdict(evaluation), sort_keys=True)
        with sqlite3.connect(self.path) as db:
            cursor = db.execute(
                "INSERT INTO evaluations(candidate_id,payload,recorded_at) VALUES(?,?,?)",
                (evaluation.candidate_id, payload, datetime.now(timezone.utc).isoformat()))
            return int(cursor.lastrowid)

    def recent(self, limit: int = 50) -> list[dict]:
        if not 1 <= limit <= 500: raise ValueError("limit must be between 1 and 500")
        with sqlite3.connect(self.path) as db:
            rows = db.execute(
                "SELECT id,payload,recorded_at FROM evaluations ORDER BY id DESC LIMIT ?",
                (limit,)).fetchall()
        return [{"id": row[0], "evaluation": json.loads(row[1]), "recorded_at": row[2]}
                for row in rows]
