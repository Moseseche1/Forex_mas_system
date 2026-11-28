import pytest

from core.autonomy import (
    Evaluation, LearningJournal, PolymorphicCoordinator, RiskGovernor,
    evaluate_candidate,
)


def safe_context(**overrides):
    context = {
        "data_valid": True, "data_stale": False, "event_risk": False,
        "spread_pips": 0.8, "proposed_risk_fraction": 0.0025,
        "aggregate_open_risk_fraction": 0.0, "daily_loss_fraction": 0.0,
        "weekly_loss_fraction": 0.0, "regime": "trend",
        "h1_bias": "bullish", "h4_bias": "bullish",
    }
    context.update(overrides)
    return context


def test_polymorphic_coordinator_selects_trend_specialist():
    result = PolymorphicCoordinator().evaluate(safe_context())
    assert result["decision"] == "long"
    assert result["execution"]["execution_authorized"] is False
    assert result["execution"]["broker_order_sent"] is False


@pytest.mark.parametrize("override", [
    {"data_stale": True}, {"event_risk": True}, {"spread_pips": 5.0},
    {"proposed_risk_fraction": 0.003}, {"aggregate_open_risk_fraction": 0.011},
    {"daily_loss_fraction": 0.015}, {"weekly_loss_fraction": 0.04},
])
def test_risk_governor_vetoes_unsafe_or_uncertain_context(override):
    result = PolymorphicCoordinator().evaluate(safe_context(**override))
    assert result["decision"] == "no_trade"
    assert result["risk_vetoes"]


def test_mean_reversion_only_activates_in_range():
    result = PolymorphicCoordinator().evaluate(
        safe_context(regime="range", rsi=25, h1_bias="neutral", h4_bias="neutral"))
    assert result["decision"] == "long"


def test_breakout_requires_confirmed_expansion():
    context = safe_context(regime="volatility_expansion", breakout_direction="short",
                           breakout_confirmed=False)
    assert PolymorphicCoordinator().evaluate(context)["decision"] == "no_trade"
    context["breakout_confirmed"] = True
    assert PolymorphicCoordinator().evaluate(context)["decision"] == "short"


def test_conflicting_specialists_abstain():
    from core.autonomy import StrategyProposal

    class Bull:
        name = "bull"
        def propose(self, context):
            return StrategyProposal(self.name, self.name, "long", 0.8, "bullish evidence")

    class Bear:
        name = "bear"
        def propose(self, context):
            return StrategyProposal(self.name, self.name, "short", 0.8, "bearish evidence")

    result = PolymorphicCoordinator(agents=[Bull(), Bear()]).evaluate(safe_context())
    assert result["decision"] == "no_trade"
    assert "conflicting specialists" in result["reason"]


def test_candidate_needs_all_research_gates():
    candidate = Evaluation("candidate-a", 250, 120, 0.12, 1.35, 0.06, True, 0.02)
    result = evaluate_candidate(candidate)
    assert result["eligible_for_human_review"] is True
    assert result["automatic_promotion"] is False
    weak = Evaluation("candidate-b", 80, 20, 0.2, 1.8, 0.02, True, 0.1)
    assert evaluate_candidate(weak)["eligible_for_human_review"] is False


def test_learning_journal_is_append_only_and_retrievable(tmp_path):
    journal = LearningJournal(str(tmp_path / "learning.sqlite3"))
    evaluation = Evaluation("test", 220, 110, 0.1, 1.3, 0.04, True, 0.01)
    journal.record(evaluation)
    assert journal.recent()[0]["evaluation"]["candidate_id"] == "test"


def test_unknown_staleness_fails_closed():
    context = safe_context()
    context.pop("data_stale")
    result = PolymorphicCoordinator(governor=RiskGovernor()).evaluate(context)
    assert result["decision"] == "no_trade"
    assert "market_data_stale_or_unknown" in result["risk_vetoes"]


def test_missing_risk_telemetry_fails_closed():
    context = safe_context()
    context.pop("proposed_risk_fraction")
    context.pop("aggregate_open_risk_fraction")
    result = PolymorphicCoordinator().evaluate(context)
    assert result["decision"] == "no_trade"
    assert "per_trade_risk_missing_or_limit" in result["risk_vetoes"]
    assert "aggregate_risk_missing_or_limit" in result["risk_vetoes"]
