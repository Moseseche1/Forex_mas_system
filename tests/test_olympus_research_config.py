import json
from pathlib import Path


def test_olympus_research_configuration_is_frozen_and_safe():
    path = Path(__file__).parents[1] / "config" / "olympus_fx_research.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))

    assert cfg["currency_universe"] == ["EURUSD", "GBPUSD"]
    assert cfg["timeframes"] == {
        "regime": "H4",
        "directional_bias": "H1",
        "entry_research": "M15",
    }
    assert cfg["demo_risk"]["max_risk_fraction_per_trade"] == 0.0025
    assert cfg["execution"]["mode"] == "paper"
    assert cfg["execution"]["mt5_demo_read_only"] is True
    assert cfg["execution"]["demo_order_submission_enabled"] is False
    assert cfg["execution"]["live_execution_enabled"] is False
    assert cfg["controls"]["martingale_enabled"] is False
    assert cfg["controls"]["grid_recovery_enabled"] is False
