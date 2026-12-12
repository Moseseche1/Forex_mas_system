from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from main import app
from orchestration.audit import AuditStore
from orchestration.engine import orchestrate_market

client = TestClient(app)


def test_orchestration_records_consensus_and_never_submits_orders(tmp_path):
    store = AuditStore(str(tmp_path / "audit.sqlite3"))
    now = datetime.now(timezone.utc)
    rising = [1.0 + i * 0.001 for i in range(40)]
    result = orchestrate_market(
        rising, data_as_of=now, audit_store=store, now=now
    )
    assert result["decision"] in ("long", "short", "no_trade")
    assert result["execution"]["orders_submitted"] is False
    assert result["execution"]["live_trading_enabled"] is False
    assert result["audit"]["status"] == "persisted"
    events = store.recent()
    assert len(events) == 1
    assert events[0]["trace_id"] == result["trace_id"]
    assert "closes" not in events[0]


def test_stale_market_data_fails_closed_and_is_audited(tmp_path):
    store = AuditStore(str(tmp_path / "audit.sqlite3"))
    now = datetime.now(timezone.utc)
    result = orchestrate_market(
        [1.0 + i * 0.001 for i in range(40)],
        data_as_of=now - timedelta(minutes=10),
        audit_store=store,
        now=now,
    )
    assert result["decision"] == "no_trade"
    assert result["reason"] == "market_data_stale"
    assert store.recent()[0]["decision"] == "no_trade"


def test_drawdown_veto_fails_closed(tmp_path):
    store = AuditStore(str(tmp_path / "audit.sqlite3"))
    now = datetime.now(timezone.utc)
    result = orchestrate_market(
        [1.0 + i * 0.001 for i in range(40)],
        data_as_of=now,
        current_drawdown=0.03,
        audit_store=store,
        now=now,
    )
    assert result["decision"] == "no_trade"
    assert result["risk_gate"]["veto"] is True


def test_audit_failure_fails_closed(monkeypatch):
    class BrokenAudit:
        def record(self, event):
            raise OSError("disk unavailable")

    now = datetime.now(timezone.utc)
    result = orchestrate_market(
        [1.0 + i * 0.001 for i in range(40)],
        data_as_of=now,
        audit_store=BrokenAudit(),
        now=now,
    )
    assert result["decision"] == "no_trade"
    assert result["reason"] == "audit_persistence_failed"
    assert result["execution"]["orders_submitted"] is False


def test_orchestration_api_requires_timezone_and_returns_paper_result():
    rising = [1.0 + i * 0.001 for i in range(40)]
    response = client.post("/agents/orchestrate", json={
        "closes": rising,
        "data_as_of": datetime.now(timezone.utc).isoformat(),
    })
    assert response.status_code == 200
    body = response.json()
    assert body["execution"]["live_trading_enabled"] is False
    assert body["execution"]["orders_submitted"] is False


def test_orchestration_api_rejects_timezone_naive_timestamp():
    rising = [1.0 + i * 0.001 for i in range(40)]
    response = client.post("/agents/orchestrate", json={
        "closes": rising,
        "data_as_of": "2026-12-12T20:00:00",
    })
    assert response.status_code == 422

 
def test_non_finite_volatility_threshold_fails_closed_and_is_audited(tmp_path):
    store = AuditStore(str(tmp_path / "audit.sqlite3"))
    now = datetime.now(timezone.utc)
    for threshold in (float("nan"), float("inf")):
        result = orchestrate_market(
            [1.0 + i * 0.001 for i in range(40)],
            data_as_of=now,
            max_bar_volatility=threshold,
            audit_store=store,
            now=now,
        )
        assert result["decision"] == "no_trade"
        assert result["volatility_gate"]["veto"] is True
        assert "invalid_volatility_threshold" in result["reason"]
    assert len(store.recent()) == 2


def test_non_finite_price_data_fails_closed_and_is_audited(tmp_path):
    store = AuditStore(str(tmp_path / "audit.sqlite3"))
    now = datetime.now(timezone.utc)
    prices = [1.0 + i * 0.001 for i in range(40)]
    prices[-1] = float("nan")
    result = orchestrate_market(prices, data_as_of=now, audit_store=store, now=now)
    assert result["decision"] == "no_trade"
    assert result["reason"] == "invalid_price_data"
    assert store.recent()[0]["decision"] == "no_trade"
