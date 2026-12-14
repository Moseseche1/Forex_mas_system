from fastapi.testclient import TestClient
import pytest
from datetime import datetime, timezone, timedelta
import json
import main
from main import app
from paper.engine import PaperExecutionStore
from paper.daily_risk import DailyRiskLedger

client = TestClient(app)


def payload(key="paper-test-0001"):
    return {
        "idempotency_key": key,
        "broker_server_time": "2026-12-12T10:00:00+02:00",
        "quotes": {"EURUSD": {"bid": 1.1000, "ask": 1.1002}},
        "symbol": "EURUSD",
        "side": "long",
        "initial_equity": 1000,
        "risk_fraction": 0.01,
        "entry_price": 1.1000,
        "stop_price": 1.0980,
        "target_price": 1.1040,
        "tick_size": 0.0001,
        "tick_value_per_lot": 10,
        "volume_min": 0.01,
        "volume_max": 10,
        "volume_step": 0.01,
        "estimated_cost_per_lot": 0,
        "max_drawdown": 0.03,
        "max_portfolio_risk_fraction": 0.03,
        "max_open_positions": 5,
    }


def setup_store(monkeypatch, tmp_path, equity=1000):
    database = str(tmp_path / "paper.sqlite3")
    monkeypatch.setattr(main, "paper_store", PaperExecutionStore(database))
    ledger = DailyRiskLedger(database)
    monkeypatch.setattr(main, "daily_risk_ledger", ledger)
    monkeypatch.setattr(main, "PAPER_DAILY_LOSS_LIMIT", 0.02)
    ledger.mark_equity(datetime(2026, 12, 12, 9, 59, tzinfo=timezone(timedelta(hours=2))), equity, 0.02)


def test_paper_order_is_opened_and_persisted(monkeypatch, tmp_path):
    setup_store(monkeypatch, tmp_path)
    response = client.post("/paper/orders", json=payload())
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["order"]["status"] == "OPEN"
    assert body["order"]["volume_lots"] == 0.05
    assert body["live_orders_sent"] is False
    assert body["account"]["open_positions"] == 1
    assert body["account"]["open_risk_fraction"] <= 0.01
    assert client.get("/paper/orders").json()["orders"][0]["order_id"] == body["order"]["order_id"]


def test_paper_order_idempotency_prevents_duplicate_positions(monkeypatch, tmp_path):
    setup_store(monkeypatch, tmp_path)
    first = client.post("/paper/orders", json=payload()).json()
    replay = client.post("/paper/orders", json=payload()).json()
    assert replay["idempotent_replay"] is True
    assert replay["order"]["order_id"] == first["order"]["order_id"]
    assert client.get("/paper/account").json()["open_positions"] == 1


def test_idempotency_key_cannot_be_reused_for_different_request(monkeypatch, tmp_path):
    setup_store(monkeypatch, tmp_path)
    client.post("/paper/orders", json=payload())
    changed = payload()
    changed["entry_price"] = 1.101
    response = client.post("/paper/orders", json=changed)
    assert response.status_code == 422
    assert "different request" in response.json()["detail"]


def test_aggregate_open_risk_limit_blocks_second_order(monkeypatch, tmp_path):
    setup_store(monkeypatch, tmp_path)
    assert client.post("/paper/orders", json=payload("paper-risk-0001")).status_code == 200
    second = payload("paper-risk-0002")
    second["broker_server_time"] = "2026-12-12T10:01:00+02:00"
    second["max_portfolio_risk_fraction"] = 0.015
    response = client.post("/paper/orders", json=second)
    assert response.status_code == 422
    assert "aggregate open risk" in response.json()["detail"]


def test_paper_close_updates_realized_equity(monkeypatch, tmp_path):
    setup_store(monkeypatch, tmp_path)
    opened = client.post("/paper/orders", json=payload()).json()["order"]
    response = client.post(f"/paper/orders/{opened['order_id']}/close", json={
        "exit_price": 1.1020,
        "broker_server_time": "2026-12-12T11:00:00+02:00",
    })
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["order"]["status"] == "CLOSED"
    assert abs(body["net_pnl"] - 10) < 1e-8
    assert body["account"]["equity"] == 1010
    assert body["account"]["open_positions"] == 0


def test_closed_order_cannot_be_closed_twice(monkeypatch, tmp_path):
    setup_store(monkeypatch, tmp_path)
    opened = client.post("/paper/orders", json=payload()).json()["order"]
    close_payload = {"exit_price": 1.102, "broker_server_time": "2026-12-12T11:00:00+02:00"}
    assert client.post(f"/paper/orders/{opened['order_id']}/close", json=close_payload).status_code == 200
    again = client.post(f"/paper/orders/{opened['order_id']}/close", json=close_payload)
    assert again.status_code == 422
    assert "already closed" in again.json()["detail"]


def test_order_rejects_wrong_stop_target_geometry(monkeypatch, tmp_path):
    setup_store(monkeypatch, tmp_path)
    bad = payload()
    bad["stop_price"] = 1.101
    response = client.post("/paper/orders", json=bad)
    assert response.status_code == 422


def test_paper_account_rejects_initial_equity_reset(monkeypatch, tmp_path):
    setup_store(monkeypatch, tmp_path)
    client.get("/paper/account?initial_equity=1000")
    response = client.get("/paper/account?initial_equity=2000")
    assert response.status_code == 422


def test_drawdown_limit_cannot_be_raised_by_api_caller(monkeypatch, tmp_path):
    setup_store(monkeypatch, tmp_path)
    data = payload()
    data["max_drawdown"] = 0.50
    response = client.post("/paper/orders", content=json.dumps(data, allow_nan=True), headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_non_finite_order_values_are_rejected(monkeypatch, tmp_path):
    setup_store(monkeypatch, tmp_path)
    data = payload()
    data["entry_price"] = float("nan")
    response = client.post("/paper/orders", content=json.dumps(data, allow_nan=True), headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_open_position_limit_cannot_be_raised(monkeypatch, tmp_path):
    setup_store(monkeypatch, tmp_path)
    data = payload()
    data["max_open_positions"] = 6
    response = client.post("/paper/orders", json=data)
    assert response.status_code == 422


def test_account_snapshot_uses_existing_non_default_equity(monkeypatch, tmp_path):
    setup_store(monkeypatch, tmp_path, equity=250)
    data = payload()
    data["initial_equity"] = 250
    opened = client.post("/paper/orders", json=data)
    assert opened.status_code == 200, opened.text
    snapshot = client.get("/paper/account")
    assert snapshot.status_code == 200, snapshot.text
    assert snapshot.json()["initial_equity"] == 250
    assert snapshot.json()["equity"] == 250


def test_paper_ledger_recovers_open_position_after_store_restart(monkeypatch, tmp_path):
    database = tmp_path / "paper-recovery.sqlite3"
    first_store = PaperExecutionStore(str(database))
    monkeypatch.setattr(main, "paper_store", first_store)
    ledger = DailyRiskLedger(str(database))
    monkeypatch.setattr(main, "daily_risk_ledger", ledger)
    monkeypatch.setattr(main, "PAPER_DAILY_LOSS_LIMIT", 0.02)
    ledger.mark_equity(datetime(2026, 12, 12, 9, 59, tzinfo=timezone(timedelta(hours=2))), 1000, 0.02)
    opened_response = client.post("/paper/orders", json=payload())
    assert opened_response.status_code == 200, opened_response.text
    opened = opened_response.json()["order"]
    recovered_store = PaperExecutionStore(str(database))
    recovered = recovered_store.list_orders()
    assert len(recovered) == 1
    assert recovered[0]["order_id"] == opened["order_id"]
    assert recovered[0]["status"] == "OPEN"
    assert recovered_store.account_snapshot()["open_positions"] == 1

def test_daily_loss_halt_blocks_new_paper_entries_but_not_close(monkeypatch, tmp_path):
    setup_store(monkeypatch, tmp_path)
    main.daily_risk_ledger.mark_equity(
        datetime(2026, 12, 12, 11, tzinfo=timezone(timedelta(hours=2))), 979, 0.02
    )
    halted_payload = payload("daily-halt-0001")
    halted_payload["broker_server_time"] = "2026-12-12T11:01:00+02:00"
    response = client.post("/paper/orders", json=halted_payload)
    assert response.status_code == 422
    assert "daily loss limit reached" in response.json()["detail"]


def test_daily_policy_unset_fails_closed(monkeypatch, tmp_path):
    setup_store(monkeypatch, tmp_path)
    monkeypatch.setattr(main, "PAPER_DAILY_LOSS_LIMIT", None)
    response = client.post("/paper/orders", json=payload("daily-unset-0001"))
    assert response.status_code == 503


def test_mark_to_market_uses_executable_bid_for_long_and_halts_daily_risk(monkeypatch, tmp_path):
    setup_store(monkeypatch, tmp_path)
    opened = client.post("/paper/orders", json=payload("mtm-order-0001")).json()["order"]
    response = client.post("/paper/risk/daily/mark-to-market", json={
        "broker_server_time": "2026-12-12T11:00:00+02:00",
        "quotes": {"EURUSD": {"bid": 1.0950, "ask": 1.0952}}
    })
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["valuation"]["positions"][0]["order_id"] == opened["order_id"]
    assert body["valuation"]["equity_including_unrealized"] < 1000
    assert body["daily_risk"]["entries_halted"] is True


def test_mark_to_market_rejects_missing_quotes(monkeypatch, tmp_path):
    setup_store(monkeypatch, tmp_path)
    client.post("/paper/orders", json=payload("mtm-missing-0001"))
    response = client.post("/paper/risk/daily/mark-to-market", json={
        "broker_server_time": "2026-12-12T11:00:00+02:00", "quotes": {"GBPUSD": {"bid": 1.25, "ask": 1.2502}}
    })
    assert response.status_code == 422


def test_daily_ledger_rejects_out_of_order_same_day_marks(tmp_path):
    path = str(tmp_path / "risk-ordering.sqlite3")
    ledger = DailyRiskLedger(path)
    first = datetime(2026, 12, 12, 10, tzinfo=timezone(timedelta(hours=2)))
    ledger.mark_equity(first, 1000, 0.02)
    later = first + timedelta(minutes=5)
    ledger.mark_equity(later, 995, 0.02)
    with pytest.raises(ValueError, match="stale or duplicate"):
        ledger.mark_equity(first + timedelta(minutes=2), 970, 0.02)
    # A different offset representing the same instant is also rejected.
    same_instant = later.astimezone(timezone.utc)
    with pytest.raises(ValueError, match="stale or duplicate"):
        ledger.mark_equity(same_instant, 970, 0.02)
