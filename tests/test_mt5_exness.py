import sqlite3
import pytest
from services.mt5_exness import (
    ExnessMT5Gateway, DemoExecutionDisabled, LiveExecutionDisabled, MT5GatewayError
)


class FakeMT5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_REAL = 2
    def __init__(self, mode=0, server="Exness-MT5Trial"):
        self.mode, self.server = mode, server
        self.shutdown_called = False
    def initialize(self, **kwargs): return True
    def account_info(self):
        return type("Account", (), {
            "trade_mode": self.mode, "server": self.server, "login": 12345,
            "currency": "USD", "equity": 100.0, "balance": 100.0, "margin_free": 100.0
        })()
    def terminal_info(self): return type("Terminal", (), {"connected": True, "trade_allowed": True})()
    def last_error(self): return (0, "ok")
    def shutdown(self): self.shutdown_called = True


def test_gateway_accepts_only_exness_demo(monkeypatch, tmp_path):
    monkeypatch.setenv("MT5_ACCOUNT_LOGIN", "12345")
    monkeypatch.setenv("MT5_ACCOUNT_PASSWORD", "demo-password")
    monkeypatch.setenv("MT5_ACCOUNT_SERVER", "Exness-MT5Trial")
    gateway = ExnessMT5Gateway(FakeMT5(), journal_path=str(tmp_path / "orders.sqlite"))
    status = gateway.connect()
    assert status["broker"] == "Exness"
    assert status["mode"] == "demo"
    assert status["live_execution_enabled"] is False


def test_gateway_rejects_real_account(monkeypatch, tmp_path):
    monkeypatch.setenv("MT5_ACCOUNT_LOGIN", "12345")
    monkeypatch.setenv("MT5_ACCOUNT_PASSWORD", "secret")
    monkeypatch.setenv("MT5_ACCOUNT_SERVER", "Exness-MT5Real")
    fake = FakeMT5(mode=FakeMT5.ACCOUNT_TRADE_MODE_REAL, server="Exness-MT5Real")
    gateway = ExnessMT5Gateway(fake, journal_path=str(tmp_path / "orders.sqlite"))
    with pytest.raises(LiveExecutionDisabled):
        gateway.connect()
    assert fake.shutdown_called


def test_demo_orders_disabled_by_default_and_live_always_blocked(tmp_path):
    gateway = ExnessMT5Gateway(FakeMT5(), enable_demo_orders=False,
                               journal_path=str(tmp_path / "orders.sqlite"))
    with pytest.raises(DemoExecutionDisabled):
        gateway.submit_demo_order(client_order_id="test-1", symbol="EURUSD",
            side="buy", stop_loss=1.0, take_profit=1.2)
    with pytest.raises(LiveExecutionDisabled):
        gateway.submit_live_order(symbol="EURUSD")


def test_read_only_mt5_api_routes_require_admin_token():
    from fastapi.testclient import TestClient
    from main import app
    client = TestClient(app)
    assert client.get("/broker/exness/mt5/status").status_code == 401
    assert client.get("/broker/exness/mt5/symbol/EURUSD").status_code == 401
    assert client.get("/broker/exness/mt5/candles/EURUSD/M15").status_code == 401
    assert client.get("/broker/exness/mt5/research/EURUSD").status_code == 401
