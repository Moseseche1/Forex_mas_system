from fastapi.testclient import TestClient
from config.settings import settings
from services import audit_store
from main import app

def test_audit_endpoints_require_admin_token(tmp_path,monkeypatch):
    monkeypatch.setattr(settings,"KILL_SWITCH_TOKEN","s"*40)
    monkeypatch.setattr(audit_store,"DB_PATH",str(tmp_path/"audit.sqlite"))
    with TestClient(app) as client:
        assert client.get("/audit/memory").status_code==401
        response=client.get("/audit/memory",headers={"X-Admin-Token":"s"*40})
        assert response.status_code==200

def test_jarvis_help_is_constrained_and_non_executing():
    with TestClient(app) as client:
        response=client.post("/jarvis/command",json={"command":"help"})
        assert response.status_code==200
        assert response.json()["execution_authority"] is False

def test_risk_endpoint_fails_closed_on_stale_feed():
    with TestClient(app) as client:
        response=client.post("/risk/evaluate",json={"risk_fraction":0.01,
            "daily_drawdown":0.0,"weekly_drawdown":0.0,"open_risk_fraction":0.0,
            "spread_pips":0.5,"market_feed_fresh":False,"kill_switch_active":False,"portfolio_evidence_verified":False})
        assert response.status_code==200
        assert response.json()["status"]=="blocked"
        assert response.json()["live_execution_enabled"] is False
