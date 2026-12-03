import json
from services import audit_store

def test_append_recall_and_hash_chain(tmp_path,monkeypatch):
    monkeypatch.setattr(audit_store,"DB_PATH",str(tmp_path/"audit.sqlite"))
    event=audit_store.append_event("test.event",{"value":7},"trace-1")
    audit_store.remember("research","EURUSD",{"decision":"no_trade"},"trace-1")
    assert event["event_id"]
    assert audit_store.recall("EURUSD")[0]["content"]["decision"]=="no_trade"
    assert audit_store.verify_chain()["valid"] is True

def test_hash_chain_detects_tampering(tmp_path,monkeypatch):
    monkeypatch.setattr(audit_store,"DB_PATH",str(tmp_path/"audit.sqlite"))
    audit_store.append_event("test.event",{"value":7},"trace-1")
    with audit_store._connect() as db:
        db.execute("UPDATE audit_events SET payload_json=?",(json.dumps({"value":8}),))
    assert audit_store.verify_chain()["valid"] is False
