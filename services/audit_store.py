"""SQLite-backed durable memory and tamper-evident append-only event log."""
from __future__ import annotations
import hashlib, json, os, sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DB_PATH = os.getenv("OLYMPUS_AUDIT_DB", "data/olympus_audit.sqlite3")
GENESIS = "0" * 64

def _connect():
    path=Path(DB_PATH); path.parent.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(str(path),timeout=10)
    db.row_factory=sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA foreign_keys=ON")
    return db

def _canonical(value: Any) -> str:
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False,default=str)

def initialize():
    with _connect() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS audit_events(
          id INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT NOT NULL UNIQUE,
          created_at TEXT NOT NULL, event_type TEXT NOT NULL, trace_id TEXT NOT NULL,
          payload_json TEXT NOT NULL, previous_hash TEXT NOT NULL, event_hash TEXT NOT NULL UNIQUE);
        CREATE INDEX IF NOT EXISTS idx_audit_trace ON audit_events(trace_id,id);
        CREATE INDEX IF NOT EXISTS idx_audit_type ON audit_events(event_type,id);
        CREATE TABLE IF NOT EXISTS agent_memory(
          id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
          memory_type TEXT NOT NULL, subject TEXT NOT NULL, content_json TEXT NOT NULL,
          trace_id TEXT NOT NULL, source_event_id TEXT);
        CREATE INDEX IF NOT EXISTS idx_memory_subject ON agent_memory(subject,id);
        """)
    return True

def append_event(event_type: str, payload: dict[str,Any], trace_id: str) -> dict:
    if not event_type or not trace_id or not isinstance(payload,dict):
        raise ValueError("event_type, trace_id and dictionary payload are required")
    initialize()
    now=datetime.now(timezone.utc).isoformat()
    event_id=hashlib.sha256(f"{now}:{trace_id}:{event_type}:{_canonical(payload)}".encode()).hexdigest()
    with _connect() as db:
        db.execute("BEGIN IMMEDIATE")
        previous=db.execute("SELECT event_hash FROM audit_events ORDER BY id DESC LIMIT 1").fetchone()
        previous_hash=previous["event_hash"] if previous else GENESIS
        body={"event_id":event_id,"created_at":now,"event_type":event_type,"trace_id":trace_id,
              "payload":payload,"previous_hash":previous_hash}
        event_hash=hashlib.sha256(_canonical(body).encode()).hexdigest()
        db.execute("INSERT INTO audit_events(event_id,created_at,event_type,trace_id,payload_json,previous_hash,event_hash) VALUES(?,?,?,?,?,?,?)",
                   (event_id,now,event_type,trace_id,_canonical(payload),previous_hash,event_hash))
    return {"event_id":event_id,"created_at":now,"event_type":event_type,"trace_id":trace_id,
            "previous_hash":previous_hash,"event_hash":event_hash}

def verify_chain() -> dict:
    initialize(); expected=GENESIS; checked=0
    with _connect() as db:
        rows=db.execute("SELECT * FROM audit_events ORDER BY id").fetchall()
    for row in rows:
        if row["previous_hash"]!=expected:
            return {"valid":False,"checked":checked,"broken_at_event_id":row["event_id"]}
        body={"event_id":row["event_id"],"created_at":row["created_at"],"event_type":row["event_type"],
              "trace_id":row["trace_id"],"payload":json.loads(row["payload_json"]),
              "previous_hash":row["previous_hash"]}
        digest=hashlib.sha256(_canonical(body).encode()).hexdigest()
        if digest!=row["event_hash"]:
            return {"valid":False,"checked":checked,"broken_at_event_id":row["event_id"]}
        expected=digest; checked+=1
    return {"valid":True,"checked":checked,"head_hash":expected}

def remember(memory_type: str, subject: str, content: dict, trace_id: str) -> int:
    if not all((memory_type,subject,trace_id)) or not isinstance(content,dict):
        raise ValueError("memory_type, subject, trace_id and dictionary content are required")
    event=append_event("memory.saved",{"memory_type":memory_type,"subject":subject,"content":content},trace_id)
    with _connect() as db:
        cur=db.execute("INSERT INTO agent_memory(created_at,memory_type,subject,content_json,trace_id,source_event_id) VALUES(?,?,?,?,?,?)",
                       (datetime.now(timezone.utc).isoformat(),memory_type,subject,_canonical(content),trace_id,event["event_id"]))
        return int(cur.lastrowid)

def recall(subject: str|None=None, limit: int=50) -> list[dict]:
    initialize(); limit=max(1,min(int(limit),200))
    with _connect() as db:
        if subject:
            rows=db.execute("SELECT * FROM agent_memory WHERE subject=? ORDER BY id DESC LIMIT ?",(subject,limit)).fetchall()
        else:
            rows=db.execute("SELECT * FROM agent_memory ORDER BY id DESC LIMIT ?",(limit,)).fetchall()
    return [{"id":r["id"],"created_at":r["created_at"],"memory_type":r["memory_type"],
             "subject":r["subject"],"content":json.loads(r["content_json"]),
             "trace_id":r["trace_id"],"source_event_id":r["source_event_id"]} for r in rows]

def recent_events(limit: int=50, trace_id: str|None=None) -> list[dict]:
    initialize(); limit=max(1,min(int(limit),200))
    with _connect() as db:
        rows=(db.execute("SELECT * FROM audit_events WHERE trace_id=? ORDER BY id DESC LIMIT ?",(trace_id,limit)).fetchall()
              if trace_id else db.execute("SELECT * FROM audit_events ORDER BY id DESC LIMIT ?",(limit,)).fetchall())
    return [{"event_id":r["event_id"],"created_at":r["created_at"],"event_type":r["event_type"],
             "trace_id":r["trace_id"],"payload":json.loads(r["payload_json"]),
             "previous_hash":r["previous_hash"],"event_hash":r["event_hash"]} for r in rows]
