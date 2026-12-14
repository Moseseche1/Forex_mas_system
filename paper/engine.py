"""Deterministic paper execution ledger. No broker or live-order interfaces exist here."""
import hashlib
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from math import isfinite
from core.risk import size_position
from paper.exits import evaluate_candle_exit


class PaperExecutionStore:
    def __init__(self, database_path="data/olympus_paper.sqlite3"):
        self.database_path = database_path
        if database_path != ":memory:":
            Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        db = self._connect()
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS paper_account (
                id INTEGER PRIMARY KEY CHECK(id=1),
                initial_equity REAL NOT NULL,
                equity REAL NOT NULL,
                peak_equity REAL NOT NULL,
                created_at TEXT NOT NULL
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS paper_orders (
                order_id TEXT PRIMARY KEY,
                idempotency_key TEXT NOT NULL UNIQUE,
                request_hash TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                entry_price REAL NOT NULL,
                stop_price REAL NOT NULL,
                target_price REAL NOT NULL,
                volume_lots REAL NOT NULL,
                risk_amount REAL NOT NULL,
                tick_size REAL NOT NULL,
                tick_value_per_lot REAL NOT NULL,
                estimated_cost_per_lot REAL NOT NULL,
                status TEXT NOT NULL,
                opened_at TEXT NOT NULL,
                closed_at TEXT,
                exit_price REAL,
                net_pnl REAL,
                close_reason TEXT
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS idx_paper_orders_status ON paper_orders(status)")
            db.execute("""CREATE TABLE IF NOT EXISTS processed_candles (
                symbol TEXT NOT NULL, timeframe TEXT NOT NULL, candle_time TEXT NOT NULL,
                processed_at TEXT NOT NULL,
                PRIMARY KEY(symbol,timeframe,candle_time)
            )""")
        finally:
            db.close()

    def _connect(self):
        db = sqlite3.connect(self.database_path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA synchronous=FULL")
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def _account(self, db, initial_equity):
        row = db.execute("SELECT * FROM paper_account WHERE id=1").fetchone()
        if row is None:
            now = datetime.now(timezone.utc).isoformat()
            db.execute("INSERT INTO paper_account VALUES (1,?,?,?,?)",
                       (initial_equity, initial_equity, initial_equity, now))
            row = db.execute("SELECT * FROM paper_account WHERE id=1").fetchone()
        elif abs(row["initial_equity"] - initial_equity) > max(1e-8, initial_equity * 1e-8):
            raise ValueError("initial_equity does not match the existing paper account")
        return row

    def account_snapshot(self, initial_equity=None):
        if initial_equity is not None and (not isfinite(initial_equity) or initial_equity <= 0):
            raise ValueError("initial_equity must be finite and positive")
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT * FROM paper_account WHERE id=1").fetchone()
            if existing is None:
                account = self._account(db, 1000.0 if initial_equity is None else initial_equity)
            elif initial_equity is None:
                account = existing
            else:
                account = self._account(db, initial_equity)
            open_orders = db.execute("SELECT * FROM paper_orders WHERE status='OPEN'").fetchall()
            risk_open = sum(row["risk_amount"] for row in open_orders)
            closed = db.execute("SELECT COUNT(*) AS n FROM paper_orders WHERE status='CLOSED'").fetchone()["n"]
            db.commit()
            return {
                "initial_equity": account["initial_equity"],
                "equity": account["equity"],
                "peak_equity": account["peak_equity"],
                "drawdown_fraction": max(0.0, (account["peak_equity"] - account["equity"]) / account["peak_equity"]),
                "open_positions": len(open_orders),
                "open_risk_amount": risk_open,
                "open_risk_fraction": risk_open / account["equity"] if account["equity"] > 0 else 1.0,
                "closed_positions": closed,
                "mode": "paper_only",
                "live_orders_sent": False,
            }
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def find_idempotent_replay(self, request):
        """Return a prior identical order before freshness gates; never creates an order."""
        payload = dict(request)
        payload.setdefault("max_drawdown", 0.03)
        payload.setdefault("max_portfolio_risk_fraction", 0.03)
        payload.setdefault("max_open_positions", 5)
        key = payload.pop("idempotency_key")
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        request_hash = hashlib.sha256(encoded.encode()).hexdigest()
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute(
                "SELECT * FROM paper_orders WHERE idempotency_key=?", (key,)
            ).fetchone()
            if prior is None:
                db.commit()
                return None
            if prior["request_hash"] != request_hash:
                raise ValueError("idempotency_key was already used with a different request")
            account = self._account(db, payload["initial_equity"])
            result = {
                "order": dict(prior),
                "account": self._snapshot_in_transaction(db, account),
                "idempotent_replay": True,
                "live_orders_sent": False,
            }
            db.commit()
            return result
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def place_order(self, request):
        payload = dict(request)
        payload.setdefault("max_drawdown", 0.03)
        payload.setdefault("max_portfolio_risk_fraction", 0.03)
        payload.setdefault("max_open_positions", 5)
        key = payload.pop("idempotency_key")
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        request_hash = hashlib.sha256(encoded.encode()).hexdigest()
        now = datetime.now(timezone.utc).isoformat()
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("SELECT * FROM paper_orders WHERE idempotency_key=?", (key,)).fetchone()
            if prior:
                if prior["request_hash"] != request_hash:
                    raise ValueError("idempotency_key was already used with a different request")
                account = self._account(db, payload["initial_equity"])
                db.commit()
                return {"order": dict(prior), "account": self._snapshot_in_transaction(db, account),
                        "idempotent_replay": True, "live_orders_sent": False}

            account = self._account(db, payload["initial_equity"])
            equity = account["equity"]
            drawdown = max(0.0, (account["peak_equity"] - equity) / account["peak_equity"])
            if drawdown >= payload["max_drawdown"]:
                raise ValueError("portfolio drawdown limit reached; new paper orders blocked")
            if drawdown < 0 or payload["risk_fraction"] > 0.01:
                raise ValueError("risk policy violation")

            open_rows = db.execute("SELECT * FROM paper_orders WHERE status='OPEN'").fetchall()
            if len(open_rows) >= payload["max_open_positions"]:
                raise ValueError("maximum open paper positions reached")
            open_risk = sum(row["risk_amount"] for row in open_rows)
            sizing = size_position(
                equity=equity,
                risk_fraction=payload["risk_fraction"],
                entry_price=payload["entry_price"],
                stop_price=payload["stop_price"],
                tick_size=payload["tick_size"],
                tick_value_per_lot=payload["tick_value_per_lot"],
                volume_min=payload["volume_min"],
                volume_max=payload["volume_max"],
                volume_step=payload["volume_step"],
                estimated_cost_per_lot=payload["estimated_cost_per_lot"],
            )
            if not sizing.approved:
                raise ValueError(sizing.reason)
            if (open_risk + sizing.estimated_loss) / equity > payload["max_portfolio_risk_fraction"]:
                raise ValueError("aggregate open risk would exceed portfolio risk limit")

            order_id = str(uuid.uuid4())
            db.execute("""INSERT INTO paper_orders
                (order_id,idempotency_key,request_hash,symbol,side,entry_price,stop_price,target_price,
                 volume_lots,risk_amount,tick_size,tick_value_per_lot,estimated_cost_per_lot,status,opened_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (order_id, key, request_hash, payload["symbol"], payload["side"],
                 payload["entry_price"], payload["stop_price"], payload["target_price"],
                 sizing.volume_lots, sizing.estimated_loss, payload["tick_size"], payload["tick_value_per_lot"],
                 payload["estimated_cost_per_lot"], "OPEN", now))
            account = db.execute("SELECT * FROM paper_account WHERE id=1").fetchone()
            order = db.execute("SELECT * FROM paper_orders WHERE order_id=?", (order_id,)).fetchone()
            snapshot = self._snapshot_in_transaction(db, account)
            db.commit()
            return {"order": dict(order), "account": snapshot, "idempotent_replay": False,
                    "sizing": {"risk_budget": sizing.risk_budget, "estimated_loss": sizing.estimated_loss},
                    "live_orders_sent": False}
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def _snapshot_in_transaction(self, db, account):
        open_rows = db.execute("SELECT * FROM paper_orders WHERE status='OPEN'").fetchall()
        open_risk = sum(row["risk_amount"] for row in open_rows)
        closed = db.execute("SELECT COUNT(*) AS n FROM paper_orders WHERE status='CLOSED'").fetchone()["n"]
        return {
            "initial_equity": account["initial_equity"], "equity": account["equity"],
            "peak_equity": account["peak_equity"],
            "drawdown_fraction": max(0.0, (account["peak_equity"]-account["equity"])/account["peak_equity"]),
            "open_positions": len(open_rows), "open_risk_amount": open_risk,
            "open_risk_fraction": open_risk/account["equity"] if account["equity"] > 0 else 1.0,
            "closed_positions": closed, "mode": "paper_only", "live_orders_sent": False,
        }

    def close_order(self, order_id, exit_price):
        if not isfinite(float(exit_price)) or exit_price <= 0:
            raise ValueError("invalid close price")
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM paper_orders WHERE order_id=?", (order_id,)).fetchone()
            if row is None:
                raise ValueError("paper order not found")
            if row["status"] != "OPEN":
                raise ValueError("paper order is already closed")
            direction = 1 if row["side"] == "long" else -1
            gross = direction * (exit_price-row["entry_price"]) / row["tick_size"] * row["tick_value_per_lot"] * row["volume_lots"]
            costs = row["estimated_cost_per_lot"] * row["volume_lots"]
            net = gross - costs
            now = datetime.now(timezone.utc).isoformat()
            db.execute("""UPDATE paper_orders SET status='CLOSED',closed_at=?,exit_price=?,net_pnl=?,close_reason='manual_paper_close'
                          WHERE order_id=? AND status='OPEN'""", (now, exit_price, net, order_id))
            account = db.execute("SELECT * FROM paper_account WHERE id=1").fetchone()
            new_equity = account["equity"] + net
            peak = max(account["peak_equity"], new_equity)
            db.execute("UPDATE paper_account SET equity=?,peak_equity=? WHERE id=1", (new_equity, peak))
            updated = db.execute("SELECT * FROM paper_orders WHERE order_id=?", (order_id,)).fetchone()
            acct = db.execute("SELECT * FROM paper_account WHERE id=1").fetchone()
            snapshot = self._snapshot_in_transaction(db, acct)
            db.commit()
            return {"order": dict(updated), "account": snapshot, "gross_pnl": gross,
                    "estimated_costs": costs, "net_pnl": net, "live_orders_sent": False}
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def process_candle(self, symbol, timeframe, candle_time, candle):
        """Process one completed candle exactly once and close triggered paper positions."""
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            try:
                db.execute("INSERT INTO processed_candles VALUES (?,?,?,?)",
                           (symbol, timeframe, candle_time, datetime.now(timezone.utc).isoformat()))
            except sqlite3.IntegrityError:
                db.rollback()
                return {"duplicate_candle": True, "closed_orders": [], "live_orders_sent": False}
            rows = db.execute(
                "SELECT * FROM paper_orders WHERE status='OPEN' AND symbol=? ORDER BY opened_at,order_id",
                (symbol,)
            ).fetchall()
            closed = []
            total_net = 0.0
            for row in rows:
                outcome = evaluate_candle_exit(dict(row), candle)
                if outcome is None:
                    continue
                exit_price = outcome["exit_price"]
                direction = 1 if row["side"] == "long" else -1
                gross = direction * (exit_price-row["entry_price"]) / row["tick_size"] * row["tick_value_per_lot"] * row["volume_lots"]
                costs = row["estimated_cost_per_lot"] * row["volume_lots"]
                net = gross - costs
                db.execute("""UPDATE paper_orders SET status='CLOSED',closed_at=?,exit_price=?,net_pnl=?,close_reason=?
                    WHERE order_id=? AND status='OPEN'""",
                    (datetime.now(timezone.utc).isoformat(), exit_price, net, outcome["reason"], row["order_id"]))
                closed.append({"order_id": row["order_id"], "exit_price": exit_price,
                               "gross_pnl": gross, "estimated_costs": costs, "net_pnl": net,
                               "close_reason": outcome["reason"], "fill_assumption": outcome["assumption"]})
                total_net += net
            if closed:
                account = db.execute("SELECT * FROM paper_account WHERE id=1").fetchone()
                new_equity = account["equity"] + total_net
                peak = max(account["peak_equity"], new_equity)
                db.execute("UPDATE paper_account SET equity=?,peak_equity=? WHERE id=1",
                           (new_equity, peak))
            acct = db.execute("SELECT * FROM paper_account WHERE id=1").fetchone()
            snapshot = self._snapshot_in_transaction(db, acct)
            db.commit()
            return {"duplicate_candle": False, "closed_orders": closed, "account": snapshot,
                    "live_orders_sent": False}
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def mark_to_market(self, quotes):
        """Value every open paper position at executable bid/ask prices."""
        db = self._connect()
        try:
            rows = db.execute("SELECT * FROM paper_orders WHERE status='OPEN'").fetchall()
            symbols = {row["symbol"] for row in rows}
            if symbols - set(quotes):
                raise ValueError("missing bid/ask quote for one or more open-position symbols")
            positions = []
            unrealized = 0.0
            for row in rows:
                quote = quotes[row["symbol"]]
                bid, ask = float(quote["bid"]), float(quote["ask"])
                if not isfinite(bid) or not isfinite(ask) or bid <= 0 or ask < bid:
                    raise ValueError("invalid bid/ask quote")
                mark = bid if row["side"] == "long" else ask
                direction = 1 if row["side"] == "long" else -1
                gross = direction * (mark-row["entry_price"]) / row["tick_size"] * row["tick_value_per_lot"] * row["volume_lots"]
                costs = row["estimated_cost_per_lot"] * row["volume_lots"]
                net = gross - costs
                unrealized += net
                positions.append({"order_id": row["order_id"], "symbol": row["symbol"], "mark_price": mark,
                                  "gross_unrealized_pnl": gross, "estimated_costs": costs,
                                  "net_unrealized_pnl": net})
            account = db.execute("SELECT * FROM paper_account WHERE id=1").fetchone()
            if account is None:
                raise ValueError("paper account is not initialized")
            return {"realized_equity": account["equity"], "unrealized_pnl": unrealized,
                    "equity_including_unrealized": account["equity"] + unrealized,
                    "positions": positions, "live_orders_sent": False}
        finally:
            db.close()

    def list_orders(self, limit=100):
        if not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        db = self._connect()
        try:
            rows = db.execute("SELECT * FROM paper_orders ORDER BY opened_at DESC LIMIT ?", (limit,)).fetchall()
            return [dict(row) for row in rows]
        finally:
            db.close()
