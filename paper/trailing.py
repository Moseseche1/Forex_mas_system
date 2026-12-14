"""Adaptive candle/tick trailing manager for paper positions.

All prices are executable-side marks: bid for longs, ask for shorts.
This module only updates the paper ledger; it has no broker execution path.
"""
from datetime import datetime
from math import isfinite
import sqlite3
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator

router = APIRouter(prefix="/paper/trailing", tags=["paper-trailing"])
_store = None


def configure_trailing_store(store):
    global _store
    _store = store
    db = store._connect()
    try:
        db.execute("""CREATE TABLE IF NOT EXISTS paper_trailing_state (
            order_id TEXT PRIMARY KEY,
            peak_price REAL NOT NULL,
            trough_price REAL NOT NULL,
            atr REAL,
            last_quote_time TEXT,
            last_candle_time TEXT,
            target_extensions INTEGER NOT NULL DEFAULT 0
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS paper_trailing_candles (
            symbol TEXT NOT NULL, timeframe TEXT NOT NULL, candle_time TEXT NOT NULL,
            open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL,
            PRIMARY KEY(symbol,timeframe,candle_time)
        )""")
    finally:
        db.close()


def _aware(value):
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must include a timezone offset")
    return value


def _validate_ohlc(c):
    o, h, l, close = (float(c[k]) for k in ("open", "high", "low", "close"))
    if not all(isfinite(x) and x > 0 for x in (o, h, l, close)):
        raise ValueError("OHLC values must be finite and positive")
    if h < max(o, close) or l > min(o, close) or h < l:
        raise ValueError("Invalid OHLC range")
    return o, h, l, close


def trailing_levels(order, state, mark, atr):
    """Monotonic protective stop; activation after 0.75R favorable excursion."""
    side = order["side"]
    entry = float(order["entry_price"])
    old_stop = float(order["stop_price"])
    old_target = float(order["target_price"])
    risk = abs(entry - old_stop)
    if risk <= 0 or not isfinite(risk):
        raise ValueError("order has invalid initial risk distance")
    peak = max(float(state["peak_price"]), mark) if side == "long" else float(state["peak_price"])
    trough = min(float(state["trough_price"]), mark) if side == "short" else float(state["trough_price"])
    favorable = peak - entry if side == "long" else entry - trough
    active = favorable >= 0.75 * risk
    new_stop = old_stop
    if active:
        distance = max(1.5 * atr, 0.8 * risk)
        tick = float(order["tick_size"])
        if side == "long":
            candidate = min(peak - distance, mark - tick)
            new_stop = max(old_stop, candidate)
        else:
            candidate = max(trough + distance, mark + tick)
            new_stop = min(old_stop, candidate)
    return {
        "stop_price": new_stop, "target_price": old_target,
        "peak_price": peak, "trough_price": trough,
        "trailing_active": active, "favorable_excursion_r": favorable / risk,
        "stop_triggered": mark <= new_stop if side == "long" else mark >= new_stop,
        "target_triggered": mark >= old_target if side == "long" else mark <= old_target,
    }


class IntrabarQuote(BaseModel):
    timestamp: datetime
    bid: float = Field(gt=0)
    ask: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_quote(self):
        _aware(self.timestamp)
        if self.ask < self.bid:
            raise ValueError("ask must be greater than or equal to bid")
        return self


class ClosedCandle(BaseModel):
    timeframe: str = Field(pattern=r"^(M1|M5|M15|M30|H1|H4|D1)$")
    timestamp: datetime
    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_candle(self):
        _aware(self.timestamp)
        _validate_ohlc(self.model_dump())
        return self


@router.post("/{symbol}/quote")
async def trail_intrabar(symbol: str, request: IntrabarQuote):
    """Update trailing stops on every fresh quote; caller supplies the quote stream."""
    if _store is None:
        raise HTTPException(status_code=503, detail="Trailing engine is not configured")
    db = _store._connect()
    updated, triggered = [], []
    try:
        db.execute("BEGIN IMMEDIATE")
        rows = db.execute("SELECT * FROM paper_orders WHERE status='OPEN' AND symbol=? ORDER BY opened_at,order_id",
                          (symbol,)).fetchall()
        for row in rows:
            order = dict(row)
            mark = request.bid if order["side"] == "long" else request.ask
            state = db.execute("SELECT * FROM paper_trailing_state WHERE order_id=?",
                               (order["order_id"],)).fetchone()
            if state is None:
                state = {"peak_price": order["entry_price"], "trough_price": order["entry_price"],
                         "atr": abs(order["entry_price"] - order["stop_price"])}
                db.execute("INSERT INTO paper_trailing_state(order_id,peak_price,trough_price,atr,last_quote_time) VALUES(?,?,?,?,?)",
                           (order["order_id"], state["peak_price"], state["trough_price"], state["atr"], None))
            if state["last_quote_time"] and request.timestamp <= datetime.fromisoformat(state["last_quote_time"]):
                continue
            atr = float(state["atr"] or abs(order["entry_price"] - order["stop_price"]))
            levels = trailing_levels(order, state, mark, atr)
            db.execute("UPDATE paper_orders SET stop_price=?,target_price=? WHERE order_id=? AND status='OPEN'",
                       (levels["stop_price"], levels["target_price"], order["order_id"]))
            db.execute("""UPDATE paper_trailing_state SET peak_price=?,trough_price=?,last_quote_time=?
                          WHERE order_id=?""",
                       (levels["peak_price"], levels["trough_price"], request.timestamp.isoformat(), order["order_id"]))
            item = {"order_id": order["order_id"], "symbol": symbol, "mark_price": mark, **levels}
            updated.append(item)
            if levels["stop_triggered"] or levels["target_triggered"]:
                triggered.append({**item, "trigger": "trailing_stop" if levels["stop_triggered"] else "take_profit"})
        db.commit()
        closed = []
        # A fresh quote that crosses a protective level closes the paper position immediately.
        for event in triggered:
            order_id = event["order_id"]
            exit_price = event["mark_price"] if event["trigger"] == "trailing_stop" else event["target_price"]
            try:
                result = _store.close_order(order_id, exit_price)
                db2 = _store._connect()
                try:
                    db2.execute("UPDATE paper_orders SET close_reason=? WHERE order_id=?",
                                (event["trigger"], order_id))
                finally:
                    db2.close()
                closed.append({"order_id": order_id, "trigger": event["trigger"],
                               "exit_price": exit_price, "net_pnl": result["net_pnl"]})
            except ValueError:
                continue
        return {"updated": updated, "triggered": triggered, "closed": closed,
                "mode": "paper_only", "live_orders_sent": False}
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@router.post("/{symbol}/candle")
async def trail_closed_candle(symbol: str, request: ClosedCandle):
    """Use a completed candle to update ATR and extend TP only on confirmed continuation.
    New levels apply to subsequent prices/candles, avoiding same-candle look-ahead.
    """
    if _store is None:
        raise HTTPException(status_code=503, detail="Trailing engine is not configured")
    db = _store._connect()
    results = []
    try:
        db.execute("BEGIN IMMEDIATE")
        c = request.model_dump()
        o, h, l, close = _validate_ohlc(c)
        prior = db.execute("""SELECT * FROM paper_trailing_candles
                              WHERE symbol=? AND timeframe=? ORDER BY candle_time DESC LIMIT 1""",
                           (symbol, request.timeframe)).fetchone()
        if prior and request.timestamp <= datetime.fromisoformat(prior["candle_time"]):
            raise ValueError("stale or duplicate completed candle")
        tr = max(h-l, abs(h-float(prior["close"])) if prior else h-l,
                 abs(l-float(prior["close"])) if prior else h-l)
        db.execute("INSERT INTO paper_trailing_candles VALUES(?,?,?,?,?,?,?,?)",
                   (symbol, request.timeframe, request.timestamp.isoformat(), o, h, l, close))
        ranges = db.execute("""SELECT high,low,close FROM paper_trailing_candles
                               WHERE symbol=? AND timeframe=? ORDER BY candle_time DESC LIMIT 14""",
                            (symbol, request.timeframe)).fetchall()
        trs = []
        previous_close = None
        for bar in reversed(ranges):
            bh, bl, bc = float(bar["high"]), float(bar["low"]), float(bar["close"])
            trs.append(max(bh-bl, abs(bh-previous_close), abs(bl-previous_close)) if previous_close is not None else bh-bl)
            previous_close = bc
        atr = sum(trs) / len(trs)
        rows = db.execute("SELECT * FROM paper_orders WHERE status='OPEN' AND symbol=?", (symbol,)).fetchall()
        for row in rows:
            order = dict(row)
            state = db.execute("SELECT * FROM paper_trailing_state WHERE order_id=?", (order["order_id"],)).fetchone()
            if state is None:
                db.execute("INSERT INTO paper_trailing_state(order_id,peak_price,trough_price,atr,last_candle_time) VALUES(?,?,?,?,?)",
                           (order["order_id"], order["entry_price"], order["entry_price"], atr, None))
                extensions = 0
            else:
                extensions = int(state["target_extensions"])
            # Confirmed continuation requires a directional body and a close beyond the prior candle extreme.
            continuation = False
            if prior:
                continuation = ((order["side"] == "long" and close > o and close > float(prior["high"])) or
                                (order["side"] == "short" and close < o and close < float(prior["low"])))
            target = float(order["target_price"])
            if continuation and extensions < 3:
                risk = abs(float(order["entry_price"]) - float(order["stop_price"]))
                target = target + risk if order["side"] == "long" else target - risk
                extensions += 1
            db.execute("UPDATE paper_orders SET target_price=? WHERE order_id=?", (target, order["order_id"]))
            db.execute("""UPDATE paper_trailing_state SET atr=?,last_candle_time=?,target_extensions=?
                          WHERE order_id=?""", (atr, request.timestamp.isoformat(), extensions, order["order_id"]))
            results.append({"order_id": order["order_id"], "atr": atr, "target_price": target,
                            "target_extensions": extensions, "continuation_confirmed": continuation})
        db.commit()
        return {"symbol": symbol, "timeframe": request.timeframe, "updated": results,
                "levels_apply_from": "next quote/candle", "mode": "paper_only", "live_orders_sent": False}
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
