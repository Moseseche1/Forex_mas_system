"""Olympus FX API — research and paper-trading only; no broker orders."""
import logging
import hmac
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any
from dataclasses import asdict
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing import Literal
import os
from math import isfinite
from config.settings import settings
from core.risk import size_position
from core.backtest import run_backtest
from core.signals import ema_crossover, rsi
from services.market_data import market_data_service, MarketDataUnavailable
from agents.engine import analyze_market
from orchestration.engine import orchestrate_market
from paper.engine import PaperExecutionStore
from paper.daily_risk import DailyRiskLedger
from paper.trailing import router as trailing_router, configure_trailing_store

PAPER_MAX_DRAWDOWN = min(settings.MAX_DRAWDOWN, 0.03) if isfinite(settings.MAX_DRAWDOWN) and settings.MAX_DRAWDOWN > 0 else 0.03

logging.basicConfig(level=settings.LOG_LEVEL)
logger=logging.getLogger("olympus_fx")
AGENT_ROLES=["executive","market_intelligence","quantitative_research","market_regime","volatility","risk","portfolio"]

class Runtime:
    def __init__(self):
        self.running=False; self.started_at=None; self.cycles_completed=0; self.last_error=None
runtime=Runtime()
@asynccontextmanager
async def lifespan(app:FastAPI):
    logger.info("Olympus FX ready in paper-only mode")
    yield
    runtime.running=False
PAPER_DB_PATH = os.getenv("OLYMPUS_PAPER_DB", "data/olympus_paper.sqlite3")
paper_store = PaperExecutionStore(PAPER_DB_PATH)
daily_risk_ledger = DailyRiskLedger(PAPER_DB_PATH)
try:
    PAPER_DAILY_LOSS_LIMIT = float(os.getenv("OLYMPUS_DAILY_LOSS_LIMIT", "0.02"))
except ValueError:
    PAPER_DAILY_LOSS_LIMIT = None
if PAPER_DAILY_LOSS_LIMIT is not None and not 0 < PAPER_DAILY_LOSS_LIMIT <= 0.02:
    PAPER_DAILY_LOSS_LIMIT = None

app=FastAPI(title="Olympus FX",version="0.2.0",description="Research and paper-trading API. Live broker execution is disabled.",lifespan=lifespan)
configure_trailing_store(paper_store)
app.include_router(trailing_router)

@app.exception_handler(RequestValidationError)
async def safe_validation_error_handler(request: Request, exc: RequestValidationError):
    # Exclude raw input/context: invalid NaN/Infinity values are not JSON serializable.
    safe_errors = [
        {"loc": error.get("loc", []), "msg": error.get("msg", "Invalid input"), "type": error.get("type", "value_error")}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": safe_errors})

def _now(): return datetime.now(timezone.utc).isoformat()
def _require_admin(token):
    expected=settings.KILL_SWITCH_TOKEN
    if not expected or not token or not hmac.compare_digest(token,expected): raise HTTPException(status_code=401,detail="Valid X-Admin-Token required")

class RiskRequest(BaseModel):
    equity:float=Field(gt=0)
    risk_fraction:float=Field(gt=0,le=.01)
    entry_price:float=Field(gt=0)
    stop_price:float=Field(gt=0)
    tick_size:float=Field(gt=0)
    tick_value_per_lot:float=Field(gt=0)
    volume_min:float=Field(gt=0)
    volume_max:float=Field(gt=0)
    volume_step:float=Field(gt=0)
    estimated_cost_per_lot:float=Field(ge=0)

class Bar(BaseModel):
    open:float=Field(gt=0); high:float=Field(gt=0); low:float=Field(gt=0); close:float=Field(gt=0)
    @model_validator(mode="after")
    def validate_range(self):
        if self.high<max(self.open,self.close) or self.low>min(self.open,self.close) or self.high<self.low:
            raise ValueError("Invalid OHLC range")
        return self

class BacktestRequest(BaseModel):
    bars:list[Bar]=Field(min_length=3,max_length=100000)
    signals:list[int]=Field(min_length=3,max_length=100000)
    initial_equity:float=Field(default=1000,gt=0)
    risk_fraction:float=Field(default=.01,gt=0,le=.01)
    stop_distance:float=Field(default=.002,gt=0)
    reward_risk:float=Field(default=2,gt=0)
    tick_size:float=Field(default=.0001,gt=0)
    tick_value_per_lot:float=Field(default=10,gt=0)
    volume_min:float=Field(default=.01,gt=0)
    volume_max:float=Field(default=100,gt=0)
    volume_step:float=Field(default=.01,gt=0)
    spread:float=Field(default=.0001,ge=0)
    slippage:float=Field(default=.00002,ge=0)
    commission_per_lot:float=Field(default=7,ge=0)
    @model_validator(mode="after")
    def validate_lengths_and_signals(self):
        if len(self.bars)!=len(self.signals): raise ValueError("bars and signals must have equal lengths")
        if any(s not in (-1,0,1) for s in self.signals): raise ValueError("signals must be -1, 0, or 1")
        return self

class SignalRequest(BaseModel):
    closes:list[float]=Field(min_length=2,max_length=100000)
    fast:int=Field(default=12,ge=1)
    slow:int=Field(default=26,ge=2)
    @model_validator(mode="after")
    def periods(self):
        if self.fast>=self.slow: raise ValueError("fast must be less than slow")
        return self

@app.get("/")
async def root()->dict[str,Any]:
    return {"name":"Olympus FX","status":"running" if runtime.running else "stopped","mode":"paper","live_trading_enabled":False,"timestamp":_now()}
@app.get("/health")
@app.get("/system/health")
async def health(): return {"status":"ok","api":"healthy","timestamp":_now()}
@app.get("/status")
async def status():
    return {"system_running":runtime.running,"trading_mode":"paper","live_trading_enabled":False,
      "total_agents":len(AGENT_ROLES),"active_agents":0,"configured_agents":len(AGENT_ROLES),"execution_workers_active":False,
      "agents":[{"agent_id":i,"role":role,"active":False,"state":"on_demand_research_only","orders_submitted":0} for i,role in enumerate(AGENT_ROLES)],
      "cycles_completed":runtime.cycles_completed,"started_at":runtime.started_at,"last_error":runtime.last_error,"timestamp":_now()}
@app.get("/agent/{agent_id}")
async def get_agent(agent_id:int):
    if agent_id<0 or agent_id>=len(AGENT_ROLES): raise HTTPException(status_code=404,detail="Agent not found")
    return {"agent_id":agent_id,"strategy":AGENT_ROLES[agent_id],"active":False,"state":"on_demand_research_only","orders_submitted":0}
@app.post("/start")
async def start_system():
    runtime.running=True; runtime.started_at=runtime.started_at or _now()
    return {"status":"research_runtime_enabled","mode":"paper","agents_started":False,"live_trading_enabled":False}
@app.post("/stop")
async def stop_system():
    runtime.running=False
    return {"status":"stopped"}
@app.post("/kill")
async def emergency_stop(x_admin_token:str|None=Header(default=None)):
    _require_admin(x_admin_token); runtime.running=False
    logger.critical("Emergency stop activated")
    return {"status":"emergency_stop","live_trading_enabled":False}
@app.post("/risk/position-size")
async def risk_position_size(request:RiskRequest):
    try: return asdict(size_position(**request.model_dump()))
    except ValueError as exc: raise HTTPException(status_code=422,detail=str(exc))
@app.post("/backtest")
async def backtest(request:BacktestRequest):
    try:
        payload=request.model_dump()
        bars=payload.pop("bars")
        signals=payload.pop("signals")
        return run_backtest(bars,signals,**payload)
    except ValueError as exc: raise HTTPException(status_code=422,detail=str(exc))
@app.post("/signals/ema-crossover")
async def ema_signal(request:SignalRequest):
    try: return {"signals":ema_crossover(request.closes,request.fast,request.slow),"rsi_14":rsi(request.closes,14),"live_orders_sent":False}
    except ValueError as exc: raise HTTPException(status_code=422,detail=str(exc))
class AgentAnalysisRequest(BaseModel):
    closes:list[float]=Field(min_length=30,max_length=100000)
    risk_fraction:float=Field(default=.01,gt=0,le=.01)
    current_drawdown:float=Field(default=0,ge=0,lt=1)
    max_bar_volatility:float=Field(default=.01,gt=0)

@app.post("/agents/analyze")
async def analyze_agents(request:AgentAnalysisRequest):
    try: return analyze_market(**request.model_dump())
    except ValueError as exc: raise HTTPException(status_code=422,detail=str(exc))

class OrchestrationRequest(BaseModel):
    closes:list[float]=Field(min_length=30,max_length=100000)
    data_as_of:datetime
    risk_fraction:float=Field(default=.01,gt=0,le=.01)
    current_drawdown:float=Field(default=0,ge=0,lt=1)
    max_bar_volatility:float=Field(default=.01,gt=0)

    @model_validator(mode="after")
    def require_timezone(self):
        if self.data_as_of.tzinfo is None or self.data_as_of.utcoffset() is None:
            raise ValueError("data_as_of must include a timezone")
        return self

@app.post("/agents/orchestrate")
async def orchestrate_agents(request:OrchestrationRequest):
    try:
        return orchestrate_market(
            **request.model_dump(),
            max_drawdown=settings.MAX_DRAWDOWN,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422,detail=str(exc))


class DailyRiskMarkRequest(BaseModel):
    broker_server_time: datetime
    equity: float = Field(gt=0)

    @model_validator(mode="after")
    def require_broker_timezone(self):
        if self.broker_server_time.tzinfo is None or self.broker_server_time.utcoffset() is None:
            raise ValueError("broker_server_time must include the broker server timezone offset")
        return self


class PaperQuote(BaseModel):
    bid: float = Field(gt=0)
    ask: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_quote(self):
        if self.ask < self.bid:
            raise ValueError("ask must be greater than or equal to bid")
        return self


class PaperMarkToMarketRequest(BaseModel):
    broker_server_time: datetime
    quotes: dict[str, PaperQuote] = Field(min_length=1)

    @model_validator(mode="after")
    def require_timezone(self):
        if self.broker_server_time.tzinfo is None or self.broker_server_time.utcoffset() is None:
            raise ValueError("broker_server_time must include the broker server timezone offset")
        return self


class CandleProcessRequest(BaseModel):
    timeframe: str = Field(min_length=2, max_length=5, pattern=r"^(M1|M5|M15|M30|H1|H4|D1)$")
    candle_time: datetime
    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_candle(self):
        if self.candle_time.tzinfo is None or self.candle_time.utcoffset() is None:
            raise ValueError("candle_time must include a timezone")
        if self.high < max(self.open, self.close) or self.low > min(self.open, self.close) or self.high < self.low:
            raise ValueError("Invalid OHLC range")
        return self


class PaperOrderRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    idempotency_key: str = Field(min_length=8, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")
    broker_server_time: datetime
    quotes: dict[str, PaperQuote] = Field(default_factory=dict)
    symbol: str = Field(min_length=3, max_length=20, pattern=r"^[A-Za-z0-9._-]+$")
    side: Literal["long", "short"]
    initial_equity: float = Field(default=1000, gt=0)
    risk_fraction: float = Field(default=0.01, gt=0, le=0.01)
    entry_price: float = Field(gt=0)
    stop_price: float = Field(gt=0)
    target_price: float = Field(gt=0)
    tick_size: float = Field(gt=0)
    tick_value_per_lot: float = Field(gt=0)
    volume_min: float = Field(default=0.01, gt=0)
    volume_max: float = Field(default=100, gt=0)
    volume_step: float = Field(default=0.01, gt=0)
    estimated_cost_per_lot: float = Field(default=0, ge=0)
    max_drawdown: float = Field(default=PAPER_MAX_DRAWDOWN, gt=0, le=PAPER_MAX_DRAWDOWN)
    max_portfolio_risk_fraction: float = Field(default=0.03, gt=0, le=0.03)
    max_open_positions: int = Field(default=5, ge=1, le=5)

    @model_validator(mode="after")
    def validate_levels(self):
        if self.broker_server_time.tzinfo is None or self.broker_server_time.utcoffset() is None:
            raise ValueError("broker_server_time must include the broker server timezone offset")
        if self.volume_max < self.volume_min:
            raise ValueError("volume_max must be at least volume_min")
        if self.side == "long" and not (self.stop_price < self.entry_price < self.target_price):
            raise ValueError("long orders require stop < entry < target")
        if self.side == "short" and not (self.target_price < self.entry_price < self.stop_price):
            raise ValueError("short orders require target < entry < stop")
        return self


class PaperCloseRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    exit_price: float = Field(gt=0)
    broker_server_time: datetime
    quotes: dict[str, PaperQuote] = Field(default_factory=dict)


@app.post("/paper/risk/daily/mark-to-market")
async def mark_paper_to_market(request: PaperMarkToMarketRequest):
    if PAPER_DAILY_LOSS_LIMIT is None:
        raise HTTPException(status_code=503, detail="Daily loss policy is not configured.")
    try:
        quotes = {symbol: quote.model_dump() for symbol, quote in request.quotes.items()}
        valuation = paper_store.mark_to_market(quotes)
        risk = daily_risk_ledger.mark_equity(request.broker_server_time, valuation["equity_including_unrealized"], PAPER_DAILY_LOSS_LIMIT)
        return {"valuation": valuation, "daily_risk": risk}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/paper/risk/daily/mark")
async def mark_daily_risk(request: DailyRiskMarkRequest):
    if PAPER_DAILY_LOSS_LIMIT is None:
        raise HTTPException(status_code=503, detail="Daily loss policy is not configured. Set OLYMPUS_DAILY_LOSS_LIMIT explicitly (maximum 0.02) before paper entries.")
    try:
        return daily_risk_ledger.mark_equity(request.broker_server_time, request.equity, PAPER_DAILY_LOSS_LIMIT)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/paper/risk/daily")
async def daily_risk_status(broker_server_time: datetime):
    if PAPER_DAILY_LOSS_LIMIT is None:
        raise HTTPException(status_code=503, detail="Daily loss policy is not configured.")
    try:
        return daily_risk_ledger.status(broker_server_time, PAPER_DAILY_LOSS_LIMIT)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/paper/candles/{symbol}/process")
async def process_paper_candle(symbol: str, request: CandleProcessRequest):
    try:
        candle = {key: getattr(request, key) for key in ("open", "high", "low", "close")}
        result = paper_store.process_candle(symbol, request.timeframe, request.candle_time.isoformat(), candle)
        if not result.get("duplicate_candle") and result.get("closed_orders") and PAPER_DAILY_LOSS_LIMIT is not None:
            try:
                result["daily_risk"] = daily_risk_ledger.mark_equity(request.candle_time, result["account"]["equity"], PAPER_DAILY_LOSS_LIMIT)
            except ValueError as exc:
                result["daily_risk_warning"] = str(exc)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/paper/account")
async def paper_account(initial_equity: float | None = None):
    try:
        return paper_store.account_snapshot(initial_equity)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/paper/orders")
async def paper_orders(limit: int = 100):
    try:
        return {"orders": paper_store.list_orders(limit), "live_orders_sent": False}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/paper/orders")
async def create_paper_order(request: PaperOrderRequest):
    try:
        if PAPER_DAILY_LOSS_LIMIT is None:
            raise HTTPException(status_code=503, detail="Daily loss policy is not configured; new paper entries are fail-closed.")
        payload = request.model_dump(exclude={"broker_server_time", "quotes"})
        # A network retry of an accepted order must replay the original result
        # before a repeated broker timestamp is rejected as stale.
        replay = paper_store.find_idempotent_replay(payload)
        if replay is not None:
            return replay
        paper_store.account_snapshot(request.initial_equity)
        quotes = {symbol: quote.model_dump() for symbol, quote in request.quotes.items()}
        valuation = paper_store.mark_to_market(quotes)
        daily_risk_ledger.mark_equity(request.broker_server_time, valuation["equity_including_unrealized"], PAPER_DAILY_LOSS_LIMIT)
        daily_risk_ledger.assert_entry_allowed(request.broker_server_time, PAPER_DAILY_LOSS_LIMIT)
        return paper_store.place_order(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/paper/orders/{order_id}/close")
async def close_paper_order(order_id: str, request: PaperCloseRequest):
    try:
        if request.broker_server_time.tzinfo is None or request.broker_server_time.utcoffset() is None:
            raise HTTPException(status_code=422, detail="broker_server_time must include the broker server timezone offset")
        result = paper_store.close_order(order_id, exit_price=request.exit_price)
        if PAPER_DAILY_LOSS_LIMIT is not None:
            try:
                quotes = {symbol: quote.model_dump() for symbol, quote in request.quotes.items()}
                valuation = paper_store.mark_to_market(quotes)
                result["daily_risk"] = daily_risk_ledger.mark_equity(request.broker_server_time, result["account"]["equity"] + valuation["unrealized_pnl"], PAPER_DAILY_LOSS_LIMIT)
            except ValueError as exc:
                result["daily_risk_warning"] = str(exc)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

class HistoricalBacktestRequest(BaseModel):
    symbol: str = Field(default="EURUSD", min_length=6, max_length=6, pattern=r"^[A-Za-z]{6}$")
    granularity: Literal["M1", "M5", "M15", "M30", "H1", "H4", "D"] = "H1"
    count: int = Field(default=1000, ge=30, le=5000)
    fast: int = Field(default=12, ge=1)
    slow: int = Field(default=26, ge=2)
    initial_equity: float = Field(default=1000, gt=0)
    risk_fraction: float = Field(default=0.01, gt=0, le=0.01)
    stop_distance: float = Field(default=0.002, gt=0)
    reward_risk: float = Field(default=2, gt=0)
    tick_size: float = Field(default=0.0001, gt=0)
    tick_value_per_lot: float = Field(default=10, gt=0)
    volume_min: float = Field(default=0.01, gt=0)
    volume_max: float = Field(default=100, gt=0)
    volume_step: float = Field(default=0.01, gt=0)
    spread: float = Field(default=0.0001, ge=0)
    slippage: float = Field(default=0.00002, ge=0)
    commission_per_lot: float = Field(default=7, ge=0)

    @model_validator(mode="after")
    def validate_periods(self):
        if self.fast >= self.slow or self.count < self.slow:
            raise ValueError("Require fast < slow and count >= slow")
        return self


@app.post("/backtest/historical")
async def historical_backtest(request: HistoricalBacktestRequest):
    try:
        candles = await market_data_service.get_historical_data(
            request.symbol, request.granularity, request.count
        )
        bars = [{key: candle[key] for key in ("open", "high", "low", "close")} for candle in candles]
        signals = ema_crossover([bar["close"] for bar in bars], request.fast, request.slow)
        params = request.model_dump(exclude={"symbol", "granularity", "count", "fast", "slow"})
        result = run_backtest(bars, signals, **params)
        return {
            "symbol": request.symbol.upper(), "granularity": request.granularity,
            "bars_received": len(bars), "first_candle": candles[0]["timestamp"],
            "last_candle": candles[-1]["timestamp"], "source": "oanda",
            "strategy": {"name": "EMA crossover", "fast": request.fast, "slow": request.slow},
            "backtest": result, "live_orders_sent": False,
        }
    except MarketDataUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        logger.exception("Historical backtest failed")
        raise HTTPException(status_code=502, detail="Historical data provider unavailable")


@app.get("/market/status")
async def market_status():
    return market_data_service.get_service_status()
@app.get("/market/quote/{symbol}")
async def market_quote(symbol:str):
    try: return await market_data_service.get_real_time_data(symbol)
    except MarketDataUnavailable as exc: raise HTTPException(status_code=503,detail=str(exc))
    except ValueError as exc: raise HTTPException(status_code=422,detail=str(exc))
    except Exception as exc:
        logger.exception("Market data provider request failed")
        raise HTTPException(status_code=502,detail="Market data provider unavailable")
@app.get("/market/candles/{symbol}")
async def market_candles(symbol:str,granularity:str="M5",count:int=500):
    try: return {"candles":await market_data_service.get_historical_data(symbol,granularity,count),"source":"oanda","read_only":True}
    except MarketDataUnavailable as exc: raise HTTPException(status_code=503,detail=str(exc))
    except ValueError as exc: raise HTTPException(status_code=422,detail=str(exc))
    except Exception:
        logger.exception("Historical market data request failed")
        raise HTTPException(status_code=502,detail="Market data provider unavailable")
@app.get("/dashboard",response_class=HTMLResponse)
async def dashboard():
    return """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Olympus FX</title><style>body{font:16px system-ui;background:#0b1220;color:#e7edf7;margin:0;padding:32px}main{max-width:900px;margin:auto}section{background:#172338;padding:24px;border-radius:16px}.pill{display:inline-block;padding:6px 12px;border-radius:20px;background:#244b43}a{color:#9cc7ff}</style></head><body><main><h1>OLYMPUS FX</h1><p>Multi-agent forex research platform</p><section><span class="pill">PAPER MODE ONLY</span><h2>Execution safeguard</h2><p>Live broker order submission is disabled. No trades are sent from this service.</p><p><a href="/health">Health</a> · <a href="/status">Status</a> · <a href="/docs">API docs</a></p></section></main></body></html>"""