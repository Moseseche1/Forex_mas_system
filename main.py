"""Olympus FX API — research and paper-trading only; no broker orders."""
import logging
import hmac
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any
from dataclasses import asdict
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, model_validator
from config.settings import settings, validate_runtime_config
from core.risk import size_position
from core.backtest import run_backtest
from core.signals import ema_crossover, rsi
from services.market_data import market_data_service, MarketDataUnavailable
from services.mt5_portfolio import portfolio_provider, MT5Unavailable
portfolio_provider.db_path=settings.OLYMPUS_PORTFOLIO_DB
from agents.engine import analyze_market
from integrations.model_router import route_analysis
from core.safety_gates import evaluate_safety_gates
from core.risk_controls import evaluate_risk_controls
from core.replay import run_historical_replay
from agents.registry import get_agent_registry
from core.market_quality import assess_candle_freshness
from services.audit_store import append_event, recent_events, recall, verify_chain
from orchestration.supervisor import supervisor

from core.paper_ledger import PaperLedger
from orchestration.paper_cycle import PaperCycleRunner
from services.mt5_market_data import MT5MarketDataProvider
from services.mt5_instrument_intelligence import MT5InstrumentIntelligence

logging.basicConfig(level=settings.LOG_LEVEL)
logger=logging.getLogger("olympus_fx")
AGENT_ROLES=["executive","market_intelligence","quantitative_research","market_regime","volatility","risk","portfolio"]

class Runtime:
    def __init__(self):
        self.running=False; self.started_at=None; self.cycles_completed=0; self.last_error=None
        self.kill_switch_active=False
runtime=Runtime()
paper_ledger=PaperLedger(settings.PAPER_LEDGER_PATH)
paper_cycle_runner=PaperCycleRunner(
    database_path=settings.PAPER_LEDGER_PATH,
    market_data=MT5MarketDataProvider(),
    instrument_provider=MT5InstrumentIntelligence(),
    portfolio_provider=portfolio_provider,
    supervisor=supervisor,
    kill_switch=lambda: runtime.kill_switch_active or supervisor.paused,
    max_per_trade_risk=settings.RISK_PER_TRADE,
    risk_limits={"max_daily_drawdown": settings.MAX_DAILY_DRAWDOWN,
                 "max_weekly_drawdown": settings.MAX_WEEKLY_DRAWDOWN,
                 "max_open_risk": settings.MAX_OPEN_RISK,
                 "max_spread_pips": settings.MAX_SPREAD_PIPS},
)
@asynccontextmanager
async def lifespan(app:FastAPI):
    config_report = validate_runtime_config()
    if not config_report["valid"]:
        raise RuntimeError("Unsafe Olympus configuration: " + "; ".join(config_report["errors"]))
    logger.info("Olympus FX ready in paper-only mode; config warnings=%s", config_report["warnings"])
    yield
    runtime.running=False
app=FastAPI(title="Olympus FX",version="0.2.0",description="Research and paper-trading API. Live broker execution is disabled.",lifespan=lifespan)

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
    return {"system_running":runtime.running,"supervisor_paused":supervisor.paused,"kill_switch_active":runtime.kill_switch_active,"cycles_completed":supervisor.cycles_completed,"trading_mode":"paper","live_trading_enabled":False,
      "total_agents":len(AGENT_ROLES),"active_agents":0,"configured_agents":len(AGENT_ROLES),"execution_workers_active":False,
      "agents":[{"agent_id":i,"role":role,"active":False,"state":"on_demand_research_only","orders_submitted":0} for i,role in enumerate(AGENT_ROLES)],
      "cycles_completed":runtime.cycles_completed,"started_at":runtime.started_at,"last_error":runtime.last_error,"timestamp":_now()}
@app.get("/agent/{agent_id}")
async def get_agent(agent_id:int):
    if agent_id<0 or agent_id>=len(AGENT_ROLES): raise HTTPException(status_code=404,detail="Agent not found")
    return {"agent_id":agent_id,"strategy":AGENT_ROLES[agent_id],"active":False,"state":"on_demand_research_only","orders_submitted":0}
@app.post("/start")
async def start_system():
    if runtime.kill_switch_active:
        raise HTTPException(status_code=423,detail="Emergency kill switch is active; authenticated reset is required")
    runtime.running=True; runtime.started_at=runtime.started_at or _now()
    return {"status":"research_runtime_enabled","mode":"paper","agents_started":False,"live_trading_enabled":False}
@app.post("/stop")
async def stop_system():
    runtime.running=False
    return {"status":"stopped"}
@app.post("/kill")
async def emergency_stop(x_admin_token:str|None=Header(default=None)):
    _require_admin(x_admin_token); runtime.running=False; runtime.kill_switch_active=True
    supervisor.pause("emergency_kill_switch")
    logger.critical("Emergency stop activated")
    return {"status":"emergency_stop","live_trading_enabled":False}
@app.post("/kill/reset")
async def reset_emergency_stop(x_admin_token:str|None=Header(default=None)):
    _require_admin(x_admin_token)
    runtime.kill_switch_active=False
    supervisor.resume("authenticated_kill_switch_reset")
    append_event("kill_switch.reset",{"actor":"authenticated_operator","live_execution_enabled":False},"kill-switch")
    return {"kill_switch_active":False,"live_execution_enabled":False,"note":"Research mode only; this does not enable broker execution"}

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

@app.get("/agents/registry")
async def agents_registry():
    return get_agent_registry()

class RiskEvaluationRequest(BaseModel):
    risk_fraction:float=Field(gt=0,le=.01)
    daily_drawdown:float|None=Field(default=None,ge=0,lt=1)
    weekly_drawdown:float|None=Field(default=None,ge=0,lt=1)
    open_risk_fraction:float|None=Field(default=None,ge=0,lt=1)
    spread_pips:float=Field(ge=0)
    market_feed_fresh:bool
    kill_switch_active:bool

@app.post("/risk/evaluate")
async def risk_evaluate(request:RiskEvaluationRequest):
    return evaluate_risk_controls(request.model_dump(),
        max_daily_drawdown=settings.MAX_DAILY_DRAWDOWN,
        max_weekly_drawdown=settings.MAX_WEEKLY_DRAWDOWN,
        max_open_risk=settings.MAX_OPEN_RISK,
        max_spread_pips=settings.MAX_SPREAD_PIPS)

class ReplayBar(BaseModel):
    timestamp:datetime
    open:float=Field(gt=0); high:float=Field(gt=0); low:float=Field(gt=0); close:float=Field(gt=0)
    @model_validator(mode="after")
    def validate_ohlc(self):
        if self.timestamp.tzinfo is None:
            raise ValueError("Replay timestamps must include a timezone")
        if self.high<max(self.open,self.close) or self.low>min(self.open,self.close) or self.high<self.low:
            raise ValueError("Invalid OHLC range")
        return self

class ReplayRequest(BaseModel):
    bars:list[ReplayBar]=Field(min_length=30,max_length=100000)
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

@app.post("/replay")
async def historical_replay(request:ReplayRequest):
    try:
        payload=request.model_dump()
        bars=payload.pop("bars")
        return run_historical_replay(bars,**payload)
    except ValueError as exc:
        raise HTTPException(status_code=422,detail=str(exc))

@app.post("/jarvis/command")
async def jarvis_command(request:dict[str,str]):
    command=(request.get("command") or "").strip()
    if not command or len(command)>200:
        raise HTTPException(status_code=422,detail="Provide a command of 1–200 characters")
    normalized=command.lower().strip()
    if normalized in {"help","commands","what can you do"}:
        return {"intent":"help","supported_commands":["status","help","analyze EURUSD M5"],"execution_authority":False}
    if normalized in {"status","system status","olympus status"}:
        return {"intent":"status","system":await status(),"execution_authority":False}
    import re
    match=re.fullmatch(r"(?:analyze|analyse)\s+([a-zA-Z]{6})(?:\s+(?:on\s+)?(M1|M5|M15|M30|H1|H4|D))?",command,re.I)
    if match:
        result=await operator_analyze(OperatorAnalysisRequest(symbol=match.group(1).upper(),granularity=(match.group(2) or "M5").upper()))
        return {"intent":"market_analysis","result":result,"execution_authority":False}
    raise HTTPException(status_code=422,detail="Command not recognized. Try: status, help, or analyze EURUSD M5")

@app.get("/command-center",response_class=HTMLResponse)
async def command_center():
    return """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Olympus Command Centre</title><style>
body{font:16px system-ui;background:#09111f;color:#e8eef8;margin:0;padding:22px}main{max-width:1000px;margin:auto}header,section{background:#142238;border:1px solid #263b59;border-radius:14px;padding:18px;margin:12px 0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}.metric{background:#0b1729;padding:14px;border-radius:10px}small,.muted{color:#aab9ce}button,input{font:inherit;padding:11px;border-radius:8px;border:1px solid #38506f;background:#0b1729;color:#fff}button{cursor:pointer;background:#234d70}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#07101d;padding:12px;border-radius:9px}</style></head><body><main><header><h1>OLYMPUS / COMMAND CENTRE</h1><p>SUPERVISED RESEARCH · PAPER MODE · LIVE EXECUTION DISABLED</p><button id="refresh">Refresh system</button> <a href="/operator">Jarvis market console</a></header>
<section><h2>System health</h2><div class="grid"><div class="metric">API status <h3 id="health">Loading</h3></div><div class="metric">Supervisor <h3 id="paused">Loading</h3></div><div class="metric">Research cycles <h3 id="cycles">—</h3></div><div class="metric">Live orders <h3>0</h3></div></div></section>
<section><h2>Agent registry</h2><pre id="agents">Loading…</pre></section><section><h2>Jarvis command</h2><p class="muted">Supported: status, help, analyze EURUSD M5</p><input id="command" placeholder="Enter a research command" style="width:min(70%,500px)"><button id="send">Run command</button><pre id="output">No command sent.</pre></section>
<script>
async function refresh(){try{const [s,h,a]=await Promise.all([fetch('/status').then(r=>r.json()),fetch('/health').then(r=>r.json()),fetch('/agents/registry').then(r=>r.json())]);document.getElementById('health').textContent=h.status;document.getElementById('paused').textContent=s.supervisor_paused?'PAUSED':'READY';document.getElementById('cycles').textContent=s.cycles_completed;document.getElementById('agents').textContent=JSON.stringify(a,null,2);}catch(e){document.getElementById('health').textContent='Unavailable';}}
document.getElementById('refresh').onclick=refresh;document.getElementById('send').onclick=async()=>{const command=document.getElementById('command').value;const out=document.getElementById('output');out.textContent='Working…';try{const r=await fetch('/jarvis/command',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({command})});const d=await r.json();if(!r.ok)throw new Error(d.detail||'Command failed');out.textContent=JSON.stringify(d,null,2);}catch(e){out.textContent=String(e);}};refresh();
</script></main></body></html>"""

@app.get("/portfolio/status")
async def portfolio_status(x_admin_token:str|None=Header(default=None)):
    _require_admin(x_admin_token)
    enabled=bool(settings.MT5_READ_ONLY_ENABLED)
    return {**portfolio_provider.status(),"enabled":enabled,"connection":"enabled_but_not_checked" if enabled else "disabled_by_configuration","live_execution_enabled":False,"orders_submitted":0}

@app.get("/portfolio/snapshot")
async def portfolio_snapshot(x_admin_token:str|None=Header(default=None)):
    _require_admin(x_admin_token)
    if not settings.MT5_READ_ONLY_ENABLED:
        raise HTTPException(status_code=503,detail="MT5 read-only adapter is disabled; enable it on the local Windows workstation")
    try:
        result=portfolio_provider.snapshot()
        append_event("portfolio.snapshot",{"provider":result["provider"],"source_timestamp":result["source_timestamp"],"equity":result["account"]["equity"],"balance":result["account"]["balance"],"open_positions_count":result["open_positions_count"],"position_risk_complete":result["position_risk_complete"],"portfolio_evidence_verified":False},"mt5-portfolio")
        return result
    except MT5Unavailable as exc:
        raise HTTPException(status_code=503,detail=str(exc))
    except Exception:
        logger.exception("Read-only MT5 portfolio snapshot failed")
        raise HTTPException(status_code=502,detail="MT5 portfolio snapshot unavailable")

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

class OperatorAnalysisRequest(BaseModel):
    symbol:str=Field(default="EURUSD",min_length=6,max_length=6)
    granularity:str=Field(default="M5")
    count:int=Field(default=300,ge=30,le=1000)

    @model_validator(mode="after")
    def validate_market_request(self):
        if self.granularity not in {"M1","M5","M15","M30","H1","H4","D"}:
            raise ValueError("Unsupported candle granularity")
        if not self.symbol.isalpha():
            raise ValueError("Symbol must be a six-letter FX pair")
        return self

@app.post("/safety/release-evaluation")
async def safety_release_evaluation(evidence:dict[str,Any]):
    return evaluate_safety_gates(evidence)

@app.post("/intelligence/route")
async def intelligence_route(payload:dict[str,Any]):
    try:
        return await route_analysis(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422,detail=str(exc))

@app.post("/operator/analyze")
async def operator_analyze(request:OperatorAnalysisRequest):
    try:
        candles=await market_data_service.get_historical_data(
            request.symbol,request.granularity,request.count
        )
        quality=assess_candle_freshness(candles,request.granularity)
        if not quality["fresh"]:
            return {"symbol":request.symbol.upper(),"timeframe":request.granularity,
                "decision":"no_trade","reason":"stale_or_unverified_market_data",
                "market_data_quality":quality,"mode":"research_only","live_orders_sent":False}
        closes=[bar["close"] for bar in candles]
        deterministic=analyze_market(closes,risk_fraction=.01)
        snapshot={
            "symbol":request.symbol.upper(),
            "timeframe":request.granularity,
            "candles":candles[-60:],
            "deterministic_research":deterministic,
            "data_source":"OANDA",
            "market_data_fresh":quality["fresh"],"market_data_quality":quality,
            "read_only":True
        }
        models=await route_analysis(snapshot)
        return {
            "symbol":request.symbol.upper(),
            "timeframe":request.granularity,
            "bars_received":len(candles),
            "deterministic_research":deterministic,
            "model_consensus":models,
            "mode":"research_only",
            "live_orders_sent":False
        }
    except MarketDataUnavailable as exc:
        raise HTTPException(status_code=503,detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422,detail=str(exc))
    except Exception:
        logger.exception("Operator analysis failed")
        raise HTTPException(status_code=502,detail="Analysis service unavailable")

@app.get("/operator",response_class=HTMLResponse)
async def operator_console():
    return """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Olympus Jarvis Console</title>
<style>
:root{color-scheme:dark}body{font:16px system-ui;background:#09111f;color:#e8eef8;margin:0;padding:22px}
main{max-width:850px;margin:auto}section{background:#142238;border:1px solid #263b59;border-radius:16px;padding:20px;margin:14px 0}
h1{letter-spacing:.08em}input,select,button{font:inherit;padding:11px;border-radius:9px;border:1px solid #38506f;background:#0b1729;color:#fff}
button{cursor:pointer;background:#234d70}button:disabled{opacity:.5}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#07101d;padding:14px;border-radius:10px}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}.status{color:#8bd5b0}.hint{color:#aab9ce;font-size:.9rem}
</style></head><body><main>
<h1>OLYMPUS / JARVIS</h1><p class="status">RESEARCH MODE · BROKER ORDERS DISABLED</p>
<section><h2>Voice + text command console</h2>
<p class="hint">Enter a six-letter FX pair or use voice input. Example: “Analyze EURUSD on M5”. Browser speech recognition availability varies.</p>
<div class="row"><input id="symbol" value="EURUSD" maxlength="6" aria-label="FX symbol">
<select id="tf"><option>M5</option><option>M15</option><option>M30</option><option>H1</option><option>H4</option><option>D</option></select>
<button id="voice">🎙 Voice input</button><button id="run">Analyze market</button></div>
<p id="message" class="hint">Ready. Voice is converted to text; confirm the symbol and timeframe before analysis.</p>
</section>
<section><h2>Analysis output</h2><pre id="output">No analysis requested.</pre></section>
<section><p class="hint">Voice recognition runs in your browser. No voice recording is uploaded by this page. Market analysis uses configured read-only OANDA data and optional model-provider API keys.</p><a href="/status">System status</a> · <a href="/docs">API documentation</a> · <a href="/dashboard">Basic dashboard</a></section>
</main><script>
const msg=document.getElementById('message'), out=document.getElementById('output');
document.getElementById('voice').onclick=()=>{
 const SR=window.SpeechRecognition||window.webkitSpeechRecognition;
 if(!SR){msg.textContent='Speech recognition is not supported in this browser. Use the text fields.';return;}
 const rec=new SR();rec.lang='en-US';rec.interimResults=false;rec.maxAlternatives=1;
 msg.textContent='Listening…';rec.onresult=e=>{
   const words=e.results[0][0].transcript.toUpperCase();
   const pair=words.match(/\\b[A-Z]{6}\b/);const tf=words.match(/\\b(M1|M5|M15|M30|H1|H4|D1|D)\b/);
   if(pair)document.getElementById('symbol').value=pair[0];
   if(tf)document.getElementById('tf').value=tf[0]==='D1'?'D':tf[0];
   msg.textContent='Recognized: '+words+'. Check the fields, then press Analyze market.';
 };
 rec.onerror=()=>msg.textContent='Voice input failed. Please use text input.';
 rec.start();
};
document.getElementById('run').onclick=async()=>{
 const symbol=document.getElementById('symbol').value.trim().toUpperCase();
 const granularity=document.getElementById('tf').value;
 if(!/^[A-Z]{6}$/.test(symbol)){msg.textContent='Enter a valid six-letter FX pair.';return;}
 msg.textContent='Fetching read-only candles and requesting research consensus…';out.textContent='Working…';
 try{
  const response=await fetch('/operator/analyze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({symbol,granularity,count:300})});
  const data=await response.json();if(!response.ok)throw new Error(data.detail||'Analysis failed');
  out.textContent=JSON.stringify(data,null,2);msg.textContent='Analysis complete. This system did not submit any broker orders.';
  if('speechSynthesis'in window){const d=data.model_consensus?.decision||'no trade';speechSynthesis.cancel();speechSynthesis.speak(new SpeechSynthesisUtterance('Olympus analysis complete. Model consensus: '+d+'. No trades were placed.'));}
 }catch(e){out.textContent=String(e);msg.textContent='Analysis unavailable. Check provider configuration and market data.';}
};
</script></body></html>"""

class PaperOrderRequest(BaseModel):
    symbol: str = Field(min_length=6, max_length=6, pattern=r"^[A-Za-z]{6}$")
    side: str
    equity: float = Field(gt=0)
    day_start_equity: float = Field(gt=0)
    risk_fraction: float = Field(gt=0, le=.01)
    entry_price: float = Field(gt=0)
    stop_price: float = Field(gt=0)
    target_price: float | None = Field(default=None, gt=0)
    tick_size: float = Field(gt=0)
    tick_value_per_lot: float = Field(gt=0)
    volume_min: float = Field(gt=0)
    volume_max: float = Field(gt=0)
    volume_step: float = Field(gt=0)
    estimated_cost_per_lot: float = Field(ge=0)
    commission_per_lot: float = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_direction(self):
        if self.side not in ("long", "short"):
            raise ValueError("side must be long or short")
        if self.side == "long" and self.stop_price >= self.entry_price:
            raise ValueError("Long stop must be below entry")
        if self.side == "short" and self.stop_price <= self.entry_price:
            raise ValueError("Short stop must be above entry")
        if self.target_price is not None:
            if self.side == "long" and self.target_price <= self.entry_price:
                raise ValueError("Long target must be above entry")
            if self.side == "short" and self.target_price >= self.entry_price:
                raise ValueError("Short target must be below entry")
        return self

class PaperCloseRequest(BaseModel):
    exit_price: float = Field(gt=0)

class PaperMarksRequest(BaseModel):
    marks: dict[str, float] = Field(min_length=1, max_length=100)
    @model_validator(mode="after")
    def validate_marks(self):
        if any(price <= 0 for price in self.marks.values()):
            raise ValueError("mark prices must be positive")
        return self

class PaperCycleRequest(BaseModel):
    cycle_key: str = Field(min_length=8, max_length=128)
    symbol: str = Field(min_length=6, max_length=6, pattern=r"^[A-Z]{6}$")
    count: int = Field(default=300, ge=100, le=5000)
    risk_fraction: float = Field(default=.01, gt=0, le=.01)
    stop_price: float | None = Field(default=None, gt=0)
    target_price: float | None = Field(default=None, gt=0)
    commission_per_lot: float | None = Field(default=None, ge=0)
    estimated_cost_per_lot: float | None = Field(default=None, ge=0)

@app.post("/paper/orders")
async def create_paper_order(request: PaperOrderRequest, x_admin_token: str | None = Header(default=None)):
    _require_admin(x_admin_token)
    now = datetime.now(timezone.utc)
    day_start = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
    day_equity = paper_ledger.get_or_set_day_start_equity(day_start[:10], request.day_start_equity)
    try:
        sizing = size_position(
            equity=request.equity,
            risk_fraction=request.risk_fraction,
            entry_price=request.entry_price,
            stop_price=request.stop_price,
            tick_size=request.tick_size,
            tick_value_per_lot=request.tick_value_per_lot,
            volume_min=request.volume_min,
            volume_max=request.volume_max,
            volume_step=request.volume_step,
            # Include the configured round-trip commission in pre-trade risk sizing.
            estimated_cost_per_lot=request.estimated_cost_per_lot + request.commission_per_lot,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    if not sizing.approved:
        raise HTTPException(status_code=409, detail=sizing.reason)
    try:
        position = paper_ledger.create_position_guarded(
            day_start_iso=day_start,
            daily_loss_limit=day_equity * settings.MAX_DRAWDOWN,
            portfolio_risk_limit=request.equity * 0.02,
            max_mark_age_seconds=60,
            symbol=request.symbol.upper(), side=request.side,
            volume_lots=sizing.volume_lots, entry_price=request.entry_price,
            stop_price=request.stop_price, target_price=request.target_price,
            tick_size=request.tick_size, tick_value_per_lot=request.tick_value_per_lot,
            commission_per_lot=request.commission_per_lot,
            risk_budget=sizing.risk_budget, estimated_loss=sizing.estimated_loss,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"mode":"paper","broker_order_sent":False,"day_start_equity":day_equity,"position":position,"sizing":asdict(sizing)}

@app.get("/paper/positions")
async def list_paper_positions(status: str | None = None, x_admin_token: str | None = Header(default=None)):
    _require_admin(x_admin_token)
    if status not in (None, "open", "closed"):
        raise HTTPException(status_code=422, detail="status must be open or closed")
    return {"mode":"paper","broker_orders_sent":0,"positions":paper_ledger.list_positions(status)}

@app.post("/paper/positions/{position_id}/close")
async def close_paper_position(position_id: str, request: PaperCloseRequest, x_admin_token: str | None = Header(default=None)):
    _require_admin(x_admin_token)
    try:
        position = paper_ledger.close_position(position_id, request.exit_price)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    if position is None:
        raise HTTPException(status_code=404, detail="Paper position not found")
    return {"mode":"paper","broker_order_sent":False,"position":position}

@app.post("/paper/marks")
async def update_paper_marks(request: PaperMarksRequest, x_admin_token: str | None = Header(default=None)):
    _require_admin(x_admin_token)
    try:
        observed_at = paper_ledger.update_marks(request.marks)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {"mode": "paper", "observed_at": observed_at, "symbols_updated": len(request.marks),
            "broker_order_sent": False}

@app.post("/paper/cycles/run")
async def run_supervised_paper_cycle(request: PaperCycleRequest, x_admin_token: str | None = Header(default=None)):
    _require_admin(x_admin_token)
    if not settings.MT5_READ_ONLY_ENABLED:
        raise HTTPException(status_code=503, detail="Read-only MT5 integration is disabled")
    proposal = None
    if request.stop_price is not None:
        proposal = {"stop_price": request.stop_price, "target_price": request.target_price,
                    "commission_per_lot": request.commission_per_lot,
                    "estimated_cost_per_lot": request.estimated_cost_per_lot}
    return await paper_cycle_runner.run_cycle(cycle_key=request.cycle_key,
        canonical_symbol=request.symbol, count=request.count, risk_fraction=request.risk_fraction,
        proposal=proposal)

@app.get("/paper/cycles/metrics")
async def supervised_paper_cycle_metrics(x_admin_token: str | None = Header(default=None)):
    _require_admin(x_admin_token)
    return paper_cycle_runner.metrics()

@app.get("/paper/events")
async def paper_event_history(limit: int = Query(default=100, ge=1, le=1000), x_admin_token: str | None = Header(default=None)):
    _require_admin(x_admin_token)
    return {"mode": "paper", "events": paper_ledger.recent_events(limit), "broker_order_sent": False}

@app.get("/paper/risk")
async def paper_risk_status(day_start_equity: float = Query(gt=0), x_admin_token: str | None = Header(default=None)):
    _require_admin(x_admin_token)
    now = datetime.now(timezone.utc)
    day_start = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
    day_equity = paper_ledger.get_or_set_day_start_equity(day_start[:10], day_start_equity)
    risk = paper_ledger.risk_snapshot(day_start, max_mark_age_seconds=60)
    loss_limit = day_equity * settings.MAX_DRAWDOWN
    loss_within_limit = risk["total_pnl"] is not None and risk["total_pnl"] > -loss_limit
    return {"mode": "paper", **risk, "day_start_equity": day_equity,
            "daily_loss_limit": loss_limit,
            "new_orders_allowed": loss_within_limit and risk["mark_data_valid"],
            "live_trading_enabled": False, "broker_order_sent": False}

@app.get("/dashboard",response_class=HTMLResponse)
async def dashboard():
    return """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Olympus FX</title><style>body{font:16px system-ui;background:#0b1220;color:#e7edf7;margin:0;padding:32px}main{max-width:900px;margin:auto}section{background:#172338;padding:24px;border-radius:16px}.pill{display:inline-block;padding:6px 12px;border-radius:20px;background:#244b43}a{color:#9cc7ff}</style></head><body><main><h1>OLYMPUS FX</h1><p>Multi-agent forex research platform</p><section><span class="pill">PAPER MODE ONLY</span><h2>Execution safeguard</h2><p>Live broker order submission is disabled. No trades are sent from this service.</p><p><a href="/health">Health</a> · <a href="/status">Status</a> · <a href="/docs">API docs</a></p></section></main></body></html>"""


class OrchestrationRequest(BaseModel):
    symbol:str=Field(default="EURUSD",min_length=6,max_length=6)
    granularity:str=Field(default="M5")
    count:int=Field(default=300,ge=30,le=1000)
    risk_fraction:float=Field(default=.01,gt=0,le=.01)
    current_drawdown:float=Field(default=0,ge=0,lt=1)
    daily_drawdown:float=Field(ge=0,lt=1)
    weekly_drawdown:float=Field(ge=0,lt=1)
    open_risk_fraction:float=Field(ge=0,lt=1)

@app.post("/orchestration/cycle")
async def orchestration_cycle(request:OrchestrationRequest):
    try:
        candles=await market_data_service.get_historical_data(request.symbol,request.granularity,request.count)
        quality=assess_candle_freshness(candles,request.granularity)
        quote=await market_data_service.get_real_time_data(request.symbol)
        pip_size=.01 if request.symbol.upper().endswith("JPY") else .0001
        spread_pips=quote["spread"]/pip_size
        feed_fresh=quality["fresh"] and quote.get("is_fresh") is True
        risk_evidence={"daily_drawdown":request.daily_drawdown,"weekly_drawdown":request.weekly_drawdown,
            "open_risk_fraction":request.open_risk_fraction,"spread_pips":spread_pips,
            "kill_switch_active":runtime.kill_switch_active,"portfolio_evidence_verified":False,
            "portfolio_evidence_source":"not_connected"}
        snapshot={"symbol":request.symbol.upper(),"timeframe":request.granularity,"candles":candles[-60:],
            "source":"OANDA","market_data_fresh":feed_fresh,"market_data_quality":quality,
            "quote_fresh":quote.get("is_fresh") is True,"spread_pips":spread_pips,"risk_evidence":risk_evidence,
            "read_only":True}
        return await supervisor.run_cycle(snapshot,closes=[bar["close"] for bar in candles],
            risk_fraction=request.risk_fraction,current_drawdown=request.current_drawdown,
            risk_evidence=risk_evidence,risk_limits={"max_daily_drawdown":settings.MAX_DAILY_DRAWDOWN,
            "max_weekly_drawdown":settings.MAX_WEEKLY_DRAWDOWN,"max_open_risk":settings.MAX_OPEN_RISK,
            "max_spread_pips":settings.MAX_SPREAD_PIPS})
    except MarketDataUnavailable as exc: raise HTTPException(status_code=503,detail=str(exc))
    except ValueError as exc: raise HTTPException(status_code=422,detail=str(exc))
    except Exception:
        logger.exception("Supervised orchestration cycle failed")
        raise HTTPException(status_code=502,detail="Orchestration cycle failed")

@app.post("/orchestration/pause")
async def orchestration_pause(x_admin_token:str|None=Header(default=None)):
    _require_admin(x_admin_token)
    return supervisor.pause("authenticated_operator_pause")

@app.post("/orchestration/resume")
async def orchestration_resume(x_admin_token:str|None=Header(default=None)):
    _require_admin(x_admin_token)
    return supervisor.resume("authenticated_operator_resume")

@app.get("/audit/events")
async def audit_events(limit:int=50,trace_id:str|None=None,x_admin_token:str|None=Header(default=None)):
    _require_admin(x_admin_token)
    return {"events":recent_events(limit,trace_id)}

@app.get("/audit/memory")
async def audit_memory(subject:str|None=None,limit:int=50,x_admin_token:str|None=Header(default=None)):
    _require_admin(x_admin_token)
    return {"memories":recall(subject,limit)}

@app.get("/audit/verify")
async def audit_verify(x_admin_token:str|None=Header(default=None)):
    _require_admin(x_admin_token)
    return verify_chain()
