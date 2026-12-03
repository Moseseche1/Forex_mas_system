"""Explainable deterministic specialist ensemble; research signals only."""
from math import isfinite
from core.signals import ema, rsi
from agents.price_action import analyze_price_action

def analyze_market(closes:list[float], *, risk_fraction:float=.01,
                   current_drawdown:float=0.0, max_bar_volatility:float=.01)->dict:
    if len(closes)<30: raise ValueError("At least 30 closing prices are required")
    if any(not isfinite(float(x)) or float(x)<=0 for x in closes): raise ValueError("Prices must be positive")
    if not 0<risk_fraction<=.01: raise ValueError("Risk per trade must be in (0, 1%]")
    if not 0<=current_drawdown<1: raise ValueError("Drawdown must be between 0 and 1")
    if not isfinite(max_bar_volatility) or max_bar_volatility<=0: raise ValueError("Volatility threshold must be positive")
    prices=[float(x) for x in closes]
    fast=ema(prices,12)[-1]; slow=ema(prices,26)[-1]
    trend="long" if fast>slow else "short" if fast<slow else "neutral"
    momentum_value=rsi(prices,14)[-1]
    momentum="long" if momentum_value is not None and momentum_value>=55 else "short" if momentum_value is not None and momentum_value<=45 else "neutral"
    price_action=analyze_price_action(prices)
    persistence=price_action["trend_persistence"]["state"]
    structure=price_action["market_structure"]["state"]
    volatility=price_action["realized_volatility"]["standard_deviation"]
    volatility_agent={"state":"normal" if volatility<=max_bar_volatility else "elevated",
                      "realized_bar_volatility":volatility,"trade_veto":volatility>max_bar_volatility}
    risk_agent={"state":"approved" if current_drawdown<.03 and risk_fraction<=.01 else "blocked",
                "risk_fraction":risk_fraction,"current_drawdown":current_drawdown,
                "trade_veto":current_drawdown>=.03 or risk_fraction>.01}
    votes=[trend,momentum,persistence]
    long_votes=votes.count("long"); short_votes=votes.count("short")
    aligned=long_votes>=2 or short_votes>=2
    direction="long" if long_votes>=2 else "short" if short_votes>=2 else "neutral"
    structure_conflict=structure in {"long","short"} and direction in {"long","short"} and structure!=direction
    veto=volatility_agent["trade_veto"] or risk_agent["trade_veto"] or structure_conflict
    decision="no_trade" if veto or not aligned else direction
    confidence=max(long_votes,short_votes)/len(votes) if aligned else 0.0
    return {"decision":decision,"confidence":confidence,"agents":{
      "market_intelligence":{"state":trend,"ema_fast":fast,"ema_slow":slow},
      "quantitative_research":{"state":momentum,"rsi_14":momentum_value},
      "market_regime":{"state":"high_volatility" if volatility_agent["trade_veto"] else "directional" if trend!="neutral" else "ranging"},
      "trend_persistence":price_action["trend_persistence"],
      "market_structure":price_action["market_structure"],
      "volatility":volatility_agent,"risk":risk_agent,
      "portfolio":{"state":"consensus" if aligned else "no_consensus","votes":votes,
          "long_votes":long_votes,"short_votes":short_votes,"structure_conflict":structure_conflict,"veto":veto},
      "executive":{"recommendation":decision,
          "explanation":"EMA trend, RSI momentum and trend persistence vote; volatility, portfolio risk and contradictory breakout structure can veto."}},
      "execution":{"mode":"research_only","live_orders_sent":False}}
