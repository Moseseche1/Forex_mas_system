"""Price-only research specialists; no external or synthetic market data."""
from __future__ import annotations
from math import isfinite, sqrt

def analyze_price_action(closes:list[float], *, efficiency_threshold:float=.20)->dict:
    if len(closes)<30:
        raise ValueError("At least 30 closes are required for price-action research")
    prices=[float(value) for value in closes]
    if any(not isfinite(value) or value<=0 for value in prices):
        raise ValueError("Prices must be finite and positive")
    window=prices[-21:]
    path=sum(abs(window[i]-window[i-1]) for i in range(1,len(window)))
    net=window[-1]-window[0]
    efficiency=abs(net)/path if path else 0.0
    persistence=("long" if net>0 else "short" if net<0 else "neutral") if efficiency>=efficiency_threshold else "neutral"
    prior=prices[-21:-1]
    breakout="long" if prices[-1]>max(prior) else "short" if prices[-1]<min(prior) else "neutral"
    returns=[prices[i]/prices[i-1]-1 for i in range(1,len(prices))]
    sample=returns[-20:]
    mean=sum(sample)/len(sample)
    volatility=sqrt(sum((item-mean)**2 for item in sample)/max(1,len(sample)-1))
    return {"trend_persistence":{"state":persistence,"efficiency_ratio":efficiency,
                "threshold":efficiency_threshold},
            "market_structure":{"state":breakout,"lookback_bars":20,
                "breakout_confirmed":breakout!="neutral"},
            "realized_volatility":{"sample_bars":20,"standard_deviation":volatility}}
