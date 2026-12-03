"""Conservative conversion of signed FX currency balances using fresh broker quotes."""
from __future__ import annotations
from collections import defaultdict, deque
from math import isfinite
from typing import Any


def _num(value: Any):
    if isinstance(value, bool): return None
    try: n=float(value)
    except (TypeError, ValueError): return None
    return n if isfinite(n) else None


def _ccy(value):
    return isinstance(value,str) and len(value)==3 and value.isalpha() and value.isupper()


class CurrencyConversionGraph:
    """Pure conversion calculator. Assets use liquidation prices; liabilities use replacement prices."""
    def __init__(self, *, max_quote_age_seconds=15.0, max_hops=3):
        age=_num(max_quote_age_seconds)
        if age is None or age<=0: raise ValueError("max_quote_age_seconds must be positive")
        if isinstance(max_hops,bool) or not isinstance(max_hops,int) or not 1<=max_hops<=5:
            raise ValueError("max_hops must be an integer between 1 and 5")
        self.max_quote_age_seconds=age
        self.max_hops=max_hops

    def _graphs(self,instruments,quotes):
        asset,liability=defaultdict(list),defaultdict(list)
        errors=[]
        for symbol in sorted(set(instruments)&set(quotes)):
            spec,quote=instruments[symbol],quotes[symbol]
            if not isinstance(spec,dict) or not isinstance(quote,dict):
                errors.append(f"{symbol}:invalid_metadata_or_quote"); continue
            base,counter=spec.get("currency_base"),spec.get("currency_profit")
            bid,ask=_num(quote.get("bid")),_num(quote.get("ask"))
            age=_num(quote.get("quote_age_seconds"))
            if not _ccy(base) or not _ccy(counter) or base==counter:
                errors.append(f"{symbol}:invalid_currency_metadata"); continue
            if spec.get("research_eligible") is not True:
                errors.append(f"{symbol}:instrument_not_research_eligible"); continue
            if quote.get("is_fresh") is not True or quote.get("source")!="metatrader5_local_terminal":
                errors.append(f"{symbol}:quote_not_fresh_or_not_broker_native"); continue
            if age is None or age<0 or age>self.max_quote_age_seconds:
                errors.append(f"{symbol}:quote_age_out_of_bounds"); continue
            if bid is None or ask is None or bid<=0 or ask<bid:
                errors.append(f"{symbol}:invalid_bid_ask"); continue
            asset[base].append((counter,bid,symbol,"bid"))
            asset[counter].append((base,1/ask,symbol,"inverse_ask"))
            liability[base].append((counter,ask,symbol,"ask"))
            liability[counter].append((base,1/bid,symbol,"inverse_bid"))
        for graph in (asset,liability):
            for ccy in graph: graph[ccy].sort(key=lambda e:(e[0],e[2],e[3]))
        return asset,liability,errors

    def _path(self,graph,source,target):
        if source==target: return [],1.0,None
        queue=deque([(source,[],1.0,frozenset({source}))])
        found=[]; shortest=None
        while queue:
            node,path,rate,visited=queue.popleft()
            if shortest is not None and len(path)>=shortest: continue
            if len(path)>=self.max_hops: continue
            for dest,mult,symbol,side in graph.get(node,[]):
                if dest in visited: continue
                next_path=path+[{"from":node,"to":dest,"symbol":symbol,"rate":mult,"price_side":side}]
                next_rate=rate*mult
                if dest==target:
                    shortest=len(next_path) if shortest is None else shortest
                    if len(next_path)==shortest: found.append((next_path,next_rate))
                elif shortest is None or len(next_path)<shortest:
                    queue.append((dest,next_path,next_rate,visited|{dest}))
        if not found: return None,None,"conversion_path_unavailable"
        if len(found)!=1: return None,None,"ambiguous_shortest_conversion_path"
        return found[0][0],found[0][1],None

    def convert(self,exposures,account_currency,instruments,quotes):
        if not _ccy(account_currency): raise ValueError("account_currency must be a three-letter uppercase currency")
        if not isinstance(exposures,list) or not isinstance(instruments,dict) or not isinstance(quotes,dict):
            raise ValueError("exposures, instruments and quotes must be list/dictionaries")
        asset,liability,input_errors=self._graphs(instruments,quotes)
        rows=[]; errors=list(input_errors); net=gross=0.0
        for item in exposures:
            if not isinstance(item,dict):
                errors.append("invalid_exposure_row"); continue
            ccy,amount=item.get("currency"),_num(item.get("net_units"))
            if not _ccy(ccy) or amount is None:
                errors.append("invalid_exposure_currency_or_amount")
                rows.append({"currency":ccy,"status":"blocked_invalid_exposure"}); continue
            if amount==0:
                rows.append({"currency":ccy,"native_units":0.0,"converted_account_amount":0.0,"status":"converted_zero"}); continue
            path,rate,error=self._path(asset if amount>0 else liability,ccy,account_currency)
            if error:
                errors.append(f"{ccy}:{error}")
                rows.append({"currency":ccy,"native_units":amount,"status":error}); continue
            value=amount*rate; net+=value; gross+=abs(value)
            rows.append({"currency":ccy,"native_units":amount,"account_currency":account_currency,
                         "conversion_rate":rate,"converted_account_amount":value,"path":path,"status":"converted"})
        complete=all(r.get("status") in {"converted","converted_zero"} for r in rows)
        return {"provider":"olympus_broker_native_currency_conversion","account_currency":account_currency,
                "max_hops":self.max_hops,"max_quote_age_seconds":self.max_quote_age_seconds,
                "conversions":rows,"net_account_currency_amount":net if complete else None,
                "gross_account_currency_amount":gross if complete else None,"conversion_complete":complete,
                "blocking_reasons":sorted(set(errors)),"quote_source_required":"metatrader5_local_terminal",
                "read_only":True,"research_only":True,"live_execution_enabled":False,"orders_submitted":0}
