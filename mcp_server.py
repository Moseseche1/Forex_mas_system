"""Olympus read-only MCP server. No order placement or broker account mutation tools."""
from __future__ import annotations
import asyncio
from mcp.server.fastmcp import FastMCP
from services.audit_store import recent_events, recall, verify_chain
from services.market_data import market_data_service
from orchestration.supervisor import supervisor

mcp=FastMCP("Olympus-ReadOnly")

@mcp.tool()
async def get_market_quote(symbol: str) -> dict:
    """Get a read-only OANDA bid/ask quote for a six-letter FX pair."""
    return await market_data_service.get_real_time_data(symbol)

@mcp.tool()
async def get_market_candles(symbol: str, timeframe: str="M5", count: int=300) -> list[dict]:
    """Get completed read-only OANDA candles. No order actions are available."""
    return await market_data_service.get_historical_data(symbol,timeframe,count)

@mcp.tool()
def get_recent_audit_events(limit: int=25, trace_id: str="") -> list[dict]:
    """Read recent immutable audit events, optionally filtered by trace ID."""
    return recent_events(limit,trace_id or None)

@mcp.tool()
def recall_research_memory(subject: str="", limit: int=25) -> list[dict]:
    """Read stored research memory for a symbol/subject; no credentials are stored."""
    return recall(subject or None,limit)

@mcp.tool()
def verify_audit_integrity() -> dict:
    """Verify the append-only audit hash chain for tampering or corruption."""
    return verify_chain()

@mcp.tool()
def get_supervisor_status() -> dict:
    """Read orchestration supervisor state. This tool cannot resume or trade."""
    return {"paused":supervisor.paused,"cycles_completed":supervisor.cycles_completed,
            "live_execution_enabled":False,"orders_submitted":0}

if __name__=="__main__":
    mcp.run(transport="stdio")
