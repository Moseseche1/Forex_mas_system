def test_mcp_server_has_no_order_tools():
    from mcp_server import mcp
    names={tool.name for tool in mcp._tool_manager.list_tools()}
    assert "get_market_quote" in names
    assert "get_market_candles" in names
    assert not any("order" in name.lower() or "execute" in name.lower() for name in names)
