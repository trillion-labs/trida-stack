"""The KRX MCP server the Mac app writes out (app/Sources/TridaChat/KRXServerScript.swift), with mcp and pykrx faked."""
import sys
import types
from pathlib import Path

SWIFT = Path(__file__).parents[1] / "app/Sources/TridaChat/KRXServerScript.swift"


def _server(monkeypatch, stock):
    class FastMCP:
        def __init__(self, name): pass
        def tool(self, **kw): return lambda f: f

    fakes = {"mcp": {}, "mcp.server": {}, "mcp.server.fastmcp": {"FastMCP": FastMCP}, "pykrx": {"stock": stock}}
    for name, attrs in fakes.items():
        module = types.ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    source = SWIFT.read_text(encoding="utf-8").split('#"""\n', 1)[1].rsplit('"""#', 1)[0]
    server = {"__name__": "krx_server"}
    exec(compile(source, "krx_server.py", "exec"), server)
    return server


def test_a_failed_listing_is_loaded_again(monkeypatch):
    """KOSDAQ failing once must not leave a KOSPI-only list behind, which hid every KOSDAQ stock until a restart."""
    names = {"005930": "삼성전자", "247540": "에코프로비엠"}
    failures = [ConnectionError("blip")]

    def ticker_list(market):
        if market == "KOSDAQ" and failures:
            raise failures.pop()
        return ["005930"] if market == "KOSPI" else ["247540"]

    server = _server(monkeypatch, types.SimpleNamespace(
        get_market_ticker_list=ticker_list, get_market_ticker_name=names.get, get_market_ohlcv=lambda *a: None))
    assert "ConnectionError" in server["stock_price"]("에코프로비엠")
    assert server["_ticker"]("에코프로비엠") == ("247540", "에코프로비엠")
