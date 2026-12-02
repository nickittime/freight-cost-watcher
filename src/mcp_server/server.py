"""MCP server (stdio). Start with: python -m src.mcp_server"""
from mcp.server.fastmcp import FastMCP

from src.mcp_server import tools

mcp = FastMCP("freight")


@mcp.tool()
def list_flags(route: str | None = None, flagged: str | None = None, limit: int = 20) -> list[dict]:
    """List flagged route-weeks. flagged: 'Yes' (unexplained) or 'No (justified)'."""
    return tools.list_flags(route=route, flagged=flagged, limit=limit)


@mcp.tool()
def explain_flag(route: str, week_of: str) -> dict:
    """Metrics, verdict, matched note id and guardrail reason for one route-week."""
    return tools.explain_flag(route=route, week_of=week_of)


@mcp.tool()
def route_trend(route: str, weeks: int = 12) -> list[dict]:
    """Recent weekly cost per tonne-km for a route, with flag status."""
    return tools.route_trend(route=route, weeks=weeks)


@mcp.tool()
def eval_summary() -> dict:
    """Headline evaluation metrics from the committed eval report."""
    return tools.eval_summary()


@mcp.tool()
def reproducibility_report() -> str:
    """Text of the 3-pass reproducibility verification report."""
    return tools.reproducibility_report()


def main() -> None:
    mcp.run()
