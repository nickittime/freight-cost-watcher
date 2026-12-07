import pytest

from src.mcp_server import tools

pytestmark = pytest.mark.skipif(
    not (tools.DEFAULT_ROOT / "outputs" / "flagged_output.csv").exists(),
    reason="committed outputs not present")


def test_list_flags_filters():
    rows = tools.list_flags(flagged="No (justified)", limit=50)
    assert rows and all(r["flagged"] == "No (justified)" for r in rows)


def test_list_flags_validates_input():
    with pytest.raises(tools.ToolError):
        tools.list_flags(flagged="maybe")
    with pytest.raises(tools.ToolError):
        tools.list_flags(limit=0)


def test_explain_flag_and_unknown_row():
    row = tools.explain_flag(route="Delhi-Jaipur", week_of="2024-11-11")
    assert row["flagged"] == "Yes"
    with pytest.raises(tools.ToolError):
        tools.explain_flag(route="Nowhere-City", week_of="2024-11-11")


@pytest.mark.parametrize("week", ["2024-11-11", "2024-11-11T00:00:00", "2024-11-13", "11/11/2024",
                                  "Nov 11, 2024", " 2024-11-11 "])
def test_explain_flag_accepts_common_date_spellings(week):
    row = tools.explain_flag(route="Delhi-Jaipur", week_of=week)
    assert row["week_of"] == "2024-11-11"


@pytest.mark.parametrize("route", ["delhi-jaipur", "Delhi Jaipur", "Delhi\u2013Jaipur", "DELHI_JAIPUR"])
def test_route_names_are_forgiving(route):
    assert tools.explain_flag(route=route, week_of="2024-11-11")["route"] == "Delhi-Jaipur"


def test_midweek_date_reports_resolved_monday():
    assert tools.explain_flag(route="Delhi-Jaipur", week_of="2024-11-13")["resolved_week_of"] == "2024-11-11"


def test_errors_are_actionable():
    with pytest.raises(tools.ToolError, match="Known routes"):
        tools.explain_flag(route="Nowhere", week_of="2024-11-11")
    with pytest.raises(tools.ToolError, match="Weeks available"):
        tools.explain_flag(route="Delhi-Jaipur", week_of="1999-01-04")
    with pytest.raises(tools.ToolError, match="Could not read"):
        tools.explain_flag(route="Delhi-Jaipur", week_of="not a date")


def test_route_trend_length_and_order():
    rows = tools.route_trend(route="Delhi-Jaipur", weeks=5)
    assert len(rows) == 5
    assert [r["week_of"] for r in rows] == sorted(r["week_of"] for r in rows)


def test_eval_summary_keys():
    s = tools.eval_summary()
    assert s["counterfactual_suite_passed"] is True and "citation_accuracy" in s


def test_stdio_server_lists_tools():
    pytest.importorskip("mcp")
    import asyncio
    import sys

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def go():
        params = StdioServerParameters(command=sys.executable,
                                       args=["-m", "src.mcp_server"], cwd=str(tools.DEFAULT_ROOT))
        async with stdio_client(params) as (r, w), ClientSession(r, w) as session:
            await session.initialize()
            names = {t.name for t in (await session.list_tools()).tools}
            result = await session.call_tool("eval_summary", {})
            return names, result

    names, result = asyncio.run(go())
    assert {"list_flags", "explain_flag", "route_trend", "eval_summary",
            "reproducibility_report"} <= names
    assert not result.isError
