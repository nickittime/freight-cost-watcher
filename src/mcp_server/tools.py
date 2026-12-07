"""Pure functions behind the MCP tools. No network, no LLM, no writes.

Kept separate from the MCP wiring so they can be unit-tested without the `mcp` package.
"""
from __future__ import annotations

import json
import re
from datetime import timedelta
from pathlib import Path

import pandas as pd

DEFAULT_ROOT = Path(__file__).resolve().parents[2]
_FLAG_VALUES = {"Yes", "No (justified)"}


class ToolError(ValueError):
    """Raised for bad input or missing files. The message is safe to show to the model."""


def _read_csv(root: Path, name: str) -> pd.DataFrame:
    path = root / "outputs" / name
    if not path.exists():
        raise ToolError(f"{name} not found. Run `python -m src.main --no-cache` first.")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _norm_route(value: str) -> str:
    """'Delhi–Jaipur', 'delhi jaipur' and 'Delhi_Jaipur' all become 'delhi-jaipur'."""
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def _norm_week(value: str) -> str:
    """Accept any common date spelling and return the Monday of that week as YYYY-MM-DD."""
    parsed = pd.to_datetime(str(value).strip(), errors="coerce", dayfirst=False)
    if pd.isna(parsed):
        raise ToolError(f"Could not read {value!r} as a date. Use YYYY-MM-DD, for example 2024-11-11.")
    day = parsed.date()
    return (day - timedelta(days=day.weekday())).isoformat()


def _route_mask(df: pd.DataFrame, route: str) -> pd.Series:
    return df["route"].map(_norm_route) == _norm_route(route)


def list_flags(root: Path = DEFAULT_ROOT, route: str | None = None,
               flagged: str | None = None, limit: int = 20) -> list[dict]:
    """Flagged route-weeks from flagged_output.csv, optionally filtered."""
    if flagged is not None and flagged not in _FLAG_VALUES:
        raise ToolError(f"flagged must be one of {sorted(_FLAG_VALUES)}")
    if not 1 <= limit <= 200:
        raise ToolError("limit must be between 1 and 200")
    df = _read_csv(root, "flagged_output.csv")
    if route:
        df = df[_route_mask(df, route)]
    if flagged:
        df = df[df["flagged"] == flagged]
    return df.head(limit).to_dict("records")


def explain_flag(root: Path = DEFAULT_ROOT, route: str = "", week_of: str = "") -> dict:
    """Full metrics and verdict for one route-week from full_weekly_analysis.csv."""
    if not route or not week_of:
        raise ToolError("route and week_of (a date, ideally the Monday as YYYY-MM-DD) are required")
    df = _read_csv(root, "full_weekly_analysis.csv")
    monday = _norm_week(week_of)
    rows = df[_route_mask(df, route)]
    if rows.empty:
        raise ToolError(f"Unknown route {route!r}. Known routes: {sorted(df['route'].unique())}")
    hit = rows[rows["week_of"] == monday]
    if hit.empty:
        raise ToolError(f"No row for {route!r} in the week of {monday}. "
                        f"Weeks available: {rows['week_of'].min()} to {rows['week_of'].max()}")
    out = hit.iloc[0].to_dict()
    if monday != str(week_of).strip():
        out["resolved_week_of"] = monday  # tell the model which Monday its date mapped to
    return out


def route_trend(root: Path = DEFAULT_ROOT, route: str = "", weeks: int = 12) -> list[dict]:
    """Last N weeks of cost per tonne-km and flag status for a route."""
    if not route:
        raise ToolError("route is required")
    if not 1 <= weeks <= 104:
        raise ToolError("weeks must be between 1 and 104")
    df = _read_csv(root, "full_weekly_analysis.csv")
    known = sorted(df["route"].unique())
    df = df[_route_mask(df, route)].sort_values("week_of")
    if df.empty:
        raise ToolError(f"Unknown route {route!r}. Known routes: {known}")
    cols = ["week_of", "cost_per_tonne_km", "vs_own_history", "vs_similar_routes", "flagged"]
    return df.tail(weeks)[cols].to_dict("records")


def eval_summary(root: Path = DEFAULT_ROOT) -> dict:
    """Headline metrics from outputs/eval_report.json."""
    path = root / "outputs" / "eval_report.json"
    if not path.exists():
        raise ToolError("eval_report.json not found. Run the evaluation harness first.")
    data = json.loads(path.read_text(encoding="utf-8"))
    keys = ["candidate_pool_size", "planted_benchmark_events_count",
            "planted_events_detector_recall", "candidate_verifier_accuracy",
            "citation_accuracy", "counterfactual_suite_passed", "mismatches"]
    return {k: data.get(k) for k in keys}


def reproducibility_report(root: Path = DEFAULT_ROOT) -> str:
    """Text of the 3-pass reproducibility report."""
    path = root / "outputs" / "reproducibility_report.txt"
    if not path.exists():
        raise ToolError("reproducibility_report.txt not found. Run the repro check first.")
    return path.read_text(encoding="utf-8")
