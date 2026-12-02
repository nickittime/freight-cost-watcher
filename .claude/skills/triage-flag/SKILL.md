---
name: triage-flag
description: Investigate why a route-week was flagged, using the freight MCP server. Use when asked "why was X flagged" or to review an Unexplained flag.
---
# Triage a flag

1. `explain_flag(route, week_of)` from the `freight` MCP server returns the metrics, the verdict,
   the matched note (if any) and the guardrail reason.
2. `route_trend(route)` shows the last weeks of cost per tonne-km to judge spike vs creep.
3. Decide: acute spike (about 10% or more over own history), sustained creep (about 20% or more
   over peers), or a justified flag with a verified note.
4. State plainly which check rejected or accepted the note. Quote the reason text from the tool.
5. Never claim a cause that no note supports; "Unexplained" is a valid, correct answer.
