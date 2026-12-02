# Freight Cost Watcher: project instructions for Claude Code

Flags unusual road-freight cost rises on 7 Indian corridors, then verifies each flag.
An LLM only *proposes* a cause. Deterministic Python checks (`src/guardrails.py`) *decide*.

## Commands (always offline; never need an API key)
- Tests: `LLM_PROVIDER=stub python -m pytest` (61 tests)
- Lint: `ruff check .`
- Eval harness: `LLM_PROVIDER=stub python -m src.evaluation.eval_harness`
- Full pipeline with the rule-based stub: `LLM_PROVIDER=stub python -m src.main --no-cache`
- Windows PowerShell: set the variable first with `$env:LLM_PROVIDER="stub"`
- The eval harness overwrites outputs/eval_report.json; run git restore outputs/ afterwards.

## Architecture in one screen
`ingestion` -> `baselines` (own last 8 weeks + same-week peer routes) -> `anomaly_detector`
(hysteresis: 20% enter / 15% exit on peer gap) -> `rag/verifier` (ChromaDB top-k notes, LLM
proposal) -> `guardrails.verify_verdict_guardrails` (5 checks) -> `outputs/*.csv`.

## Hard rules
1. **Never let the LLM decide.** Any change must keep the LLM as proposer and the guardrails as judge.
2. **No invented numbers.** Do not write metrics into docs or code unless a script produced them.
3. **Determinism.** Temperature 0, seed 42. A change that alters `outputs/flagged_output.csv`
   must be explained and re-verified with `python -m src.evaluation.repro_check`.
4. **Never edit by hand:** `outputs/`, `data/shipment_records.csv`, `.env` (hooks block this).
5. **Every new guardrail check needs a mutation test** in `tests/test_guardrails_mutations.py`:
   a test that fails when the check is removed.
6. Tests must pass and `ruff check .` must be clean before you say a task is done. Run them;
   do not claim they pass.
7. Small commits, message form `type: summary` (feat, fix, test, docs, refactor).

## Tooling in this repo
- Skills: `run-eval`, `add-guardrail-check`, `triage-flag` (in `.claude/skills/`)
- Subagents: `guardrail-reviewer` (read-only), `test-writer`, `eval-runner` (in `.claude/agents/`)
- Hooks (`.claude/settings.json`): guard (blocks risky edits and commands), lint-after-edit,
  stop-gate (runs tests before Claude may finish)
- MCP server `freight` (`.mcp.json`): read-only tools to explore flags and eval results
- Slash command: `/verify`
