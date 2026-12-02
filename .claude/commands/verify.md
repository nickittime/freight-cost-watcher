---
description: Run lint, tests and the offline eval, then report real results
---
Run, in order, and report the actual output of each (do not summarize from memory):
1. `ruff check .`
2. `LLM_PROVIDER=stub python -m pytest`
3. If `.cache/enriched_notes.json` does not exist, run `python -m src.main` first to build it,
   then `git restore outputs/` so the committed baseline is untouched.
4. Use the `eval-runner` subagent for the evaluation harness, then `git restore outputs/` again,
   because the harness rewrites outputs/eval_report.json.
Finish with a three-line pass/fail table and any failing test names.
