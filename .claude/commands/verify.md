---
description: Run lint, tests and the offline eval, then report real results
---
Run, in order, and report the actual output of each (do not summarize from memory):
1. `ruff check .`
2. `LLM_PROVIDER=stub python -m pytest`
3. Use the `eval-runner` subagent for the evaluation harness.
Finish with a three-line pass/fail table and any failing test names.
