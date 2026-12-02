---
name: add-guardrail-check
description: Step-by-step procedure for adding a new deterministic check to the verifier guardrails, including its mutation test. Use when asked to reject a new class of invalid LLM reason.
---
# Add a guardrail check

1. Write the failing test first in `tests/test_guardrails_mutations.py`: a hand-built note and
   candidate that the new check must reject, plus one that it must still accept.
2. Add the check to `diagnose_note_failure` in `src/guardrails.py`. It returns a short failure
   string, or None. Put thresholds in `src/config.py`, not inline.
3. Make sure `verify_verdict_guardrails` surfaces the failure as an `Overridden: ...` reason.
4. Prove the mutation test is real: comment out the new check, confirm the test fails, restore it.
5. Run `LLM_PROVIDER=stub python -m pytest`, `ruff check .`, then the `run-eval` skill.
6. Spawn the `guardrail-reviewer` subagent on the diff. Address every requested change.
7. Update the README check list and test count only with numbers from the real test run.
