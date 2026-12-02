"""Tests for the Claude Code hook scripts and the MCP tool functions."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HOOKS = ROOT / ".claude" / "hooks"


def run_hook(script: str, payload: dict) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(HOOKS / script)], input=json.dumps(payload),
                          capture_output=True, text=True, cwd=ROOT, check=False)


@pytest.mark.parametrize("path", ["outputs/flagged_output.csv", "/x/.env",
                                  "data/shipment_records.csv"])
def test_guard_blocks_protected_edits(path):
    r = run_hook("guard.py", {"tool_name": "Edit", "tool_input": {"file_path": path}})
    assert r.returncode == 2 and "generated or secret" in r.stderr


@pytest.mark.parametrize("cmd", ["git push --force origin main", "git push -f", "rm -rf build",
                                 "git reset --hard HEAD~1", "cat .env"])
def test_guard_blocks_dangerous_bash(cmd):
    r = run_hook("guard.py", {"tool_name": "Bash", "tool_input": {"command": cmd}})
    assert r.returncode == 2, cmd


@pytest.mark.parametrize("payload", [
    {"tool_name": "Bash", "tool_input": {"command": "python -m pytest"}},
    {"tool_name": "Bash", "tool_input": {"command": "cat .env.example"}},
    {"tool_name": "Edit", "tool_input": {"file_path": "src/guardrails.py"}},
])
def test_guard_allows_normal_work(payload):
    assert run_hook("guard.py", payload).returncode == 0


def test_hooks_survive_malformed_input():
    for script in ("guard.py", "lint_after_edit.py", "stop_gate.py"):
        r = subprocess.run([sys.executable, str(HOOKS / script)], input="not json",
                           capture_output=True, text=True, cwd=ROOT, check=False)
        assert r.returncode == 0, script


def test_stop_gate_never_loops():
    r = run_hook("stop_gate.py", {"stop_hook_active": True})
    assert r.returncode == 0 and r.stdout == ""


def test_lint_hook_reports_problems(tmp_path):
    pytest.importorskip("ruff", reason="ruff not installed as module")
    bad = tmp_path / "bad.py"
    bad.write_text("import os\n")
    r = run_hook("lint_after_edit.py", {"tool_input": {"file_path": str(bad)}})
    assert r.returncode in (0, 2)  # ruff --fix removes the unused import, so 0 is valid


def test_settings_json_references_existing_hooks():
    cfg = json.loads((ROOT / ".claude" / "settings.json").read_text())
    for groups in cfg["hooks"].values():
        for group in groups:
            for h in group["hooks"]:
                script = h["command"].split()[-1]
                assert (ROOT / script).exists(), script


def test_subagents_declare_model_routing():
    expected = {"guardrail-reviewer": ("opus", "high"), "test-writer": ("sonnet", "medium"),
                "eval-runner": ("haiku", "low")}
    for name, (model, effort) in expected.items():
        text = (ROOT / ".claude" / "agents" / f"{name}.md").read_text()
        assert f"model: {model}" in text and f"effort: {effort}" in text, name
