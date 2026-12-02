#!/usr/bin/env python3
"""Stop hook: if Python files changed, Claude may not finish until the tests pass.

`stop_hook_active` is true when Claude is already continuing because of this hook, so we
let it stop the second time. This prevents an infinite loop.
"""
import json
import os
import subprocess
import sys


def changed_python_files() -> bool:
    out = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=False)
    return any(line[3:].strip().endswith(".py") for line in out.stdout.splitlines())


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    if payload.get("stop_hook_active") or not changed_python_files():
        return 0
    env = {**os.environ, "LLM_PROVIDER": "stub"}
    result = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q"],
                            capture_output=True, text=True, env=env, check=False)
    if result.returncode == 0:
        return 0
    tail = "\n".join((result.stdout + result.stderr).splitlines()[-25:])
    print(json.dumps({"decision": "block",
                      "reason": f"Tests are failing. Fix them before finishing.\n{tail}"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
