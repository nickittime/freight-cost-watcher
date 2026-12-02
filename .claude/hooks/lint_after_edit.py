#!/usr/bin/env python3
"""PostToolUse hook: auto-fix lint on edited Python files and report what remains.

Exit code 2 sends the remaining ruff errors back to Claude so it fixes them immediately.
"""
import json
import shutil
import subprocess
import sys


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    path = str((payload.get("tool_input") or {}).get("file_path", ""))
    if not path.endswith(".py") or shutil.which("ruff") is None:
        return 0
    subprocess.run(["ruff", "check", "--fix", "--quiet", path], capture_output=True, text=True, check=False)
    result = subprocess.run(["ruff", "check", "--output-format", "concise", path],
                            capture_output=True, text=True, check=False)
    if result.returncode != 0:
        print(f"ruff found problems in {path}:\n{result.stdout}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
