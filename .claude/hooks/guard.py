#!/usr/bin/env python3
"""PreToolUse hook: block risky commands and edits to generated or secret files.

Reads the hook payload as JSON on stdin. Exit code 2 blocks the tool call and shows
stderr to Claude. Exit code 0 allows it.
"""
import json
import re
import sys

PROTECTED_PATH = re.compile(r"(^|[\\/])(outputs[\\/]|\.env$|data[\\/]shipment_records\.csv$)")
DANGEROUS_BASH = [
    (re.compile(r"\bgit\s+push\b.*(--force|--force-with-lease|\s-f\b)"), "force-push is blocked"),
    (re.compile(r"\bgit\s+reset\s+--hard\b"), "git reset --hard is blocked; ask the user first"),
    (re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f|\brm\s+-[a-zA-Z]*f[a-zA-Z]*r"), "rm -rf is blocked"),
    (re.compile(r"(^|[\s;&|])(cat|type|less|more|head|tail|grep)\s+[^|;&]*\.env\b(?!\.example)"),
     "reading .env is blocked (it holds API keys)"),
]


def decide(payload: dict) -> str | None:
    """Return a reason string to block, or None to allow."""
    tool = payload.get("tool_name", "")
    tool_input = payload.get("tool_input") or {}
    if tool in ("Edit", "Write", "MultiEdit"):
        path = str(tool_input.get("file_path", ""))
        if PROTECTED_PATH.search(path):
            return (f"{path} is generated or secret. Change the code that produces it, "
                    "then regenerate it with the pipeline.")
    if tool == "Bash":
        cmd = str(tool_input.get("command", ""))
        for pattern, why in DANGEROUS_BASH:
            if pattern.search(cmd):
                return f"Blocked command: {why}."
    return None


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0  # never break the session on malformed input
    reason = decide(payload)
    if reason:
        print(reason, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
