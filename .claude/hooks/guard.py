#!/usr/bin/env python3
"""PreToolUse hook: block risky commands and edits to generated or secret files.

Reads the hook payload as JSON on stdin. Exit code 2 blocks the tool call and shows
stderr to Claude. Exit code 0 allows it.
"""
import json
import re
import shlex
import sys

PROTECTED_PATH = re.compile(
    r"(^|[\\/])(outputs([\\/]|$)|\.env$|data[\\/]shipment_records\.csv$)")
DANGEROUS_BASH = [
    (re.compile(r"\bgit\s+push\b.*(--force|--force-with-lease|\s-f\b)"), "force-push is blocked"),
    (re.compile(r"\bgit\s+reset\s+--hard\b"), "git reset --hard is blocked; ask the user first"),
    (re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f|\brm\s+-[a-zA-Z]*f[a-zA-Z]*r"), "rm -rf is blocked"),
    (re.compile(r"(^|[\s;&|])(cat|type|less|more|head|tail|grep)\s+[^|;&]*\.env\b(?!\.example)"),
     "reading .env is blocked (it holds API keys)"),
]


# Shell commands that write to their destination (last argument) or to every path argument.
DEST_WRITERS = {"cp", "mv", "copy", "move", "copy-item", "move-item", "install", "ln"}
PATH_WRITERS = {"rm", "del", "erase", "rmdir", "remove-item", "truncate", "touch", "tee",
                "set-content", "add-content", "out-file", "new-item"}
REDIRECT = re.compile(r"(?<![0-9&<>])>>?\s*(\"[^\"]*\"|'[^']*'|\S+)")
PY_WRITE = re.compile(r"\b(open\s*\([^)]*,\s*['\"][wax]|to_csv|to_json|write_text|write_bytes|json\.dump)")


PROTECTED_MENTION = re.compile(r"outputs[\\/]|\.env\b(?!\.example)|shipment_records\.csv")


def _is_protected(token: str) -> bool:
    return bool(PROTECTED_PATH.search(token.strip("\"'")))


def shell_writes_protected(cmd: str) -> bool:
    """Best-effort: does this shell command write to a protected path?

    Catches redirects, cp/mv (destination), rm/tee/touch/Set-Content style commands, sed -i,
    dd of=, and python one-liners that write. An arbitrary program can still write anywhere,
    so this is a guard rail, not a sandbox.
    """
    for segment in re.split(r"&&|\|\||[;|\n]", cmd):
        if any(_is_protected(m.group(1)) for m in REDIRECT.finditer(segment)):
            return True
        try:
            tokens = shlex.split(segment, posix=False)
        except ValueError:
            tokens = segment.split()
        while tokens and re.match(r"^\w+=", tokens[0]):  # drop leading VAR=value prefixes
            tokens = tokens[1:]
        if not tokens:
            continue
        name = tokens[0].strip("\"'").lower()
        name = re.split(r"[\\/]", name)[-1]
        args = tokens[1:]
        if name in DEST_WRITERS and args and _is_protected(args[-1]):
            return True
        if name in PATH_WRITERS and any(_is_protected(a) for a in args):
            return True
        if name == "sed" and any(a.startswith("-i") or a == "--in-place" for a in args) \
                and any(_is_protected(a) for a in args):
            return True
        if name == "dd" and any(a.startswith("of=") and _is_protected(a[3:]) for a in args):
            return True
    # python one-liners can contain ';' and quotes, so inspect the whole command
    is_inline_python = re.search(r"\bpython[\d.]*\b.*\s-c\b", cmd)
    return bool(is_inline_python and PY_WRITE.search(cmd) and PROTECTED_MENTION.search(cmd))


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
        if shell_writes_protected(cmd):
            return ("Blocked command: it writes to a generated or secret path "
                    "(outputs/, .env, data/shipment_records.csv). Change the code that produces "
                    "it and regenerate it with the pipeline.")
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
