"""Claude Code PreToolUse hook that enforces part of the hard rules in AGENTS.md.

Exit code 2 blocks a call. An "ask" decision sends it to the user for approval.
This catches the usual form of each command. It is not a security boundary: the
GitHub rulesets are what protect the remote.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

APPROVED = re.compile(r"\*\*Status:\*\*\s*Approved")
DECISION_ENTRY = re.compile(r"D-\d{3}|\*\*(Date|Status|Decision|Rationale):\*\*")
GIT = r"\bgit(?:\.exe)?\s+(?:-[cC]\s+\S+\s+)*"


def block(reason: str) -> None:
    print(f"Blocked by .claude/hooks/guard.py: {reason}", file=sys.stderr)
    sys.exit(2)


def ask(reason: str) -> None:
    decision = {
        "hookEventName": "PreToolUse",
        "permissionDecision": "ask",
        "permissionDecisionReason": reason,
    }
    print(json.dumps({"hookSpecificOutput": decision}))
    sys.exit(0)


def git(cwd: str, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def check_command(command: str, cwd: str) -> None:
    on_main = git(cwd, "branch", "--show-current") == "main"
    pushed = bool(git(cwd, "rev-parse", "--abbrev-ref", "@{upstream}"))

    # Ignore quoted text with spaces, such as commit messages.
    command = re.sub(r"\"[^\"]*\s[^\"]*\"|'[^']*\s[^']*'", "TEXT", command)

    # A compound command may switch branches before it commits.
    for part in re.split(r"&&|\|\||;|\||\n", command):
        switch = re.search(
            GIT + r"(?:switch|checkout)\s+(?:(-c|-b)\s+)?([\w./-]+)\s*$", part
        )
        if switch:
            on_main = switch[2] == "main"
            pushed = pushed and not switch[1]
        if re.search(GIT + r"commit\b", part):
            if on_main:
                block("never commit to main. Create a feature branch first.")
            if re.search(r"--no-verify|\s-n\b", part):
                block("do not skip the pre-commit checks.")
            if "--amend" in part and pushed:
                block("never rewrite history on a pushed branch.")
        if re.search(GIT + r"(?:rebase|filter-branch|filter-repo)\b", part) and pushed:
            block("never rewrite history on a pushed branch.")
        if re.search(GIT + r"merge\b(?!-)", part) and on_main:
            block("never merge into main. The user merges.")
        if re.search(GIT + r"push\b", part):
            if re.search(r"\s--force|\s-[a-zA-Z]*f\b|\s\+\S", part):
                block("never force-push.")
            if on_main or re.search(r"[\s:](?:refs/heads/)?main\b(?![-/.])", part):
                block("never push to main. Open a pull request.")
        if re.search(r"\bgh\s+pr\s+merge\b|\bgh\s+api\b.*/merge\b", part):
            block("never merge a pull request. The user merges.")


def check_edit(tool: str, data: dict, cwd: str) -> None:
    path = Path(cwd, data["file_path"])
    posix = path.as_posix()
    old = data.get("old_string", "")
    new = data.get("new_string", data.get("content", ""))

    if "/docs/specs/" in posix and path.name != "_template.md":
        current = path.read_text(encoding="utf-8") if path.exists() else ""
        if APPROVED.search(current):
            ask("This spec is Approved. Editing it needs your approval.")
        if APPROVED.search(new):
            ask("This marks a spec Approved, which only you can do.")
    if posix.endswith("/docs/decisions.md") and path.exists():
        if tool == "Write" or DECISION_ENTRY.search(old):
            ask("This may change an existing decision entry.")


def main() -> None:
    event = json.load(sys.stdin)
    tool, data = event["tool_name"], event["tool_input"]
    if tool in ("Bash", "PowerShell"):
        check_command(data["command"], event["cwd"])
    elif tool in ("Edit", "Write"):
        check_edit(tool, data, event["cwd"])


if __name__ == "__main__":
    main()
