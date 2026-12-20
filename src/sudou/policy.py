"""Command-execution safety policy.

Policy modes
------------
``ask``      Confirm every state-changing or command-executing action.
``auto``     Auto-run clearly read-only shell commands (and low-risk tools);
             confirm everything else.
``trusted``  Auto-run everything that is not blocked outright.

A small set of destructive commands is always denied, and commands that can
power off or reboot the machine always require confirmation — even in
``trusted`` mode.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

VALID_POLICIES = ("ask", "auto", "trusted")

_DANGEROUS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\brm\s+(?:-[a-zA-Z]*[rf][a-zA-Z]*\s+|--recursive\s+|--force\s+)+(?:--no-preserve-root\s+)?(?:/\*?|~/?|\$HOME/?|/home(?:/[^/\s]+)?/?|/etc/?|/usr/?|/var/?|/boot/?)(?:\s|$|[;&|])"),
        "recursive delete of a system or home directory",
    ),
    (re.compile(r"\brm\s+[^;&|]*--no-preserve-root\b"), "--no-preserve-root delete"),
    (re.compile(r"\bmkfs(?:\.[a-z0-9]+)?\b"), "filesystem formatting (mkfs)"),
    (re.compile(r"\bdd\b[^;&|]*\bof=/dev/"), "raw disk overwrite with dd"),
    (re.compile(r">\s*/dev/(?:sd|nvme|hd|vd|mmcblk|xvd)"), "raw disk overwrite via redirection"),
    (re.compile(r"\bwipefs\b"), "filesystem signature wiping (wipefs)"),
    (re.compile(r"\b(?:fdisk|sfdisk|sgdisk|parted|gdisk)\b[^;&|]*/dev/"), "partition table modification"),
    (re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"), "fork bomb"),
    (re.compile(r"\bchmod\s+(?:-R|--recursive)\s+777\s+/(?:\s|$|[;&|])"), "chmod 777 on /"),
    (re.compile(r"\bchown\s+(?:-R|--recursive)\s+\S+\s+/(?:\s|$|[;&|])"), "chown on /"),
    (re.compile(r"\b(?:shred|wipe)\b[^;&|]*/dev/(?:sd|nvme|hd|vd|mmcblk)"), "disk shredding"),
]

_ALWAYS_CONFIRM: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?:^|[;&|]\s*)(?:sudo\s+)?(?:shutdown|reboot|poweroff|halt)\b"), "system power command"),
    (re.compile(r"(?:^|[;&|]\s*)(?:sudo\s+)?(?:init|telinit)\s+[06]\b"), "system runlevel change"),
    (re.compile(r"(?:^|[;&|]\s*)(?:sudo\s+)?systemctl\s+(?:poweroff|reboot|halt|kexec|soft-reboot)\b"), "system power command"),
]

# Read-only commands that `auto` mode may run without asking.  Anything with
# shell metacharacters, subshells or redirection is never auto-approved.
_SAFE_COMMANDS = re.compile(
    r"^(?:"
    r"ls|pwd|cat|head|tail|wc|file|stat|du|df|free|uptime|uname|whoami|id|date|cal|"
    r"which|whereis|type|echo|printf|env|printenv|hostname|lsblk|findmnt|ps|pgrep|"
    r"lscpu|lsusb|lspci|nvidia-smi|ip\s+(?:a|addr|address|r|route)|ss\s+-[a-z]+|"
    r"git\s+(?:status|log|diff|show|branch|remote\s+-v|rev-parse|describe|blame)(?=\s|$)|"
    r"ollama\s+(?:list|ps|show|--version)(?=\s|$)|"
    r"[\w./-]+\s+--(?:version|help)"
    r")(?:\s|$)"
)
_SHELL_META = re.compile(r"[;&|<>`$(){}\[\]\n\r]|>>|<<")

DANGEROUS_DENY_MESSAGE = (
    "Blocked by Sudou's safety policy: this command looks destructive. "
    "Ask the user to run it themselves if it is really intended."
)


@dataclass
class PolicyDecision:
    action: str  # "allow" | "confirm" | "deny"
    risk: str  # "low" | "medium" | "high"
    reason: str = ""


def check_dangerous(command: str) -> str | None:
    """Return a short reason if *command* is on the always-deny list."""

    for pattern, reason in _DANGEROUS:
        if pattern.search(command):
            return reason
    return None


def check_always_confirm(command: str) -> str | None:
    for pattern, reason in _ALWAYS_CONFIRM:
        if pattern.search(command):
            return reason
    return None


def is_safe_readonly(command: str) -> bool:
    cmd = command.strip()
    if not cmd or _SHELL_META.search(cmd):
        return False
    if len(cmd) > 400:
        return False
    return bool(_SAFE_COMMANDS.match(cmd))


def evaluate_tool(tool_name: str, arguments: dict[str, Any], base_risk: str, policy: str) -> PolicyDecision:
    """Decide whether a tool invocation may run, needs confirmation, or is denied."""

    if policy not in VALID_POLICIES:
        policy = "ask"

    if tool_name == "run_command":
        command = str(arguments.get("command") or "").strip()
        dangerous = check_dangerous(command)
        if dangerous:
            return PolicyDecision("deny", "high", f"Blocked destructive command ({dangerous})")
        always = check_always_confirm(command)
        if always:
            return PolicyDecision("confirm", "high", f"Requires confirmation: {always}")
        if policy == "trusted":
            return PolicyDecision("allow", "medium", "Allowed by trusted policy")
        if policy == "auto" and is_safe_readonly(command):
            return PolicyDecision("allow", "low", "Read-only command auto-approved")
        if policy == "ask":
            return PolicyDecision("confirm", "medium", "Shell commands need approval under the 'ask' policy")
        return PolicyDecision("confirm", "medium", "Command needs approval under the 'auto' policy")

    if tool_name == "claude_code":
        if policy == "trusted":
            return PolicyDecision("allow", "high", "Allowed by trusted policy")
        return PolicyDecision("confirm", "high", "Claude Code can edit files and run commands")

    if tool_name == "open_app":
        if policy in ("auto", "trusted"):
            return PolicyDecision("allow", "medium", f"Allowed by {policy} policy")
        return PolicyDecision("confirm", "medium", "Launching an application needs approval under the 'ask' policy")

    # Low-risk, non-mutating tools (get_time, open_url) are always allowed.
    if base_risk == "low":
        return PolicyDecision("allow", "low", "Low-risk tool")
    if policy == "trusted":
        return PolicyDecision("allow", base_risk, "Allowed by trusted policy")
    return PolicyDecision("confirm", base_risk, "Tool requires approval")


def preview_command(arguments: dict[str, Any], max_len: int = 400) -> str:
    command = str(arguments.get("command") or "").strip()
    cwd = arguments.get("cwd")
    text = f"$ {command}"
    if cwd:
        text += f"   (in {cwd})"
    if len(text) > max_len:
        text = text[: max_len - 1] + "…"
    return text
