import pytest

from sudou.policy import (
    check_always_confirm,
    check_dangerous,
    evaluate_tool,
    is_safe_readonly,
    preview_command,
)


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf /",
        "rm -rf /*",
        "sudo rm -rf / --no-preserve-root",
        "rm -rf ~",
        "rm -rf ~/",
        "rm -rf $HOME",
        "rm -rf /home/user",
        "rm -fr /etc",
        "mkfs.ext4 /dev/sda1",
        "dd if=/dev/zero of=/dev/sda bs=1M",
        "echo x > /dev/sda",
        "wipefs -a /dev/nvme0n1",
        "fdisk /dev/sda",
        "parted /dev/sda mklabel gpt",
        ":(){ :|:& };:",
        "chmod -R 777 /",
        "chown -R nobody /",
        "shred -n 3 /dev/sdb",
    ],
)
def test_destructive_commands_are_flagged(command):
    assert check_dangerous(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf build/",
        "rm -rf /home/user/project/build",
        "rm -rf ./node_modules",
        "ls -la",
        "git status",
        "rm note.txt",
        "echo 'hello'",
        "git log --oneline -5",
    ],
)
def test_safe_or_local_commands_are_not_dangerous(command):
    assert check_dangerous(command) is None


@pytest.mark.parametrize(
    "command",
    ["shutdown now", "sudo reboot", "poweroff", "halt", "systemctl poweroff", "sudo init 0", "ls; reboot"],
)
def test_power_commands_always_confirm(command):
    assert check_always_confirm(command) is not None


@pytest.mark.parametrize(
    "command, expected",
    [
        ("ls -la", True),
        ("pwd", True),
        ("git status", True),
        ("git log --oneline -5", True),
        ("git diff HEAD~1", True),
        ("cat README.md", True),
        ("df -h", True),
        ("ollama list", True),
        ("claude --version", True),
        ("ls -la && rm file", False),
        ("ls | wc -l", False),
        ("echo hi > file.txt", False),
        ("ls $(rm x)", False),
        ("sudo ls", False),
        ("rm file.txt", False),
        ("python script.py", False),
        ("git push origin main", False),
        ("git commit -m x", False),
        ("find . -delete", False),
    ],
)
def test_safe_readonly_classifier(command, expected):
    assert is_safe_readonly(command) is expected


@pytest.mark.parametrize("policy", ["ask", "auto", "trusted"])
def test_dangerous_commands_denied_in_every_policy(policy):
    decision = evaluate_tool("run_command", {"command": "rm -rf /"}, "medium", policy)
    assert decision.action == "deny"
    assert decision.risk == "high"


@pytest.mark.parametrize("policy", ["ask", "auto", "trusted"])
def test_power_commands_confirm_even_in_trusted(policy):
    decision = evaluate_tool("run_command", {"command": "shutdown now"}, "medium", policy)
    assert decision.action == "confirm"
    assert "confirmation" in decision.reason.lower()


def test_ask_policy_confirms_commands_and_apps_but_allows_low_risk():
    assert evaluate_tool("run_command", {"command": "ls -la"}, "medium", "ask").action == "confirm"
    assert evaluate_tool("claude_code", {"task": "fix tests"}, "high", "ask").action == "confirm"
    assert evaluate_tool("open_app", {"app": "firefox"}, "medium", "ask").action == "confirm"
    assert evaluate_tool("open_url", {"url": "https://example.com"}, "low", "ask").action == "allow"
    assert evaluate_tool("get_time", {}, "low", "ask").action == "allow"


def test_auto_policy_allows_safe_readonly_but_confirms_rest():
    assert evaluate_tool("run_command", {"command": "ls -la"}, "medium", "auto").action == "allow"
    assert evaluate_tool("run_command", {"command": "git status"}, "medium", "auto").action == "allow"
    assert evaluate_tool("run_command", {"command": "rm file.txt"}, "medium", "auto").action == "confirm"
    assert evaluate_tool("run_command", {"command": "ls; rm file"}, "medium", "auto").action == "confirm"
    assert evaluate_tool("claude_code", {"task": "fix tests"}, "high", "auto").action == "confirm"
    assert evaluate_tool("open_app", {"app": "firefox"}, "medium", "auto").action == "allow"


def test_trusted_policy_allows_everything_not_blocked():
    assert evaluate_tool("run_command", {"command": "make build"}, "medium", "trusted").action == "allow"
    assert evaluate_tool("claude_code", {"task": "fix tests"}, "high", "trusted").action == "allow"
    assert evaluate_tool("open_app", {"app": "firefox"}, "medium", "trusted").action == "allow"


def test_invalid_policy_falls_back_to_ask():
    assert evaluate_tool("run_command", {"command": "ls"}, "medium", "yolo").action == "confirm"


def test_preview_command():
    text = preview_command({"command": "echo hi", "cwd": "project"})
    assert text.startswith("$ echo hi")
    assert "project" in text
    long_text = preview_command({"command": "x" * 1000}, max_len=100)
    assert len(long_text) == 100 and long_text.endswith("…")
