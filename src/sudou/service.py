"""Helpers for installing the user-level systemd service and desktop launcher."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from pathlib import Path


ICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#6D8BFF"/>
      <stop offset="1" stop-color="#3B2E8C"/>
    </linearGradient>
  </defs>
  <rect x="4" y="4" width="120" height="120" rx="30" fill="url(#bg)"/>
  <circle cx="64" cy="64" r="9" fill="#FFFFFF"/>
  <path d="M47 47 a24 24 0 0 0 0 34" fill="none" stroke="#BFD0FF" stroke-width="7" stroke-linecap="round"/>
  <path d="M81 47 a24 24 0 0 1 0 34" fill="none" stroke="#BFD0FF" stroke-width="7" stroke-linecap="round"/>
  <path d="M30 36 a42 42 0 0 0 0 56" fill="none" stroke="#7EF0DD" stroke-width="7" stroke-linecap="round"/>
  <path d="M98 36 a42 42 0 0 1 0 56" fill="none" stroke="#7EF0DD" stroke-width="7" stroke-linecap="round"/>
</svg>
"""


def _quote_exec(value: str) -> str:
    # systemd ExecStart supports double-quoted arguments.
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def systemd_unit_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "systemd" / "user" / "sudou.service"


def desktop_entry_path() -> Path:
    return Path.home() / ".local" / "share" / "applications" / "sudou.desktop"


def icon_path() -> Path:
    return Path.home() / ".local" / "share" / "icons" / "hicolor" / "scalable" / "apps" / "sudou.svg"


def render_systemd_unit(python: str, config_path: str | None = None, socket_path: str | None = None) -> str:
    args = [python, "-m", "sudou", "daemon"]
    if config_path:
        args += ["--config", config_path]
    if socket_path:
        args += ["--socket", socket_path]
    exec_start = " ".join(_quote_exec(a) for a in args)
    return f"""[Unit]
Description=Sudou voice-first AI assistant daemon
After=graphical-session.target pipewire.service pulseaudio.service
Wants=pipewire.service

[Service]
Type=simple
ExecStart={exec_start}
Restart=on-failure
RestartSec=3
# The voice pipeline and local ML models are memory hungry; let systemd manage.
TimeoutStopSec=15

[Install]
WantedBy=default.target
"""


def render_desktop_entry(python: str, config_path: str | None = None) -> str:
    args = [python, "-m", "sudou", "app"]
    if config_path:
        args += ["--config", config_path]
    exec_line = " ".join(shlex.quote(a) for a in args)
    return f"""[Desktop Entry]
Type=Application
Name=Sudou
GenericName=Voice AI Assistant
Comment=Voice-first AI assistant with wake word "Sudou"
Exec={exec_line}
Icon=sudou
Terminal=false
Categories=Utility;AudioVideo;Audio;
StartupNotify=false
StartupWMClass=sudou
"""


def _run_systemctl(*args: str) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            ["systemctl", "--user", *args],
            capture_output=True,
            text=True,
            timeout=20,
        )
        return proc.returncode, (proc.stdout + proc.stderr).strip()
    except Exception as exc:  # pragma: no cover - depends on host
        return 1, str(exc)


def install_service(
    python: str,
    *,
    config_path: str | None = None,
    enable: bool = False,
) -> dict[str, object]:
    unit_path = systemd_unit_path()
    unit_path.parent.mkdir(parents=True, exist_ok=True)
    unit_path.write_text(render_systemd_unit(python, config_path), encoding="utf-8")

    desktop_path = desktop_entry_path()
    desktop_path.parent.mkdir(parents=True, exist_ok=True)
    desktop_path.write_text(render_desktop_entry(python, config_path), encoding="utf-8")

    icon = icon_path()
    icon.parent.mkdir(parents=True, exist_ok=True)
    icon.write_text(ICON_SVG, encoding="utf-8")

    messages: list[str] = []
    code, output = _run_systemctl("daemon-reload")
    messages.append(f"systemctl --user daemon-reload -> {code}")
    if enable:
        code, output = _run_systemctl("enable", "--now", "sudou.service")
        messages.append(f"systemctl --user enable --now sudou.service -> {code} {output}")
    else:
        messages.append("Service written but not enabled. Enable it with: systemctl --user enable --now sudou.service")
    return {
        "unit": str(unit_path),
        "desktop": str(desktop_path),
        "icon": str(icon),
        "messages": messages,
    }


def uninstall_service(*, disable: bool = False) -> dict[str, object]:
    messages: list[str] = []
    if disable:
        code, output = _run_systemctl("disable", "--now", "sudou.service")
        messages.append(f"systemctl --user disable --now sudou.service -> {code} {output}")
    removed: list[str] = []
    for path in (systemd_unit_path(), desktop_entry_path(), icon_path()):
        try:
            if path.exists():
                path.unlink()
                removed.append(str(path))
        except OSError as exc:
            messages.append(f"Could not remove {path}: {exc}")
    code, _output = _run_systemctl("daemon-reload")
    messages.append(f"systemctl --user daemon-reload -> {code}")
    return {"removed": removed, "messages": messages}
