"""Blocking Unix-socket client for the Sudou daemon (used by the CLI and the app)."""

from __future__ import annotations

import json
import select
import socket
import time
from typing import Any


class DaemonNotRunning(RuntimeError):
    pass


class SudouClient:
    """Line-delimited JSON client.  Thread-safe for one sender thread + one reader thread."""

    def __init__(self, socket_path: str, role: str = "ui", connect_timeout: float = 3.0) -> None:
        self.socket_path = str(socket_path)
        self.role = role
        self.connect_timeout = connect_timeout
        self.sock: socket.socket | None = None
        self._buf = b""

    # ------------------------------------------------------------------ lifecycle
    def connect(self) -> "SudouClient":
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.connect_timeout)
        try:
            sock.connect(self.socket_path)
        except OSError as exc:
            sock.close()
            raise DaemonNotRunning(
                f"Sudou daemon is not running at {self.socket_path} ({exc})"
            ) from exc
        self.sock = sock
        self._buf = b""
        self.send({"type": "hello", "role": self.role})
        return self

    def close(self) -> None:
        sock = self.sock
        self.sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    # ---------------------------------------------------------------------- I/O
    def send(self, obj: dict[str, Any]) -> None:
        sock = self.sock
        if sock is None:
            raise ConnectionError("Client is not connected")
        data = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        sock.sendall(data)

    def recv(self, timeout: float | None = 30.0) -> dict[str, Any] | None:
        """Return the next event, or None if *timeout* elapses first."""

        sock = self.sock
        if sock is None:
            raise ConnectionError("Client is not connected")
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            idx = self._buf.find(b"\n")
            if idx != -1:
                line = self._buf[:idx]
                self._buf = self._buf[idx + 1 :]
                if not line.strip():
                    continue
                return json.loads(line.decode("utf-8"))
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
            else:
                remaining = None
            try:
                readable, _, _ = select.select([sock], [], [], remaining)
            except (OSError, ValueError) as exc:
                raise ConnectionError(f"Connection error: {exc}") from exc
            if not readable:
                return None
            try:
                chunk = sock.recv(65536)
            except (OSError, ValueError) as exc:
                raise ConnectionError(f"Connection error: {exc}") from exc
            if not chunk:
                raise ConnectionError("Sudou daemon closed the connection")
            self._buf += chunk

    def wait_for(self, predicate: Any, timeout: float | None = 10.0) -> dict[str, Any] | None:
        """Read events until one satisfies *predicate* (other events are dropped)."""

        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
            else:
                remaining = None
            event = self.recv(timeout=remaining)
            if event is None:
                return None
            if predicate(event):
                return event
