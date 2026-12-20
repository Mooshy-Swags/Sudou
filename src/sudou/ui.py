"""PySide6 desktop interface for the Sudou daemon.

The app is a thin IPC client: it never loads speech models itself, so the
daemon keeps listening in the background and the window can be opened only
when needed (wake word, approval request, or manually).
"""

from __future__ import annotations

import copy
import math
import os
import random
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QCursor,
    QFont,
    QFontDatabase,
    QFontMetrics,
    QHelpEvent,
    QIcon,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
    QShortcut,
    QTextDocument,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSystemTrayIcon,
    QTabWidget,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from .client import DaemonNotRunning, SudouClient
from .tts import voice_display, voice_keys_for

# ------------------------------------------------------------------ palette

BG = "#0E1015"
SURFACE = "#161A22"
SURFACE2 = "#1D2330"
BORDER = "#2A3242"
TEXT = "#E9EDF5"
MUTED = "#8D98AC"
ACCENT = "#7C9CFF"
TEAL = "#5EEAD4"
AMBER = "#FBBF24"
RED = "#F87171"
GREEN = "#34D399"
PURPLE = "#C084FC"

ORB_COLORS = {
    "listening": ACCENT,
    "awake": TEAL,
    "thinking": AMBER,
    "speaking": PURPLE,
    "confirm": AMBER,
    "paused": "#64748B",
    "error": RED,
    "disabled": "#64748B",
    "starting": "#94A3B8",
    "idle": TEAL,
}

_QSS = """
* { font-family: "Inter", "Noto Sans", "Noto Sans CJK JP", "DejaVu Sans", sans-serif; color: $TEXT; }
QToolTip { background: $SURFACE2; color: $TEXT; border: 1px solid #3B475D; border-radius: 7px; padding: 6px 9px; font-size: 12px; }
QMainWindow, QDialog { background: $BG; }
QWidget#central, QWidget#regularUi { background: $BG; }
QWidget#particleField { background: #05060A; }
QFrame#header { background: #12151C; border-bottom: 1px solid $BORDER; }
QLabel#brandTitle { font-size: 20px; font-weight: 800; letter-spacing: 0.3px; }
QLabel#brandSub { color: $MUTED; font-size: 11px; }
QLabel#pill { background: $SURFACE2; border: 1px solid $BORDER; border-radius: 11px; padding: 4px 10px; color: #B7C2D6; font-size: 11.5px; font-weight: 600; }
QPushButton { background: $SURFACE2; border: 1px solid $BORDER; border-radius: 9px; padding: 7px 13px; color: $TEXT; font-weight: 600; font-size: 13px; }
QPushButton:hover { background: #262E3E; border-color: #3B475D; }
QPushButton:pressed { background: #1A202C; }
QPushButton:disabled { color: #586277; background: #151922; border-color: #222938; }
QPushButton#primaryButton { background: $ACCENT; color: #0B1020; border: none; padding: 8px 18px; font-weight: 800; }
QPushButton#primaryButton:hover { background: #93AEFF; }
QPushButton#primaryButton:disabled { background: #3C4A72; color: #8794B4; }
QPushButton#ghostButton { background: transparent; border: 1px solid transparent; color: $MUTED; padding: 5px 9px; font-weight: 600; }
QPushButton#ghostButton:hover { color: $TEXT; background: $SURFACE2; }
QPushButton#historyDeleteButton { background: #231419; border: 1px solid #4A222B; color: #FFB4B4; padding: 5px 11px; font-size: 12.5px; font-weight: 600; }
QPushButton#historyDeleteButton:hover { background: #331A21; border-color: #6B2B36; color: #FFD6D6; }
QPushButton#historyDeleteButton:disabled { background: #171319; border-color: #2B2228; color: #62555A; }
QPushButton#stopSpeakButton { background: #2B2038; border: 1px solid #5B3F7A; color: #E9D5FF; padding: 6px 12px; font-size: 12.5px; font-weight: 700; }
QPushButton#stopSpeakButton:hover { background: #3A2A4D; border-color: #8B5CF6; color: #F5ECFF; }
QPushButton#stopSpeakButton:pressed { background: #241A30; }
QPushButton#suggestion { background: $SURFACE; border: 1px solid $BORDER; border-radius: 12px; padding: 11px 14px; color: $TEXT; font-weight: 500; font-size: 13px; text-align: left; }
QPushButton#suggestion:hover { border-color: $ACCENT; background: #1A2130; }
QFrame#voiceCard { background: #131720; border: 1px solid $BORDER; border-radius: 16px; }
QLabel#voiceTitle { font-size: 17px; font-weight: 800; }
QLabel#voiceHint { color: $MUTED; font-size: 12.5px; }
QLabel#caption { color: #B9C6DD; font-size: 12.5px; font-weight: 500; }
QLabel#banner { background: #3A1D24; color: #FFD6D6; border-bottom: 1px solid #6B2B36; padding: 9px 16px; font-size: 13px; }
QScrollArea#chatScroll { background: transparent; border: none; }
QWidget#chatContainer { background: transparent; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 4px 2px 4px 2px; }
QScrollBar::handle:vertical { background: #2C3547; border-radius: 4px; min-height: 30px; }
QScrollBar::handle:vertical:hover { background: #3B465C; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QFrame#userBubble { background: #2C3D73; border: 1px solid #3D55A0; border-radius: 16px; }
QFrame#assistantBubble { background: #181D27; border: 1px solid $BORDER; border-radius: 16px; }
QFrame#userBubble QLabel, QFrame#assistantBubble QLabel { background: transparent; font-size: 14px; }
QLabel#bubbleMeta { color: #AEBBE8; font-size: 10px; font-weight: 800; letter-spacing: 1px; }
QFrame#toolCard { background: #131822; border: 1px solid $BORDER; border-radius: 12px; }
QLabel#toolPreview { font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace; font-size: 12.5px; color: #CBD6EC; }
QLabel#toolStatus { font-size: 11px; font-weight: 800; }
QLabel#toolResult { color: $MUTED; font-size: 12px; }
QLabel#chip { background: #141B26; border: 1px solid #243247; border-radius: 11px; color: $MUTED; font-size: 11.5px; padding: 4px 12px; }
QLabel#chipError { background: #2A171B; border: 1px solid #5A2832; border-radius: 11px; color: #FFB4B4; font-size: 11.5px; padding: 4px 12px; }
QFrame#emptyState { background: transparent; }
QLabel#emptyTitle { font-size: 24px; font-weight: 800; }
QLabel#emptyText { color: $MUTED; font-size: 14px; }
QFrame#footer { background: transparent; }
QProgressBar#tokenBar { background: #1C2330; border: none; border-radius: 3px; max-height: 6px; min-height: 6px; }
QProgressBar#tokenBar::chunk { background: $ACCENT; border-radius: 3px; }
QLabel#footerLabel { color: $MUTED; font-size: 11.5px; }
QFrame#inputBar { background: #12151C; border-top: 1px solid $BORDER; }
QLineEdit#messageInput { background: #0F131A; border: 1px solid $BORDER; border-radius: 12px; padding: 11px 14px; font-size: 14px; }
QLineEdit#messageInput:focus { border-color: $ACCENT; }
QLineEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox { background: #0F131A; border: 1px solid $BORDER; border-radius: 8px; padding: 6px 9px; font-size: 13px; selection-background-color: #3B4F8F; }
QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color: $ACCENT; }
QLineEdit:read-only { color: #AAB5C9; background: #12161E; }
QComboBox::drop-down { border: none; width: 22px; }
QComboBox QAbstractItemView { background: $SURFACE2; border: 1px solid $BORDER; selection-background-color: #33457F; outline: 0; padding: 4px; }
QCheckBox { spacing: 8px; font-size: 13px; }
QCheckBox::indicator { width: 16px; height: 16px; border-radius: 4px; border: 1px solid #44506A; background: #0F131A; }
QCheckBox::indicator:checked { background: $ACCENT; border-color: $ACCENT; }
QCheckBox::indicator:hover { border-color: $ACCENT; }
QTabWidget::pane { border: 1px solid $BORDER; border-radius: 10px; top: -1px; background: #12161E; }
QTabBar::tab { background: transparent; color: $MUTED; padding: 8px 14px; border-bottom: 2px solid transparent; font-weight: 700; font-size: 12.5px; }
QTabBar::tab:selected { color: $TEXT; border-bottom: 2px solid $ACCENT; }
QTabBar::tab:hover { color: $TEXT; }
QScrollArea#formScroll { background: transparent; border: none; }
QWidget#formContent { background: transparent; }
QGroupBox { background: #10141C; border: 1px solid $BORDER; border-radius: 10px; margin-top: 14px; padding: 14px 14px 12px 14px; }
QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; left: 12px; padding: 0 6px; color: $ACCENT; font-weight: 800; font-size: 12px; }
QLabel#dialogTitle { font-size: 19px; font-weight: 800; }
QLabel#dialogHint { color: $MUTED; font-size: 12.5px; }
QLabel#formLabel { color: #AEB9CD; font-size: 12.5px; }
QLabel#formNote { color: $MUTED; font-size: 11.5px; }
QLabel#riskBadge { font-size: 10.5px; font-weight: 800; letter-spacing: 0.6px; padding: 4px 9px; border-radius: 8px; }
QPlainTextEdit#previewBox { background: #0C1017; border: 1px solid $BORDER; border-radius: 10px; font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace; font-size: 13px; padding: 8px; }
QPushButton#approveButton { background: $ACCENT; color: #0B1020; border: none; padding: 9px 20px; font-weight: 800; }
QPushButton#approveButton:hover { background: #93AEFF; }
QPushButton#dangerButton { background: #3A1D24; color: #FFB4B4; border: 1px solid #6B2B36; padding: 9px 20px; }
QPushButton#dangerButton:hover { background: #4A242D; }
QMenu { background: #1A1F2B; border: 1px solid $BORDER; border-radius: 8px; padding: 6px; }
QMenu::item { padding: 6px 18px 6px 14px; border-radius: 6px; color: $TEXT; font-size: 13px; }
QMenu::item:selected { background: #2A3550; }
QMenu::item:disabled { color: $MUTED; }
QMenu::separator { height: 1px; background: $BORDER; margin: 5px 8px; }
"""


def _stylesheet() -> str:
    tokens = {
        "$BG": BG,
        "$SURFACE": SURFACE,
        "$SURFACE2": SURFACE2,
        "$BORDER": BORDER,
        "$TEXT": TEXT,
        "$MUTED": MUTED,
        "$ACCENT": ACCENT,
    }
    css = _QSS
    # Replace longer tokens first so "$SURFACE" does not corrupt "$SURFACE2".
    for key in sorted(tokens, key=len, reverse=True):
        css = css.replace(key, tokens[key])
    return css


def _fmt_tokens(value: int) -> str:
    if value >= 1000:
        text = f"{value / 1000:.1f}k"
        return text.replace(".0k", "k")
    return str(value)


# --------------------------------------------------------- text measurement
# QLabel's own size hints for wrapped text are unreliable inside layouts with
# Maximum/Fixed size policies, which clips chat bubbles.  We measure the text
# ourselves with QFontMetrics (plain) or QTextDocument (Markdown) and give each
# label an explicit width and height.

TEXT_MAX_WIDTH = 600


def _measure_plain_text(text: str, font: QFont, max_width: int = TEXT_MAX_WIDTH) -> tuple[int, int]:
    fm = QFontMetrics(font)
    lines = text.split("\n") or [""]
    longest = max((fm.horizontalAdvance(line) for line in lines), default=0)
    if longest <= max_width:
        width = max(24, longest + 2)
        height = max(fm.lineSpacing(), len(lines) * fm.lineSpacing()) + 2
        return width, height
    flags = int(Qt.TextFlag.TextWordWrap) | int(Qt.TextFlag.TextExpandTabs)
    rect = fm.boundingRect(0, 0, max_width, 100000, flags, text)
    return max_width, max(fm.lineSpacing(), rect.height()) + 2


def _measure_markdown_text(text: str, font: QFont, max_width: int = TEXT_MAX_WIDTH) -> tuple[int, int]:
    doc = QTextDocument()
    doc.setDefaultFont(font)
    doc.setDocumentMargin(0)
    doc.setMarkdown(text)
    doc.setTextWidth(max_width)
    ideal = doc.idealWidth()
    width = int(min(max_width, max(24, ideal + 1)))
    doc.setTextWidth(width)
    height = int(max(font.pixelSize() if font.pixelSize() > 0 else 14, doc.size().height())) + 4
    return width, height


def _configure_plain_label(label: QLabel, text: str, font_px: int, max_width: int, extra_w: int = 0, extra_h: int = 0) -> None:
    font = QFont(label.font())
    font.setPixelSize(font_px)
    label.setFont(font)
    width, height = _measure_plain_text(text, font, max_width)
    label.setWordWrap(True)
    label.setFixedWidth(width + extra_w)
    label.setFixedHeight(height + extra_h)


def make_app_icon() -> QIcon:
    pm = QPixmap(128, 128)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    grad = QLinearGradient(0, 0, 128, 128)
    grad.setColorAt(0.0, QColor("#6D8BFF"))
    grad.setColorAt(1.0, QColor("#3B2E8C"))
    painter.setBrush(QBrush(grad))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRoundedRect(QRectF(4, 4, 120, 120), 30, 30)
    for color, rect, start, span, width in (
        ("#BFD0FF", QRectF(40, 44, 48, 40), 150, 120, 7),
        ("#BFD0FF", QRectF(40, 44, 48, 40), 30, -120 - 360, 7),
        ("#7EF0DD", QRectF(22, 30, 84, 68), 150, 120, 7),
        ("#7EF0DD", QRectF(22, 30, 84, 68), 30, -120 - 360, 7),
    ):
        pen = QPen(QColor(color), width)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawArc(rect, start * 16, span * 16)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(QColor("#FFFFFF")))
    painter.drawEllipse(QPointF(64, 64), 9, 9)
    painter.end()
    return QIcon(pm)


# ------------------------------------------------------------------ IPC thread


class DaemonClient(QThread):
    """Owns the socket in a background thread and emits daemon events as Qt signals."""

    eventReceived = Signal(dict)
    connectionChanged = Signal(bool, str)

    def __init__(self, socket_path: str) -> None:
        super().__init__()
        self.socket_path = socket_path
        self._stop = threading.Event()
        self._send_lock = threading.Lock()
        self._client: SudouClient | None = None

    def run(self) -> None:  # noqa: D401 - QThread entry point
        while not self._stop.is_set():
            client = SudouClient(self.socket_path, role="ui", connect_timeout=2.0)
            try:
                client.connect()
            except (DaemonNotRunning, OSError) as exc:
                self.connectionChanged.emit(False, str(exc))
                self._stop.wait(1.5)
                continue
            with self._send_lock:
                self._client = client
            self.connectionChanged.emit(True, "")
            reason = "Connection lost — reconnecting…"
            try:
                while not self._stop.is_set():
                    event = client.recv(timeout=0.25)
                    if event is not None:
                        self.eventReceived.emit(event)
            except ConnectionError as exc:
                reason = f"{exc} — reconnecting…"
            except Exception as exc:  # pragma: no cover - defensive
                reason = f"Connection error: {exc} — reconnecting…"
            finally:
                with self._send_lock:
                    self._client = None
                client.close()
            if not self._stop.is_set():
                self.connectionChanged.emit(False, reason)
                self._stop.wait(1.5)

    def send(self, obj: dict[str, Any]) -> bool:
        with self._send_lock:
            client = self._client
            if client is None:
                return False
            try:
                client.send(obj)
                return True
            except Exception:
                return False

    def stop(self) -> None:
        self._stop.set()
        self.wait(3000)


# ------------------------------------------------------------------ widgets


class StatusOrb(QWidget):
    """Animated status orb; clickable to toggle Listening mode or stop speech."""

    clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(58, 58)
        self._state = "starting"
        self._phase = 0.0
        self._interactive = False
        self._hover = False
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(40)

    def set_state(self, state: str) -> None:
        if state != self._state:
            self._state = state
            self.update()

    def set_interactive(self, interactive: bool) -> None:
        """Enable or disable click/keyboard activation and show the hand cursor."""

        interactive = bool(interactive)
        if interactive == self._interactive:
            return
        self._interactive = interactive
        if not interactive:
            self._hover = False
        self.setCursor(Qt.CursorShape.PointingHandCursor if interactive else Qt.CursorShape.ArrowCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus if interactive else Qt.FocusPolicy.NoFocus)
        self.update()

    @property
    def interactive(self) -> bool:
        return self._interactive

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if self._interactive and event.button() == Qt.MouseButton.LeftButton:
            self.setFocus()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if (
            self._interactive
            and event.button() == Qt.MouseButton.LeftButton
            and self.rect().contains(event.position().toPoint())
        ):
            self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if (
            self._interactive
            and not event.isAutoRepeat()
            and event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter)
        ):
            self.clicked.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def enterEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if self._interactive:
            self._hover = True
            self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if self._hover:
            self._hover = False
            self.update()
        super().leaveEvent(event)

    def _tick(self) -> None:
        if self._state in ("listening", "awake", "thinking", "speaking", "confirm", "starting"):
            self._phase = (self._phase + 0.035) % 1.0
            self.update()

    def paintEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor(ORB_COLORS.get(self._state, "#94A3B8"))
        cx, cy = self.width() / 2.0, self.height() / 2.0
        animated = self._state in ("listening", "awake", "thinking", "speaking", "confirm", "starting")
        if self._interactive and self._hover:
            halo = QColor(color)
            halo.setAlphaF(0.22)
            painter.setPen(QPen(halo, 1.6))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(cx, cy), 26.0, 26.0)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for i in range(3):
            if animated:
                progress = (self._phase + i / 3.0) % 1.0
                radius = 9.0 + progress * 17.0
                c = QColor(color)
                c.setAlphaF(max(0.0, 0.55 * (1.0 - progress)))
                painter.setPen(QPen(c, 2.2))
            else:
                radius = 15.0 + i * 5.0
                c = QColor(color)
                c.setAlphaF(0.22 - i * 0.06 if self._state not in ("error",) else 0.35 - i * 0.08)
                painter.setPen(QPen(c, 2.0))
            painter.drawEllipse(QPointF(cx, cy), radius, radius)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(color))
        painter.drawEllipse(QPointF(cx, cy), 8.5, 8.5)
        painter.end()


class ParticleField(QWidget):
    """Futuristic 3D particle field used by the chromeless particle mode.

    A perspective-projected cloud of glowing particles floats in a deep field
    with orbital HUD rings and a neural constellation of links.  The look is
    driven by the same state colours as the normal voice orb: blue while waiting
    for the wake word, green while listening, amber while thinking, purple while
    speaking.  Entering the speaking state pulls the whole cloud into a bright
    central core whose waveform, glow and shockwaves follow Sudou's real TTS
    loudness; in Listening mode the cloud reacts to the user's microphone level
    and emits green attention ripples.  No text or controls are drawn.
    """

    STATE_COLORS = dict(ORB_COLORS)
    MODE_PARAMS = {
        # spread: cloud radius, pull: collapse to centre, swirl: orbital speed,
        # core/glow: central light, links: constellation visibility
        "listening": {"spread": 1.00, "pull": 0.00, "swirl": 0.18, "core": 0.22, "glow": 0.30, "links": 0.25},
        "starting": {"spread": 1.00, "pull": 0.00, "swirl": 0.18, "core": 0.18, "glow": 0.24, "links": 0.18},
        "idle": {"spread": 0.95, "pull": 0.00, "swirl": 0.14, "core": 0.15, "glow": 0.20, "links": 0.18},
        "awake": {"spread": 0.88, "pull": 0.08, "swirl": 0.30, "core": 0.30, "glow": 0.45, "links": 0.45},
        "thinking": {"spread": 0.74, "pull": 0.22, "swirl": 1.10, "core": 0.34, "glow": 0.40, "links": 0.55},
        "speaking": {"spread": 0.52, "pull": 0.90, "swirl": 0.55, "core": 1.00, "glow": 1.00, "links": 0.70},
        "confirm": {"spread": 0.70, "pull": 0.28, "swirl": 0.42, "core": 0.48, "glow": 0.55, "links": 0.45},
        "paused": {"spread": 1.08, "pull": 0.00, "swirl": 0.04, "core": 0.06, "glow": 0.10, "links": 0.08},
        "error": {"spread": 1.12, "pull": 0.00, "swirl": 0.85, "core": 0.20, "glow": 0.35, "links": 0.12},
        "disabled": {"spread": 1.08, "pull": 0.00, "swirl": 0.04, "core": 0.06, "glow": 0.10, "links": 0.08},
    }

    N_DUST = 620
    N_NODES = 84
    N_STARS = 170
    CAMERA = 5.0
    FOCAL = 3.4
    SCREEN_K = 0.38

    clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("particleField")
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self._state = "listening"
        self._interactive = False
        self._hover = False
        self._hover_mix = 0.0
        self._pressed = False
        self._hit_radius = 80.0
        self._tooltips_enabled = True
        self._time = 0.0
        self._phase = 0.0
        self._spin = 0.0
        self._rot_y = 0.0
        self._level = 0.06
        self._prev_level = 0.06
        self._attention = 0.0
        self._prev_attention = 0.0
        self._real_level = 0.0
        self._real_ts = -10.0
        self._real_mic = 0.0
        self._mic_ts = -10.0
        self._last_tick = time.monotonic()
        self._last_ripple = -10.0
        self._last_mic_ripple = -10.0
        self._rng = random.Random(20261219)
        self._sparks: list[dict[str, float]] = []
        self._ripples: list[dict[str, float]] = []
        self._level_history = np.zeros(96, dtype=np.float64)

        rng = np.random.default_rng(20261219)
        self._dust_base, self._dust_dir, self._dust_r = self._make_cloud(rng, self.N_DUST, 0.15, 1.55)
        self._dust_phase = rng.uniform(0.0, math.tau, self.N_DUST)
        self._dust_speed = rng.uniform(0.55, 1.45, self.N_DUST) * rng.choice([-1.0, 1.0], self.N_DUST)
        self._dust_size = rng.uniform(0.55, 2.05, self.N_DUST)
        self._dust_bright = rng.uniform(0.45, 1.15, self.N_DUST)
        self._dust_twinkle = rng.uniform(0.6, 2.5, self.N_DUST)

        self._node_base, self._node_dir, self._node_r = self._make_cloud(rng, self.N_NODES, 0.30, 1.28)
        self._node_phase = rng.uniform(0.0, math.tau, self.N_NODES)
        self._node_speed = rng.uniform(0.45, 1.15, self.N_NODES)
        self._node_size = rng.uniform(1.1, 2.3, self.N_NODES)
        self._node_bright = rng.uniform(0.75, 1.3, self.N_NODES)
        self._node_twinkle = rng.uniform(0.7, 1.8, self.N_NODES)

        self._star_base = rng.uniform(-3.4, 3.4, (self.N_STARS, 3))
        self._star_base[:, 2] = rng.uniform(-4.5, -2.0, self.N_STARS)
        self._star_size = rng.uniform(0.35, 1.15, self.N_STARS)
        self._star_bright = rng.uniform(0.20, 0.85, self.N_STARS)

        self._p = dict(self.MODE_PARAMS["listening"])
        initial = QColor(self.STATE_COLORS["listening"])
        self._rgb = (initial.redF(), initial.greenF(), initial.blueF())
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(8)  # up to ~120 animation ticks/s on high-refresh displays
        self._timer.timeout.connect(self._tick)

    # -------------------------------------------------------------- construction
    @staticmethod
    def _make_cloud(rng: Any, count: int, rmin: float, rmax: float) -> tuple[Any, Any, Any]:
        vec = rng.normal(size=(count, 3))
        vec /= np.maximum(1e-6, np.linalg.norm(vec, axis=1))[:, None]
        radius = rmin + (rmax - rmin) * np.power(rng.random(count), 0.72)
        base = vec * radius[:, None]
        norm = np.maximum(1e-6, np.linalg.norm(base, axis=1))
        return base, base / norm[:, None], norm

    # ------------------------------------------------------------- public API
    def set_state(self, state: str) -> None:
        if state not in self.STATE_COLORS:
            state = "idle"
        if state != self._state:
            self._state = state
            self._ripples.append({"age": 0.0, "life": 1.15, "strength": 0.55, "kind": "state"})
            if len(self._ripples) > 8:
                del self._ripples[:-8]

    def push_voice_level(self, level: float) -> None:
        """Feed a live speech loudness sample (0..1) from the TTS engine."""

        self._real_level = max(0.0, min(1.0, float(level)))
        self._real_ts = time.monotonic()

    def push_input_level(self, level: float) -> None:
        """Feed a live microphone loudness sample (0..1) from the daemon."""

        self._real_mic = max(0.0, min(1.0, float(level)))
        self._mic_ts = time.monotonic()

    def pulse(self, energy: float = 0.6) -> None:
        self._spawn_sparks(12, max(0.2, min(1.0, energy)))

    def set_interactive(self, interactive: bool, tooltip: str = "") -> None:
        """Enable the central orb as a button (click / Space / Enter)."""

        interactive = bool(interactive)
        if interactive != self._interactive:
            self._interactive = interactive
            if not interactive:
                self._hover = False
                self._pressed = False
        if interactive:
            # Qt does not send a fresh mouse-move when the pointer is stationary,
            # so re-evaluate the current pointer position on re-activation.
            local = self.mapFromGlobal(QCursor.pos())
            self._hover = self.rect().contains(local) and self._hit_test(local)
        self.setToolTip(tooltip or "")
        self.setCursor(Qt.CursorShape.PointingHandCursor if (interactive and self._hover) else Qt.CursorShape.ArrowCursor)
        self.update()

    @property
    def interactive(self) -> bool:
        return self._interactive

    def set_tooltips_enabled(self, enabled: bool) -> None:
        """Globally enable/disable the orb's hover text (off in particle mode)."""

        self._tooltips_enabled = bool(enabled)
        if not self._tooltips_enabled:
            QToolTip.hideText()

    def _hit_test(self, pos: Any) -> bool:
        if not self._interactive:
            return False
        dx = float(pos.x()) - self.width() * 0.5
        dy = float(pos.y()) - self.height() * 0.5
        return dx * dx + dy * dy <= self._hit_radius * self._hit_radius

    # ------------------------------------------------------------ Qt lifecycle
    def showEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        self._last_tick = time.monotonic()
        self._timer.start()
        super().showEvent(event)

    def hideEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        self._timer.stop()
        super().hideEvent(event)

    def event(self, event: Any) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            # The action tooltip belongs to the central orb only; the rest of
            # the chromeless canvas stays inert and tooltip-free.
            help_event = event
            if (
                self._tooltips_enabled
                and isinstance(help_event, QHelpEvent)
                and self._interactive
                and self._hit_test(help_event.pos())
            ):
                QToolTip.showText(help_event.globalPos(), self.toolTip(), self)
            else:
                QToolTip.hideText()
            return True
        return super().event(event)

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        hover = self._hit_test(event.position())
        if hover != self._hover:
            self._hover = hover
            self.setCursor(Qt.CursorShape.PointingHandCursor if hover else Qt.CursorShape.ArrowCursor)
            self.update()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if self._interactive and event.button() == Qt.MouseButton.LeftButton and self._hit_test(event.position()):
            self._pressed = True
            self.setFocus()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if self._pressed and event.button() == Qt.MouseButton.LeftButton:
            self._pressed = False
            if self._hit_test(event.position()):
                self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if (
            self._interactive
            and not event.isAutoRepeat()
            and event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter)
        ):
            self.clicked.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def leaveEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if self._hover or self._pressed:
            self._hover = False
            self._pressed = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.update()
        super().leaveEvent(event)

    def focusOutEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        self._pressed = False
        super().focusOutEvent(event)

    # ----------------------------------------------------------------- colour
    @staticmethod
    def _rgba(rgb: tuple[float, float, float], brightness: float = 1.0, alpha: float = 1.0, white: float = 0.0) -> QColor:
        r, g, b = rgb
        r = min(1.0, r * brightness + (1.0 - r) * white)
        g = min(1.0, g * brightness + (1.0 - g) * white)
        b = min(1.0, b * brightness + (1.0 - b) * white)
        color = QColor()
        color.setRgbF(max(0.0, r), max(0.0, g), max(0.0, b), max(0.0, min(1.0, alpha)))
        return color

    def _make_palette(self, rgb: tuple[float, float, float], brightness_steps: int = 8, alpha_steps: int = 24) -> list[list[QColor]]:
        palette: list[list[QColor]] = []
        for b in range(brightness_steps):
            brightness = 0.32 + (1.25 - 0.32) * b / max(1, brightness_steps - 1)
            row: list[QColor] = []
            for a in range(alpha_steps):
                row.append(self._rgba(rgb, brightness, a / max(1, alpha_steps - 1)))
            palette.append(row)
        return palette

    # ----------------------------------------------------------------- sparks
    def _spawn_sparks(self, count: int, energy: float) -> None:
        for _ in range(max(0, count)):
            theta = self._rng.uniform(0.0, math.tau)
            phi = math.acos(self._rng.uniform(-1.0, 1.0))
            speed = self._rng.uniform(0.35, 1.05) * (0.55 + 0.9 * energy)
            direction = (
                math.sin(phi) * math.cos(theta),
                math.cos(phi),
                math.sin(phi) * math.sin(theta),
            )
            self._sparks.append(
                {
                    "x": direction[0] * 0.18,
                    "y": direction[1] * 0.18,
                    "z": direction[2] * 0.18,
                    "vx": direction[0] * speed,
                    "vy": direction[1] * speed,
                    "vz": direction[2] * speed,
                    "life": 0.0,
                    "max_life": self._rng.uniform(0.45, 1.10),
                    "size": self._rng.uniform(0.8, 2.2),
                }
            )
        if len(self._sparks) > 160:
            del self._sparks[: len(self._sparks) - 160]

    # ----------------------------------------------------------------- animation
    def _tick(self) -> None:
        now = time.monotonic()
        dt = max(1e-3, min(0.05, now - self._last_tick))
        self._last_tick = now
        self._time += dt
        t = self._time
        state = self._state
        params = self.MODE_PARAMS.get(state, self.MODE_PARAMS["idle"])

        if now - self._real_ts < 0.40:
            target = self._real_level
        elif state == "speaking":
            target = 0.24 + 0.20 * math.sin(t * 11.0) + 0.13 * math.sin(t * 17.3 + 1.2) + 0.10 * math.sin(t * 5.1)
            target = max(0.08, min(1.0, target + self._rng.uniform(-0.04, 0.04)))
        elif state == "confirm":
            target = 0.22 + 0.12 * math.sin(t * 5.0)
        elif state == "thinking":
            target = 0.18 + 0.09 * math.sin(t * 2.4) + 0.05 * math.sin(t * 5.7)
        elif state == "awake":
            target = 0.10 + 0.05 * math.sin(t * 2.2)
        elif state in ("listening", "starting"):
            target = 0.055 + 0.035 * math.sin(t * 1.4)
        elif state == "error":
            target = 0.05 + 0.03 * math.sin(t * 3.0)
        else:
            target = 0.02
        target = max(0.0, min(1.0, target))
        rate = 16.0 if target > self._level else 6.5
        self._level += (target - self._level) * (1.0 - math.exp(-dt * rate))
        self._level_history = np.roll(self._level_history, -1)
        self._level_history[-1] = self._level

        # Microphone attention: real input level while in Listening mode (green),
        # with a gentler response in wake-word mode.
        mic_target = self._real_mic if now - self._mic_ts < 0.35 else 0.0
        if state == "awake":
            mic_target = min(1.0, mic_target * 1.25)
        elif state in ("listening", "starting"):
            mic_target *= 0.45
        else:
            mic_target *= 0.15
        mic_rate = 20.0 if mic_target > self._attention else 5.0
        self._attention += (mic_target - self._attention) * (1.0 - math.exp(-dt * mic_rate))
        self._attention = max(0.0, min(1.0, self._attention))

        # Smoothly blend the mode parameters so colour/geometry transitions glide.
        for key, value in params.items():
            speed = 4.5 if key == "pull" and state == "speaking" else 2.6
            self._p[key] += (value - self._p[key]) * (1.0 - math.exp(-dt * speed))

        target_color = QColor(self.STATE_COLORS.get(state, self.STATE_COLORS["idle"]))
        mix = 1.0 - math.exp(-dt * 2.4)
        self._rgb = (
            self._rgb[0] + (target_color.redF() - self._rgb[0]) * mix,
            self._rgb[1] + (target_color.greenF() - self._rgb[1]) * mix,
            self._rgb[2] + (target_color.blueF() - self._rgb[2]) * mix,
        )

        self._phase += dt * (0.45 + 2.7 * self._level + 1.4 * self._attention)
        self._spin += dt * (0.10 + self._p["swirl"] * (0.40 + 0.80 * self._level + 0.55 * self._attention))
        self._rot_y += dt * (0.055 + 0.16 * self._p["swirl"] + 0.10 * self._level)
        hover_target = 1.0 if (self._interactive and self._hover) else 0.0
        self._hover_mix += (hover_target - self._hover_mix) * (1.0 - math.exp(-dt * 10.0))

        # Frame-rate-independent onset detection: compare the smoothed rise per
        # second, not per tick, so 8 ms and 40 ms frames trigger the same effects.
        rise = self._level - self._prev_level
        rise_rate = rise / dt
        if rise_rate > 1.875 and now - self._last_ripple > 0.13:
            self._last_ripple = now
            normalized_rise = rise * (0.04 / dt)
            self._ripples.append(
                {"age": 0.0, "life": 1.10, "strength": min(1.0, 0.35 + normalized_rise * 2.2), "kind": "voice"}
            )
            self._spawn_sparks(min(12, 2 + int(normalized_rise * 34)), self._level)
        mic_rise = self._attention - self._prev_attention
        mic_rise_rate = mic_rise / dt
        if mic_rise_rate > 2.5 and now - self._last_mic_ripple > 0.28 and state in ("awake", "listening"):
            self._last_mic_ripple = now
            normalized_rise = mic_rise * (0.04 / dt)
            self._ripples.append(
                {"age": 0.0, "life": 1.35, "strength": min(1.0, 0.30 + normalized_rise * 2.0), "kind": "mic"}
            )
        self._prev_level = self._level
        self._prev_attention = self._attention

        if self._sparks:
            alive: list[dict[str, float]] = []
            drag = max(0.0, 1.0 - 0.85 * dt)
            for spark in self._sparks:
                spark["life"] += dt
                if spark["life"] >= spark["max_life"]:
                    continue
                spark["x"] += spark["vx"] * dt
                spark["y"] += spark["vy"] * dt
                spark["z"] += spark["vz"] * dt
                spark["vx"] *= drag
                spark["vy"] *= drag
                spark["vz"] *= drag
                alive.append(spark)
            self._sparks = alive
        for ripple in self._ripples:
            ripple["age"] += dt
        self._ripples = [r for r in self._ripples if r["age"] < r["life"]]
        self.update()

    # ----------------------------------------------------------------- projection
    def _project(self, points: Any, cx: float, cy: float, S: float) -> tuple[Any, Any, Any, Any]:
        cos_y, sin_y = math.cos(self._rot_y), math.sin(self._rot_y)
        tilt = 0.24 + 0.06 * math.sin(self._time * 0.11)
        cos_x, sin_x = math.cos(tilt), math.sin(tilt)
        x = points[:, 0]
        y = points[:, 1]
        z = points[:, 2]
        x1 = x * cos_y + z * sin_y
        z1 = -x * sin_y + z * cos_y
        y1 = y * cos_x - z1 * sin_x
        z2 = y * sin_x + z1 * cos_x
        scale = self.FOCAL / np.maximum(0.25, self.CAMERA - z2)
        return cx + x1 * scale * S * self.SCREEN_K, cy + y1 * scale * S * self.SCREEN_K, z2, scale

    def _cloud_positions(
        self,
        direction: Any,
        radius: Any,
        phase: Any,
        speed: Any,
        twinkle: Any,
        t: float,
        spread: float,
        pull: float,
        swirl: float,
        level: float,
        attention: float,
    ) -> Any:
        breathe = 1.0 + 0.045 * np.sin(t * twinkle + phase)
        rr = radius * (spread * (1.0 - 0.58 * pull)) * breathe
        if attention > 0.001:
            rr = rr * (1.0 - 0.10 * attention * (0.5 + 0.5 * np.sin(t * 4.0 + phase)))
        if pull > 0.01:
            rr = rr * (1.0 + 0.14 * level * np.sin(t * 8.0 + phase))
        angular = phase * 0.35 + t * speed * swirl * (0.35 + 0.9 / (radius + 0.35))
        cos_a = np.cos(angular)
        sin_a = np.sin(angular)
        x = direction[:, 0] * cos_a + direction[:, 2] * sin_a
        z = -direction[:, 0] * sin_a + direction[:, 2] * cos_a
        y = direction[:, 1] + 0.10 * np.sin(t * 0.55 + phase) * (0.4 + 0.6 * radius)
        return np.column_stack((x * rr, y * rr, z * rr))

    # ------------------------------------------------------------------ painting
    def _waveform_geometry(self, cx: float, cy: float, S: float, t: float) -> tuple[list[QPointF], list[QPointF], float, Any, Any]:
        """Mirrored upper/lower waveform geometry for the speaking ring.

        The upper half carries the loudness history from left to right; the
        lower half is an exact mirror.  A sin² taper brings both ends to the
        base circle with zero slope, so the two ends meet smoothly.
        """

        segments = 64
        base_r = S * (0.145 + 0.020 * self._p["core"])
        u = np.linspace(0.0, 1.0, segments + 1)
        history = self._level_history
        values = np.interp(u, np.linspace(0.0, 1.0, history.size), history)
        taper = np.sin(np.pi * u) ** 2
        shimmer = 0.72 + 0.28 * np.sin(np.arange(segments + 1) * 0.7 + t * 3.0)
        modulation = S * (0.008 + 0.085 * values * shimmer) * taper
        top_angles = math.pi + math.pi * u
        bottom_angles = math.pi - math.pi * u
        top_points: list[QPointF] = []
        bottom_points: list[QPointF] = []
        for i in range(segments + 1):
            outer = base_r + float(modulation[i])
            top_angle = float(top_angles[i])
            bottom_angle = float(bottom_angles[i])
            top_points.append(QPointF(cx + math.cos(top_angle) * outer, cy + math.sin(top_angle) * outer))
            bottom_points.append(QPointF(cx + math.cos(bottom_angle) * outer, cy + math.sin(bottom_angle) * outer))
        return top_points, bottom_points, base_r, values, taper

    def paintEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        if w <= 2 or h <= 2:
            painter.end()
            return
        S = float(min(w, h))
        cx, cy = w * 0.5, h * 0.5
        t = self._time
        state = self._state
        level = max(0.0, min(1.0, self._level))
        attention = max(0.0, min(1.0, self._attention))
        rgb = self._rgb
        glow = self._p["glow"]
        core = self._p["core"]
        links_strength = self._p["links"]
        scale_unit = max(0.55, min(1.8, S / 760.0))

        # Deep-space backdrop and a faint state-coloured nebula.
        background = QLinearGradient(0.0, 0.0, 0.0, float(h))
        background.setColorAt(0.0, QColor("#020308"))
        background.setColorAt(0.55, QColor("#070A14"))
        background.setColorAt(1.0, QColor("#03040B"))
        painter.fillRect(self.rect(), background)
        nebula = QRadialGradient(QPointF(cx, cy), S * 0.80)
        nebula.setColorAt(0.0, self._rgba(rgb, 0.75, 0.050 + 0.085 * glow))
        nebula.setColorAt(0.45, self._rgba(rgb, 0.60, 0.025 + 0.040 * glow))
        nebula.setColorAt(1.0, self._rgba(rgb, 0.40, 0.0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(nebula))
        painter.fillRect(self.rect(), QBrush(nebula))

        # Starfield with slow parallax.
        star_pts = np.column_stack(
            (
                self._star_base[:, 0] + 0.10 * math.sin(t * 0.05),
                self._star_base[:, 1],
                self._star_base[:, 2],
            )
        )
        sx, sy, _sz, sscale = self._project(star_pts, cx, cy, S)
        for i in range(self.N_STARS):
            alpha = 0.14 + 0.42 * self._star_bright[i] * (0.75 + 0.25 * math.sin(t * 0.7 + i))
            painter.setPen(QPen(QColor(170, 190, 225, int(255 * min(0.75, alpha))), self._star_size[i] * scale_unit))
            painter.drawPoint(QPointF(float(sx[i]), float(sy[i])))

        # Gyroscopic orbital HUD rings.
        painter.setBrush(Qt.BrushStyle.NoBrush)
        ring_specs = ((1.65, 0.45, 0.0, 0.20), (1.84, 1.10, 1.7, 0.15), (2.00, 0.75, 3.3, 0.11))
        for radius, tilt_ring, phase_ring, alpha_ring in ring_specs:
            angles = np.linspace(0.0, math.tau, 110)
            ring = np.column_stack(
                (
                    np.cos(angles) * radius,
                    np.sin(angles) * radius * math.cos(tilt_ring),
                    np.sin(angles) * radius * math.sin(tilt_ring),
                )
            )
            # Slow precession of each ring around the vertical axis.
            rot = self._rot_y * 0.45 + phase_ring + t * 0.03
            cr, sr = math.cos(rot), math.sin(rot)
            x2 = ring[:, 0] * cr + ring[:, 2] * sr
            z2 = -ring[:, 0] * sr + ring[:, 2] * cr
            ring = np.column_stack((x2, ring[:, 1], z2))
            rx, ry, _rz, _rs = self._project(ring, cx, cy, S)
            pen = QPen(self._rgba(rgb, 0.9, alpha_ring * (0.65 + 0.7 * glow)), 1.0)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawPolyline(QPolygonF([QPointF(float(rx[i]), float(ry[i])) for i in range(len(rx))]))
            # A bright satellite riding each ring.  Compute its position
            # analytically (not by indexing the polyline) so the dot glides
            # smoothly instead of stepping from vertex to vertex.
            direction = -1.0 if phase_ring > 2.0 else 1.0
            sat_angle = direction * t * (0.42 + 0.13 * phase_ring) + phase_ring * 2.3
            sat = np.array(
                [[
                    math.cos(sat_angle) * radius,
                    math.sin(sat_angle) * radius * math.cos(tilt_ring),
                    math.sin(sat_angle) * radius * math.sin(tilt_ring),
                ]]
            )
            sat_x = sat[:, 0] * cr + sat[:, 2] * sr
            sat_z = -sat[:, 0] * sr + sat[:, 2] * cr
            sat = np.column_stack((sat_x, sat[:, 1], sat_z))
            sat_px, sat_py, _sat_z, _sat_scale = self._project(sat, cx, cy, S)
            sat_x = float(sat_px[0])
            sat_y = float(sat_py[0])
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(self._rgba(rgb, 1.15, 0.16 + 0.12 * glow))
            sat_r = (1.5 + 1.1 * glow) * scale_unit
            painter.drawEllipse(QPointF(sat_x, sat_y), sat_r * 3.1, sat_r * 3.1)
            painter.setBrush(self._rgba(rgb, 1.25, 0.55 + 0.35 * glow, white=0.20))
            painter.drawEllipse(QPointF(sat_x, sat_y), sat_r, sat_r)

        # Constellation nodes and links.
        node_pts = self._cloud_positions(
            self._node_dir, self._node_r, self._node_phase, self._node_speed,
            self._node_twinkle, t, self._p["spread"], self._p["pull"], self._p["swirl"],
            level, attention,
        )
        nx, ny, nz, nscale = self._project(node_pts, cx, cy, S)
        if links_strength > 0.02:
            dx = nx[:, None] - nx[None, :]
            dy = ny[:, None] - ny[None, :]
            dist2 = dx * dx + dy * dy
            threshold = (S * 0.115) ** 2
            ii, jj = np.where(np.triu((dist2 > 1.0) & (dist2 < threshold), 1))
            if len(ii) > 190:
                ii = ii[:190]
                jj = jj[:190]
            buckets: list[list[tuple[float, float, float, float]]] = [[], [], [], []]
            for a, b in zip(ii.tolist(), jj.tolist()):
                closeness = 1.0 - math.sqrt(float(dist2[a, b])) / (S * 0.115)
                bucket = min(3, max(0, int(closeness * 4.0 * links_strength)))
                buckets[bucket].append((float(nx[a]), float(ny[a]), float(nx[b]), float(ny[b])))
            for bucket, lines in enumerate(buckets):
                if not lines:
                    continue
                alpha = (0.035 + 0.045 * bucket) * (0.55 + 0.75 * links_strength)
                painter.setPen(QPen(self._rgba(rgb, 0.95, min(0.55, alpha)), 0.8))
                for x1, y1, x2, y2 in lines:
                    painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))

        # Dust particles, sorted far-to-near for real depth.
        dust_pts = self._cloud_positions(
            self._dust_dir, self._dust_r, self._dust_phase, self._dust_speed,
            self._dust_twinkle, t, self._p["spread"], self._p["pull"], self._p["swirl"],
            level, attention,
        )
        dx, dy, dz, dscale = self._project(dust_pts, cx, cy, S)
        order = np.argsort(dz, kind="stable")
        palette = self._make_palette(rgb)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        for idx in order.tolist():
            depth_factor = max(0.25, min(1.5, float(dscale[idx])))
            twinkle = 0.62 + 0.38 * math.sin(t * float(self._dust_twinkle[idx]) + float(self._dust_phase[idx]))
            energy = 0.72 + 0.55 * level + 0.35 * attention
            brightness = float(self._dust_bright[idx]) * (0.55 + 0.55 * depth_factor) * (0.70 + 0.55 * twinkle) * energy
            b_idx = min(7, max(0, int(brightness * 3.4)))
            alpha = (0.18 + 0.46 * twinkle) * min(1.25, depth_factor) * float(self._dust_bright[idx])
            alpha *= 0.72 + 0.45 * level + 0.30 * attention
            a_idx = min(23, max(1, int(alpha * 18.0)))
            radius = float(self._dust_size[idx]) * scale_unit * depth_factor * (0.80 + 0.45 * level)
            radius = max(0.35, min(7.5, radius))
            x = float(dx[idx])
            y = float(dy[idx])
            if x < -20 or x > w + 20 or y < -20 or y > h + 20:
                continue
            glow_color = palette[b_idx][max(0, a_idx // 4)]
            painter.setBrush(glow_color)
            painter.drawEllipse(QPointF(x, y), radius * 2.9, radius * 2.9)
            painter.setBrush(palette[b_idx][a_idx])
            painter.drawEllipse(QPointF(x, y), radius, radius)

        # Node cores on top of the dust.
        for idx in np.argsort(nz, kind="stable").tolist():
            depth_factor = max(0.3, min(1.5, float(nscale[idx])))
            twinkle = 0.70 + 0.30 * math.sin(t * float(self._node_twinkle[idx]) + float(self._node_phase[idx]))
            b_idx = min(7, max(0, int(float(self._node_bright[idx]) * 3.6)))
            a_idx = min(23, max(2, int((0.45 + 0.45 * twinkle) * 20)))
            radius = max(0.6, min(5.5, float(self._node_size[idx]) * scale_unit * depth_factor * (0.85 + 0.4 * level)))
            x, y = float(nx[idx]), float(ny[idx])
            painter.setBrush(palette[b_idx][max(0, a_idx // 3)])
            painter.drawEllipse(QPointF(x, y), radius * 3.1, radius * 3.1)
            painter.setBrush(self._rgba(rgb, 1.25, min(1.0, 0.45 + 0.45 * twinkle), white=0.30))
            painter.drawEllipse(QPointF(x, y), radius, radius)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

        # Interactive affordance: a faint ring around the central orb that
        # brightens under the pointer, matching the normal-mode orb button.
        self._hit_radius = max(46.0, S * 0.17)
        if self._interactive:
            ring_alpha = 0.05 + 0.22 * self._hover_mix
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(self._rgba(rgb, 1.05, ring_alpha, white=0.10), 1.2 + 1.0 * self._hover_mix))
            painter.drawEllipse(QPointF(cx, cy), self._hit_radius, self._hit_radius)
            if self._hover_mix > 0.02:
                for i in range(4):
                    angle = self._time * 0.9 + i * math.pi / 2.0
                    painter.setPen(QPen(self._rgba(rgb, 1.2, 0.35 * self._hover_mix, white=0.25), 2.0))
                    painter.drawArc(
                        QRectF(cx - self._hit_radius - 6.0, cy - self._hit_radius - 6.0,
                               (self._hit_radius + 6.0) * 2.0, (self._hit_radius + 6.0) * 2.0),
                        int(math.degrees(angle) * 16) % (360 * 16),
                        int(24 * 16),
                    )

        # Energy core and halo.
        halo_r = S * (0.10 + 0.12 * glow + 0.05 * level) * (1.0 + 0.06 * self._hover_mix)
        mid_r = S * (0.045 + 0.050 * level + 0.020 * core) * (1.0 + 0.05 * self._hover_mix)
        hot_r = S * (0.012 + 0.018 * level + 0.010 * core)
        halo = QRadialGradient(QPointF(cx, cy), halo_r)
        halo.setColorAt(0.0, self._rgba(rgb, 1.10, 0.30 + 0.34 * glow, white=0.12))
        halo.setColorAt(0.35, self._rgba(rgb, 0.95, 0.11 + 0.22 * glow))
        halo.setColorAt(1.0, self._rgba(rgb, 0.55, 0.0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(halo))
        painter.drawEllipse(QPointF(cx, cy), halo_r, halo_r)
        mid = QRadialGradient(QPointF(cx, cy), mid_r * 1.6)
        mid.setColorAt(0.0, self._rgba(rgb, 1.30, 0.62 + 0.30 * level, white=0.42))
        mid.setColorAt(0.45, self._rgba(rgb, 1.05, 0.36 + 0.32 * level, white=0.10))
        mid.setColorAt(1.0, self._rgba(rgb, 0.80, 0.0))
        painter.setBrush(QBrush(mid))
        painter.drawEllipse(QPointF(cx, cy), mid_r * 1.6, mid_r * 1.6)
        hot = QRadialGradient(QPointF(cx, cy), max(1.0, hot_r))
        hot.setColorAt(0.0, QColor(255, 255, 255, int(255 * min(1.0, 0.70 + 0.30 * level))))
        hot.setColorAt(0.35, self._rgba(rgb, 1.2, 0.72 + 0.25 * level, white=0.55))
        hot.setColorAt(1.0, self._rgba(rgb, 0.9, 0.0))
        painter.setBrush(QBrush(hot))
        painter.drawEllipse(QPointF(cx, cy), hot_r, hot_r)

        # Circular waveform while Sudou speaks (or reads an approval prompt),
        # driven by the real loudness history.  Other modes stay distinct: mic
        # attention is shown by the green cloud/ripples, thinking by the vortex.
        #
        # The wave occupies the upper half of the circle; the lower half is an
        # exact mirror.  A sin² taper brings both ends to the base circle with
        # zero slope, so the two halves meet smoothly at 3 and 9 o'clock instead
        # of leaving a seam or a jump between the last and first bars.
        if state in ("speaking", "confirm"):
            top_points, bottom_points, base_r, values, taper = self._waveform_geometry(cx, cy, S, t)
            for i in range(len(top_points)):
                value = float(values[i])
                alpha = (0.16 + 0.62 * min(1.0, value * 1.25)) * (0.30 + 0.70 * float(taper[i]))
                painter.setPen(QPen(self._rgba(rgb, 1.05, alpha, white=0.10), 1.2 + 1.7 * level))
                top_angle = math.pi + math.pi * (i / (len(top_points) - 1))
                bottom_angle = math.pi - math.pi * (i / (len(top_points) - 1))
                painter.drawLine(
                    QPointF(cx + math.cos(top_angle) * base_r, cy + math.sin(top_angle) * base_r),
                    top_points[i],
                )
                painter.drawLine(
                    QPointF(cx + math.cos(bottom_angle) * base_r, cy + math.sin(bottom_angle) * base_r),
                    bottom_points[i],
                )
            # Join the bar tips into one continuous closed wave: top left→right,
            # then the mirrored lower half right→left, closing at the left.
            wave_pen = QPen(self._rgba(rgb, 1.05, 0.22 + 0.38 * level, white=0.08), 1.0)
            wave_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            wave_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(wave_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            outline = top_points + list(reversed(bottom_points))
            outline.append(top_points[0])
            painter.drawPolyline(QPolygonF(outline))
            painter.setPen(QPen(self._rgba(rgb, 1.0, 0.25 + 0.35 * level), 1.0))
            painter.drawEllipse(QPointF(cx, cy), base_r - 4.0 * scale_unit, base_r - 4.0 * scale_unit)

        # HUD tick ring: always visible, more pronounced while thinking/listening.
        tick_alpha = 0.10 + 0.16 * glow + (0.10 if state == "thinking" else 0.0)
        if tick_alpha > 0.02:
            tick_r = S * 0.285
            painter.setPen(QPen(self._rgba(rgb, 0.9, tick_alpha), 1.0))
            for i in range(72):
                angle = math.tau * i / 72 - self._rot_y * 0.6
                length = (6.0 if i % 6 == 0 else 3.0) * scale_unit
                painter.drawLine(
                    QPointF(cx + math.cos(angle) * tick_r, cy + math.sin(angle) * tick_r),
                    QPointF(cx + math.cos(angle) * (tick_r + length), cy + math.sin(angle) * (tick_r + length)),
                )
        if state in ("thinking", "confirm"):
            arc_r = S * (0.205 + 0.012 * math.sin(t * 3.0))
            rect = QRectF(cx - arc_r, cy - arc_r, arc_r * 2.0, arc_r * 2.0)
            for offset, span, alpha in ((0.0, 74.0, 0.55), (180.0, 52.0, 0.38), (96.0, 28.0, 0.30)):
                painter.setPen(QPen(self._rgba(rgb, 1.1, alpha), 2.0))
                painter.drawArc(rect, int((t * 95.0 + offset) * 16) % (360 * 16), int(span * 16))

        # Expanding voice/attention ripples.
        for ripple in self._ripples:
            progress = max(0.0, min(1.0, ripple["age"] / ripple["life"]))
            eased = 1.0 - (1.0 - progress) ** 3
            start = S * (0.08 if ripple["kind"] != "mic" else 0.12)
            radius = start + eased * S * 0.46
            alpha = (1.0 - progress) * ripple["strength"] * 0.55
            if alpha <= 0.005:
                continue
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(self._rgba(rgb, 1.1, alpha, white=0.10), 1.2 + 1.8 * (1.0 - progress)))
            painter.drawEllipse(QPointF(cx, cy), radius, radius)

        # Speech sparks: short 3D streaks ejected from the core.
        if self._sparks:
            points = np.array([[s["x"], s["y"], s["z"]] for s in self._sparks], dtype=np.float64)
            spx, spy, _spz, spscale = self._project(points, cx, cy, S)
            tails = points - np.array([[s["vx"], s["vy"], s["vz"]] for s in self._sparks]) * 0.045
            tx, ty, _tz, _ts = self._project(tails, cx, cy, S)
            for i, spark in enumerate(self._sparks):
                life_k = max(0.0, 1.0 - spark["life"] / spark["max_life"])
                painter.setPen(QPen(self._rgba(rgb, 1.2, life_k * 0.85, white=0.25), max(0.5, spark["size"] * scale_unit * 0.6)))
                painter.drawLine(QPointF(float(spx[i]), float(spy[i])), QPointF(float(tx[i]), float(ty[i])))

        # Soft vignette to keep the scene cinematic and the edges clean.
        vignette = QRadialGradient(QPointF(cx, cy), max(w, h) * 0.72)
        vignette.setColorAt(0.58, QColor(0, 0, 0, 0))
        vignette.setColorAt(1.0, QColor(0, 0, 0, 170))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(vignette))
        painter.fillRect(self.rect(), QBrush(vignette))
        painter.end()


class MessageBubble(QFrame):
    def __init__(self, role: str, content: str, lang: str | None = None) -> None:
        super().__init__()
        self.role = role
        self.setObjectName("userBubble" if role == "user" else "assistantBubble")
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 10, 15, 11)
        layout.setSpacing(4)
        font = QFont(self.font())
        font.setPixelSize(14)
        if role == "user":
            meta = QLabel(f"YOU · {'日本語' if lang == 'ja' else 'EN'}")
            meta.setObjectName("bubbleMeta")
            layout.addWidget(meta)
            text_w, text_h = _measure_plain_text(content, font)
            label = QLabel(content)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setFixedHeight(text_h)
        else:
            text_w, text_h = _measure_markdown_text(content, font)
            label = QLabel(content)
            label.setTextFormat(Qt.TextFormat.MarkdownText)
            label.setOpenExternalLinks(True)
            label.setFixedHeight(text_h)
        label.setFont(font)
        label.setFixedWidth(text_w)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        label.setStyleSheet("background: transparent;")
        layout.addWidget(label)
        self.setFixedWidth(text_w + 30)
        self.label = label


class ToolCard(QFrame):
    STATUS_TEXT = {
        "awaiting_approval": ("Awaiting approval…", AMBER),
        "running": ("Running…", ACCENT),
        "done": ("Done", GREEN),
        "error": ("Failed", RED),
        "denied": ("Denied", RED),
    }

    CARD_WIDTH = 600

    def __init__(self, event: dict[str, Any]) -> None:
        super().__init__()
        self.setObjectName("toolCard")
        self.setFixedWidth(self.CARD_WIDTH)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Minimum)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(13, 9, 13, 10)
        layout.setSpacing(5)
        top = QHBoxLayout()
        top.setSpacing(8)
        name = {"run_command": "Shell", "claude_code": "Claude Code", "open_app": "App", "open_url": "Browser", "get_time": "Clock"}.get(
            event.get("name", ""), event.get("name", "Tool")
        )
        badge = QLabel(name.upper())
        badge.setObjectName("bubbleMeta")
        badge.setStyleSheet(f"color: {ACCENT}; background: transparent;")
        top.addWidget(badge)
        top.addStretch(1)
        self.status_label = QLabel("")
        self.status_label.setObjectName("toolStatus")
        self.status_label.setStyleSheet("background: transparent;")
        top.addWidget(self.status_label)
        layout.addLayout(top)
        self.preview_label = QLabel("")
        self.preview_label.setObjectName("toolPreview")
        self.preview_label.setWordWrap(True)
        self.preview_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.preview_label.setStyleSheet("background: transparent;")
        layout.addWidget(self.preview_label)
        self.result_label = QLabel("")
        self.result_label.setObjectName("toolResult")
        self.result_label.setWordWrap(True)
        self.result_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.result_label.setStyleSheet("background: transparent;")
        self.result_label.hide()
        layout.addWidget(self.result_label)
        self.update_from_event(event)

    def update_from_event(self, event: dict[str, Any]) -> None:
        preview = event.get("preview") or ""
        if not preview:
            args = event.get("arguments") or {}
            if event.get("name") == "run_command":
                preview = f"$ {args.get('command', '')}"
            elif event.get("name") == "claude_code":
                preview = f"Claude Code task: {args.get('task', '')}"
            elif event.get("name") in ("open_app", "open_url"):
                preview = str(args.get("app") or args.get("url") or "")
            else:
                preview = str(args)
        if len(preview) > 420:
            preview = preview[:419] + "…"
        self.preview_label.setText(preview)
        _configure_plain_label(self.preview_label, preview, 13, self.CARD_WIDTH - 28)
        status = event.get("status", "running")
        text, color = self.STATUS_TEXT.get(status, (status, MUTED))
        self.status_label.setText(text)
        self.status_label.setStyleSheet(f"color: {color}; background: transparent;")
        result = event.get("result_preview") or ""
        if status in ("done", "error", "denied") and result:
            snippet = result.strip()
            if len(snippet) > 360:
                snippet = snippet[:360] + "…"
            self._set_result(snippet)
        elif status == "awaiting_approval" and event.get("reason"):
            self._set_result(str(event["reason"]))
        self.adjustSize()

    def _set_result(self, text: str) -> None:
        self.result_label.setText(text)
        _configure_plain_label(self.result_label, text, 12, self.CARD_WIDTH - 28)
        self.result_label.show()


# ------------------------------------------------------------------ dialogs


class ConfirmDialog(QDialog):
    def __init__(self, parent: QWidget | None, request: dict[str, Any], send_fn: Callable[[dict[str, Any]], bool]) -> None:
        super().__init__(parent)
        self.request = dict(request)
        self.request_id = str(request.get("request_id") or "")
        self._send = send_fn
        self.resolved = False
        self.setWindowTitle("Sudou — approval needed")
        self.setModal(True)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setMinimumWidth(640)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(11)

        top = QHBoxLayout()
        title = QLabel(str(request.get("title") or "Approve this action?"))
        title.setObjectName("dialogTitle")
        title.setWordWrap(True)
        top.addWidget(title, 1)
        risk = str(request.get("risk") or "medium")
        badge = QLabel({"high": "HIGH RISK", "medium": "CONFIRM", "low": "LOW RISK"}.get(risk, "CONFIRM"))
        badge.setObjectName("riskBadge")
        bg, fg = {"high": ("#4A2028", "#FFB4B4"), "medium": ("#453514", "#FCD34D"), "low": ("#123A33", "#7EE7B8")}.get(
            risk, ("#453514", "#FCD34D")
        )
        badge.setStyleSheet(f"background: {bg}; color: {fg};")
        top.addWidget(badge, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(top)

        hint = QLabel("Sudou wants to perform an action on your computer. Review it carefully.")
        hint.setObjectName("dialogHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        preview = QPlainTextEdit()
        preview.setObjectName("previewBox")
        preview.setReadOnly(True)
        preview.setPlainText(str(request.get("preview") or ""))
        preview.setFixedHeight(86 if len(str(request.get("preview") or "")) < 200 else 140)
        layout.addWidget(preview)

        reason = QLabel(str(request.get("reason") or ""))
        reason.setObjectName("dialogHint")
        reason.setWordWrap(True)
        layout.addWidget(reason)

        voice_hint = QLabel("Voice reply works too: say “yes” / “はい” to approve, or “no” / “いいえ” to deny.")
        voice_hint.setObjectName("formNote")
        voice_hint.setWordWrap(True)
        layout.addWidget(voice_hint)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        deny = QPushButton("Deny")
        deny.setObjectName("dangerButton")
        deny.clicked.connect(lambda: self._respond(False))
        approve = QPushButton("Approve")
        approve.setObjectName("approveButton")
        approve.clicked.connect(lambda: self._respond(True))
        buttons.addWidget(deny)
        buttons.addWidget(approve)
        layout.addLayout(buttons)
        approve.setDefault(True)

    def _respond(self, approved: bool) -> None:
        if self.resolved:
            return
        self.resolved = True
        self._send({"type": "confirm", "request_id": self.request_id, "approve": bool(approved)})
        self.done(1 if approved else 0)

    def resolve_externally(self, approved: bool) -> None:
        if self.resolved:
            return
        self.resolved = True
        self.done(1 if approved else 0)

    def reject(self) -> None:  # Esc / window close = deny
        if not self.resolved:
            self._respond(False)
        else:
            super().reject()


class DeleteHistoryDialog(QDialog):
    """Confirmation dialog shown before permanently deleting all chat history."""

    def __init__(self, parent: QWidget | None, send_fn: Callable[[dict[str, Any]], bool]) -> None:
        super().__init__(parent)
        self._send = send_fn
        self.sent = False
        self.setWindowTitle("Sudou — delete chat history")
        self.setModal(True)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setMinimumWidth(590)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(11)
        title = QLabel("Delete all chat history?")
        title.setObjectName("dialogTitle")
        title.setWordWrap(True)
        layout.addWidget(title)

        body = QLabel(
            "This permanently removes Sudou's conversation history:\n\n"
            "•  the chat transcript shown in the app\n"
            "•  the model's working context and the compressed rolling summary\n"
            "•  compression counters and the saved chat log file on disk\n\n"
            "Your persona, settings, voices, microphone setup and the system tray are not affected. "
            "This cannot be undone."
        )
        body.setWordWrap(True)
        body.setTextFormat(Qt.TextFormat.PlainText)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        body.setStyleSheet("color: #C7D2E8; font-size: 13px; background: transparent;")
        layout.addWidget(body)

        note = QLabel(
            "Note: diagnostic transcripts already written to the systemd journal are managed separately by journald. "
            "Tip: turn off “Show what Sudou hears” in Settings → Voice to stop those."
        )
        note.setObjectName("formNote")
        note.setWordWrap(True)
        layout.addWidget(note)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        self.delete_button = QPushButton("Delete history")
        self.delete_button.setObjectName("dangerButton")
        self.delete_button.clicked.connect(self._confirm)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.delete_button)
        layout.addLayout(buttons)
        self.cancel_button.setDefault(True)

    def _confirm(self) -> None:
        if self.sent:
            return
        self.sent = True
        self._send({"type": "control", "action": "clear_history"})
        self.done(1)


class SettingsDialog(QDialog):
    POLICY_OPTIONS = [
        ("ask", "Ask before running commands or launching apps (recommended)"),
        ("auto", "Auto-run safe read-only shell commands; ask for everything else"),
        ("trusted", "Trusted — run everything except blocked destructive commands"),
    ]

    def __init__(self, parent: QWidget | None, config: dict[str, Any], health: dict[str, Any], send_fn: Callable[[dict[str, Any]], bool]) -> None:
        super().__init__(parent)
        self._send = send_fn
        self.config = copy.deepcopy(config)
        self.health = copy.deepcopy(health or {})
        self.profiles: dict[str, dict[str, Any]] = {p["name"]: copy.deepcopy(p) for p in config.get("profiles", [])}
        self.profile_order: list[str] = [p["name"] for p in config.get("profiles", [])]
        self.current_name = str(config["profile"]["name"])
        self.pending_keys: dict[str, str] = {}
        self.test_request_id: str | None = None
        self._saving = False
        self._audio_devices_request_id: str | None = None
        self._preview_request_ids: set[str] = set()
        self._preview_buttons: dict[str, QPushButton] = {}

        self.setWindowTitle("Sudou — Settings")
        self.setModal(True)
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setMinimumSize(880, 720)
        self.resize(960, 860)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(12)
        title = QLabel("Settings")
        title.setObjectName("dialogTitle")
        root.addWidget(title)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)
        self.tabs.addTab(self._build_connection_tab(), "Connection")
        self.tabs.addTab(self._build_assistant_tab(), "Assistant")
        self.tabs.addTab(self._build_voice_tab(), "Voice")
        self.tabs.addTab(self._build_tools_tab(), "Tools && Safety")  # && escapes the Qt mnemonic
        self.tabs.addTab(self._build_general_tab(), "General")

        footer = QHBoxLayout()
        self.status_label = QLabel("")
        self.status_label.setObjectName("formNote")
        self.status_label.setWordWrap(True)
        footer.addWidget(self.status_label, 1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        self.save_button = QPushButton("Save")
        self.save_button.setObjectName("primaryButton")
        self.save_button.clicked.connect(self._save)
        footer.addWidget(cancel)
        footer.addWidget(self.save_button)
        root.addLayout(footer)

        # While a voice preview is playing, Ctrl+C interrupts it (otherwise the
        # key is left alone so it still copies text from line edits).
        self.preview_stop_shortcut = QShortcut(QKeySequence("Ctrl+C"), self)
        self.preview_stop_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self.preview_stop_shortcut.setEnabled(False)
        self.preview_stop_shortcut.activated.connect(self._stop_preview)

        self._populate_profile_combo()
        self._load_profile(self.current_name)

    # ------------------------------------------------------------ tab builders
    @staticmethod
    def _note(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("formNote")
        label.setWordWrap(True)
        return label

    def _build_connection_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        row = QHBoxLayout()
        label = QLabel("Ollama profile")
        label.setObjectName("formLabel")
        row.addWidget(label)
        self.profile_combo = QComboBox()
        self.profile_combo.setMinimumWidth(220)
        self.profile_combo.currentTextChanged.connect(self._on_profile_changed)
        row.addWidget(self.profile_combo)
        new_btn = QPushButton("New profile…")
        new_btn.clicked.connect(self._new_profile)
        row.addWidget(new_btn)
        row.addStretch(1)
        layout.addLayout(row)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(9)
        self.name_edit = QLineEdit()
        self.name_edit.setReadOnly(True)
        form.addRow(self._form_label("Name"), self.name_edit)
        self.url_edit = QLineEdit()
        self.url_edit.setPlaceholderText("http://127.0.0.1:11434  or  https://ollama.example.com")
        form.addRow(self._form_label("Base URL"), self.url_edit)
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        form.addRow(self._form_label("API key"), self.key_edit)
        self.key_hint = self._note("")
        form.addRow("", self.key_hint)
        self.verify_cb = QCheckBox("Verify TLS certificate (turn off only for self-signed HTTPS)")
        form.addRow("", self.verify_cb)
        self.timeout_spin = QDoubleSpinBox()
        self.timeout_spin.setRange(5, 600)
        self.timeout_spin.setDecimals(0)
        self.timeout_spin.setSuffix(" s")
        form.addRow(self._form_label("Request timeout"), self.timeout_spin)
        layout.addLayout(form)

        model_row = QHBoxLayout()
        model_label = self._form_label("Model")
        model_label.setFixedWidth(88)
        model_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        model_row.addWidget(model_label)
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.model_combo.setMinimumWidth(300)
        model_row.addWidget(self.model_combo, 1)
        self.test_button = QPushButton("Test connection")
        self.test_button.clicked.connect(self._test_connection)
        model_row.addWidget(self.test_button)
        layout.addLayout(model_row)
        self.test_label = self._note("")
        layout.addWidget(self.test_label)

        layout.addSpacing(4)
        layout.addWidget(
            self._note(
                "Use a different profile for each Ollama endpoint: a local daemon (http://127.0.0.1:11434), "
                "Ollama Cloud (https://ollama.com with an API key), or a self-hosted server on another machine "
                "(for example http://192.168.1.20:11434 or https://ollama.example.com). The active profile is used "
                "for all chat, summary and tool-decision requests."
            )
        )
        layout.addStretch(1)
        return w

    def _form_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("formLabel")
        return label

    def _build_assistant_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(10)
        self.prompt_edit = QPlainTextEdit()
        self.prompt_edit.setMinimumHeight(170)
        self.prompt_edit.setPlaceholderText("System prompt / persona for Sudou")
        form.addRow(self._form_label("System prompt"), self.prompt_edit)
        self.temp_spin = QDoubleSpinBox()
        self.temp_spin.setRange(0.0, 2.0)
        self.temp_spin.setSingleStep(0.05)
        self.temp_spin.setDecimals(2)
        form.addRow(self._form_label("Temperature"), self.temp_spin)
        self.context_spin = QSpinBox()
        self.context_spin.setRange(1024, 262144)
        self.context_spin.setSingleStep(1024)
        self.context_spin.setSuffix(" tokens")
        form.addRow(self._form_label("Context budget"), self.context_spin)
        self.summarize_cb = QCheckBox("Summarise older turns when the budget fills (automatic token compression)")
        form.addRow("", self.summarize_cb)
        layout.addLayout(form)
        layout.addWidget(
            self._note(
                "Automatic token compression is layered: old tool output is pruned first, then the oldest turns are "
                "merged into a rolling summary by the model, and only as a last resort are turns trimmed. "
                "Compression triggers when the conversation reaches 75% of the context budget. "
                "The full chat stays visible in this app."
            )
        )
        layout.addWidget(
            self._note(
                "Ollama customisation: pick any local, cloud or custom model (for example one created with "
                "`ollama create sudou -f Modelfile`), or edit this prompt and temperature. These settings are sent "
                "with every request."
            )
        )
        layout.addStretch(1)
        return w

    @staticmethod
    def _make_form() -> QFormLayout:
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setFormAlignment(Qt.AlignmentFlag.AlignTop)
        form.setHorizontalSpacing(18)
        form.setVerticalSpacing(12)
        return form

    def _build_voice_tab(self) -> QWidget:
        w = QWidget()
        outer = QVBoxLayout(w)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setObjectName("formScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content = QWidget()
        content.setObjectName("formContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(18, 12, 18, 18)
        layout.setSpacing(14)

        # ------------------------------------------------------- Listening
        listening_box = QGroupBox("Listening")
        listening_layout = QVBoxLayout(listening_box)
        listening_layout.setContentsMargins(16, 16, 16, 14)
        listening_layout.setSpacing(10)

        self.audio_enabled_cb = QCheckBox("Microphone enabled (always listening for “Sudou”)")
        self.two_step_wake_cb = QCheckBox("Two-step wake: say “Sudou”, wait for the chime / Listening…, then speak your command")
        self.two_step_wake_cb.setToolTip(
            "Recommended. Saying “Sudou” immediately activates Listening mode (chime + awake status) and the next "
            "utterance is your command; any words spoken in the same breath as the wake word are ignored. "
            "Uncheck to allow “Sudou, what time is it?” in one breath (no separate confirmation step)."
        )
        self.debug_hear_cb = QCheckBox("Show what Sudou hears in the app caption (diagnostics; text stays local)")
        self.debug_hear_cb.setToolTip(
            "Displays the local Whisper transcript of utterances that did not match the wake word, so you can see "
            "how Whisper spells your voice. Nothing is sent to the model."
        )
        listening_layout.addWidget(self.audio_enabled_cb)
        listening_layout.addWidget(self.two_step_wake_cb)
        listening_layout.addWidget(self.debug_hear_cb)
        listening_layout.addSpacing(4)

        listening_form = self._make_form()
        self.mic_combo = QComboBox()
        self.mic_combo.addItem("System default (follows the desktop's default input)", "")
        self.mic_combo.setToolTip("Choose the microphone Sudou listens to. Changing it restarts the voice pipeline.")
        listening_form.addRow(self._form_label("Microphone input"), self.mic_combo)

        self.sensitivity_spin = QDoubleSpinBox()
        self.sensitivity_spin.setRange(0.20, 0.80)
        self.sensitivity_spin.setSingleStep(0.05)
        self.sensitivity_spin.setDecimals(2)
        self.sensitivity_spin.setToolTip(
            "Speech-detection threshold. Lower = more sensitive: try 0.35–0.45 if Sudou misses your voice, "
            "or raise it if background noise triggers it."
        )
        listening_form.addRow(self._form_label("Voice detection"), self.sensitivity_spin)

        self.pause_reply_spin = QDoubleSpinBox()
        self.pause_reply_spin.setRange(0.4, 6.0)
        self.pause_reply_spin.setSingleStep(0.1)
        self.pause_reply_spin.setDecimals(1)
        self.pause_reply_spin.setSuffix(" s")
        self.pause_reply_spin.setToolTip(
            "How long Sudou waits in silence after you stop talking before it answers. "
            "Increase this (for example 2.0–3.0 s) if you speak slowly or pause mid-sentence; "
            "lower it for snappier replies. Changing it briefly restarts listening."
        )
        listening_form.addRow(self._form_label("Pause before reply"), self.pause_reply_spin)

        self.wake_ack_spin = QDoubleSpinBox()
        self.wake_ack_spin.setRange(3, 60)
        self.wake_ack_spin.setSingleStep(1)
        self.wake_ack_spin.setDecimals(0)
        self.wake_ack_spin.setSuffix(" s")
        self.wake_ack_spin.setToolTip(
            "After you say only “Sudou”, how long Sudou waits in silence for you to start speaking before returning "
            "to wake-word listening. The countdown pauses while you are speaking, so long sentences are not cut off."
        )
        listening_form.addRow(self._form_label("Wait after “Sudou”"), self.wake_ack_spin)

        self.followup_spin = QDoubleSpinBox()
        self.followup_spin.setRange(0, 120)
        self.followup_spin.setDecimals(0)
        self.followup_spin.setSuffix(" s")
        self.followup_spin.setToolTip(
            "After a reply, how long follow-up questions are accepted without repeating the wake word."
        )
        listening_form.addRow(self._form_label("Follow-up window"), self.followup_spin)

        self.post_speech_spin = QDoubleSpinBox()
        self.post_speech_spin.setRange(0.0, 5.0)
        self.post_speech_spin.setSingleStep(0.1)
        self.post_speech_spin.setDecimals(1)
        self.post_speech_spin.setSuffix(" s")
        self.post_speech_spin.setToolTip(
            "How long the microphone stays muted after Sudou finishes speaking before follow-up listening starts. "
            "This buffer discards the audio tail and room echo so Sudou's own last words are never picked up as a "
            "command. Raise it if Sudou still reacts to itself; lower it for a snappier follow-up."
        )
        listening_form.addRow(self._form_label("Buffer after reply"), self.post_speech_spin)

        self.lang_combo = QComboBox()
        self.lang_combo.addItem("Auto-detect (English / 日本語)", "auto")
        self.lang_combo.addItem("English", "en")
        self.lang_combo.addItem("日本語 (Japanese)", "ja")
        listening_form.addRow(self._form_label("Speech language"), self.lang_combo)
        listening_layout.addLayout(listening_form)

        listening_layout.addWidget(
            self._note(
                "Audio is processed locally by Silero voice-activity detection and Whisper, then discarded when no wake "
                "word is present. If Sudou misses you: raise the mic volume modestly in your desktop mixer, pick the right "
                "Microphone input, lower Voice detection to ~0.40, or run `sudou mic-test` in a terminal."
            )
        )
        layout.addWidget(listening_box)

        # -------------------------------------------------- Voice & speech
        speech_box = QGroupBox("Voice && speech")
        speech_layout = QVBoxLayout(speech_box)
        speech_layout.setContentsMargins(16, 16, 16, 14)
        speech_layout.setSpacing(10)

        self.tts_enabled_cb = QCheckBox("Speak replies aloud with local Kokoro TTS")
        self.chime_cb = QCheckBox("Play a short chime when the wake word is heard")
        speech_layout.addWidget(self.tts_enabled_cb)
        speech_layout.addWidget(self.chime_cb)
        speech_layout.addSpacing(4)

        speech_form = self._make_form()

        # Kokoro-82M v1.0 pack: 28 English + 5 Japanese voices
        self.voice_en_combo = QComboBox()
        self.voice_en_combo.setMinimumWidth(360)
        self._populate_voice_combo(self.voice_en_combo, "en", "af_heart")
        preview_en = QPushButton("Preview")
        preview_en.setToolTip("Play a short sample with the selected English voice")
        preview_en.clicked.connect(lambda: self._preview_voice("en"))
        self._preview_buttons["en"] = preview_en
        speech_form.addRow(self._form_label("English voice"), self._voice_row(self.voice_en_combo, preview_en))

        self.voice_ja_combo = QComboBox()
        self.voice_ja_combo.setMinimumWidth(360)
        self._populate_voice_combo(self.voice_ja_combo, "ja", "jf_alpha")
        preview_ja = QPushButton("Preview")
        preview_ja.setToolTip("Play a short sample with the selected Japanese voice")
        preview_ja.clicked.connect(lambda: self._preview_voice("ja"))
        self._preview_buttons["ja"] = preview_ja
        speech_form.addRow(self._form_label("日本語 voice"), self._voice_row(self.voice_ja_combo, preview_ja))

        self.speed_spin = QDoubleSpinBox()
        self.speed_spin.setRange(0.6, 1.8)
        self.speed_spin.setSingleStep(0.05)
        self.speed_spin.setDecimals(2)
        self.speed_spin.setSuffix(" ×")
        speech_form.addRow(self._form_label("Speaking speed"), self.speed_spin)
        speech_layout.addLayout(speech_form)

        self.preview_label = self._note(
            "Voices from the local Kokoro-82M v1.0 pack — pick one and press Preview to hear it, then Save to keep it."
        )
        speech_layout.addWidget(self.preview_label)
        layout.addWidget(speech_box)
        layout.addStretch(1)

        scroll.setWidget(content)
        outer.addWidget(scroll)
        return w

    @staticmethod
    def _voice_row(combo: QComboBox, button: QPushButton) -> QWidget:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(combo, 1)
        layout.addWidget(button)
        return row

    @staticmethod
    def _populate_voice_combo(combo: QComboBox, lang: str, current_key: str) -> None:
        combo.blockSignals(True)
        combo.clear()
        for key in voice_keys_for(lang):
            combo.addItem(voice_display(key), key)
        index = combo.findData(current_key)
        if index < 0 and current_key:
            combo.addItem(f"{current_key} (custom)", current_key)
            index = combo.count() - 1
        combo.setCurrentIndex(max(0, index))
        combo.blockSignals(False)

    def _build_tools_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)
        self.tools_enabled_cb = QCheckBox("Allow Sudou to use tools (shell commands, apps, Claude Code, URLs)")
        layout.addWidget(self.tools_enabled_cb)
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(9)
        self.policy_combo = QComboBox()
        for value, label in self.POLICY_OPTIONS:
            self.policy_combo.addItem(label, value)
        form.addRow(self._form_label("Approval policy"), self.policy_combo)
        layout.addLayout(form)
        ws_row = QHBoxLayout()
        ws_label = self._form_label("Workspace")
        ws_label.setFixedWidth(86)
        ws_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        ws_row.addWidget(ws_label)
        self.workspace_edit = QLineEdit()
        ws_row.addWidget(self.workspace_edit, 1)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse_workspace)
        ws_row.addWidget(browse)
        layout.addLayout(ws_row)
        layout.addWidget(
            self._note(
                "Tools available: run_command (bash), claude_code (runs `claude -p` headlessly in the workspace), "
                "open_app, open_url and get_time. Under the “ask” policy every command, app launch and Claude Code "
                "task needs your approval — click Approve in the popup or say “yes” / “はい”. "
                "Destructive commands (for example rm -rf /, mkfs, dd to a disk) are always blocked, and shutdown/reboot "
                "always require confirmation. Commands are not sandboxed: they run with your user permissions."
            )
        )
        layout.addStretch(1)
        return w

    def _build_general_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)
        self.autostart_cb = QCheckBox("Open the desktop app automatically when needed (wake word or approval)")
        self.open_on_wake_cb = QCheckBox("Open the window when the wake word is heard (otherwise only for approvals)")
        layout.addWidget(self.autostart_cb)
        layout.addWidget(self.open_on_wake_cb)
        cfg_path = QLabel(f"Config file: {self.config.get('config_path', '')}")
        cfg_path.setObjectName("formNote")
        cfg_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        cfg_path.setWordWrap(True)
        layout.addSpacing(6)
        layout.addWidget(cfg_path)
        layout.addWidget(
            self._note(
                "Profiles, wake words, STT model sizes, tool timeouts and environment overrides can also be edited "
                "directly in config.toml (see config.example.toml for a commented reference)."
            )
        )
        layout.addStretch(1)
        return w

    # ----------------------------------------------------------- profile state
    def _populate_profile_combo(self) -> None:
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        for name in self.profile_order:
            self.profile_combo.addItem(name)
        if self.current_name in self.profile_order:
            self.profile_combo.setCurrentText(self.current_name)
        self.profile_combo.blockSignals(False)

    def _models_for_combo(self) -> list[str]:
        models = list(self.health.get("models") or [])
        return [m if isinstance(m, str) else str(m.get("name", m)) for m in models]

    def _load_profile(self, name: str) -> None:
        profile = self.profiles.get(name)
        if profile is None:
            return
        self.current_name = name
        self.name_edit.setText(name)
        self.url_edit.setText(str(profile.get("base_url") or ""))
        self.verify_cb.setChecked(bool(profile.get("verify_ssl", True)))
        try:
            self.timeout_spin.setValue(float(profile.get("timeout") or 180.0))
        except (TypeError, ValueError):
            self.timeout_spin.setValue(180.0)
        models = self._models_for_combo()
        current_model = str(profile.get("model") or "")
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self.model_combo.addItems(models)
        self.model_combo.setCurrentText(current_model)
        self.model_combo.blockSignals(False)
        self.key_edit.clear()
        if self.pending_keys.get(name):
            self.key_edit.setPlaceholderText("New key typed — it will replace the saved key on Save")
        elif profile.get("has_api_key"):
            self.key_edit.setPlaceholderText("A key is configured — leave blank to keep it")
        else:
            env_name = profile.get("api_key_env") or "OLLAMA_API_KEY"
            self.key_edit.setPlaceholderText(f"Optional — or set ${env_name}")
        self.test_label.setText("")

    def _store_current_fields(self) -> None:
        profile = self.profiles.get(self.current_name)
        if profile is None:
            return
        profile["base_url"] = self.url_edit.text().strip()
        profile["model"] = self.model_combo.currentText().strip()
        profile["verify_ssl"] = self.verify_cb.isChecked()
        profile["timeout"] = float(self.timeout_spin.value())
        typed = self.key_edit.text().strip()
        if typed:
            self.pending_keys[self.current_name] = typed

    def _on_profile_changed(self, name: str) -> None:
        if not name or name == self.current_name:
            return
        self._store_current_fields()
        if name in self.profiles:
            self._load_profile(name)

    def _new_profile(self) -> None:
        self._store_current_fields()
        base = "profile"
        idx = 2
        while f"{base}-{idx}" in self.profiles:
            idx += 1
        name = f"{base}-{idx}"
        self.profiles[name] = {
            "name": name,
            "base_url": self.url_edit.text().strip() or "http://127.0.0.1:11434",
            "model": self.model_combo.currentText().strip(),
            "verify_ssl": True,
            "api_key_env": "OLLAMA_API_KEY",
            "has_api_key": False,
            "timeout": 180.0,
        }
        self.profile_order.append(name)
        self._populate_profile_combo()
        self.profile_combo.blockSignals(True)
        self.profile_combo.setCurrentText(name)
        self.profile_combo.blockSignals(False)
        self._load_profile(name)
        self.url_edit.setFocus()
        self.url_edit.selectAll()
        self.tabs.setCurrentIndex(0)

    def _browse_workspace(self) -> None:
        start = str(Path(self.workspace_edit.text().strip() or "~").expanduser())
        chosen = QFileDialog.getExistingDirectory(self, "Choose workspace directory", start)
        if chosen:
            self.workspace_edit.setText(chosen)

    # ------------------------------------------------------------- test / save
    def _test_connection(self) -> None:
        self._store_current_fields()
        profile = self.profiles.get(self.current_name) or {}
        api_key = self.pending_keys.get(self.current_name, "")
        self.test_request_id = uuid.uuid4().hex[:10]
        self.test_button.setEnabled(False)
        self.test_label.setStyleSheet(f"color: {MUTED};")
        self.test_label.setText("Testing connection…")
        sent = self._send(
            {
                "type": "test_connection",
                "request_id": self.test_request_id,
                "base_url": profile.get("base_url", ""),
                "api_key": api_key,
                "api_key_env": profile.get("api_key_env") or "OLLAMA_API_KEY",
                "verify_ssl": bool(profile.get("verify_ssl", True)),
                "timeout": float(profile.get("timeout") or 20.0),
            }
        )
        if not sent:
            self.test_button.setEnabled(True)
            self.test_label.setStyleSheet(f"color: {RED};")
            self.test_label.setText("Not connected to the Sudou daemon.")

    def on_connection_test(self, event: dict[str, Any]) -> None:
        if event.get("request_id") != self.test_request_id:
            return
        self.test_button.setEnabled(True)
        if event.get("ok"):
            version = event.get("version") or "?"
            models = [m for m in (event.get("models") or []) if isinstance(m, str)]
            current_text = self.model_combo.currentText()
            self.model_combo.clear()
            self.model_combo.addItems(models)
            if current_text:
                self.model_combo.setCurrentText(current_text)
            elif models:
                self.model_combo.setCurrentText(models[0])
            extra = ""
            if event.get("warning"):
                extra = f" (model list unavailable: {event['warning']})"
            self.test_label.setStyleSheet(f"color: {GREEN};")
            self.test_label.setText(f"Connected — Ollama {version}, {len(models)} model(s) available{extra}")
        else:
            self.test_label.setStyleSheet(f"color: {RED};")
            self.test_label.setText(f"Connection failed: {event.get('error', 'unknown error')}")

    # ------------------------------------------------- microphone & voice preview
    def _set_mic_selection(self, device: str) -> None:
        device = str(device or "")
        index = self.mic_combo.findData(device)
        if index < 0:
            label = "System default (follows the desktop's default input)" if not device else f"{device} (saved)"
            self.mic_combo.addItem(label, device)
            index = self.mic_combo.count() - 1
        self.mic_combo.setCurrentIndex(index)

    def request_audio_devices(self) -> None:
        self._audio_devices_request_id = uuid.uuid4().hex[:10]
        self._send({"type": "list_audio_devices", "request_id": self._audio_devices_request_id})

    def on_audio_devices(self, event: dict[str, Any]) -> None:
        if event.get("request_id") != self._audio_devices_request_id:
            return
        current = self.mic_combo.currentData()
        current = "" if current is None else str(current)
        self.mic_combo.blockSignals(True)
        self.mic_combo.clear()
        self.mic_combo.addItem("System default (follows the desktop's default input)", "")
        seen: set[str] = set()
        for device in event.get("devices") or []:
            index = str(device.get("index", ""))
            if not index or index in seen:
                continue
            seen.add(index)
            label = f"{device.get('name', 'Input device')} (#{index})" + (" — system default" if device.get("default") else "")
            self.mic_combo.addItem(label, index)
        self._set_mic_selection(current)
        self.mic_combo.blockSignals(False)

    def _preview_voice(self, lang: str) -> None:
        combo = self.voice_ja_combo if lang == "ja" else self.voice_en_combo
        voice = str(combo.currentData() or "").strip()
        if not voice:
            return
        request_id = uuid.uuid4().hex[:10]
        self._preview_request_ids.add(request_id)
        for button in self._preview_buttons.values():
            button.setEnabled(False)
        self.preview_label.setStyleSheet(f"color: {MUTED};")
        self.preview_label.setText(f"Playing a preview with {voice_display(voice)}… (Ctrl+C to stop)")
        self._update_preview_stop()
        if not self._send({"type": "preview_voice", "request_id": request_id, "voice": voice, "lang": lang}):
            self._preview_request_ids.discard(request_id)
            for button in self._preview_buttons.values():
                button.setEnabled(True)
            self._update_preview_stop()
            self.preview_label.setStyleSheet(f"color: {RED};")
            self.preview_label.setText("Not connected to the Sudou daemon.")

    def _stop_preview(self) -> None:
        if self._preview_request_ids:
            self._send({"type": "control", "action": "stop_speaking"})

    def _update_preview_stop(self) -> None:
        shortcut = getattr(self, "preview_stop_shortcut", None)
        if shortcut is not None:
            shortcut.setEnabled(bool(self._preview_request_ids))

    def on_voice_preview_result(self, event: dict[str, Any]) -> None:
        request_id = str(event.get("request_id") or "")
        if request_id not in self._preview_request_ids:
            return
        self._preview_request_ids.discard(request_id)
        for button in self._preview_buttons.values():
            button.setEnabled(True)
        self._update_preview_stop()
        voice = str(event.get("voice") or "")
        if event.get("stopped"):
            self.preview_label.setStyleSheet(f"color: {MUTED};")
            self.preview_label.setText(f"Preview stopped ({voice_display(voice)}).")
        elif event.get("ok"):
            self.preview_label.setStyleSheet(f"color: {MUTED};")
            self.preview_label.setText(f"Played preview with {voice_display(voice)}. Click Save to use this voice.")
        else:
            self.preview_label.setStyleSheet(f"color: {RED};")
            self.preview_label.setText(f"Preview failed: {event.get('error') or 'unknown error'}")

    def on_settings_saved(self, config: dict[str, Any]) -> None:
        if not self._saving:
            return
        self._saving = False
        self.config = config
        self.done(1)

    def on_error(self, message: str) -> None:
        if not self._saving:
            return
        self._saving = False
        self.save_button.setEnabled(True)
        self.status_label.setStyleSheet(f"color: {RED};")
        self.status_label.setText(message)

    def _save(self) -> None:
        self._store_current_fields()
        profile = self.profiles.get(self.current_name)
        if profile is None:
            return
        base_url = str(profile.get("base_url") or "").strip()
        model = str(profile.get("model") or "").strip()
        if not base_url:
            self.status_label.setStyleSheet(f"color: {RED};")
            self.status_label.setText("Base URL cannot be empty.")
            return
        if not model:
            self.status_label.setStyleSheet(f"color: {RED};")
            self.status_label.setText("Model cannot be empty.")
            return
        settings: dict[str, Any] = {
            "profile_name": self.current_name,
            "base_url": base_url,
            "model": model,
            "verify_ssl": bool(profile.get("verify_ssl", True)),
            "timeout": float(profile.get("timeout") or 180.0),
            "system_prompt": self.prompt_edit.toPlainText(),
            "temperature": float(self.temp_spin.value()),
            "context_max_tokens": int(self.context_spin.value()),
            "context_summarize": self.summarize_cb.isChecked(),
            "audio_enabled": self.audio_enabled_cb.isChecked(),
            "tts_enabled": self.tts_enabled_cb.isChecked(),
            "tts_chime": self.chime_cb.isChecked(),
            "tts_voice_en": str(self.voice_en_combo.currentData() or self.voice_en_combo.currentText()).strip(),
            "tts_voice_ja": str(self.voice_ja_combo.currentData() or self.voice_ja_combo.currentText()).strip(),
            "tts_speed": float(self.speed_spin.value()),
            "followup_seconds": float(self.followup_spin.value()),
            "end_silence_seconds": float(self.pause_reply_spin.value()),
            "post_speech_buffer_seconds": float(self.post_speech_spin.value()),
            "wake_ack_seconds": float(self.wake_ack_spin.value()),
            "two_step_wake": self.two_step_wake_cb.isChecked(),
            "language": self.lang_combo.currentData(),
            "input_device": str(self.mic_combo.currentData() if self.mic_combo.currentData() is not None else ""),
            "vad_threshold": float(self.sensitivity_spin.value()),
            "debug_hear_all": self.debug_hear_cb.isChecked(),
            "tools_enabled": self.tools_enabled_cb.isChecked(),
            "policy": self.policy_combo.currentData(),
            "workspace": self.workspace_edit.text().strip(),
            "ui_autostart": self.autostart_cb.isChecked(),
            "ui_open_on_wake": self.open_on_wake_cb.isChecked(),
        }
        typed_key = self.pending_keys.get(self.current_name, "")
        if typed_key:
            settings["api_key"] = typed_key
        self._saving = True
        self.save_button.setEnabled(False)
        self.status_label.setStyleSheet(f"color: {MUTED};")
        self.status_label.setText("Saving…")
        if not self._send({"type": "update_settings", "settings": settings}):
            self._saving = False
            self.save_button.setEnabled(True)
            self.status_label.setStyleSheet(f"color: {RED};")
            self.status_label.setText("Not connected to the Sudou daemon.")

    # ---------------------------------------------------------------- populate
    def load_from_config(self, config: dict[str, Any], health: dict[str, Any] | None = None) -> None:
        self.config = copy.deepcopy(config)
        self.health = copy.deepcopy(health or self.health)
        section = config
        self.prompt_edit.setPlainText(str(section["system_prompt"]))
        self.temp_spin.setValue(float(section.get("temperature", 0.6)))
        self.context_spin.setValue(int(section.get("context", {}).get("max_tokens", 8192)))
        self.summarize_cb.setChecked(bool(section.get("context", {}).get("summarize", True)))
        voice = section.get("voice") or section.get("tts", {})
        audio = section.get("audio", {})
        self.audio_enabled_cb.setChecked(bool(audio.get("enabled", True)))
        self.tts_enabled_cb.setChecked(bool(voice.get("enabled", True)))
        self.chime_cb.setChecked(bool(voice.get("chime", True)))
        idx = self.lang_combo.findData(section.get("stt", {}).get("language", "auto"))
        self.lang_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.followup_spin.setValue(float(audio.get("followup_seconds", 25.0)))
        self.pause_reply_spin.setValue(float(audio.get("end_silence_ms", 1200)) / 1000.0)
        self.post_speech_spin.setValue(float(audio.get("post_speech_buffer_ms", 1000)) / 1000.0)
        self.wake_ack_spin.setValue(float(audio.get("wake_ack_seconds", 10.0)))
        self.sensitivity_spin.setValue(float(audio.get("vad_threshold", 0.5)))
        self.debug_hear_cb.setChecked(bool(audio.get("debug_hear_all", False)))
        self.two_step_wake_cb.setChecked(bool(audio.get("two_step_wake", True)))
        self._set_mic_selection(str(audio.get("input_device", "") or ""))
        self._populate_voice_combo(self.voice_en_combo, "en", str(voice.get("voice_en", "af_heart")))
        self._populate_voice_combo(self.voice_ja_combo, "ja", str(voice.get("voice_ja", "jf_alpha")))
        self.speed_spin.setValue(float(voice.get("speed", 1.05)))
        tools = section.get("tools", {})
        self.tools_enabled_cb.setChecked(bool(tools.get("enabled", True)))
        pidx = self.policy_combo.findData(tools.get("policy", "ask"))
        self.policy_combo.setCurrentIndex(pidx if pidx >= 0 else 0)
        self.workspace_edit.setText(str(tools.get("workspace", "~/Documents")))
        ui = section.get("ui", {})
        self.autostart_cb.setChecked(bool(ui.get("autostart", True)))
        self.open_on_wake_cb.setChecked(bool(ui.get("open_on_wake", True)))


# ------------------------------------------------------------------ main window


class MainWindow(QMainWindow):
    def __init__(self, socket_path: str) -> None:
        super().__init__()
        self.socket_path = socket_path
        self.connected = False
        self.state: dict[str, Any] = {}
        self.config: dict[str, Any] = {}
        self.health: dict[str, Any] = {}
        self.token_stats: dict[str, Any] = {}
        self.status: dict[str, Any] = {}
        self.seen_message_ids: set[str] = set()
        self.tool_cards: dict[str, ToolCard] = {}
        self.confirm_dialog: ConfirmDialog | None = None
        self.settings_dialog: SettingsDialog | None = None
        self.delete_history_dialog: DeleteHistoryDialog | None = None
        self.tray: QSystemTrayIcon | None = None
        self.tray_menu: QMenu | None = None
        self.tray_status_action: QAction | None = None
        self.tray_pause_action: QAction | None = None
        self.tray_stop_action: QAction | None = None
        self._tray_hint_shown = False
        self._really_quit = False
        self._last_heard = ""

        self.setWindowTitle("Sudou — Voice AI")
        self.setWindowIcon(make_app_icon())
        self.resize(980, 760)
        self.setMinimumSize(760, 580)

        central = QWidget()
        central.setObjectName("central")
        self.setCentralWidget(central)
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        self.regular_ui = QWidget()
        self.regular_ui.setObjectName("regularUi")
        central_layout.addWidget(self.regular_ui)
        root = QVBoxLayout(self.regular_ui)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Connection banner
        self.banner = QLabel("")
        self.banner.setObjectName("banner")
        self.banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.banner.setWordWrap(True)
        self.banner.hide()
        root.addWidget(self.banner)

        # Header
        header = QFrame()
        header.setObjectName("header")
        header.setFixedHeight(62)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(20, 8, 20, 8)
        hl.setSpacing(10)
        logo = QLabel()
        logo.setPixmap(make_app_icon().pixmap(QSize(32, 32)))
        logo.setFixedSize(32, 32)
        hl.addWidget(logo)
        brand = QVBoxLayout()
        brand.setSpacing(0)
        brand_title = QLabel("Sudou")
        brand_title.setObjectName("brandTitle")
        brand_sub = QLabel("voice-first AI for Linux")
        brand_sub.setObjectName("brandSub")
        brand.addWidget(brand_title)
        brand.addWidget(brand_sub)
        hl.addLayout(brand)
        hl.addStretch(1)
        self.health_pill = QLabel("Checking Ollama…")
        self.health_pill.setObjectName("pill")
        hl.addWidget(self.health_pill)
        self.model_pill = QLabel("no model")
        self.model_pill.setObjectName("pill")
        hl.addWidget(self.model_pill)
        self.pause_button = QPushButton("Pause")
        self.pause_button.setToolTip("Pause or resume listening")
        self.pause_button.clicked.connect(self._toggle_pause)
        hl.addWidget(self.pause_button)
        self.settings_button = QPushButton("Settings")
        self.settings_button.clicked.connect(self._open_settings)
        hl.addWidget(self.settings_button)
        root.addWidget(header)

        # Voice status card
        voice_wrap = QVBoxLayout()
        voice_wrap.setContentsMargins(20, 14, 20, 8)
        voice_card = QFrame()
        voice_card.setObjectName("voiceCard")
        vl = QHBoxLayout(voice_card)
        vl.setContentsMargins(18, 12, 18, 12)
        vl.setSpacing(14)
        self.orb = StatusOrb()
        self.orb.clicked.connect(self._on_orb_clicked)
        vl.addWidget(self.orb)
        vtext = QVBoxLayout()
        vtext.setSpacing(2)
        self.voice_title = QLabel("Connecting…")
        self.voice_title.setObjectName("voiceTitle")
        self.voice_hint = QLabel("Talking to the Sudou daemon")
        self.voice_hint.setObjectName("voiceHint")
        self.voice_hint.setWordWrap(True)
        self.caption = QLabel("")
        self.caption.setObjectName("caption")
        self.caption.setWordWrap(True)
        vtext.addWidget(self.voice_title)
        vtext.addWidget(self.voice_hint)
        vtext.addWidget(self.caption)
        vl.addLayout(vtext, 1)
        self.stop_button = QPushButton("Stop speaking")
        self.stop_button.setObjectName("stopSpeakButton")
        self.stop_button.setToolTip("Interrupt Sudou mid-sentence (Ctrl+C)")
        self.stop_button.clicked.connect(self._stop_speaking)
        self.stop_button.hide()
        vl.addWidget(self.stop_button, 0, Qt.AlignmentFlag.AlignTop)
        self.particle_button = QPushButton("Particles")
        self.particle_button.setToolTip("Enter particle mode (F9)")
        self.particle_button.clicked.connect(self._toggle_particle_mode)
        vl.addWidget(self.particle_button, 0, Qt.AlignmentFlag.AlignTop)
        langs = QLabel("EN · 日本語")
        langs.setObjectName("pill")
        vl.addWidget(langs, 0, Qt.AlignmentFlag.AlignTop)
        voice_wrap.addWidget(voice_card)
        root.addLayout(voice_wrap)

        # Chat area
        self.chat_scroll = QScrollArea()
        self.chat_scroll.setObjectName("chatScroll")
        self.chat_scroll.setWidgetResizable(True)
        self.chat_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.chat_container = QWidget()
        self.chat_container.setObjectName("chatContainer")
        self.chat_layout = QVBoxLayout(self.chat_container)
        self.chat_layout.setContentsMargins(20, 10, 20, 12)
        self.chat_layout.setSpacing(10)
        self.chat_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.chat_layout.addWidget(self._build_empty_state())
        self.chat_layout.addStretch(1)
        self.chat_scroll.setWidget(self.chat_container)
        root.addWidget(self.chat_scroll, 1)

        # Context footer
        footer_wrap = QVBoxLayout()
        footer_wrap.setContentsMargins(20, 2, 20, 8)
        footer_wrap.setSpacing(5)
        self.token_bar = QProgressBar()
        self.token_bar.setObjectName("tokenBar")
        self.token_bar.setTextVisible(False)
        self.token_bar.setRange(0, 8192)
        self.token_bar.setValue(0)
        footer_wrap.addWidget(self.token_bar)
        frow = QHBoxLayout()
        self.token_label = QLabel("Context 0 / 0 tokens")
        self.token_label.setObjectName("footerLabel")
        frow.addWidget(self.token_label)
        frow.addStretch(1)
        self.clear_button = QPushButton("Delete chat history")
        self.clear_button.setObjectName("historyDeleteButton")
        self.clear_button.setToolTip("Permanently delete the chat transcript, model context, compressed summary and saved log file")
        self.clear_button.clicked.connect(self._confirm_delete_history)
        frow.addWidget(self.clear_button)
        footer_wrap.addLayout(frow)
        root.addLayout(footer_wrap)

        # Input bar
        input_bar = QFrame()
        input_bar.setObjectName("inputBar")
        il = QHBoxLayout(input_bar)
        il.setContentsMargins(20, 12, 20, 12)
        il.setSpacing(10)
        self.message_input = QLineEdit()
        self.message_input.setObjectName("messageInput")
        self.message_input.setPlaceholderText("Type a message…  (or just say “Sudou, …”)")
        self.message_input.returnPressed.connect(self._send_from_input)
        il.addWidget(self.message_input, 1)
        self.send_button = QPushButton("Send")
        self.send_button.setObjectName("primaryButton")
        self.send_button.clicked.connect(self._send_from_input)
        il.addWidget(self.send_button)
        root.addWidget(input_bar)

        # Clean particle visualisation (shown only in particle mode; F9 toggles)
        self.particles = ParticleField(self)
        self.particles.clicked.connect(self._on_particle_clicked)
        self.particles.hide()
        central_layout.addWidget(self.particles)

        # Particle-mode state and global (window) shortcuts
        self.particle_mode = False
        self._particle_shortcut = QShortcut(QKeySequence("F9"), self)
        self._particle_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self._particle_shortcut.activated.connect(self._toggle_particle_mode)
        self._escape_shortcut = QShortcut(QKeySequence("Escape"), self)
        self._escape_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self._escape_shortcut.activated.connect(self._on_escape_pressed)
        # Ctrl+C stops Sudou mid-sentence, but only while it is actually speaking
        # so that the key keeps its normal copy behaviour in the text input.
        self.stop_shortcut = QShortcut(QKeySequence("Ctrl+C"), self)
        self.stop_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self.stop_shortcut.setEnabled(False)
        self.stop_shortcut.activated.connect(self._stop_speaking)

        # System tray (when the desktop provides one)
        self._setup_tray()

        # Daemon client
        self.client = DaemonClient(socket_path)
        self.client.eventReceived.connect(self._on_event)
        self.client.connectionChanged.connect(self._on_connection_changed)
        self._set_connected_ui(False)
        self._update_status_view()
        # Catch Ctrl+C even when a text field has focus (QLineEdit would
        # otherwise claim it for Copy and bypass the window shortcut). Only
        # while Sudou is speaking, so copying works normally at all other times.
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
        self.client.start()

    # ------------------------------------------------------------------ tray
    def _setup_tray(self) -> None:
        """Put Sudou in the system tray when a tray host (StatusNotifier/AppIndicator) is available.

        Closing the window then hides it to the tray instead of quitting the app.
        If no tray is available (e.g. a bare window manager or GNOME without an
        AppIndicator extension), closing the window exits as usual.
        """

        if os.environ.get("SUDOU_NO_TRAY") == "1":
            return
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        tray = QSystemTrayIcon(make_app_icon(), self)
        tray.setToolTip("Sudou — voice-first AI")
        menu = QMenu(self)
        self.tray_status_action = QAction("Connecting…", self)
        self.tray_status_action.setEnabled(False)
        menu.addAction(self.tray_status_action)
        menu.addSeparator()
        open_action = QAction("Open Sudou", self)
        open_action.triggered.connect(self._present_window)
        menu.addAction(open_action)
        particle_action = QAction("Particle mode", self)
        particle_action.triggered.connect(self._enter_particle_mode)
        menu.addAction(particle_action)
        self.tray_stop_action = QAction("Stop speaking", self)
        self.tray_stop_action.setEnabled(False)
        self.tray_stop_action.triggered.connect(self._stop_speaking)
        menu.addAction(self.tray_stop_action)
        self.tray_pause_action = QAction("Pause listening", self)
        self.tray_pause_action.triggered.connect(self._toggle_pause)
        menu.addAction(self.tray_pause_action)
        settings_action = QAction("Settings…", self)
        settings_action.triggered.connect(self._open_settings_from_tray)
        menu.addAction(settings_action)
        menu.addSeparator()
        quit_action = QAction("Quit Sudou app", self)
        quit_action.triggered.connect(self._quit_app)
        menu.addAction(quit_action)
        tray.setContextMenu(menu)
        tray.activated.connect(self._on_tray_activated)
        tray.messageClicked.connect(self._present_window)
        tray.show()
        self.tray = tray
        self.tray_menu = menu
        app = QApplication.instance()
        if app is not None:
            # Keep the app (and its daemon connection) alive when the window is hidden.
            app.setQuitOnLastWindowClosed(False)

    def _present_window(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _show_preserving_window_state(self) -> None:
        """Bring the window forward without unmaximizing or leaving fullscreen."""

        state = self.windowState()
        if self.isMinimized() or not self.isVisible():
            # Clear only the minimized flag; preserve maximized/fullscreen state.
            self.setWindowState(state & ~Qt.WindowState.WindowMinimized)
            self.show()
        self.raise_()
        self.activateWindow()

    def _toggle_window(self) -> None:
        # Never hide the window while an approval dialog needs an answer.
        if self.confirm_dialog is not None:
            self._present_window()
            return
        if self.isVisible() and not self.isMinimized():
            self.hide()
        else:
            self._present_window()

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick):
            self._toggle_window()

    # -------------------------------------------------------- particle mode
    def _on_escape_pressed(self) -> None:
        if self.particle_mode:
            self._exit_particle_mode()

    def _toggle_particle_mode(self) -> None:
        if self.particle_mode:
            self._exit_particle_mode()
        else:
            self._enter_particle_mode()

    def _enter_particle_mode(self) -> None:
        """Hide all chrome and let the particle field fill the whole window.

        The window geometry and state are deliberately left untouched: this is a
        chromeless view inside the current window, not a fullscreen takeover.
        """

        if self.particle_mode:
            # The tray action must still foreground/reopen an already-active
            # particle view (hidden or minimized windows, or another workspace).
            self._show_preserving_window_state()
            self.particles.set_tooltips_enabled(False)
            return
        self._show_preserving_window_state()
        self.particle_mode = True
        self.particles.set_tooltips_enabled(False)
        self.banner.hide()
        self.regular_ui.hide()
        self.particles.set_state(self.orb._state)
        self.particles.show()
        self.particles.setFocus()

    def _exit_particle_mode(self) -> None:
        if not self.particle_mode:
            return
        self.particle_mode = False
        self.particles.set_tooltips_enabled(True)
        self.particles.hide()
        self.regular_ui.show()
        if not self.connected:
            # Entering particle mode hid the banner explicitly; restore it.
            self.banner.show()
        self.raise_()
        self.activateWindow()
        if self.message_input.isEnabled():
            self.message_input.setFocus()
        elif self.particle_button.isEnabled():
            # Never leave focus on the now-hidden particle canvas (offline the
            # text input is disabled, so use the always-available mode button).
            self.particle_button.setFocus()

    def _open_settings_from_tray(self) -> None:
        self._present_window()
        self._open_settings()

    def _quit_app(self) -> None:
        self._really_quit = True
        if self.particle_mode:
            self._exit_particle_mode()
        if self.confirm_dialog is not None:
            self.confirm_dialog.resolve_externally(False)
        if self.settings_dialog is not None:
            self.settings_dialog.close()
        if self.delete_history_dialog is not None:
            self.delete_history_dialog.close()
        if self.tray is not None:
            self.tray.hide()
        self.client.stop()
        self.close()
        QApplication.quit()

    def _update_tray(self, title: str) -> None:
        tray = self.tray
        if tray is None:
            return
        tray.setToolTip(f"Sudou — {title}")
        if self.tray_status_action is not None:
            self.tray_status_action.setText(title)
        if self.tray_stop_action is not None:
            self.tray_stop_action.setEnabled(self._is_speaking())
        if self.tray_pause_action is not None:
            audio = self.status.get("audio")
            paused = bool(self.state.get("paused")) or audio == "paused"
            self.tray_pause_action.setText("Resume listening" if paused else "Pause listening")
            self.tray_pause_action.setEnabled(self.connected and audio in ("listening", "awake", "paused"))

    # ------------------------------------------------------------ build pieces
    def _build_empty_state(self) -> QWidget:
        self.empty_state = QFrame()
        self.empty_state.setObjectName("emptyState")
        layout = QVBoxLayout(self.empty_state)
        layout.setContentsMargins(24, 26, 24, 18)
        layout.setSpacing(10)
        title = QLabel("Say “Sudou” to begin")
        title.setObjectName("emptyTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)
        text = QLabel(
            "Always listening on this machine. Speak English or 日本語 — Sudou follows your language.\n"
            "After the wake word you can ask a question, open apps, run commands, or hand a coding task to Claude Code."
        )
        text.setObjectName("emptyText")
        text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        text.setWordWrap(True)
        layout.addWidget(text)
        layout.addSpacing(6)
        suggestions = [
            ("“Sudou, what time is it?”", "what time is it?"),
            ("「スドウ、今何時？」", "今何時？"),
            ("“Sudou, open Firefox”", "open Firefox"),
            ("“Sudou, run git status”", "run git status"),
        ]
        for label, payload in suggestions:
            btn = QPushButton(label)
            btn.setObjectName("suggestion")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, p=payload: self._submit_text(p))
            layout.addWidget(btn, 0, Qt.AlignmentFlag.AlignHCenter)
        return self.empty_state

    # ----------------------------------------------------------- client events
    def _on_connection_changed(self, connected: bool, message: str) -> None:
        self.connected = connected
        self._set_connected_ui(connected)
        if not connected:
            self.banner.setText(
                f"Can't reach the Sudou daemon at {self.socket_path}. Start it with “sudou daemon” or “systemctl --user start sudou”. {message}"
            )
            self.banner.show()
            self._update_status_view()
        else:
            self.banner.hide()

    def _set_connected_ui(self, connected: bool) -> None:
        self.message_input.setEnabled(connected)
        self.send_button.setEnabled(connected)
        self.settings_button.setEnabled(connected)
        busy = self.status.get("agent", "idle") != "idle" or bool(self.status.get("confirmation_pending"))
        self.clear_button.setEnabled(connected and not busy)
        if connected:
            self.pause_button.setEnabled(self.status.get("audio") in ("listening", "awake", "paused"))
        else:
            self.pause_button.setEnabled(False)
            self.model_pill.setText("offline")
            self.health_pill.setText("Daemon offline")
            self.health_pill.setStyleSheet(f"border-color: #6B2B36; color: #FFB4B4;")

    def _on_event(self, event: dict[str, Any]) -> None:
        etype = event.get("type")
        if etype == "state":
            self._apply_state(event)
        elif etype == "status":
            self.status = {
                "agent": event.get("agent", self.status.get("agent", "idle")),
                "audio": event.get("audio", self.status.get("audio", "disabled")),
                "confirmation_pending": event.get("confirmation_pending", False),
            }
            if "paused" in event:
                self.state["paused"] = bool(event["paused"])
            self._update_status_view()
        elif etype == "config":
            self._apply_config_event(event)
        elif etype == "health":
            self.health = dict(event)
            self._update_header()
        elif etype == "message":
            self._on_message(event)
        elif etype == "transcript":
            self._last_heard = f"You said ({'日本語' if event.get('lang') == 'ja' else 'EN'}): “{event.get('text', '')}”"
            self.caption.setText(self._last_heard)
        elif etype == "wake":
            self.state["last_lang"] = event.get("lang", "en")
            self._last_heard = ""
            self.caption.setText("")
            self.orb.set_state("awake")
            self.particles.set_state("awake")
            self._maybe_present_on_wake()
        elif etype == "tool_call":
            self._on_tool_call(event)
        elif etype == "compression":
            before = int(event.get("before") or 0)
            after = int(event.get("after") or 0)
            methods = ", ".join(event.get("methods") or [])
            pretty = {
                "pruned_tool_outputs": "pruned tool output",
                "summarized": "rolling summary",
                "hard_trim": "trimmed old turns",
            }
            method_text = ", ".join(pretty.get(m, m) for m in (event.get("methods") or [])) or methods
            self._add_chip(f"Context compressed · {_fmt_tokens(before)} → {_fmt_tokens(after)} tokens ({method_text})")
        elif etype == "token_stats":
            self.token_stats = dict(event)
            self._update_token_view()
        elif etype == "confirm_request":
            self._show_confirm_dialog(event)
        elif etype == "confirm_resolved":
            if self.confirm_dialog is not None and self.confirm_dialog.request_id == event.get("request_id"):
                self.confirm_dialog.resolve_externally(bool(event.get("approved")))
        elif etype == "error":
            where = event.get("where")
            message = str(event.get("message") or "Unknown error")
            self._add_chip(message, error=True)
            if where == "audio":
                self.status["audio"] = "error"
                self._update_status_view()
            if self.settings_dialog is not None and self.settings_dialog._saving:
                self.settings_dialog.on_error(message)
        elif etype == "settings_saved":
            if self.settings_dialog is not None:
                self.settings_dialog.on_settings_saved(event.get("config") or self.config)
        elif etype == "connection_test":
            if self.settings_dialog is not None:
                self.settings_dialog.on_connection_test(event)
        elif etype == "audio_devices":
            if self.settings_dialog is not None:
                self.settings_dialog.on_audio_devices(event)
        elif etype == "voice_preview_result":
            if self.settings_dialog is not None:
                self.settings_dialog.on_voice_preview_result(event)
        elif etype == "heard":
            lang_tag = "日本語" if event.get("lang") == "ja" else "EN"
            self.caption.setText(f"Heard ({lang_tag}): “{event.get('text', '')}” · no wake word matched")
        elif etype == "voice_level":
            try:
                self.particles.push_voice_level(float(event.get("level") or 0.0))
            except (TypeError, ValueError):
                pass
        elif etype == "input_level":
            try:
                self.particles.push_input_level(float(event.get("level") or 0.0))
            except (TypeError, ValueError):
                pass
        elif etype == "tts_status":
            self.state["tts"] = {k: v for k, v in event.items() if k != "type"}
            self._update_stop_controls()
        elif etype == "history_cleared":
            self._reset_chat([])
            self._last_heard = ""
            self.caption.setText("")
            self._add_chip("Chat history deleted — transcript, model context, summary and saved log removed.")
        elif etype == "presence":
            if self.state:
                self.state["ui_sessions"] = event.get("ui_sessions", 0)

    # ------------------------------------------------------------------ state
    def _apply_state(self, event: dict[str, Any]) -> None:
        self.state = dict(event)
        self.config = event.get("config") or {}
        self.health = dict(event.get("health") or {})
        self.token_stats = dict(event.get("token_stats") or {})
        self.status = dict(event.get("status") or {})
        self.banner.hide()
        self._update_header()
        self._update_token_view()
        self._reset_chat(list(event.get("history") or []))
        self._update_status_view()
        self._update_tool_pause_controls()
        pending = event.get("pending_confirmation")
        if pending and self.connected:
            self._show_confirm_dialog(pending)

    def _apply_config_event(self, event: dict[str, Any]) -> None:
        if event.get("config"):
            self.config = event["config"]
        if event.get("health"):
            self.health = dict(event["health"])
        if event.get("token_stats"):
            self.token_stats = dict(event["token_stats"])
        if event.get("tts") is not None and self.state:
            self.state["tts"] = event["tts"]
        self._update_header()
        self._update_token_view()
        self._update_tool_pause_controls()
        self._update_stop_controls()

    def _update_header(self) -> None:
        profile = (self.config or {}).get("profile") or {}
        model = profile.get("model") or "no model"
        name = profile.get("name") or "default"
        self.model_pill.setText(f"{model} · {name}")
        self.model_pill.setToolTip(f"{profile.get('base_url', '')}")
        reachable = self.health.get("reachable")
        if reachable is True:
            version = self.health.get("version")
            self.health_pill.setText("Ollama online" + (f" · v{version}" if version else ""))
            self.health_pill.setStyleSheet(f"border-color: #1F5B4E; color: {TEAL};")
            self.health_pill.setToolTip(str(self.health.get("base_url") or ""))
        elif reachable is False:
            self.health_pill.setText("Ollama offline")
            self.health_pill.setStyleSheet("border-color: #6B2B36; color: #FFB4B4;")
            self.health_pill.setToolTip(str(self.health.get("error") or ""))
        else:
            self.health_pill.setText("Checking Ollama…")
            self.health_pill.setStyleSheet("")
            self.health_pill.setToolTip("")

    def _update_tool_pause_controls(self) -> None:
        paused = bool(self.state.get("paused")) or self.status.get("audio") == "paused"
        self.pause_button.setText("Resume" if paused else "Pause")
        self.pause_button.setEnabled(self.connected and self.status.get("audio") in ("listening", "awake", "paused"))
        busy = self.status.get("agent", "idle") != "idle" or bool(self.status.get("confirmation_pending"))
        self.clear_button.setEnabled(self.connected and not busy)

    def _update_status_view(self) -> None:
        if not self.connected:
            title, hint, orb, accent = ("Offline", "Waiting for the Sudou daemon", "error", RED)
        else:
            agent = self.status.get("agent", "idle")
            audio = self.status.get("audio", "disabled")
            paused = bool(self.state.get("paused")) or audio == "paused"
            if agent == "awaiting_confirmation":
                title, hint, orb, accent = (
                    "Waiting for your approval",
                    "Approve or deny the request in the popup, or say “yes” / “はい” or “no” / “いいえ”.",
                    "confirm",
                    AMBER,
                )
            elif agent == "thinking":
                title, hint, orb, accent = ("Thinking…", "Working on your request", "thinking", AMBER)
            elif agent == "speaking":
                title, hint, orb, accent = (
                    "Speaking…",
                    "Reading the reply aloud — press Ctrl+C or Stop speaking to interrupt",
                    "speaking",
                    PURPLE,
                )
            elif paused:
                title, hint, orb, accent = ("Paused", "The microphone is off — click Resume to listen again", "paused", MUTED)
            elif audio == "listening":
                title, hint, orb, accent = (
                    "Listening for “Sudou”",
                    "English · 日本語 — say “Sudou” or click the orb to start listening",
                    "listening",
                    ACCENT,
                )
            elif audio == "awake":
                title, hint, orb, accent = (
                    "Listening…",
                    "Go ahead — speak your command; click the orb to return to wake-word mode",
                    "awake",
                    TEAL,
                )
            elif audio == "starting":
                title, hint, orb, accent = (
                    "Starting voice…",
                    "Loading Whisper speech models (the first run downloads them)",
                    "starting",
                    "#94A3B8",
                )
            elif audio == "error":
                title, hint, orb, accent = (
                    "Microphone unavailable",
                    "Text chat still works. Check Settings or the daemon log for audio details.",
                    "error",
                    RED,
                )
            elif audio == "disabled":
                title, hint, orb, accent = (
                    "Voice is off",
                    "Enable the microphone in Settings, or type a message below",
                    "disabled",
                    MUTED,
                )
            else:
                title, hint, orb, accent = ("Ready", "Connected to the Sudou daemon", "idle", TEAL)
        self.voice_title.setText(title)
        self.voice_hint.setText(hint)
        self.orb.set_state(orb)
        self.particles.set_state(orb)
        self.voice_title.setStyleSheet(f"color: {accent if orb in ('error', 'confirm', 'speaking', 'thinking') else TEXT};")
        # The orb doubles as a button: toggle Listening mode, or stop speech.
        orb_interactive = False
        orb_tooltip = ""
        if self.connected:
            orb_agent = self.status.get("agent", "idle")
            orb_audio = self.status.get("audio", "disabled")
            if orb_agent == "speaking":
                orb_interactive = True
                orb_tooltip = "Stop speaking (Ctrl+C)"
            elif orb_agent == "idle" and orb_audio == "listening":
                orb_interactive = True
                orb_tooltip = "Click to start listening — no wake word needed"
            elif orb_agent == "idle" and orb_audio == "awake":
                orb_interactive = True
                orb_tooltip = "Listening — click to return to wake-word mode"
        self.orb.set_interactive(orb_interactive)
        self.orb.setToolTip(orb_tooltip)
        self.orb.setAccessibleName("Sudou status orb")
        self.orb.setAccessibleDescription(orb_tooltip or title)
        # The central orb of the particle field mirrors the normal orb button.
        self.particles.set_interactive(orb_interactive, orb_tooltip)
        self.particles.setAccessibleName("Sudou particle orb")
        self.particles.setAccessibleDescription(orb_tooltip or title)
        self._update_tool_pause_controls()
        self._update_stop_controls()
        self._update_tray(title)

    def _on_orb_clicked(self) -> None:
        self._handle_orb_action()

    def _on_particle_clicked(self) -> None:
        self._handle_orb_action()

    def _handle_orb_action(self) -> None:
        if not self.connected:
            return
        agent = self.status.get("agent", "idle")
        if agent == "speaking":
            self._stop_speaking()
            return
        if agent != "idle":
            return
        if self.status.get("audio") not in ("listening", "awake"):
            return
        self.client.send({"type": "control", "action": "toggle_listening"})

    def _is_speaking(self) -> bool:
        if not self.connected:
            return False
        if self.status.get("agent") == "speaking":
            return True
        tts = self.state.get("tts") if isinstance(self.state, dict) else None
        return bool(isinstance(tts, dict) and tts.get("speaking"))

    def _update_stop_controls(self) -> None:
        speaking = self._is_speaking()
        self.stop_button.setVisible(speaking)
        self.stop_button.setEnabled(speaking)
        self.stop_shortcut.setEnabled(speaking)
        if self.tray_stop_action is not None:
            self.tray_stop_action.setEnabled(speaking)

    def _update_token_view(self) -> None:
        ts = self.token_stats or {}
        used = int(ts.get("tokens") or 0)
        budget = int(ts.get("budget") or 0)
        limit = int(ts.get("limit") or 0)
        compressions = int(ts.get("compressions") or 0)
        saved = int(ts.get("total_saved_tokens") or 0)
        self.token_bar.setRange(0, max(1, budget))
        self.token_bar.setValue(min(used, max(1, budget)))
        if limit and used >= limit:
            color = AMBER
        elif budget and used >= budget * 0.9:
            color = RED
        else:
            color = ACCENT
        self.token_bar.setStyleSheet(f"QProgressBar::chunk {{ background: {color}; border-radius: 3px; }}")
        parts = [f"Context {_fmt_tokens(used)} / {_fmt_tokens(budget)} tokens"]
        if compressions:
            parts.append(f"{compressions} compression{'s' if compressions != 1 else ''}")
        if ts.get("summary_active"):
            parts.append("summary active")
        if saved:
            parts.append(f"{_fmt_tokens(saved)} saved")
        if limit and used >= int(limit * 0.85):
            parts.append("compressing soon")
        self.token_label.setText(" · ".join(parts) if budget else "Context —")

    # ------------------------------------------------------------------- chat
    def _reset_chat(self, history: list[dict[str, Any]]) -> None:
        while self.chat_layout.count():
            item = self.chat_layout.takeAt(0)
            widget = item.widget()
            if widget is not None and widget is not self.empty_state:
                widget.deleteLater()
        self.tool_cards.clear()
        self.seen_message_ids.clear()
        self.chat_layout.addWidget(self.empty_state)
        for entry in history:
            role = entry.get("role")
            content = str(entry.get("content") or "")
            if role in ("user", "assistant") and content:
                self._add_bubble(role, content, entry.get("lang"), scroll=False)
        self.chat_layout.addStretch(1)
        self.empty_state.setVisible(len([h for h in history if h.get("role") in ("user", "assistant")]) == 0)
        self._scroll_to_bottom()

    def _insert_chat_widget(self, widget: QWidget, alignment: Qt.AlignmentFlag | None = None) -> None:
        index = max(0, self.chat_layout.count() - 1)
        if alignment is None:
            self.chat_layout.insertWidget(index, widget)
        else:
            self.chat_layout.insertWidget(index, widget, 0, alignment)

    def _add_bubble(self, role: str, content: str, lang: str | None = None, *, scroll: bool = True) -> None:
        bubble = MessageBubble(role, content, lang)
        if role == "user":
            self._insert_chat_widget(bubble, Qt.AlignmentFlag.AlignRight)
        else:
            self._insert_chat_widget(bubble, Qt.AlignmentFlag.AlignLeft)
        self.empty_state.setVisible(False)
        if scroll:
            self._scroll_to_bottom()

    def _add_chip(self, text: str, *, error: bool = False) -> None:
        chip = QLabel(text)
        chip.setObjectName("chipError" if error else "chip")
        chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        chip.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        # The chip stylesheet adds 12px horizontal and 4px vertical padding.
        _configure_plain_label(chip, text, 12, 620, extra_w=26, extra_h=10)
        self._insert_chat_widget(chip, Qt.AlignmentFlag.AlignHCenter)
        self._scroll_to_bottom()

    def _on_message(self, event: dict[str, Any]) -> None:
        message_id = str(event.get("id") or "")
        if message_id and message_id in self.seen_message_ids:
            return
        if message_id:
            self.seen_message_ids.add(message_id)
        role = event.get("role")
        content = str(event.get("content") or "")
        if role in ("user", "assistant") and content:
            self._add_bubble(role, content, event.get("lang"))
            if role == "assistant":
                self._notify_if_hidden("Sudou", content, 6000)
            if role == "user":
                self._last_heard = ""
                self.caption.setText("")

    def _on_tool_call(self, event: dict[str, Any]) -> None:
        call_id = str(event.get("id") or uuid.uuid4().hex[:8])
        card = self.tool_cards.get(call_id)
        if card is None:
            card = ToolCard(event)
            self.tool_cards[call_id] = card
            self._insert_chat_widget(card, Qt.AlignmentFlag.AlignLeft)
            self.empty_state.setVisible(False)
        else:
            card.update_from_event(event)
        self._scroll_to_bottom()

    def _scroll_to_bottom(self) -> None:
        def _do() -> None:
            bar = self.chat_scroll.verticalScrollBar()
            bar.setValue(bar.maximum())

        QTimer.singleShot(0, _do)
        QTimer.singleShot(60, _do)

    # ------------------------------------------------------------- user input
    def _send_from_input(self) -> None:
        text = self.message_input.text().strip()
        if not text:
            return
        if self._submit_text(text):
            self.message_input.clear()

    def _submit_text(self, text: str) -> bool:
        text = text.strip()
        if not text or not self.connected:
            return False
        chat_id = uuid.uuid4().hex[:12]
        sent = self.client.send({"type": "chat", "text": text, "chat_id": chat_id, "source": "ui"})
        if not sent:
            self._add_chip("Not connected to the Sudou daemon.", error=True)
        return sent

    def _toggle_pause(self) -> None:
        paused = bool(self.state.get("paused")) or self.status.get("audio") == "paused"
        self.client.send({"type": "control", "action": "resume" if paused else "pause"})

    def _stop_speaking(self) -> None:
        if not self.connected:
            return
        if not self._is_speaking():
            return
        self.client.send({"type": "control", "action": "stop_speaking"})

    def eventFilter(self, watched: Any, event: Any) -> bool:  # noqa: N802 - Qt API
        if event.type() == QEvent.Type.KeyPress and self._is_speaking():
            modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
            if event.key() == Qt.Key.Key_C and modifiers == Qt.KeyboardModifier.ControlModifier:
                self._stop_speaking()
                return True
        return super().eventFilter(watched, event)

    def _confirm_delete_history(self) -> None:
        if not self.connected or self.delete_history_dialog is not None:
            return
        dialog = DeleteHistoryDialog(self, self.client.send)
        self.delete_history_dialog = dialog
        dialog.finished.connect(lambda _result, d=dialog: self._on_delete_history_finished(d))
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _on_delete_history_finished(self, dialog: DeleteHistoryDialog) -> None:
        if self.delete_history_dialog is dialog:
            self.delete_history_dialog = None

    # ------------------------------------------------------- tray notifications
    def _window_in_view(self) -> bool:
        return self.isVisible() and not self.isMinimized()

    def _notify_if_hidden(self, title: str, message: str, msecs: int = 5000) -> None:
        if self.tray is None or self._window_in_view():
            return
        text = " ".join(str(message).split())
        if len(text) > 180:
            text = text[:179] + "…"
        self.tray.showMessage(title, text, make_app_icon(), msecs)

    def _maybe_present_on_wake(self) -> None:
        if self.tray is None or self._window_in_view():
            return
        ui_cfg = (self.config or {}).get("ui", {})
        if ui_cfg.get("autostart", True) and ui_cfg.get("open_on_wake", True):
            self._present_window()
        else:
            self._notify_if_hidden("Sudou", "Wake word heard — listening…", 2500)

    # ------------------------------------------------------------- confirm UI
    def _show_confirm_dialog(self, request: dict[str, Any]) -> None:
        if self.particle_mode:
            self._exit_particle_mode()
        if self.confirm_dialog is not None:
            if self.confirm_dialog.request_id == str(request.get("request_id")):
                return
            self.confirm_dialog.resolve_externally(False)
        dialog = ConfirmDialog(self, request, self.client.send)
        self.confirm_dialog = dialog
        dialog.finished.connect(lambda _result, d=dialog: self._on_confirm_finished(d))
        dialog.show()
        self._show_preserving_window_state()
        QApplication.alert(self)

    def _on_confirm_finished(self, dialog: ConfirmDialog) -> None:
        if self.confirm_dialog is dialog:
            self.confirm_dialog = None

    # -------------------------------------------------------------- settings UI
    def _open_settings(self) -> None:
        if not self.config:
            return
        if self.settings_dialog is not None:
            self.settings_dialog.raise_()
            self.settings_dialog.activateWindow()
            return
        dialog = SettingsDialog(self, self.config, self.health, self.client.send)
        dialog.load_from_config(self.config, self.health)
        self.settings_dialog = dialog
        dialog.finished.connect(lambda _result, d=dialog: self._on_settings_finished(d))
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        dialog.request_audio_devices()

    def _on_settings_finished(self, dialog: SettingsDialog) -> None:
        if self.settings_dialog is dialog:
            self.settings_dialog = None
        # Closing Settings while a voice preview is still playing stops it.
        if dialog._preview_request_ids and self.connected:
            self.client.send({"type": "control", "action": "stop_speaking"})

    # ------------------------------------------------------------------- close
    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt API
        if self.particle_mode:
            self._exit_particle_mode()
        # With a system tray available, closing the window only hides it: the app
        # stays connected so the daemon can show it again on the wake word,
        # approval requests, or a tray click.  Quit from the tray menu instead.
        if self.tray is not None and not self._really_quit:
            event.ignore()
            self.hide()
            if not self._tray_hint_shown and self.tray.supportsMessages():
                self._tray_hint_shown = True
                self.tray.showMessage(
                    "Sudou is still running",
                    "Sudou keeps listening in the system tray. Click the tray icon to reopen, or choose “Quit Sudou app” from its menu.",
                    make_app_icon(),
                    4500,
                )
            return
        if self.confirm_dialog is not None:
            self.confirm_dialog.resolve_externally(False)
        if self.settings_dialog is not None:
            self.settings_dialog.close()
        if self.delete_history_dialog is not None:
            self.delete_history_dialog.close()
        self.client.stop()
        event.accept()


# ------------------------------------------------------------------ entry point


def run_app(socket_path: str) -> int:
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("sudou")
    app.setApplicationDisplayName("Sudou")
    app.setDesktopFileName("sudou")
    app.setStyle("Fusion")
    families = set(QFontDatabase.families())
    for name in ("Inter", "Noto Sans", "Noto Sans CJK JP", "DejaVu Sans"):
        if name in families:
            font = QFont(name)
            font.setPixelSize(14)
            app.setFont(font)
            break
    app.setStyleSheet(_stylesheet())
    app.setWindowIcon(make_app_icon())
    window = MainWindow(socket_path)
    window.show()
    return int(app.exec())
