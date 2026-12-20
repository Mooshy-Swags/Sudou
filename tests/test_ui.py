import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QObject, QPoint, Qt, Signal
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QPushButton

import sudou.ui as ui
from sudou.config import Config, DEFAULT_MODEL, public_config


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(ui._stylesheet())
    yield app


class DummyClient(QObject):
    eventReceived = Signal(dict)
    connectionChanged = Signal(bool, str)

    def __init__(self, socket_path):
        super().__init__()
        self.socket_path = socket_path
        self.sent = []
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def send(self, obj):
        self.sent.append(obj)
        return True


class FakeTray:
    def __init__(self):
        self.messages = []
        self.visible = True
        self.tooltip = ""
        self.hidden = False

    def setToolTip(self, text):
        self.tooltip = text

    def showMessage(self, *args):
        self.messages.append(args)

    def supportsMessages(self):
        return True

    def hide(self):
        self.visible = False
        self.hidden = True


def make_window(monkeypatch, socket_path="/tmp/sudou-ui-test.sock"):
    monkeypatch.setattr(ui, "DaemonClient", DummyClient)
    monkeypatch.delenv("SUDOU_NO_TRAY", raising=False)
    window = ui.MainWindow(socket_path)
    return window


def make_state(**overrides):
    cfg = public_config(Config())
    state = {
        "type": "state",
        "version": "0.1.0",
        "status": {"agent": "idle", "audio": "listening", "confirmation_pending": False},
        "pending_confirmation": None,
        "paused": False,
        "last_lang": "en",
        "config": cfg,
        "health": {"reachable": True, "version": "0.40.21", "error": None, "models": [DEFAULT_MODEL], "base_url": "http://127.0.0.1:11434"},
        "token_stats": {"tokens": 120, "budget": 8192, "limit": 6144, "compressions": 0, "summary_active": False, "total_saved_tokens": 0},
        "history": [],
        "tts": {"enabled": True, "ready": True, "engine": "kokoro", "speaking": False, "error": None},
        "ui_sessions": 1,
    }
    state.update(overrides)
    return state


def cleanup(window, qapp):
    window._really_quit = True
    if window.tray is not None:
        window.tray.hide()
    window.close()
    window.deleteLater()
    qapp.processEvents()


def test_stylesheet_tokens_do_not_collide():
    css = ui._stylesheet()
    assert "#161A222" not in css  # old $SURFACE/$SURFACE2 replacement bug
    assert "#1D2330" in css and "#161A22" in css
    # Tooltips use an explicit readable foreground on the dark surface.
    assert "QToolTip { background: #1D2330; color: #E9EDF5;" in css
    assert "$" not in css.replace("$", "", 0) or all(tok not in css for tok in ("$BG", "$SURFACE", "$SURFACE2", "$BORDER", "$TEXT", "$MUTED", "$ACCENT"))


def test_plain_window_without_tray_closes_normally(qapp, monkeypatch):
    monkeypatch.setattr(ui.QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: False))
    window = make_window(monkeypatch)
    try:
        assert window.tray is None
        assert window.client.started is True
        window.show()
        qapp.processEvents()
        window.close()
        qapp.processEvents()
        assert window.isVisible() is False
        assert window.client.stopped is True  # closing without a tray exits the app cleanly
    finally:
        cleanup(window, qapp)


def test_tray_menu_status_hide_notify_and_quit(qapp, monkeypatch):
    monkeypatch.setattr(ui.QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: True))
    window = make_window(monkeypatch)
    fake = None
    try:
        assert window.tray is not None
        assert qapp.quitOnLastWindowClosed() is False  # app survives closing the window
        labels = [a.text() for a in window.tray_menu.actions() if a.text()]
        assert labels == [
            "Offline",
            "Open Sudou",
            "Particle mode",
            "Stop speaking",
            "Pause listening",
            "Settings…",
            "Quit Sudou app",
        ]
        assert window.tray_pause_action.isEnabled() is False  # offline
        assert window.tray_stop_action.isEnabled() is False  # offline

        window._on_connection_changed(True, "")
        window._on_event(make_state())
        assert "Listening for" in window.tray.toolTip()
        assert window.tray_status_action.text() == "Listening for “Sudou”"
        assert window.tray_pause_action.isEnabled() is True
        assert window.tray_pause_action.text() == "Pause listening"
        assert window.tray_stop_action.isEnabled() is False  # idle

        # While Sudou is speaking the tray menu can interrupt it.
        window._on_event({"type": "status", "agent": "speaking", "audio": "awake", "confirmation_pending": False})
        assert window.tray_stop_action.isEnabled() is True
        window.tray_stop_action.trigger()
        assert window.client.sent[-1] == {"type": "control", "action": "stop_speaking"}
        window._on_event({"type": "status", "agent": "idle", "audio": "listening", "confirmation_pending": False})
        assert window.tray_stop_action.isEnabled() is False

        # Pause from the tray sends the control action; status updates the menu label.
        window.tray_pause_action.trigger()
        assert window.client.sent[-1] == {"type": "control", "action": "pause"}
        window._on_event({"type": "status", "agent": "idle", "audio": "paused", "confirmation_pending": False, "paused": True})
        assert window.tray_pause_action.text() == "Resume listening"
        window.tray_pause_action.trigger()
        assert window.client.sent[-1] == {"type": "control", "action": "resume"}
        window._on_event({"type": "status", "agent": "idle", "audio": "listening", "confirmation_pending": False, "paused": False})

        # Closing the window hides it to the tray instead of quitting.
        window.show()
        qapp.processEvents()
        window.close()
        qapp.processEvents()
        assert window.isVisible() is False
        assert window.client.stopped is False
        assert window._tray_hint_shown is True

        # Swap in a recording tray to observe notifications while hidden.
        fake = FakeTray()
        window.tray = fake

        window._on_event({"type": "message", "id": "hidden-1", "role": "assistant", "content": "This is a long spoken reply. " * 20, "lang": "en"})
        assert fake.messages
        title, body = fake.messages[-1][0], fake.messages[-1][1]
        assert title == "Sudou"
        assert "long spoken reply" in body and len(body) <= 180
        # The bubble still fits the chat width.
        assert window.chat_layout.count() >= 2

        # Wake word while hidden: stays hidden if open_on_wake is off, notifies instead.
        window.config["ui"]["open_on_wake"] = False
        fake.messages.clear()
        window._on_event({"type": "wake", "lang": "en"})
        assert window.isVisible() is False
        assert fake.messages and "Wake word" in fake.messages[-1][1]

        # ...and opens the window when open_on_wake is on.
        window.config["ui"]["open_on_wake"] = True
        window.config["ui"]["autostart"] = True
        window._on_event({"type": "wake", "lang": "en"})
        qapp.processEvents()
        assert window.isVisible() is True

        # Tray click toggles visibility; double click opens again.
        window._on_tray_activated(ui.QSystemTrayIcon.ActivationReason.Trigger)
        qapp.processEvents()
        assert window.isVisible() is False
        window._on_tray_activated(ui.QSystemTrayIcon.ActivationReason.DoubleClick)
        qapp.processEvents()
        assert window.isVisible() is True

        # A confirmation dialog keeps the window from being hidden by a tray click.
        dialog = ui.ConfirmDialog(window, {"request_id": "r1", "title": "Run a shell command?", "preview": "$ ls", "reason": "ask policy", "risk": "medium"}, lambda o: True)
        window.confirm_dialog = dialog
        window._toggle_window()
        qapp.processEvents()
        assert window.isVisible() is True
        dialog.resolve_externally(False)
        window.confirm_dialog = None

        # Quit from the tray stops the client and closes the app.
        window._quit_app()
        qapp.processEvents()
        assert window.client.stopped is True
        assert fake.visible is False
        assert window._really_quit is True
    finally:
        window.tray = fake if fake is not None else window.tray
        cleanup(window, qapp)


def test_particle_mode_toggle_clean_fullscreen_and_voice_levels(qapp, monkeypatch):
    monkeypatch.setattr(ui.QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: False))
    window = make_window(monkeypatch, "/tmp/sudou-ui-particles.sock")
    try:
        window.resize(1000, 760)
        window.show()
        qapp.processEvents()
        window._on_connection_changed(True, "")
        window._on_event(make_state())
        assert window.particle_mode is False
        assert window.particles.isHidden() is True

        # The normal-mode "Particles" button opens the same view as F9.
        assert window.particle_button.text() == "Particles"
        window.particle_button.click()
        qapp.processEvents()
        assert window.particle_mode is True
        assert window.particles.isHidden() is False
        window._exit_particle_mode()
        qapp.processEvents()
        assert window.particle_mode is False

        # F9 enters particle mode: only the particle canvas is visible, filling the
        # current window without any fullscreen takeover or geometry change.
        fullscreen_requests = []
        monkeypatch.setattr(window, "showFullScreen", lambda: fullscreen_requests.append(True))
        window._particle_shortcut.activated.emit()
        qapp.processEvents()
        assert window.particle_mode is True
        assert window.regular_ui.isHidden() is True
        assert window.particles.isHidden() is False
        assert window.particles._tooltips_enabled is False
        assert fullscreen_requests == []
        assert window.isFullScreen() is False
        assert window.particles.width() == window.centralWidget().width()
        assert window.particles.height() == window.centralWidget().height()
        # The particle canvas is paint-only: no buttons or labels are children of it.
        assert window.particles.findChildren(QPushButton) == []
        assert window.particles.findChildren(QLabel) == []
        # High-refresh animation: 8 ms timer, precise scheduling.
        assert window.particles._timer.interval() == 8
        assert window.particles._timer.timerType() == Qt.TimerType.PreciseTimer

        # The central particle orb is a button, just like the normal-mode orb.
        assert window.particles.interactive is True
        assert "start listening" in window.particles.toolTip()
        center = window.particles.rect().center()
        assert window.particles._hit_test(center) is True
        assert window.particles._hit_test(window.particles.rect().topLeft() + QPoint(4, 4)) is False
        QTest.mouseClick(window.particles, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, center)
        qapp.processEvents()
        assert window.client.sent[-1] == {"type": "control", "action": "toggle_listening"}
        # A click outside the central orb is inert.
        window.client.sent.clear()
        QTest.mouseClick(
            window.particles,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
            window.particles.rect().topLeft() + QPoint(4, 4),
        )
        qapp.processEvents()
        assert window.client.sent == []
        # Keyboard activation works too.
        window.particles.setFocus()
        QTest.keyClick(window.particles, Qt.Key.Key_Space)
        qapp.processEvents()
        assert window.client.sent == [{"type": "control", "action": "toggle_listening"}]

        # A wake event flips the particle field to the green Listening state too.
        window._on_event({"type": "wake", "lang": "en"})
        assert window.particles._state == "awake"

        # Live TTS loudness events from the daemon drive the speaking animation.
        window._on_event({"type": "voice_level", "level": 0.85})
        assert window.particles._real_level == pytest.approx(0.85)
        assert window.particles._real_ts > 0
        # Live microphone levels drive the attention response while listening.
        window._on_event({"type": "input_level", "level": 0.65})
        assert window.particles._real_mic == pytest.approx(0.65)
        assert window.particles._mic_ts > 0
        window.particles.set_state("speaking")
        for _ in range(20):  # simulate ~25 fps frames
            window.particles._last_tick -= 0.04
            window.particles._tick()
        assert 0.0 < window.particles._level <= 1.0
        assert window.particles._level > 0.5
        assert window.particles._sparks or window.particles._level > 0.3
        window.particles.push_voice_level(0.0)
        pixmap = window.particles.grab()
        assert pixmap.width() == window.particles.width() and pixmap.height() == window.particles.height()
        assert not pixmap.isNull()

        # Esc exits cleanly: chrome returns and the window geometry is unchanged.
        window._escape_shortcut.activated.emit()
        qapp.processEvents()
        assert window.particle_mode is False
        assert window.regular_ui.isHidden() is False
        assert window.particles.isHidden() is True
        assert window.particles._tooltips_enabled is True
        assert window.isVisible() is True
        assert window.isFullScreen() is False
        assert QApplication.overrideCursor() is None

        # F9 toggles both ways as well.
        window._particle_shortcut.activated.emit()
        qapp.processEvents()
        assert window.particle_mode is True
        window._particle_shortcut.activated.emit()
        qapp.processEvents()
        assert window.particle_mode is False

        # Entering from the tray while the window is hidden must still show it.
        window.hide()
        qapp.processEvents()
        assert window.isVisible() is False
        window._enter_particle_mode()
        qapp.processEvents()
        assert window.particle_mode is True
        assert window.isVisible() is True
        # Hiding the window keeps particle mode active; the tray action must
        # still be able to bring that same particle view back.
        window.hide()
        qapp.processEvents()
        window._enter_particle_mode()
        qapp.processEvents()
        assert window.particle_mode is True
        assert window.isVisible() is True
        window._exit_particle_mode()
        qapp.processEvents()

        # If the daemon disconnected while particle mode was active, leaving it
        # restores the connection banner.
        window._on_connection_changed(False, "offline")
        assert window.banner.isHidden() is False
        window._enter_particle_mode()
        qapp.processEvents()
        assert window.banner.isHidden() is True
        window._exit_particle_mode()
        qapp.processEvents()
        assert window.banner.isHidden() is False

        # Offline exit must not leave focus on the hidden particle canvas.
        window._enter_particle_mode()
        qapp.processEvents()
        window.particles.setFocus()
        qapp.processEvents()
        assert QApplication.focusWidget() is window.particles
        window._exit_particle_mode()
        qapp.processEvents()
        assert QApplication.focusWidget() is not window.particles

        # Entering particle mode directly with a speaking state paints without errors.
        window._on_connection_changed(True, "")
        window._on_event({"type": "status", "agent": "speaking", "audio": "awake", "confirmation_pending": False})
        window._enter_particle_mode()
        qapp.processEvents()
        assert window.particles._state == "speaking"
        window.particles.push_voice_level(0.6)
        window.particles._tick()
        window.particles.grab()
        window._exit_particle_mode()
        qapp.processEvents()
        assert window.particle_mode is False
    finally:
        cleanup(window, qapp)


def test_particle_waveform_is_mirrored_and_meets_smoothly(qapp):
    field = ui.ParticleField()
    field.set_state("speaking")
    field._level_history = np.linspace(0.05, 0.95, 96)
    top, bottom, base_r, values, taper = field._waveform_geometry(500.0, 400.0, 800.0, 0.5)
    assert len(top) == len(bottom) == 65
    # The lower half is an exact mirror of the upper half about the horizontal axis.
    for top_pt, bottom_pt in zip(top, bottom):
        assert top_pt.x() == pytest.approx(bottom_pt.x())
        assert top_pt.y() == pytest.approx(800.0 - bottom_pt.y())
    # Both ends meet on the base circle (no gap or jump between the two halves).
    assert top[0].x() == pytest.approx(bottom[0].x())
    assert top[0].y() == pytest.approx(bottom[0].y())
    assert top[-1].x() == pytest.approx(bottom[-1].x())
    assert top[-1].y() == pytest.approx(bottom[-1].y())
    for point in (top[0], top[-1]):
        radius = ((point.x() - 500.0) ** 2 + (point.y() - 400.0) ** 2) ** 0.5
        assert radius == pytest.approx(base_r)
    # Sin² taper: the modulation and its slope vanish at both joins.
    assert taper[0] == pytest.approx(0.0)
    assert taper[-1] == pytest.approx(0.0)
    assert values.shape == taper.shape == (65,)
    field.close()


def test_particle_effects_trigger_at_high_frame_rate(qapp):
    field = ui.ParticleField()
    field.set_state("speaking")
    for _ in range(80):
        field.push_voice_level(0.24)
        field._last_tick -= 0.008
        field._tick()
    field._ripples.clear()
    field._sparks.clear()
    field._last_ripple = -10.0
    for _ in range(60):
        field.push_voice_level(0.85)
        field._last_tick -= 0.008
        field._tick()
    assert field._ripples
    assert field._sparks

    # Microphone attention ripples are frame-rate independent too.
    field.set_state("awake")
    for _ in range(80):
        field.push_input_level(0.0)
        field._last_tick -= 0.008
        field._tick()
    field._ripples.clear()
    field._last_mic_ripple = -10.0
    for _ in range(60):
        field.push_input_level(0.5)
        field._last_tick -= 0.008
        field._tick()
    assert any(r.get("kind") == "mic" for r in field._ripples)
    field.close()


def test_particle_orb_hover_restore_and_scoped_tooltip(qapp, monkeypatch):
    field = ui.ParticleField()
    field.resize(500, 400)
    field.show()
    qapp.processEvents()
    center = field.rect().center()
    global_center = field.mapToGlobal(center)

    class FakeCursor:
        @staticmethod
        def pos():
            return global_center

    monkeypatch.setattr(ui, "QCursor", FakeCursor)
    field.set_interactive(True, "Click to start listening")
    assert field._hover is True
    assert field.cursor().shape() == Qt.CursorShape.PointingHandCursor

    # Losing interactivity clears hover; regaining it while the pointer is
    # stationary must restore the hover ring and hand cursor.
    field.set_interactive(False)
    assert field._hover is False
    assert field.cursor().shape() == Qt.CursorShape.ArrowCursor
    field.set_interactive(True, "Click to start listening")
    assert field._hover is True
    assert field.cursor().shape() == Qt.CursorShape.PointingHandCursor

    calls = []
    monkeypatch.setattr(ui.QToolTip, "showText", staticmethod(lambda *args, **kwargs: calls.append("show")))
    monkeypatch.setattr(ui.QToolTip, "hideText", staticmethod(lambda: calls.append("hide")))
    outside_pos = field.rect().topLeft() + QPoint(4, 4)
    outside = ui.QHelpEvent(ui.QEvent.Type.ToolTip, outside_pos, field.mapToGlobal(outside_pos))
    assert field.event(outside) is True
    assert calls[-1] == "hide"
    inside = ui.QHelpEvent(ui.QEvent.Type.ToolTip, center, global_center)
    assert field.event(inside) is True
    assert calls[-1] == "show"
    # Particle mode turns hover text off entirely, even over the central orb.
    field.set_tooltips_enabled(False)
    assert field.event(inside) is True
    assert calls[-1] == "hide"
    field.set_tooltips_enabled(True)
    assert field.event(inside) is True
    assert calls[-1] == "show"
    field.close()


def test_confirm_dialog_approve_deny_and_external_resolution(qapp):
    sent = []
    request = {"request_id": "req-42", "title": "Run a shell command?", "preview": "$ echo hi", "reason": "needs approval", "risk": "high"}
    dialog = ui.ConfirmDialog(None, request, lambda obj: sent.append(obj) or True)
    labels = [label.text() for label in dialog.findChildren(QLabel)]
    assert "Run a shell command?" in labels
    assert "HIGH RISK" in labels
    dialog.show()
    qapp.processEvents()
    dialog.findChild(QPushButton, "approveButton").click()
    qapp.processEvents()
    assert dialog.resolved is True
    assert sent == [{"type": "confirm", "request_id": "req-42", "approve": True}]

    sent.clear()
    dialog2 = ui.ConfirmDialog(None, request, lambda obj: sent.append(obj) or True)
    dialog2.reject()  # Esc / window close means deny
    assert dialog2.resolved is True
    assert sent == [{"type": "confirm", "request_id": "req-42", "approve": False}]

    sent.clear()
    dialog3 = ui.ConfirmDialog(None, request, lambda obj: sent.append(obj) or True)
    dialog3.resolve_externally(True)  # resolved by voice/another client: no duplicate message
    assert dialog3.resolved is True
    assert sent == []


def test_settings_dialog_loads_validates_saves_and_tests_connection(qapp):
    cfg_view = public_config(Config())
    sent = []
    dialog = ui.SettingsDialog(None, cfg_view, {"models": [DEFAULT_MODEL]}, lambda obj: sent.append(obj) or True)
    dialog.load_from_config(cfg_view, {"models": [DEFAULT_MODEL]})
    assert dialog.profile_combo.currentText() == "default"
    assert dialog.url_edit.text() == "http://127.0.0.1:11434"
    assert dialog.model_combo.currentText() == DEFAULT_MODEL
    assert dialog.policy_combo.currentData() == "ask"
    assert dialog.lang_combo.currentData() == "auto"
    assert dialog.audio_enabled_cb.isChecked() and dialog.tts_enabled_cb.isChecked()
    assert dialog.pause_reply_spin.value() == pytest.approx(1.2)  # new default: wait 1.2 s of silence
    assert dialog.wake_ack_spin.value() == pytest.approx(10.0)
    assert dialog.post_speech_spin.value() == pytest.approx(1.0)  # buffer after reply before follow-up listening
    assert dialog.pause_reply_spin.minimum() == pytest.approx(0.4)
    assert dialog.pause_reply_spin.maximum() == pytest.approx(6.0)
    assert dialog.post_speech_spin.minimum() == pytest.approx(0.0)
    assert dialog.post_speech_spin.maximum() == pytest.approx(5.0)
    assert dialog.two_step_wake_cb.isChecked() is True  # wake word and command are separate utterances by default

    # Test connection with overrides: sends request, populates models on reply.
    dialog.url_edit.setText("https://remote.example.com")
    dialog.verify_cb.setChecked(False)
    dialog._test_connection()
    req = sent[-1]
    assert req["type"] == "test_connection"
    assert req["base_url"] == "https://remote.example.com"
    assert req["verify_ssl"] is False
    assert "api_key" in req and req["api_key"] == ""
    rid = req["request_id"]
    dialog.on_connection_test({"type": "connection_test", "request_id": rid, "ok": True, "version": "1.2.3", "models": ["m-one", "m-two"]})
    assert "Connected" in dialog.test_label.text() and "1.2.3" in dialog.test_label.text()
    assert dialog.test_button.isEnabled() is True
    assert dialog.model_combo.itemText(0) == "m-one" and dialog.model_combo.itemText(1) == "m-two"
    dialog.on_connection_test({"type": "connection_test", "request_id": rid, "ok": False, "error": "connection refused", "models": []})
    assert "Connection failed" in dialog.test_label.text() and "refused" in dialog.test_label.text()

    # Save: edits are collected; typed key is sent; nothing closes until the daemon confirms.
    dialog.model_combo.setCurrentText("m-two")
    dialog.key_edit.setText("typed-key")
    dialog.temp_spin.setValue(0.3)
    dialog.context_spin.setValue(12288)
    dialog.summarize_cb.setChecked(False)
    dialog.policy_combo.setCurrentIndex(dialog.policy_combo.findData("auto"))
    dialog.workspace_edit.setText("/tmp/work")
    dialog.voice_ja_combo.setCurrentIndex(dialog.voice_ja_combo.findData("jf_gongitsune"))
    dialog.sensitivity_spin.setValue(0.4)
    dialog.pause_reply_spin.setValue(2.5)
    dialog.post_speech_spin.setValue(1.5)
    dialog.wake_ack_spin.setValue(15)
    dialog.two_step_wake_cb.setChecked(False)
    dialog.debug_hear_cb.setChecked(True)
    dialog.audio_enabled_cb.setChecked(False)
    dialog.tts_enabled_cb.setChecked(False)
    dialog._save()
    payload = sent[-1]
    assert payload["type"] == "update_settings"
    settings = payload["settings"]
    assert settings["profile_name"] == "default"
    assert settings["base_url"] == "https://remote.example.com"
    assert settings["model"] == "m-two"
    assert settings["api_key"] == "typed-key"
    assert settings["verify_ssl"] is False
    assert settings["temperature"] == pytest.approx(0.3)
    assert settings["context_max_tokens"] == 12288
    assert settings["context_summarize"] is False
    assert settings["policy"] == "auto"
    assert settings["workspace"] == "/tmp/work"
    assert settings["tts_voice_ja"] == "jf_gongitsune"
    assert settings["tts_voice_en"] == "af_heart"
    assert settings["vad_threshold"] == pytest.approx(0.4)
    assert settings["end_silence_seconds"] == pytest.approx(2.5)
    assert settings["post_speech_buffer_seconds"] == pytest.approx(1.5)
    assert settings["wake_ack_seconds"] == pytest.approx(15.0)
    assert settings["two_step_wake"] is False
    assert settings["debug_hear_all"] is True
    assert settings["input_device"] == ""
    assert settings["audio_enabled"] is False
    assert settings["tts_enabled"] is False
    assert dialog.save_button.isEnabled() is False
    assert dialog._saving is True

    # Daemon error re-enables Save and shows the message.
    dialog.on_error("disk full")
    assert dialog._saving is False
    assert dialog.save_button.isEnabled() is True
    assert "disk full" in dialog.status_label.text()

    # Second save without a typed key must not send an api_key field.
    dialog.key_edit.clear()
    dialog.pending_keys.clear()
    dialog._save()
    assert "api_key" not in sent[-1]["settings"]
    dialog.on_settings_saved({**cfg_view, "profile": {**cfg_view["profile"], "name": "default"}})
    assert dialog.result() == 1

    # Empty URL / model are rejected client-side.
    dialog2 = ui.SettingsDialog(None, cfg_view, {}, lambda obj: sent.append(obj) or True)
    dialog2.load_from_config(cfg_view, {})
    before = len(sent)
    dialog2.url_edit.setText("   ")
    dialog2._save()
    assert len(sent) == before
    assert "Base URL" in dialog2.status_label.text()
    dialog2.url_edit.setText("http://127.0.0.1:11434")
    dialog2.model_combo.setCurrentText("  ")
    dialog2._save()
    assert len(sent) == before
    assert "Model" in dialog2.status_label.text()


def test_settings_new_profile_and_switching():
    cfg = Config()
    cfg.ollama.profiles.append(cfg.ollama.profiles[0].__class__(name="cloud", base_url="https://ollama.com", model="cloud-model", api_key="k"))
    cfg.ollama.active_profile = "default"
    view = public_config(cfg)
    sent = []
    dialog = ui.SettingsDialog(None, view, {}, lambda obj: sent.append(obj) or True)
    dialog.load_from_config(view, {})

    # Switching profiles loads their fields and masks the API key.
    dialog.profile_combo.setCurrentText("cloud")
    assert dialog.current_name == "cloud"
    assert dialog.url_edit.text() == "https://ollama.com"
    assert dialog.model_combo.currentText() == "cloud-model"
    assert "configured" in dialog.key_edit.placeholderText()
    assert dialog.key_edit.text() == ""

    # New profile keeps a unique name and copies current settings.
    dialog._new_profile()
    assert dialog.current_name == "profile-2"
    assert dialog.url_edit.text() == "https://ollama.com"
    dialog.url_edit.setText("http://192.168.1.50:11434")
    dialog.model_combo.setCurrentText("lan-model")
    dialog._save()
    settings = sent[-1]["settings"]
    assert settings["profile_name"] == "profile-2"
    assert settings["base_url"] == "http://192.168.1.50:11434"
    assert settings["model"] == "lan-model"
    assert "api_key" not in settings  # no typed key for the new profile


def test_settings_voice_catalog_preview_and_mic_devices(qapp):
    cfg = Config()
    cfg.audio.input_device = "5"
    view = public_config(cfg)
    sent = []
    dialog = ui.SettingsDialog(None, view, {}, lambda obj: sent.append(obj) or True)
    dialog.load_from_config(view, {})

    # All 28 English voices + 25 Japanese voices (5 Kokoro + 20 VOICEVOX) are offered.
    assert dialog.voice_en_combo.count() == 28
    assert dialog.voice_ja_combo.count() == 25
    en_keys = [dialog.voice_en_combo.itemData(i) for i in range(dialog.voice_en_combo.count())]
    assert {"af_heart", "af_bella", "bf_emma", "am_michael", "bm_george"} <= set(en_keys)
    assert "Heart" in dialog.voice_en_combo.currentText() and "grade A" in dialog.voice_en_combo.currentText()
    assert dialog.voice_en_combo.currentData() == "af_heart"
    ja_keys = [dialog.voice_ja_combo.itemData(i) for i in range(dialog.voice_ja_combo.count())]
    assert ja_keys[:5] == ["jf_alpha", "jf_gongitsune", "jf_tebukuro", "jf_nezumi", "jm_kumo"]
    assert "vv_metan_normal" in ja_keys and "vv_takehiro_normal" in ja_keys
    assert dialog.voice_ja_combo.currentData() == "jf_alpha"
    # The Japanese picker includes both female and male VOICEVOX options.
    labels = [dialog.voice_ja_combo.itemText(i) for i in range(dialog.voice_ja_combo.count())]
    assert any("四国めたん" in label and "female" in label for label in labels)
    assert any("玄野武宏" in label and "male" in label for label in labels)
    # Saved custom device that isn't in the initial list is still selectable.
    assert dialog.mic_combo.currentData() == "5"

    # Enumerated audio devices replace the list while preserving the selection.
    dialog.request_audio_devices()
    req = sent[-1]
    assert req["type"] == "list_audio_devices"
    dialog.on_audio_devices(
        {
            "type": "audio_devices",
            "request_id": req["request_id"],
            "devices": [
                {"index": 3, "name": "Built-in Analog Stereo", "channels": 2, "default": True},
                {"index": 5, "name": "USB Webcam Mic", "channels": 1, "default": False},
            ],
        }
    )
    datas = [dialog.mic_combo.itemData(i) for i in range(dialog.mic_combo.count())]
    assert datas == ["", "3", "5"]
    assert dialog.mic_combo.currentData() == "5"  # selection preserved
    assert "USB Webcam Mic" in dialog.mic_combo.currentText()
    assert "system default" in dialog.mic_combo.itemText(1)
    # A stale reply is ignored.
    dialog.on_audio_devices({"type": "audio_devices", "request_id": "other", "devices": []})
    assert dialog.mic_combo.count() == 3

    # Voice preview: sends the selected key and language, then reports the result.
    assert dialog.preview_stop_shortcut.isEnabled() is False  # Ctrl+C stays a normal copy key
    dialog.voice_en_combo.setCurrentIndex(dialog.voice_en_combo.findData("bf_emma"))
    dialog._preview_voice("en")
    req = sent[-1]
    assert req["type"] == "preview_voice"
    assert req["voice"] == "bf_emma" and req["lang"] == "en"
    assert dialog._preview_buttons["en"].isEnabled() is False
    assert "Playing a preview" in dialog.preview_label.text()
    assert dialog.preview_stop_shortcut.isEnabled() is True
    dialog.on_voice_preview_result({"type": "voice_preview_result", "request_id": req["request_id"], "ok": True, "voice": "bf_emma", "lang": "en"})
    assert dialog._preview_buttons["en"].isEnabled() is True
    assert dialog.preview_stop_shortcut.isEnabled() is False
    assert "Played preview" in dialog.preview_label.text() and "Emma" in dialog.preview_label.text()
    assert "Save" in dialog.preview_label.text()

    dialog.voice_ja_combo.setCurrentIndex(dialog.voice_ja_combo.findData("jm_kumo"))
    dialog._preview_voice("ja")
    req = sent[-1]
    assert req["voice"] == "jm_kumo" and req["lang"] == "ja"
    dialog.on_voice_preview_result({"type": "voice_preview_result", "request_id": req["request_id"], "ok": False, "voice": "jm_kumo", "lang": "ja", "error": "TTS is disabled"})
    assert dialog._preview_buttons["ja"].isEnabled() is True
    assert "Preview failed" in dialog.preview_label.text() and "TTS is disabled" in dialog.preview_label.text()

    # Ctrl+C interrupts a playing preview and it is reported as stopped, not failed.
    dialog._preview_voice("en")
    req = sent[-1]
    assert dialog.preview_stop_shortcut.isEnabled() is True
    dialog.preview_stop_shortcut.activated.emit()
    assert sent[-1] == {"type": "control", "action": "stop_speaking"}
    dialog.on_voice_preview_result(
        {"type": "voice_preview_result", "request_id": req["request_id"], "ok": False, "stopped": True, "error": None, "voice": "bf_emma", "lang": "en"}
    )
    assert dialog.preview_stop_shortcut.isEnabled() is False
    assert "Preview stopped" in dialog.preview_label.text()

    # Saving reports the catalog keys, not the display labels.
    dialog._save()
    settings = sent[-1]["settings"]
    assert settings["tts_voice_en"] == "bf_emma"
    assert settings["tts_voice_ja"] == "jm_kumo"
    assert settings["input_device"] == "5"


def test_delete_history_button_dialog_and_busy_state(qapp, monkeypatch):
    monkeypatch.setattr(ui.QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: False))
    window = make_window(monkeypatch, "/tmp/sudou-ui-delete-history.sock")
    try:
        window.show()
        qapp.processEvents()
        window._on_connection_changed(True, "")
        window._on_event(make_state())
        assert window.clear_button.text() == "Delete chat history"
        assert window.clear_button.isEnabled() is True

        # Clicking the button opens a confirmation dialog; Cancel sends nothing.
        window.clear_button.click()
        qapp.processEvents()
        dialog = window.delete_history_dialog
        assert dialog is not None and dialog.isVisible()
        assert "Delete all chat history?" in [label.text() for label in dialog.findChildren(QLabel)]
        assert dialog.delete_button.text() == "Delete history"
        assert dialog.cancel_button.isDefault() is True
        dialog.cancel_button.click()
        qapp.processEvents()
        assert window.delete_history_dialog is None
        assert window.client.sent == []

        # Confirming sends the clear_history control action.
        window.clear_button.click()
        qapp.processEvents()
        dialog = window.delete_history_dialog
        assert dialog is not None
        dialog.delete_button.click()
        qapp.processEvents()
        assert window.client.sent[-1] == {"type": "control", "action": "clear_history"}
        assert window.delete_history_dialog is None

        # The daemon's confirmation clears the view and adds a notice.
        window._on_event({"type": "message", "id": "m-keep", "role": "user", "content": "hello there", "lang": "en"})
        assert window.empty_state.isHidden() is True
        window._on_event({"type": "history_cleared", "removed_files": ["/tmp/conv.json"]})
        assert window.empty_state.isHidden() is False
        chips = [label.text() for label in window.chat_container.findChildren(QLabel) if label.objectName() == "chip"]
        assert any("Chat history deleted" in text for text in chips)

        # Hidden/disabled while the daemon is busy or disconnected.
        window._on_event({"type": "status", "agent": "thinking", "audio": "awake", "confirmation_pending": False})
        assert window.clear_button.isEnabled() is False
        window._on_event({"type": "status", "agent": "idle", "audio": "awake", "confirmation_pending": False})
        assert window.clear_button.isEnabled() is True
        window._on_connection_changed(False, "daemon lost")
        assert window.clear_button.isEnabled() is False
        window._on_connection_changed(True, "")
        assert window.clear_button.isEnabled() is True
    finally:
        if window.delete_history_dialog is not None:
            window.delete_history_dialog.close()
        cleanup(window, qapp)


def test_message_bubbles_and_tool_cards_measure_text(qapp):
    short_user = ui.MessageBubble("user", "hello", "en")
    long_user = ui.MessageBubble("user", "word " * 300, "ja")
    short_user.adjustSize()
    long_user.adjustSize()
    assert "EN" in [l.text() for l in short_user.findChildren(QLabel)][0]
    assert any("日本語" in l.text() for l in long_user.findChildren(QLabel))
    assert long_user.width() <= ui.TEXT_MAX_WIDTH + 31
    assert long_user.height() > short_user.height() * 3
    assert short_user.width() < 200

    jp = ui.MessageBubble("assistant", "こんにちは、" * 80, "ja")
    jp.adjustSize()
    assert jp.width() <= ui.TEXT_MAX_WIDTH + 31
    assert jp.height() > 60
    md = ui.MessageBubble("assistant", "This is **bold** and `code`.\n\n- one\n- two", "en")
    md.adjustSize()
    assert md.width() <= ui.TEXT_MAX_WIDTH + 31

    card = ui.ToolCard({"id": "c1", "name": "run_command", "arguments": {"command": "ls -la"}, "status": "awaiting_approval", "preview": "$ ls -la", "reason": "needs approval"})
    assert card.width() == ui.ToolCard.CARD_WIDTH
    assert card.result_label.isVisible() is False or card.result_label.text() == "needs approval"
    assert card.result_label.text() == "needs approval"
    card.update_from_event({"id": "c1", "name": "run_command", "status": "done", "ok": True, "preview": "$ ls -la", "result_preview": "exit_code: 0\n" + "line\n" * 100})
    assert card.status_label.text() == "Done"
    assert card.result_label.text().startswith("exit_code: 0")
    assert len(card.result_label.text()) <= 362
    assert card.width() == ui.ToolCard.CARD_WIDTH


def test_ctrl_c_stop_control_only_active_while_speaking(qapp, monkeypatch):
    monkeypatch.setattr(ui.QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: False))
    window = make_window(monkeypatch, "/tmp/sudou-ui-stop.sock")
    try:
        window._on_connection_changed(True, "")
        window._on_event(make_state())
        assert window.stop_shortcut.isEnabled() is False  # Ctrl+C still copies in the input
        assert window.stop_button.isHidden() is True

        # Invoking stop while idle does not send anything.
        window._stop_speaking()
        assert not any(msg.get("action") == "stop_speaking" for msg in window.client.sent)

        # While Sudou speaks, the shortcut and Stop speaking button are armed.
        window._on_event({"type": "status", "agent": "speaking", "audio": "awake", "confirmation_pending": False})
        assert window.stop_shortcut.isEnabled() is True
        assert window.stop_button.isHidden() is False and window.stop_button.isEnabled() is True
        assert "Ctrl+C" in window.voice_hint.text()

        window.stop_shortcut.activated.emit()
        assert window.client.sent[-1] == {"type": "control", "action": "stop_speaking"}
        window.stop_button.click()
        assert window.client.sent[-1] == {"type": "control", "action": "stop_speaking"}

        # It works in particle mode too (no buttons there, shortcut stays active).
        window._enter_particle_mode()
        qapp.processEvents()
        assert window.particle_mode is True
        assert window.stop_shortcut.isEnabled() is True
        window.stop_shortcut.activated.emit()
        assert window.client.sent[-1] == {"type": "control", "action": "stop_speaking"}
        assert window.particle_mode is True
        window._exit_particle_mode()
        qapp.processEvents()

        # Once the turn ends, Ctrl+C is released back to normal typing/copying.
        window._on_event({"type": "status", "agent": "idle", "audio": "listening", "confirmation_pending": False})
        assert window.stop_shortcut.isEnabled() is False
        assert window.stop_button.isHidden() is True

        # A TTS speaking status alone also arms the controls (e.g. a spoken
        # approval prompt while the agent status is awaiting_confirmation).
        window._on_event({"type": "tts_status", "enabled": True, "ready": True, "engine": "kokoro", "speaking": True, "error": None})
        assert window.stop_shortcut.isEnabled() is True
        assert window.stop_button.isHidden() is False
        window._on_event({"type": "tts_status", "enabled": True, "ready": True, "engine": "kokoro", "speaking": False, "error": None})
        assert window.stop_shortcut.isEnabled() is False
        assert window.stop_button.isHidden() is True

        window._on_event({"type": "status", "agent": "awaiting_confirmation", "audio": "awake", "confirmation_pending": True})
        assert window.stop_shortcut.isEnabled() is False
        window._on_event({"type": "tts_status", "enabled": True, "ready": True, "engine": "kokoro", "speaking": True, "error": None})
        assert window.stop_shortcut.isEnabled() is True
        assert window.stop_button.isHidden() is False
        window._on_event({"type": "tts_status", "enabled": True, "ready": True, "engine": "kokoro", "speaking": False, "error": None})
        assert window.stop_shortcut.isEnabled() is False
    finally:
        cleanup(window, qapp)


def test_orb_button_toggles_listening_and_stops_speech(qapp, monkeypatch):
    monkeypatch.setattr(ui.QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: False))
    window = make_window(monkeypatch, "/tmp/sudou-ui-orb.sock")
    try:
        window.show()
        window._on_connection_changed(True, "")
        window._on_event(make_state())
        window.activateWindow()
        qapp.processEvents()

        # Waiting for the wake word: both orbs are buttons that enter Listening mode.
        assert window.orb.interactive is True
        assert window.particles.interactive is True
        assert "start listening" in window.orb.toolTip()
        assert "start listening" in window.particles.toolTip()
        assert window.orb.cursor().shape() == Qt.CursorShape.PointingHandCursor
        QTest.mouseClick(window.orb, Qt.MouseButton.LeftButton)
        qapp.processEvents()
        assert window.client.sent[-1] == {"type": "control", "action": "toggle_listening"}
        window.particles.clicked.emit()
        assert window.client.sent[-1] == {"type": "control", "action": "toggle_listening"}

        # Listening mode: clicking again returns to wake-word mode.
        window._on_event({"type": "status", "agent": "idle", "audio": "awake", "confirmation_pending": False})
        qapp.processEvents()
        assert window.orb.interactive is True
        assert window.particles.interactive is True
        assert "return to wake-word" in window.orb.toolTip()
        window.orb.clicked.emit()
        assert window.client.sent[-1] == {"type": "control", "action": "toggle_listening"}
        window.particles.clicked.emit()
        assert window.client.sent[-1] == {"type": "control", "action": "toggle_listening"}

        # Speaking: clicking either orb stops speech rather than toggling listening.
        window._on_event({"type": "status", "agent": "speaking", "audio": "awake", "confirmation_pending": False})
        qapp.processEvents()
        assert window.orb.interactive is True
        assert window.particles.interactive is True
        assert "Stop speaking" in window.orb.toolTip()
        window.client.sent.clear()
        window.orb.clicked.emit()
        assert window.client.sent == [{"type": "control", "action": "stop_speaking"}]
        window.client.sent.clear()
        window.particles.clicked.emit()
        assert window.client.sent == [{"type": "control", "action": "stop_speaking"}]

        # Busy / paused / offline states make both orbs non-interactive and inert.
        window._on_event({"type": "status", "agent": "thinking", "audio": "awake", "confirmation_pending": False})
        assert window.orb.interactive is False
        assert window.particles.interactive is False
        window.orb.clicked.emit()
        assert window.client.sent == [{"type": "control", "action": "stop_speaking"}]
        window.particles.clicked.emit()
        assert window.client.sent == [{"type": "control", "action": "stop_speaking"}]
        window._on_event({"type": "status", "agent": "idle", "audio": "paused", "confirmation_pending": False, "paused": True})
        assert window.orb.interactive is False
        assert window.particles.interactive is False
        window.orb.clicked.emit()
        assert window.client.sent == [{"type": "control", "action": "stop_speaking"}]
        window.particles.clicked.emit()
        assert window.client.sent == [{"type": "control", "action": "stop_speaking"}]
        window._on_connection_changed(False, "offline")
        assert window.orb.interactive is False
        assert window.particles.interactive is False
        window.orb.clicked.emit()
        assert window.client.sent == [{"type": "control", "action": "stop_speaking"}]
        window.particles.clicked.emit()
        assert window.client.sent == [{"type": "control", "action": "stop_speaking"}]
    finally:
        cleanup(window, qapp)


def test_closing_settings_while_preview_pending_stops_preview(qapp, monkeypatch):
    monkeypatch.setattr(ui.QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: False))
    window = make_window(monkeypatch, "/tmp/sudou-ui-preview-close.sock")
    try:
        window._on_connection_changed(True, "")
        window._on_event(make_state())
        window._open_settings()
        qapp.processEvents()
        dialog = window.settings_dialog
        assert dialog is not None
        dialog._preview_voice("en")
        assert window.client.sent[-1]["type"] == "preview_voice"
        window.client.sent.clear()
        dialog.reject()
        qapp.processEvents()
        assert window.settings_dialog is None
        assert window.client.sent == [{"type": "control", "action": "stop_speaking"}]
    finally:
        cleanup(window, qapp)


def test_real_ctrl_c_keystroke_stops_speech_in_input_and_particle_mode(qapp, monkeypatch):
    monkeypatch.setattr(ui.QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: False))
    window = make_window(monkeypatch, "/tmp/sudou-ui-ctrl-c.sock")
    try:
        window.show()
        window._on_connection_changed(True, "")
        window._on_event(make_state())
        window.activateWindow()
        qapp.processEvents()
        window.message_input.setText("copy me")
        window.message_input.selectAll()
        window.message_input.setFocus()
        qapp.processEvents()

        # Idle: Ctrl+C keeps its normal copy behaviour and does not stop anything.
        QTest.keyClick(window.message_input, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
        qapp.processEvents()
        assert not any(m.get("action") == "stop_speaking" for m in window.client.sent)

        # Speaking: a real Ctrl+C in the focused text box interrupts the speech.
        window._on_event({"type": "status", "agent": "speaking", "audio": "awake", "confirmation_pending": False})
        window.message_input.setFocus()
        qapp.processEvents()
        QTest.keyClick(window.message_input, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
        qapp.processEvents()
        assert window.client.sent[-1] == {"type": "control", "action": "stop_speaking"}

        # Also works in particle mode, which has no buttons or focused text box.
        window._enter_particle_mode()
        qapp.processEvents()
        window.client.sent.clear()
        QTest.keyClick(window.particles, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
        qapp.processEvents()
        assert window.client.sent == [{"type": "control", "action": "stop_speaking"}]
        assert window.particle_mode is True
    finally:
        if window.particle_mode:
            window._exit_particle_mode()
        cleanup(window, qapp)


def test_state_rendering_history_messages_and_token_view(qapp, monkeypatch):
    monkeypatch.setattr(ui.QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: False))
    window = make_window(monkeypatch, "/tmp/sudou-ui-render.sock")
    try:
        window._on_connection_changed(True, "")
        history = [
            {"role": "user", "content": "Hello", "lang": "en"},
            {"role": "assistant", "content": "Hi there!", "lang": "en"},
        ]
        state = make_state(
            history=history,
            token_stats={"tokens": 5600, "budget": 8192, "limit": 6144, "compressions": 2, "summary_active": True, "total_saved_tokens": 4200},
        )
        window._on_event(state)
        assert window.empty_state.isHidden() is True  # history replaces the empty state
        assert window.model_pill.text() == f"{DEFAULT_MODEL} · default"
        assert "Ollama online" in window.health_pill.text()
        assert "5.6k / 8.2k tokens" in window.token_label.text()
        assert "2 compressions" in window.token_label.text()
        assert "summary active" in window.token_label.text()
        assert "4.2k saved" in window.token_label.text()
        assert "Listening for" in window.voice_title.text()
        assert window.pause_button.isEnabled() is True
        assert window.pause_button.text() == "Pause"

        # Streaming messages are de-duplicated by id and appended as bubbles.
        before = window.chat_layout.count()
        event = {"type": "message", "id": "msg-1", "role": "user", "content": "Typed message", "lang": "en", "source": "ui"}
        window._on_event(event)
        window._on_event(event)
        assert window.chat_layout.count() == before + 1
        window._on_event({"type": "message", "id": "msg-2", "role": "assistant", "content": "Reply", "lang": "en"})
        assert window.chat_layout.count() == before + 2

        # Compression chip, tool cards and errors render without crashing.
        window._on_event({"type": "compression", "before": 9000, "after": 4300, "saved": 4700, "methods": ["summarized"], "summary_active": True})
        window._on_event({"type": "tool_call", "id": "t1", "name": "get_time", "arguments": {}, "status": "running", "preview": "Get current time (local)"})
        window._on_event({"type": "tool_call", "id": "t1", "name": "get_time", "arguments": {}, "status": "done", "ok": True, "preview": "Get current time (local)", "result_preview": "12:00 UTC"})
        assert "t1" in window.tool_cards
        window._on_event({"type": "error", "where": "audio", "message": "Microphone missing"})
        assert window.status["audio"] == "error"
        assert "Microphone unavailable" in window.voice_title.text()

        # Diagnostic transcripts that missed the wake word appear in the caption only.
        before = window.chat_layout.count()
        window._on_event({"type": "heard", "text": "sue toe", "lang": "en"})
        assert window.chat_layout.count() == before
        assert "Heard (EN)" in window.caption.text() and "sue toe" in window.caption.text()
        assert "no wake word matched" in window.caption.text()

        # Disconnected UI shows the banner and disables input.
        window._on_connection_changed(False, "not running")
        assert window.banner.isHidden() is False  # logically shown (parent window is not shown in this test)
        assert window.message_input.isEnabled() is False
        assert "Offline" in window.voice_title.text()

        # History cleared resets the chat and shows the empty state again.
        window._on_connection_changed(True, "")
        assert window.banner.isHidden() is True
        window._on_event({"type": "history_cleared"})
        assert window.empty_state.isHidden() is False

        # Sending a typed message produces a chat request with a chat id.
        window._on_connection_changed(True, "")
        window.message_input.setText("  hello daemon  ")
        window._send_from_input()
        assert window.client.sent[-1]["type"] == "chat"
        assert window.client.sent[-1]["text"] == "hello daemon"
        assert window.client.sent[-1]["source"] == "ui"
        assert window.message_input.text() == ""
    finally:
        cleanup(window, qapp)
