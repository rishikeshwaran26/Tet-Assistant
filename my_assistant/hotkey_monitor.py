import ctypes
import sys
import time
from typing import Callable

from PySide6.QtCore import QMetaObject, QObject, QThread, QTimer, Qt, Signal


VK_LCONTROL = 0xA2
DEFAULT_HOLD_SECONDS = 5.0
DEFAULT_GRACE_SECONDS = 0.4
DEFAULT_POLL_INTERVAL_MS = 100


def is_left_ctrl_pressed() -> bool:
    """Return True only when the physical Left Ctrl key (VK_LCONTROL) is currently held."""
    if sys.platform != "win32":
        return False
    state = ctypes.windll.user32.GetAsyncKeyState(VK_LCONTROL)
    return bool(state & 0x8000)


class LeftCtrlMonitor(QObject):
    """Non-blocking monitor that triggers activation after holding Left Ctrl continuously."""

    holding_changed = Signal(bool)
    hold_progress = Signal(float)
    activated = Signal()

    def __init__(
        self,
        hold_seconds: float = DEFAULT_HOLD_SECONDS,
        grace_seconds: float = DEFAULT_GRACE_SECONDS,
        poll_interval_ms: int = DEFAULT_POLL_INTERVAL_MS,
        key_state_fn: Callable[[], bool] | None = None,
        clock_fn: Callable[[], float] | None = None,
        parent: QObject | None = None,
    ):
        super().__init__(parent)
        self.hold_seconds = hold_seconds
        self.grace_seconds = min(grace_seconds, hold_seconds * 0.5)
        self.poll_interval_ms = poll_interval_ms
        self._key_state_fn = key_state_fn or is_left_ctrl_pressed
        self._clock_fn = clock_fn or time.monotonic

        self._enabled = False
        self._press_started_at: float | None = None
        self._latched = False
        self._showing_holding = False

        self._timer = QTimer(self)
        self._timer.setInterval(self.poll_interval_ms)
        self._timer.timeout.connect(self.poll)

    @property
    def is_active(self) -> bool:
        return self._timer.isActive()

    @property
    def is_latched(self) -> bool:
        return self._latched

    @property
    def is_holding(self) -> bool:
        """Return True if Left Ctrl is currently held while monitoring is enabled."""
        if not self._enabled:
            return False
        return bool(
            self._showing_holding
            or self._latched
            or self._press_started_at is not None
            or self._key_state_fn()
        )

    def set_enabled(self, enabled: bool):
        """Enable or disable activation tracking (e.g. disabled while model loads)."""
        self._enabled = enabled
        if not enabled:
            self._reset_hold_state()

    def start(self):
        """Start monitoring Left Ctrl without interfering with normal keyboard input."""
        if not self._timer.isActive():
            self._timer.start()

    def stop(self):
        """Stop monitoring Left Ctrl cleanly from any thread."""
        self._enabled = False
        self._reset_hold_state()
        if QThread.currentThread() is self._timer.thread():
            if self._timer.isActive():
                self._timer.stop()
        else:
            QMetaObject.invokeMethod(self._timer, "stop", Qt.QueuedConnection)

    def _reset_hold_state(self):
        was_showing = self._showing_holding
        self._press_started_at = None
        self._latched = False
        self._showing_holding = False
        if was_showing:
            self.hold_progress.emit(0.0)
            self.holding_changed.emit(False)

    def poll(self):
        """Inspect Left Ctrl state once per timer tick and update hold timing."""
        if not self._enabled:
            return

        pressed = bool(self._key_state_fn())
        now = self._clock_fn()

        if not pressed:
            # Key released: cancel pending activation if < 5s, or clear latch after >= 5s.
            was_showing = self._showing_holding
            self._press_started_at = None
            self._latched = False
            self._showing_holding = False
            if was_showing:
                self.hold_progress.emit(0.0)
                self.holding_changed.emit(False)
            return

        if self._latched:
            # Already activated during this continuous hold; wait for release.
            return

        if self._press_started_at is None:
            self._press_started_at = now
            return

        elapsed = now - self._press_started_at
        if elapsed >= self.hold_seconds:
            self._latched = True
            self._showing_holding = False
            self.hold_progress.emit(0.0)
            self.activated.emit()
            return

        if elapsed >= self.grace_seconds:
            if not self._showing_holding:
                self._showing_holding = True
                self.holding_changed.emit(True)
            progress = min(max(elapsed / self.hold_seconds, 0.0), 1.0)
            self.hold_progress.emit(progress)
