import sys
from pathlib import Path
import time
import unittest

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QWidget

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ui.tet_ui import (
    DEFAULT_AUTO_HIDE_MS,
    TetUI,
    WS_EX_LAYERED,
    WS_EX_NOACTIVATE,
    WS_EX_TOOLWINDOW,
    WS_EX_TRANSPARENT,
)


def _get_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _pump_events(duration_ms: int) -> None:
    app = _get_qapp()
    deadline = time.monotonic() + (duration_ms / 1000.0)
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()


class TetUIv3Step1Tests(unittest.TestCase):
    def setUp(self):
        self.app = _get_qapp()
        self.ui = TetUI(
            auto_hide_ms=80,
            fade_in_ms=20,
            fade_out_ms=20,
            enable_tray=False,
        )

    def tearDown(self):
        self.ui.cleanup()
        self.ui.close()
        self.app.processEvents()

    def test_starts_hidden_in_idle_with_timers_stopped(self):
        self.assertEqual(self.ui.state, "IDLE")
        self.assertFalse(self.ui.isVisible())
        self.assertAlmostEqual(self.ui.windowOpacity(), 0.0, places=2)
        self.assertFalse(self.ui.timer.isActive())
        self.assertFalse(self.ui._auto_hide_timer.isActive())
        self.assertEqual(DEFAULT_AUTO_HIDE_MS, 3000)

    def test_state_transitions_keep_visible_and_completed_auto_hides_to_idle(self):
        self.ui.set_state("ACTIVATED")
        _pump_events(40)
        self.assertTrue(self.ui.isVisible())
        self.assertTrue(self.ui.timer.isActive())
        self.assertGreater(self.ui.windowOpacity(), 0.5)

        self.ui.set_state("LISTENING")
        self.ui.set_audio_level(0.75)
        self.assertTrue(self.ui.isVisible())
        self.assertEqual(self.ui.audio_level, 0.75)

        self.ui.set_state("THINKING")
        self.assertTrue(self.ui.isVisible())

        self.ui.set_state("RESPONDING")
        self.ui.set_response_level(0.6)
        self.assertTrue(self.ui.isVisible())
        self.assertEqual(self.ui.response_level, 0.6)

        self.ui.set_state("COMPLETED")
        self.assertTrue(self.ui.isVisible())
        self.assertTrue(self.ui._auto_hide_timer.isActive())

        # After auto_hide_ms + fade_out_ms, UI fades out and returns to hidden IDLE
        _pump_events(160)
        self.assertFalse(self.ui.isVisible())
        self.assertEqual(self.ui.state, "IDLE")
        self.assertFalse(self.ui.timer.isActive())
        self.assertFalse(self.ui._auto_hide_timer.isActive())

    def test_reactivation_cancels_pending_auto_hide_and_no_duplicate_timers(self):
        anim_timer_ref = self.ui.timer
        hide_timer_ref = self.ui._auto_hide_timer

        self.ui.set_state("ACTIVATED")
        self.ui.set_state("COMPLETED")
        self.assertTrue(self.ui._auto_hide_timer.isActive())

        # Rapid re-activation during COMPLETED countdown must cancel auto-hide
        _pump_events(30)
        self.ui.set_state("ACTIVATED")
        self.ui.set_state("LISTENING")
        self.assertFalse(self.ui._auto_hide_timer.isActive())

        # Wait past the original 80ms countdown; UI MUST stay visible
        _pump_events(120)
        self.assertTrue(self.ui.isVisible())
        self.assertEqual(self.ui.state, "LISTENING")
        self.assertIs(self.ui.timer, anim_timer_ref)
        self.assertIs(self.ui._auto_hide_timer, hide_timer_ref)

    def test_win32_click_through_transparency_and_avatar_host_mount(self):
        self.ui.set_state("LISTENING")
        _pump_events(30)

        self.assertTrue(self.ui.testAttribute(Qt.WA_TranslucentBackground))
        self.assertTrue(self.ui.testAttribute(Qt.WA_TransparentForMouseEvents))
        self.assertTrue(self.ui.testAttribute(Qt.WA_ShowWithoutActivating))
        self.assertTrue(bool(self.ui.windowFlags() & Qt.FramelessWindowHint))
        self.assertTrue(bool(self.ui.windowFlags() & Qt.WindowDoesNotAcceptFocus))

        if sys.platform == "win32":
            import ctypes

            hwnd = int(self.ui.winId())
            ex_style = ctypes.windll.user32.GetWindowLongW(hwnd, -20)
            required = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
            self.assertEqual(ex_style & required, required)

        # Verify Step 2 avatar_host container accepts a child widget cleanly
        child = QWidget()
        self.ui.attach_avatar_widget(child)
        self.assertIs(child.parentWidget(), self.ui.avatar_host)
        self.assertTrue(child.testAttribute(Qt.WA_TransparentForMouseEvents))

    def test_cleanup_stops_timers_and_animations_safely(self):
        self.ui.set_state("COMPLETED")
        _pump_events(20)
        self.assertTrue(self.ui.timer.isActive())
        self.assertTrue(self.ui._auto_hide_timer.isActive())

        self.ui.cleanup()
        self.assertFalse(self.ui.timer.isActive())
        self.assertFalse(self.ui._auto_hide_timer.isActive())


if __name__ == "__main__":
    unittest.main()
