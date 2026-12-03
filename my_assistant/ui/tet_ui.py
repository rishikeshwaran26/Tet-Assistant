import ctypes
import math
import sys

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon, QWidget


GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000


STATE_PALETTES = {
    "LOADING": QColor(135, 165, 200),
    "IDLE": QColor(80, 170, 255),
    "ACTIVATING": QColor(255, 165, 95),
    "LISTENING": QColor(255, 105, 115),
    "THINKING": QColor(175, 110, 255),
}


class TetUI(QWidget):
    """Click-through central taskbar visualizer and system tray controller for Tet."""

    quit_requested = Signal()

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Tet")
        self.setWindowFlags(
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.Tool
            | Qt.WindowTransparentForInput
            | Qt.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)

        # ─────────────────────────────
        # VISUAL STATE
        # ─────────────────────────────
        self.state = "IDLE"
        self.phase = 0.0
        self.audio_level = 0.0
        self.smooth_audio_level = 0.0
        self.activation_progress = 0.0

        self._current_color = QColor(STATE_PALETTES["IDLE"])
        self._target_color = QColor(STATE_PALETTES["IDLE"])
        self._smooth_energy = 0.08
        self._is_shutting_down = False

        # ─────────────────────────────
        # POSITIONING & SCREEN EVENTS
        # ─────────────────────────────
        self.reposition()
        app = QApplication.instance()
        if app is not None:
            screen = app.primaryScreen()
            if screen is not None:
                screen.geometryChanged.connect(self._on_screen_changed)
                screen.availableGeometryChanged.connect(self._on_screen_changed)
            app.primaryScreenChanged.connect(self._on_primary_screen_changed)

        # ─────────────────────────────
        # SYSTEM TRAY
        # ─────────────────────────────
        self.tray_icon = None
        self.status_action = None
        self._setup_tray()

        # ─────────────────────────────
        # ANIMATION TIMER (~50 FPS)
        # ─────────────────────────────
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.animate)
        self.timer.start(20)

    # ─────────────────────────────────
    # WINDOW & POSITIONING
    # ─────────────────────────────────

    def _on_primary_screen_changed(self, screen):
        if screen is not None:
            screen.geometryChanged.connect(self._on_screen_changed)
            screen.availableGeometryChanged.connect(self._on_screen_changed)
        self.reposition()

    def _on_screen_changed(self, _rect):
        self.reposition()

    def reposition(self):
        """Center the compact visualizer right along the top edge of the central taskbar."""
        app = QApplication.instance()
        screen = app.primaryScreen() if app is not None else None
        if screen is None:
            self.resize(340, 76)
            return

        full = screen.geometry()
        avail = screen.availableGeometry()

        # Scale width conservatively with screen width so corners/tray remain untouched.
        width = max(260, min(int(full.width() * 0.22), 380))
        height = max(68, min(int(full.height() * 0.095), 88))
        self.resize(width, height)

        x = full.x() + (full.width() - width) // 2

        if avail.bottom() < full.bottom():
            # Standard bottom taskbar: baseline sits flush along the taskbar's top edge
            # so Start/Search/pinned icons and the right system tray stay completely uncovered.
            y = avail.bottom() - height + 4
        elif avail.top() > full.top():
            # Top taskbar
            y = avail.top()
        else:
            # Left, right, or auto-hidden taskbar
            x = avail.x() + (avail.width() - width) // 2
            y = avail.bottom() - height + 2

        self.move(x, y)

    def showEvent(self, event):
        super().showEvent(event)
        self._apply_win32_click_through()

    def _apply_win32_click_through(self):
        """Ensure Windows extended window styles enforce click-through without focus theft."""
        if sys.platform != "win32":
            return
        try:
            hwnd = int(self.winId())
            user32 = ctypes.windll.user32
            ex_style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            desired = ex_style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
            if desired != ex_style:
                user32.SetWindowLongW(hwnd, GWL_EXSTYLE, desired)
        except Exception:
            pass

    # ─────────────────────────────────
    # SYSTEM TRAY
    # ─────────────────────────────────

    def _build_tray_icon(self, color: QColor) -> QIcon:
        size = 32
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.transparent)

        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        try:
            center = size / 2.0
            glow = QRadialGradient(center, center, size * 0.48)
            outer = QColor(color)
            outer.setAlpha(210)
            edge = QColor(color)
            edge.setAlpha(0)
            glow.setColorAt(0.0, QColor(255, 255, 255, 245))
            glow.setColorAt(0.45, outer)
            glow.setColorAt(1.0, edge)

            painter.setBrush(glow)
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QRectF(2, 2, size - 4, size - 4))
        finally:
            painter.end()

        return QIcon(pixmap)

    def _setup_tray(self):
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return

        self.tray_icon = QSystemTrayIcon(self)
        self.tray_icon.setIcon(self._build_tray_icon(self._target_color))
        self.tray_icon.setToolTip(f"Tet — {self.state}")

        menu = QMenu()
        self.status_action = QAction(f"Status: {self.state}", menu)
        self.status_action.setEnabled(False)
        menu.addAction(self.status_action)
        menu.addSeparator()

        quit_action = QAction("Quit", menu)
        quit_action.triggered.connect(self.request_quit)
        menu.addAction(quit_action)

        self.tray_menu = menu
        self.tray_icon.setContextMenu(menu)
        self.tray_icon.show()

    def _update_tray_status(self):
        if self.tray_icon is None:
            return
        self.tray_icon.setIcon(self._build_tray_icon(self._target_color))
        self.tray_icon.setToolTip(f"Tet — {self.state}")
        if self.status_action is not None:
            self.status_action.setText(f"Status: {self.state}")

    # ─────────────────────────────────
    # PUBLIC SLOTS / STATE API
    # ─────────────────────────────────

    def set_state(self, state: str):
        if self._is_shutting_down:
            return
        normalized = str(state).strip().upper()
        if normalized not in STATE_PALETTES:
            normalized = "IDLE"

        if normalized != self.state:
            self.state = normalized
            print("UI state:", self.state, flush=True)

        if self.state != "ACTIVATING":
            self.activation_progress = 0.0

        self._target_color = QColor(STATE_PALETTES[self.state])
        self._update_tray_status()
        self.update()

    def set_audio_level(self, level: float):
        self.audio_level = float(max(0.0, min(level, 1.0)))

    def set_activation_progress(self, progress: float):
        self.activation_progress = float(max(0.0, min(progress, 1.0)))

    def request_quit(self):
        if self._is_shutting_down:
            return
        self._is_shutting_down = True
        self.quit_requested.emit()
        self.cleanup()
        self.close()
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def cleanup(self):
        if self.timer.isActive():
            self.timer.stop()
        if self.tray_icon is not None:
            self.tray_icon.hide()
            self.tray_icon.deleteLater()
            self.tray_icon = None

    # ─────────────────────────────────
    # ANIMATION
    # ─────────────────────────────────

    def _target_energy(self) -> float:
        audio = self.smooth_audio_level
        if self.state == "LOADING":
            return 0.16 + 0.08 * math.sin(self.phase * 1.4)
        if self.state == "IDLE":
            return 0.08 + 0.04 * (math.sin(self.phase * 0.55) + 1.0) * 0.5
        if self.state == "ACTIVATING":
            return 0.25 + self.activation_progress * 0.65
        if self.state == "LISTENING":
            return min(1.0, 0.38 + audio * 0.62)
        if self.state == "THINKING":
            return 0.34 + 0.14 * (math.sin(self.phase * 0.9) + 1.0) * 0.5
        return 0.08

    def animate(self):
        # State-specific animation speed
        if self.state == "THINKING":
            phase_step = 0.045
        elif self.state == "LISTENING":
            phase_step = 0.105
        elif self.state == "ACTIVATING":
            phase_step = 0.09
        elif self.state == "LOADING":
            phase_step = 0.065
        else:
            phase_step = 0.04

        self.phase += phase_step
        self.smooth_audio_level += (self.audio_level - self.smooth_audio_level) * 0.18
        self._smooth_energy += (self._target_energy() - self._smooth_energy) * 0.14

        # Smoothly interpolate color transitions
        blend = 0.16
        r = int(self._current_color.red() + (self._target_color.red() - self._current_color.red()) * blend)
        g = int(self._current_color.green() + (self._target_color.green() - self._current_color.green()) * blend)
        b = int(self._current_color.blue() + (self._target_color.blue() - self._current_color.blue()) * blend)
        self._current_color = QColor(r, g, b)

        self.update()

    # ─────────────────────────────────
    # PAINTING
    # ─────────────────────────────────

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        try:
            w = float(self.width())
            h = float(self.height())
            cx = w * 0.5
            baseline_y = h - 10.0

            color = self._current_color
            energy = self._smooth_energy
            audio = self.smooth_audio_level

            # 1. Soft horizontal taskbar horizon glow
            horizon_w = w * (0.46 + energy * 0.36)
            horizon_h = 18.0 + energy * 24.0
            glow = QRadialGradient(cx, baseline_y, horizon_w * 0.55)
            c0 = QColor(color)
            c0.setAlpha(int(65 + energy * 105))
            c1 = QColor(color)
            c1.setAlpha(int(20 + energy * 45))
            c2 = QColor(color)
            c2.setAlpha(0)
            glow.setColorAt(0.0, c0)
            glow.setColorAt(0.45, c1)
            glow.setColorAt(1.0, c2)

            painter.setBrush(glow)
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(
                QRectF(
                    cx - horizon_w * 0.5,
                    baseline_y - horizon_h,
                    horizon_w,
                    horizon_h * 1.4,
                )
            )

            # 2. Flowing state-specific ribbons / waves along the central taskbar
            if self.state == "LOADING":
                self._paint_loading(painter, cx, baseline_y, w, color)
            else:
                self._paint_waves(painter, cx, baseline_y, w, h, color, energy, audio)

            # 3. Optional activation progress arc/bar while Left Ctrl is held
            if self.state == "ACTIVATING" or self.activation_progress > 0.01:
                self._paint_activation_bar(painter, cx, baseline_y + 3.0, w * 0.54, color)

            # 4. Compact central energy core resting above taskbar center
            core_r = 6.5 + energy * 6.5
            core_y = baseline_y - 11.0 - energy * 5.0
            core_grad = QRadialGradient(cx, core_y, core_r * 1.9)
            mid = QColor(color)
            mid.setAlpha(235)
            outer = QColor(color)
            outer.setAlpha(0)
            core_grad.setColorAt(0.0, QColor(255, 255, 255, 245))
            core_grad.setColorAt(0.35, mid)
            core_grad.setColorAt(1.0, outer)

            painter.setBrush(core_grad)
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(
                QRectF(cx - core_r * 1.6, core_y - core_r * 1.6, core_r * 3.2, core_r * 3.2)
            )

        finally:
            painter.end()

    def _paint_loading(self, painter: QPainter, cx: float, baseline_y: float, w: float, color: QColor):
        bar_w = w * 0.42
        left = cx - bar_w * 0.5
        right = cx + bar_w * 0.5

        base_pen = QPen(QColor(color.red(), color.green(), color.blue(), 65))
        base_pen.setWidthF(2.0)
        base_pen.setCapStyle(Qt.RoundCap)
        painter.setPen(base_pen)
        painter.drawLine(QPointF(left, baseline_y), QPointF(right, baseline_y))

        # Sweeping muted pulse
        sweep = (math.sin(self.phase * 1.35) + 1.0) * 0.5
        seg_w = bar_w * 0.28
        seg_x = left + sweep * (bar_w - seg_w)

        grad = QLinearGradient(seg_x, baseline_y, seg_x + seg_w, baseline_y)
        grad.setColorAt(0.0, QColor(color.red(), color.green(), color.blue(), 0))
        grad.setColorAt(0.5, QColor(210, 225, 245, 210))
        grad.setColorAt(1.0, QColor(color.red(), color.green(), color.blue(), 0))

        pulse_pen = QPen(grad, 3.0)
        pulse_pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pulse_pen)
        painter.drawLine(QPointF(seg_x, baseline_y), QPointF(seg_x + seg_w, baseline_y))

    def _paint_waves(
        self,
        painter: QPainter,
        cx: float,
        baseline_y: float,
        w: float,
        h: float,
        color: QColor,
        energy: float,
        audio: float,
    ):
        span = w * (0.64 if self.state == "IDLE" else 0.84)
        left = cx - span * 0.5
        steps = 64

        if self.state == "IDLE":
            wave_count = 2
            max_amp = 4.5 + energy * 6.0
        elif self.state == "THINKING":
            wave_count = 3
            max_amp = 9.0 + energy * 16.0
        else:
            # LISTENING / ACTIVATING
            wave_count = 4
            max_amp = min(h * 0.42, 10.0 + energy * 22.0 + audio * 18.0)

        for idx in range(wave_count):
            path = QPainterPath()
            freq = 2.2 + idx * 0.85
            speed = (0.75 if self.state == "THINKING" else 1.45) + idx * 0.25
            phase_offset = idx * 1.15
            layer_scale = 1.0 - idx * 0.18

            for step in range(steps + 1):
                t = step / float(steps)
                px = left + t * span
                # Taper cleanly to zero at both horizontal ends
                envelope = math.sin(t * math.pi) ** 1.6

                wave1 = math.sin(t * math.pi * freq + self.phase * speed + phase_offset)
                wave2 = math.sin(t * math.pi * (freq * 1.9) - self.phase * 1.1 + idx)
                displacement = (wave1 * 0.72 + wave2 * 0.28) * max_amp * layer_scale * envelope

                # Keep waves rising above the taskbar center line
                py = baseline_y - 4.0 - abs(displacement)
                if step == 0:
                    path.moveTo(px, py)
                else:
                    path.lineTo(px, py)

            alpha = max(55, int((195 - idx * 35) * (0.45 if self.state == "IDLE" else 1.0)))
            pen = QPen(QColor(color.red(), color.green(), color.blue(), alpha))
            pen.setWidthF(2.2 if idx == 0 else 1.35)
            pen.setCapStyle(Qt.RoundCap)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawPath(path)

    def _paint_activation_bar(self, painter: QPainter, cx: float, y: float, bar_w: float, color: QColor):
        left = cx - bar_w * 0.5
        track_pen = QPen(QColor(255, 255, 255, 55), 2.5)
        track_pen.setCapStyle(Qt.RoundCap)
        painter.setPen(track_pen)
        painter.drawLine(QPointF(left, y), QPointF(left + bar_w, y))

        fill_w = bar_w * self.activation_progress
        if fill_w > 1.0:
            fill_pen = QPen(QColor(color.red(), color.green(), color.blue(), 235), 3.0)
            fill_pen.setCapStyle(Qt.RoundCap)
            painter.setPen(fill_pen)
            painter.drawLine(QPointF(left, y), QPointF(left + fill_w, y))

    # ─────────────────────────────────
    # CLEANUP
    # ─────────────────────────────────

    def closeEvent(self, event):
        self.cleanup()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    tet = TetUI()
    tet.show()
    sys.exit(app.exec())
