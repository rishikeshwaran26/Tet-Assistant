import ctypes
import math
import sys

from PySide6.QtCore import QEasingCurve, QPointF, QPropertyAnimation, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QFont,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
)
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon, QVBoxLayout, QWidget


GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000

DEFAULT_AUTO_HIDE_MS = 3000
FADE_IN_DURATION_MS = 220
FADE_OUT_DURATION_MS = 280


STATE_PALETTES = {
    "LOADING": QColor(110, 160, 215),
    "IDLE": QColor(0, 229, 255),
    "ACTIVATING": QColor(56, 189, 248),
    "ACTIVATED": QColor(0, 229, 255),
    "LISTENING": QColor(0, 229, 255),
    "THINKING": QColor(168, 85, 247),
    "RESPONDING": QColor(99, 102, 241),
    "COMPLETED": QColor(34, 211, 238),
}

STATE_LABELS = {
    "LOADING": "Starting...",
    "IDLE": "Idle",
    "ACTIVATING": "Activating...",
    "ACTIVATED": "Activated",
    "LISTENING": "Listening...",
    "THINKING": "Thinking...",
    "RESPONDING": "Responding...",
    "COMPLETED": "Done",
}

VISIBLE_STATES = frozenset(
    {"ACTIVATING", "ACTIVATED", "LISTENING", "THINKING", "RESPONDING", "COMPLETED"}
)


class TetUI(QWidget):
    """Click-through floating holographic glass shell and system tray controller for Tet."""

    quit_requested = Signal()

    def __init__(
        self,
        *,
        auto_hide_ms: int = DEFAULT_AUTO_HIDE_MS,
        fade_in_ms: int = FADE_IN_DURATION_MS,
        fade_out_ms: int = FADE_OUT_DURATION_MS,
        enable_tray: bool = True,
    ):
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
        # VISUAL & LIFECYCLE STATE
        # ─────────────────────────────
        self.state = "IDLE"
        self.phase = 0.0
        self.audio_level = 0.0
        self.smooth_audio_level = 0.0
        self.response_level = 0.0
        self.smooth_response_level = 0.0
        self.activation_progress = 0.0

        self._auto_hide_ms = max(0, int(auto_hide_ms))
        self._fade_in_ms = max(0, int(fade_in_ms))
        self._fade_out_ms = max(0, int(fade_out_ms))
        self._current_color = QColor(STATE_PALETTES["IDLE"])
        self._target_color = QColor(STATE_PALETTES["IDLE"])
        self._smooth_energy = 0.15
        self._is_shutting_down = False
        self._fading_out = False

        # Central placeholder container reserved for Step 2 QtQuick3D viewport
        self.avatar_host = QWidget(self)
        self.avatar_host.setObjectName("TetAvatarHost")
        self.avatar_host.setAttribute(Qt.WA_TranslucentBackground, True)
        self.avatar_host.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._avatar_layout = QVBoxLayout(self.avatar_host)
        self._avatar_layout.setContentsMargins(0, 0, 0, 0)

        # ─────────────────────────────
        # OPACITY & AUTO-HIDE TIMERS
        # ─────────────────────────────
        self._fade_anim = QPropertyAnimation(self, b"windowOpacity", self)
        self._fade_anim.setEasingCurve(QEasingCurve.OutCubic)
        self._fade_anim.finished.connect(self._on_fade_finished)

        self._auto_hide_timer = QTimer(self)
        self._auto_hide_timer.setSingleShot(True)
        self._auto_hide_timer.timeout.connect(self._on_auto_hide_timeout)

        # Animation loop (~50 FPS) runs ONLY while the floating shell is visible
        self.timer = QTimer(self)
        self.timer.setInterval(20)
        self.timer.timeout.connect(self.animate)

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
        if enable_tray:
            self._setup_tray()

        # Always start hidden in IDLE
        self.setWindowOpacity(0.0)
        self.hide()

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
        """Center the floating glass shell right above the Windows taskbar."""
        app = QApplication.instance()
        screen = app.primaryScreen() if app is not None else None
        if screen is None:
            width, height = 440, 148
            self.resize(width, height)
            self._layout_avatar_host(width, height)
            return

        full = screen.geometry()
        avail = screen.availableGeometry()

        width = max(400, min(int(full.width() * 0.28), 520))
        height = max(136, min(int(full.height() * 0.16), 172))
        self.resize(width, height)
        self._layout_avatar_host(width, height)

        x = full.x() + (full.width() - width) // 2

        if avail.bottom() < full.bottom():
            y = avail.bottom() - height - 10
        elif avail.top() > full.top():
            y = avail.top() + 10
        else:
            x = avail.x() + (avail.width() - width) // 2
            y = avail.bottom() - height - 12

        self.move(x, y)

    def _layout_avatar_host(self, width: float, height: float):
        host_w = int(min(132, width * 0.30))
        host_h = int(height - 34)
        host_x = int((width - host_w) * 0.5)
        host_y = 8
        self.avatar_host.setGeometry(host_x, host_y, host_w, host_h)

    def attach_avatar_widget(self, widget: QWidget):
        """Mount a Step 2 3D viewport widget inside the reserved central avatar area."""
        while self._avatar_layout.count():
            item = self._avatar_layout.takeAt(0)
            old = item.widget()
            if old is not None:
                old.setParent(None)
        widget.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._avatar_layout.addWidget(widget)

    def showEvent(self, event):
        super().showEvent(event)
        self._apply_win32_click_through()

    def _apply_win32_click_through(self) -> bool:
        """Ensure Windows extended window styles enforce click-through without focus theft."""
        if sys.platform != "win32":
            return True
        try:
            hwnd = int(self.winId())
            user32 = ctypes.windll.user32
            ex_style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            required = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
            desired = ex_style | required
            if desired != ex_style:
                user32.SetWindowLongW(hwnd, GWL_EXSTYLE, desired)
            actual = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            return (actual & required) == required
        except Exception:
            return False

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
    # VISIBILITY & FADE LIFECYCLE
    # ─────────────────────────────────

    def _cancel_auto_hide(self):
        if self._auto_hide_timer.isActive():
            self._auto_hide_timer.stop()

    def _start_animation_loop(self):
        if not self._is_shutting_down and not self.timer.isActive():
            self.timer.start()

    def _stop_animation_loop(self):
        if self.timer.isActive():
            self.timer.stop()

    def _show_and_fade_in(self):
        if self._is_shutting_down:
            return
        self._cancel_auto_hide()
        self._fading_out = False

        if self._fade_anim.state() == QPropertyAnimation.Running:
            self._fade_anim.stop()

        if not self.isVisible():
            self.setWindowOpacity(0.0)
            self.reposition()
            self.show()

        self._apply_win32_click_through()
        self._start_animation_loop()

        if self._fade_in_ms <= 0:
            self.setWindowOpacity(1.0)
            return

        current_opacity = float(self.windowOpacity())
        if current_opacity >= 0.99:
            self.setWindowOpacity(1.0)
            return

        self._fade_anim.setDuration(self._fade_in_ms)
        self._fade_anim.setStartValue(current_opacity)
        self._fade_anim.setEndValue(1.0)
        self._fade_anim.start()

    def _fade_out_and_hide(self):
        self._cancel_auto_hide()
        if not self.isVisible():
            self._fading_out = False
            self.setWindowOpacity(0.0)
            self._stop_animation_loop()
            return

        if self._fading_out and self._fade_anim.state() == QPropertyAnimation.Running:
            return

        self._fading_out = True
        if self._fade_anim.state() == QPropertyAnimation.Running:
            self._fade_anim.stop()

        if self._fade_out_ms <= 0:
            self._complete_hide()
            return

        self._fade_anim.setDuration(self._fade_out_ms)
        self._fade_anim.setStartValue(float(self.windowOpacity()))
        self._fade_anim.setEndValue(0.0)
        self._fade_anim.start()

    def _complete_hide(self):
        self._fading_out = False
        self.setWindowOpacity(0.0)
        self.hide()
        self._stop_animation_loop()
        if self.state != "IDLE" and not self._is_shutting_down:
            self.state = "IDLE"
            self._target_color = QColor(STATE_PALETTES["IDLE"])
            self._update_tray_status()

    def _on_fade_finished(self):
        if self._fading_out:
            self._complete_hide()

    def _on_auto_hide_timeout(self):
        if self._is_shutting_down:
            return
        if self.state == "COMPLETED":
            self._fade_out_and_hide()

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

        if self.state in ("IDLE", "LOADING"):
            self._fade_out_and_hide()
        elif self.state == "COMPLETED":
            self._show_and_fade_in()
            self._auto_hide_timer.start(self._auto_hide_ms)
        elif self.state in VISIBLE_STATES:
            self._show_and_fade_in()

        self.update()

    def set_audio_level(self, level: float):
        self.audio_level = float(max(0.0, min(level, 1.0)))

    def set_response_level(self, level: float):
        """Set TTS speaking amplitude (0.0–1.0) for future RESPONDING animation."""
        self.response_level = float(max(0.0, min(level, 1.0)))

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
        self._cancel_auto_hide()
        if self._fade_anim.state() == QPropertyAnimation.Running:
            self._fade_anim.stop()
        self._fading_out = False
        self._stop_animation_loop()
        if self.tray_icon is not None:
            self.tray_icon.hide()
            self.tray_icon.deleteLater()
            self.tray_icon = None

    # ─────────────────────────────────
    # ANIMATION
    # ─────────────────────────────────

    def _target_energy(self) -> float:
        audio = self.smooth_audio_level
        resp = self.smooth_response_level
        if self.state in ("ACTIVATED", "ACTIVATING"):
            return 0.35 + self.activation_progress * 0.55
        if self.state == "LISTENING":
            return min(1.0, 0.42 + audio * 0.58)
        if self.state == "THINKING":
            return 0.46 + 0.18 * (math.sin(self.phase * 1.1) + 1.0) * 0.5
        if self.state == "RESPONDING":
            return min(1.0, 0.40 + resp * 0.60)
        if self.state == "COMPLETED":
            return 0.30
        return 0.15

    def animate(self):
        if not self.isVisible():
            return

        if self.state == "THINKING":
            phase_step = 0.075
        elif self.state == "LISTENING":
            phase_step = 0.11
        elif self.state == "RESPONDING":
            phase_step = 0.095
        elif self.state in ("ACTIVATED", "ACTIVATING"):
            phase_step = 0.085
        else:
            phase_step = 0.045

        self.phase += phase_step
        self.smooth_audio_level += (self.audio_level - self.smooth_audio_level) * 0.22
        self.smooth_response_level += (self.response_level - self.smooth_response_level) * 0.22
        self._smooth_energy += (self._target_energy() - self._smooth_energy) * 0.16

        blend = 0.18
        r = int(self._current_color.red() + (self._target_color.red() - self._current_color.red()) * blend)
        g = int(self._current_color.green() + (self._target_color.green() - self._current_color.green()) * blend)
        b = int(self._current_color.blue() + (self._target_color.blue() - self._current_color.blue()) * blend)
        self._current_color = QColor(r, g, b)

        self.update()

    # ─────────────────────────────────
    # PAINTING (GLASS SHELL + PLACEHOLDERS)
    # ─────────────────────────────────

    def paintEvent(self, _event):
        if not self.isVisible() or self.windowOpacity() <= 0.005:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        try:
            w = float(self.width())
            h = float(self.height())
            cx = w * 0.5
            cy = h * 0.46
            color = self._current_color
            energy = self._smooth_energy

            # 1. Chamfered dark-glass floating shell
            pad_x = 12.0
            pad_top = 8.0
            pad_bot = 10.0
            bevel = 18.0
            shell = QPolygonF(
                [
                    QPointF(pad_x + bevel, pad_top),
                    QPointF(w - pad_x - bevel, pad_top),
                    QPointF(w - pad_x, pad_top + bevel),
                    QPointF(w - pad_x - 8.0, h - pad_bot - bevel * 0.7),
                    QPointF(w - pad_x - bevel * 1.6, h - pad_bot),
                    QPointF(pad_x + bevel * 1.6, h - pad_bot),
                    QPointF(pad_x + 8.0, h - pad_bot - bevel * 0.7),
                    QPointF(pad_x, pad_top + bevel),
                ]
            )

            bg_grad = QLinearGradient(0.0, pad_top, 0.0, h - pad_bot)
            bg_grad.setColorAt(0.0, QColor(8, 18, 34, 218))
            bg_grad.setColorAt(0.6, QColor(10, 22, 42, 206))
            bg_grad.setColorAt(1.0, QColor(18, 16, 40, 215))

            painter.setBrush(bg_grad)
            border_grad = QLinearGradient(pad_x, pad_top, w - pad_x, h - pad_bot)
            border_grad.setColorAt(0.0, QColor(0, 229, 255, 200))
            border_grad.setColorAt(0.5, QColor(59, 130, 246, 215))
            border_grad.setColorAt(1.0, QColor(168, 85, 247, 195))
            painter.setPen(QPen(border_grad, 1.6))
            painter.drawPolygon(shell)

            # Subtle inner cyan/purple bottom accent line
            accent_pen = QPen(QColor(168, 85, 247, int(110 + energy * 90)), 1.4)
            painter.setPen(accent_pen)
            painter.drawLine(
                QPointF(pad_x + bevel * 2.0, h - pad_bot - 1.0),
                QPointF(w - pad_x - bevel * 2.0, h - pad_bot - 1.0),
            )

            # 2. Small non-interactive Tet identity indicator (top-left)
            dot_x = pad_x + 22.0
            dot_y = pad_top + 14.0
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(0, 229, 255, 235))
            painter.drawEllipse(QPointF(dot_x, dot_y), 3.6, 3.6)

            id_font = QFont("Segoe UI", 9, QFont.DemiBold)
            painter.setFont(id_font)
            painter.setPen(QColor(215, 242, 255, 225))
            painter.drawText(QRectF(dot_x + 9.0, dot_y - 9.0, 48.0, 18.0), Qt.AlignVCenter | Qt.AlignLeft, "Tet")

            # 3. Symmetric waveform placeholders flanking the central avatar host
            host_rect = self.avatar_host.geometry()
            left_span = max(36.0, host_rect.left() - (pad_x + 26.0))
            right_span = max(36.0, (w - pad_x - 26.0) - host_rect.right())
            wave_amp = self.smooth_audio_level if self.state == "LISTENING" else (
                self.smooth_response_level if self.state == "RESPONDING" else energy * 0.45
            )
            self._paint_side_waveform(
                painter,
                start_x=host_rect.left() - 8.0,
                span=left_span,
                direction=-1.0,
                cy=cy,
                color=color,
                level=wave_amp,
            )
            self._paint_side_waveform(
                painter,
                start_x=host_rect.right() + 8.0,
                span=right_span,
                direction=1.0,
                cy=cy,
                color=color,
                level=wave_amp,
            )

            # 4. Central 3D avatar placeholder (only drawn when Step 2 3D child is not mounted)
            if self._avatar_layout.count() == 0:
                self._paint_avatar_placeholder(painter, cx, cy, min(host_rect.width(), host_rect.height()), color, energy)

            # 5. Optional Left Ctrl activation bar
            if self.state == "ACTIVATING" or self.activation_progress > 0.01:
                self._paint_activation_bar(painter, cx, h - pad_bot - 6.0, w * 0.42, color)

            # 6. Minimal state label
            label_text = STATE_LABELS.get(self.state, self.state.title())
            lbl_font = QFont("Segoe UI", 9, QFont.Medium)
            painter.setFont(lbl_font)
            painter.setPen(QColor(210, 240, 255, 235))
            painter.drawText(
                QRectF(cx - 90.0, h - pad_bot - 24.0, 180.0, 18.0),
                Qt.AlignCenter,
                label_text,
            )
        finally:
            painter.end()

    def _paint_side_waveform(
        self,
        painter: QPainter,
        *,
        start_x: float,
        span: float,
        direction: float,
        cy: float,
        color: QColor,
        level: float,
    ):
        bar_count = 11
        step = (span - 8.0) / float(bar_count)
        for idx in range(bar_count):
            t = idx / float(max(1, bar_count - 1))
            envelope = math.sin((1.0 - t) * math.pi * 0.85) ** 1.1
            osc = 0.5 + 0.5 * math.sin(self.phase * 1.8 - idx * 0.55)
            bar_h = max(4.0, (6.0 + level * 26.0 * osc) * envelope)
            bx = start_x + direction * (6.0 + idx * step)
            bar_col = QColor(color if idx % 3 != 2 else QColor(168, 85, 247))
            bar_col.setAlpha(int(120 + level * 120))
            pen = QPen(bar_col, 2.4)
            pen.setCapStyle(Qt.RoundCap)
            painter.setPen(pen)
            painter.drawLine(QPointF(bx, cy - bar_h * 0.5), QPointF(bx, cy + bar_h * 0.5))

    def _paint_avatar_placeholder(
        self,
        painter: QPainter,
        cx: float,
        cy: float,
        size: float,
        color: QColor,
        energy: float,
    ):
        radius = max(24.0, size * 0.36)
        glow = QRadialGradient(cx, cy, radius * 1.45)
        c_mid = QColor(color)
        c_mid.setAlpha(int(75 + energy * 85))
        c_out = QColor(168, 85, 247, 0)
        glow.setColorAt(0.0, QColor(0, 229, 255, 130))
        glow.setColorAt(0.55, c_mid)
        glow.setColorAt(1.0, c_out)
        painter.setPen(Qt.NoPen)
        painter.setBrush(glow)
        painter.drawEllipse(QPointF(cx, cy), radius * 1.4, radius * 1.4)

        # Holographic orbital rings (tilted horizontally, animated during THINKING)
        painter.save()
        painter.translate(cx, cy + radius * 0.35)
        tilt = math.sin(self.phase * 0.8) * 9.0 if self.state == "THINKING" else 0.0
        painter.rotate(tilt)
        ring_pen = QPen(QColor(0, 229, 255, 195), 1.6)
        painter.setPen(ring_pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(QPointF(0.0, 0.0), radius * 1.15, radius * 0.34)
        purple_pen = QPen(QColor(168, 85, 247, 150), 1.2)
        painter.setPen(purple_pen)
        painter.drawEllipse(QPointF(0.0, 0.0), radius * 1.32, radius * 0.42)
        painter.restore()

        # Stylized holographic tri-emblem core placeholder
        tri_r = radius * 0.48
        tri = QPolygonF(
            [
                QPointF(cx - tri_r * 0.85, cy - tri_r * 0.55),
                QPointF(cx + tri_r * 0.85, cy - tri_r * 0.55),
                QPointF(cx, cy + tri_r * 0.85),
            ]
        )
        painter.setPen(QPen(QColor(190, 248, 255, 225), 1.8))
        painter.setBrush(QColor(0, 229, 255, 40))
        painter.drawPolygon(tri)

    def _paint_activation_bar(self, painter: QPainter, cx: float, y: float, bar_w: float, color: QColor):
        left = cx - bar_w * 0.5
        track_pen = QPen(QColor(255, 255, 255, 45), 2.0)
        track_pen.setCapStyle(Qt.RoundCap)
        painter.setPen(track_pen)
        painter.drawLine(QPointF(left, y), QPointF(left + bar_w, y))

        fill_w = bar_w * self.activation_progress
        if fill_w > 1.0:
            fill_pen = QPen(QColor(color.red(), color.green(), color.blue(), 235), 2.4)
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
    tet.set_state("LISTENING")
    sys.exit(app.exec())
