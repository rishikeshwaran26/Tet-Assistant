import sys
import math
import threading

import numpy as np
import sounddevice as sd

from PySide6.QtCore import Qt, QTimer, QRectF
from PySide6.QtGui import QPainter, QColor, QPen, QRadialGradient
from PySide6.QtWidgets import QApplication, QWidget


class TetUI(QWidget):

    def __init__(self):
        super().__init__()

        # ─────────────────────────────────────
        # WINDOW
        # ─────────────────────────────────────

        self.setWindowTitle("Tet")

        self.setWindowFlags(
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.Tool
        )

        self.setAttribute(
            Qt.WA_TranslucentBackground
        )

        self.resize(360, 260)

        # ─────────────────────────────────────
        # ANIMATION
        # ─────────────────────────────────────

        self.phase = 0.0

        self.audio_level = 0.0
        self.smooth_audio_level = 0.0

        # ─────────────────────────────────────
        # DRAGGING
        # ─────────────────────────────────────

        self.drag_position = None

        # ─────────────────────────────────────
        # POSITION
        # ─────────────────────────────────────

        screen = (
            QApplication
            .primaryScreen()
            .availableGeometry()
        )

        x = (
            screen.right()
            - self.width()
            - 40
        )

        y = (
            screen.bottom()
            - self.height()
            - 40
        )

        self.move(x, y)

        # ─────────────────────────────────────
        # UI TIMER
        # ─────────────────────────────────────

        self.timer = QTimer(self)

        self.timer.timeout.connect(
            self.animate
        )

        self.timer.start(16)

        # ─────────────────────────────────────
        # MICROPHONE THREAD
        # ─────────────────────────────────────

        self.running = True

        self.audio_thread = threading.Thread(
            target=self.monitor_microphone,
            daemon=True
        )

        self.audio_thread.start()

        print(
            "Tet microphone monitor started."
        )

    # ─────────────────────────────────────────
    # MICROPHONE
    # ─────────────────────────────────────────

    def monitor_microphone(self):

        try:

            with sd.InputStream(
                samplerate=16000,
                channels=1,
                blocksize=1024,
                dtype="float32"
            ) as stream:

                while self.running:

                    audio, overflowed = (
                        stream.read(1024)
                    )

                    if overflowed:
                        continue

                    samples = audio[:, 0]

                    rms = np.sqrt(
                        np.mean(
                            samples ** 2
                        )
                    )

                    # Convert numpy.float32
                    # to normal Python float
                    level = float(
                        min(
                            float(rms) * 12.0,
                            1.0
                        )
                    )

                    self.audio_level = level

        except Exception as e:

            print(
                "Microphone error:",
                e
            )

    # ─────────────────────────────────────────
    # ANIMATION
    # ─────────────────────────────────────────

    def animate(self):

        self.phase += 0.08

        self.smooth_audio_level += (
            self.audio_level
            - self.smooth_audio_level
        ) * 0.12

        self.update()

    # ─────────────────────────────────────────
    # DRAGGING
    # ─────────────────────────────────────────

    def mousePressEvent(self, event):

        if event.button() == Qt.LeftButton:

            self.drag_position = (
                event.globalPosition().toPoint()
                - self.frameGeometry().topLeft()
            )

            event.accept()

    def mouseMoveEvent(self, event):

        if self.drag_position is not None:

            self.move(
                event.globalPosition().toPoint()
                - self.drag_position
            )

            event.accept()

    def mouseReleaseEvent(self, event):

        self.drag_position = None

    # ─────────────────────────────────────────
    # PAINT
    # ─────────────────────────────────────────

    def paintEvent(self, event):

        painter = QPainter(self)

        painter.setRenderHint(
            QPainter.Antialiasing
        )

        try:

            center_x = float(
                self.width() / 2
            )

            center_y = float(
                self.height() / 2
            )

            audio = float(
                self.smooth_audio_level
            )

            # ─────────────────────────────────
            # IDLE BREATHING
            # ─────────────────────────────────

            breathing = (
                math.sin(
                    self.phase * 0.7
                ) + 1
            ) / 2

            # ─────────────────────────────────
            # CORE SIZE
            # ─────────────────────────────────

            base_radius = 34.0

            radius = (
                base_radius
                + breathing * 4.0
                + audio * 22.0
            )

            # ─────────────────────────────────
            # OUTER GLOW
            # ─────────────────────────────────

            gradient = QRadialGradient(
                center_x,
                center_y,
                radius * 2.8
            )

            gradient.setColorAt(
                0.0,
                QColor(
                    80,
                    170,
                    255,
                    120
                )
            )

            gradient.setColorAt(
                0.30,
                QColor(
                    80,
                    170,
                    255,
                    55
                )
            )

            gradient.setColorAt(
                1.0,
                QColor(
                    80,
                    170,
                    255,
                    0
                )
            )

            painter.setBrush(gradient)

            painter.setPen(Qt.NoPen)

            painter.drawEllipse(
                QRectF(
                    center_x - radius * 2.8,
                    center_y - radius * 2.8,
                    radius * 5.6,
                    radius * 5.6
                )
            )

            # ─────────────────────────────────
            # WAVES
            # ─────────────────────────────────

            for wave in range(6):

                points = []

                wave_radius = (
                    radius
                    + 12.0
                    + wave * 13.0
                    + audio * (
                        25.0
                        + wave * 9.0
                    )
                )

                for i in range(140):

                    angle = (
                        i / 140.0
                    ) * math.pi * 2.0

                    wave1 = math.sin(
                        angle * (3 + wave)
                        + self.phase * (
                            1.1
                            + wave * 0.12
                        )
                    )

                    wave2 = math.sin(
                        angle * 7.0
                        - self.phase * 1.4
                        + wave
                    )

                    wave3 = math.sin(
                        angle * 11.0
                        + self.phase * 0.8
                    )

                    distortion = (
                        wave1 * 4.0
                        + wave2 * 2.0
                        + wave3 * 1.5
                    )

                    distortion *= (
                        0.20
                        + audio * 3.0
                    )

                    r = (
                        wave_radius
                        + distortion
                    )

                    px = (
                        center_x
                        + math.cos(angle) * r
                    )

                    py = (
                        center_y
                        + math.sin(angle) * r
                    )

                    points.append(
                        (
                            float(px),
                            float(py)
                        )
                    )

                # ─────────────────────────────
                # WAVE STYLE
                # ─────────────────────────────

                alpha = max(
                    15,
                    90 - wave * 13
                )

                pen = QPen(
                    QColor(
                        90,
                        180,
                        255,
                        alpha
                    )
                )

                pen.setWidthF(
                    2.0
                    if wave < 2
                    else 1.1
                )

                painter.setPen(pen)

                painter.setBrush(
                    Qt.NoBrush
                )

                # ─────────────────────────────
                # DRAW WAVE
                # ─────────────────────────────

                for i in range(
                    len(points)
                ):

                    x1, y1 = points[i]

                    x2, y2 = points[
                        (i + 1)
                        % len(points)
                    ]

                    painter.drawLine(
                        float(x1),
                        float(y1),
                        float(x2),
                        float(y2)
                    )

            # ─────────────────────────────────
            # CORE GRADIENT
            # ─────────────────────────────────

            core_gradient = (
                QRadialGradient(
                    center_x,
                    center_y,
                    radius
                )
            )

            core_gradient.setColorAt(
                0.0,
                QColor(
                    255,
                    255,
                    255,
                    255
                )
            )

            core_gradient.setColorAt(
                0.20,
                QColor(
                    190,
                    235,
                    255,
                    255
                )
            )

            core_gradient.setColorAt(
                0.60,
                QColor(
                    80,
                    170,
                    255,
                    230
                )
            )

            core_gradient.setColorAt(
                1.0,
                QColor(
                    40,
                    100,
                    220,
                    20
                )
            )

            painter.setBrush(
                core_gradient
            )

            painter.setPen(Qt.NoPen)

            painter.drawEllipse(
                QRectF(
                    center_x - radius / 2.0,
                    center_y - radius / 2.0,
                    radius,
                    radius
                )
            )

            # ─────────────────────────────────
            # INNER CORE
            # ─────────────────────────────────

            inner_radius = (
                8.0
                + audio * 6.0
            )

            painter.setBrush(
                QColor(
                    255,
                    255,
                    255,
                    235
                )
            )

            painter.drawEllipse(
                QRectF(
                    center_x - inner_radius,
                    center_y - inner_radius,
                    inner_radius * 2.0,
                    inner_radius * 2.0
                )
            )

            # ─────────────────────────────────
            # TET LABEL
            # ─────────────────────────────────

            painter.setPen(
                QColor(
                    220,
                    240,
                    255,
                    220
                )
            )

            font = painter.font()

            font.setPointSize(10)

            painter.setFont(font)

            painter.drawText(
                int(center_x - 18),
                int(center_y + 78),
                "TET"
            )

        finally:

            painter.end()

    # ─────────────────────────────────────────
    # CLEANUP
    # ─────────────────────────────────────────

    def closeEvent(self, event):

        self.running = False

        event.accept()


# ─────────────────────────────────────────────
# START
# ─────────────────────────────────────────────

app = QApplication(sys.argv)

tet = TetUI()

tet.show()

sys.exit(
    app.exec()
)