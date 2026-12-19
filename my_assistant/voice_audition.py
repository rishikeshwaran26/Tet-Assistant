"""Standalone PySide6 offline Voice Audition window for Tet (Sherpa-ONNX + Kokoro INT8)."""

from __future__ import annotations

from pathlib import Path
import sys
import threading
from typing import Sequence

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from tts_service import (
    AUDITION_VOICE_BY_LABEL,
    AuditionVoiceSpec,
    DEFAULT_KOKORO_MODEL_DIR,
    DEFAULT_KOKORO_SPEED,
    DEFAULT_KOKORO_THREADS,
    KOKORO_AUDITION_VOICES,
    KOKORO_TTS_BACKEND,
    SherpaKokoroBackend,
    TTSService,
)


AUDITION_SENTENCE_1 = "Hey Rishi! I'm ready. What about you?"
AUDITION_SENTENCE_2 = "Shall we begin our three daily tasks?"
AUDITION_TEXT = f"{AUDITION_SENTENCE_1} {AUDITION_SENTENCE_2}"


class AuditionController(QObject):
    """Non-blocking background controller enforcing single-voice playback without UI freezes."""

    model_ready = Signal(bool, str)
    status_changed = Signal(str)
    current_voice_changed = Signal(str)
    playback_active_changed = Signal(bool)
    error_occurred = Signal(str)

    def __init__(
        self,
        *,
        tts_service: TTSService | None = None,
        voices: Sequence[AuditionVoiceSpec] = KOKORO_AUDITION_VOICES,
        audition_text: str = AUDITION_TEXT,
        speed: float = DEFAULT_KOKORO_SPEED,
        model_dir: Path | str = DEFAULT_KOKORO_MODEL_DIR,
        num_threads: int = DEFAULT_KOKORO_THREADS,
        parent: QObject | None = None,
    ):
        super().__init__(parent)
        self.voices: tuple[AuditionVoiceSpec, ...] = tuple(voices)
        self._voices_by_label: dict[str, AuditionVoiceSpec] = {v.label: v for v in self.voices}
        self.audition_text = audition_text
        self.speed = float(speed)
        self.tts_service = tts_service or TTSService(
            backend=KOKORO_TTS_BACKEND,
            kokoro_model_dir=model_dir,
            speed=self.speed,
            num_threads=num_threads,
        )

        self._ctrl_lock = threading.Lock()
        self._ctrl_cond = threading.Condition(self._ctrl_lock)
        self._shutdown_event = threading.Event()
        self._request_seq = 0
        self._pending_voice: AuditionVoiceSpec | None = None
        self._dispatch_thread: threading.Thread | None = None
        self._loader_thread: threading.Thread | None = None

    def start(self) -> None:
        """Load the offline Kokoro model and start the single-voice playback worker."""
        if self._shutdown_event.is_set():
            return

        if self._dispatch_thread is None or not self._dispatch_thread.is_alive():
            self._dispatch_thread = threading.Thread(
                target=self._dispatch_loop,
                name="TetVoiceAuditionDispatch",
                daemon=True,
            )
            self._dispatch_thread.start()

        if self._loader_thread is None or not self._loader_thread.is_alive():
            self.status_changed.emit("Loading offline Kokoro INT8 model on CPU...")
            self._loader_thread = threading.Thread(
                target=self._load_worker,
                name="TetVoiceAuditionLoader",
                daemon=True,
            )
            self._loader_thread.start()

    def _load_worker(self) -> None:
        if self._shutdown_event.is_set():
            return
        ok = self.tts_service.initialize()
        if self._shutdown_event.is_set():
            return
        if ok:
            self.model_ready.emit(True, "Ready — select any voice to audition on CPU.")
        else:
            err = self.tts_service.last_error or "Failed to load offline Kokoro TTS model."
            self.model_ready.emit(False, err)

    def play_voice(self, label: str) -> bool:
        """Queue `label` for non-blocking audition, cancelling any prior voice immediately."""
        voice = self._voices_by_label.get(label) or AUDITION_VOICE_BY_LABEL.get(label)
        if voice is None:
            self.error_occurred.emit(f"Unknown voice label: {label}")
            return False
        if not self.tts_service.is_available():
            self.error_occurred.emit(
                self.tts_service.last_error or "TTS model is not loaded yet."
            )
            return False

        # Non-blocking immediate interrupt on audio stream before swapping voice
        self.tts_service.interrupt(wait_timeout=0.0)
        with self._ctrl_cond:
            self._request_seq += 1
            self._pending_voice = voice
            self._ctrl_cond.notify_all()

        self.current_voice_changed.emit(
            f"{voice.label} ({voice.speaker_name}, sid={voice.speaker_id}, {voice.accent})"
        )
        self.status_changed.emit(f"Preparing {voice.label} ({voice.speaker_name})...")
        return True

    def stop_playback(self) -> None:
        """Stop active or pending audition playback without blocking GUI thread."""
        with self._ctrl_cond:
            self._request_seq += 1
            self._pending_voice = None
            self._ctrl_cond.notify_all()
        self.tts_service.interrupt(wait_timeout=0.0)
        self.playback_active_changed.emit(False)
        self.current_voice_changed.emit("None")
        self.status_changed.emit("Stopped.")

    def _dispatch_loop(self) -> None:
        while not self._shutdown_event.is_set():
            with self._ctrl_cond:
                while self._pending_voice is None and not self._shutdown_event.is_set():
                    self._ctrl_cond.wait(timeout=0.25)
                if self._shutdown_event.is_set():
                    return
                req_seq = self._request_seq
                voice = self._pending_voice
                self._pending_voice = None

            if voice is None:
                continue

            # Ensure previous playback thread/generation fully finished off the UI thread
            self.tts_service.interrupt(wait_timeout=10.0)
            self.tts_service.clear_pending_interrupt()

            with self._ctrl_cond:
                if self._shutdown_event.is_set() or self._request_seq != req_seq:
                    continue

            self.status_changed.emit(
                f"Synthesizing {voice.label} ({voice.speaker_name}) on CPU..."
            )
            self.playback_active_changed.emit(True)

            def _on_start(v: AuditionVoiceSpec = voice, seq: int = req_seq) -> None:
                with self._ctrl_cond:
                    if self._shutdown_event.is_set() or self._request_seq != seq:
                        return
                self.status_changed.emit(
                    f"Playing {v.label} ({v.speaker_name}, {v.accent})..."
                )

            ok = self.tts_service.speak(
                self.audition_text,
                speaker_id=voice.speaker_id,
                speed=self.speed,
                on_start=_on_start,
                blocking=True,
            )

            with self._ctrl_cond:
                superseded = self._request_seq != req_seq or self._pending_voice is not None

            if self._shutdown_event.is_set():
                return
            if not superseded:
                self.playback_active_changed.emit(False)
                if ok:
                    self.status_changed.emit(
                        f"Finished {voice.label} ({voice.speaker_name})."
                    )
                else:
                    err = self.tts_service.last_error or f"{voice.label} stopped or failed."
                    self.status_changed.emit(err)

    def shutdown(self) -> None:
        self._shutdown_event.set()
        with self._ctrl_cond:
            self._request_seq += 1
            self._pending_voice = None
            self._ctrl_cond.notify_all()
        self.tts_service.shutdown()
        if self._dispatch_thread is not None and self._dispatch_thread.is_alive():
            self._dispatch_thread.join(timeout=2.0)


class VoiceAuditionWindow(QMainWindow):
    """PySide6 window displaying 10 female + 10 male offline English voices for fair comparison."""

    def __init__(
        self,
        *,
        controller: AuditionController | None = None,
        tts_service: TTSService | None = None,
        auto_start: bool = True,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.controller = controller or AuditionController(tts_service=tts_service, parent=self)
        self.play_buttons: dict[str, QPushButton] = {}
        self._model_loaded = False

        self.setWindowTitle("Tet Voice Audition — Offline Kokoro INT8 (CPU)")
        self.resize(840, 680)
        self._build_ui()
        self._connect_signals()
        self._set_play_buttons_enabled(False)

        if auto_start:
            self.controller.start()

    def _build_ui(self) -> None:
        root = QWidget(self)
        root.setStyleSheet(
            """
            QWidget { background-color: #0b1220; color: #e2e8f0; font-family: 'Segoe UI'; }
            QFrame#card { background-color: #111b2e; border: 1px solid #1e3a5f; border-radius: 10px; }
            QPushButton {
                background-color: #0ea5e9; color: #04101f; font-weight: 600;
                border-radius: 6px; padding: 6px 14px; border: none;
            }
            QPushButton:hover { background-color: #38bdf8; }
            QPushButton:disabled { background-color: #1e293b; color: #64748b; }
            QPushButton#stopBtn { background-color: #ef4444; color: #ffffff; }
            QPushButton#stopBtn:hover { background-color: #f87171; }
            QPushButton#stopBtn:disabled { background-color: #3b1d24; color: #94a3b8; }
            """
        )
        layout = QVBoxLayout(root)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        header = QLabel("Tet Offline Voice Audition (20 English Kokoro INT8 Voices on CPU)")
        header.setStyleSheet("font-size: 16px; font-weight: 700; color: #38bdf8;")
        layout.addWidget(header)

        prompt_card = QFrame()
        prompt_card.setObjectName("card")
        prompt_layout = QVBoxLayout(prompt_card)
        prompt_title = QLabel("Audition Script (identical text & speed=1.0 for every voice):")
        prompt_title.setStyleSheet("font-weight: 600; color: #94a3b8;")
        prompt_body = QLabel(f'1. "{AUDITION_SENTENCE_1}"\n2. "{AUDITION_SENTENCE_2}"')
        prompt_body.setWordWrap(True)
        prompt_body.setStyleSheet("font-size: 13px; color: #f8fafc;")
        prompt_layout.addWidget(prompt_title)
        prompt_layout.addWidget(prompt_body)
        layout.addWidget(prompt_card)

        status_card = QFrame()
        status_card.setObjectName("card")
        status_row = QHBoxLayout(status_card)
        status_col = QVBoxLayout()
        self.current_voice_label = QLabel("Current voice: None")
        self.current_voice_label.setStyleSheet("font-weight: 700; color: #22d3ee;")
        self.status_label = QLabel("Initializing...")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #cbd5e1;")
        status_col.addWidget(self.current_voice_label)
        status_col.addWidget(self.status_label)
        status_row.addLayout(status_col, 1)

        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("stopBtn")
        self.stop_button.setMinimumWidth(100)
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.controller.stop_playback)
        status_row.addWidget(self.stop_button)
        layout.addWidget(status_card)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll_content = QWidget()
        columns = QHBoxLayout(scroll_content)
        columns.setSpacing(14)

        female_voices = [v for v in self.controller.voices if v.gender == "female"]
        male_voices = [v for v in self.controller.voices if v.gender == "male"]
        columns.addWidget(self._build_section_card("Female Voices (01–10)", female_voices), 1)
        columns.addWidget(self._build_section_card("Male Voices (01–10)", male_voices), 1)

        scroll.setWidget(scroll_content)
        layout.addWidget(scroll, 1)
        self.setCentralWidget(root)

    def _build_section_card(self, title: str, voices: Sequence[AuditionVoiceSpec]) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        vbox = QVBoxLayout(card)
        vbox.setSpacing(8)

        heading = QLabel(title)
        heading.setStyleSheet("font-size: 14px; font-weight: 700; color: #7dd3fc;")
        vbox.addWidget(heading)

        grid = QGridLayout()
        grid.setVerticalSpacing(8)
        grid.setHorizontalSpacing(8)
        for row_idx, voice in enumerate(voices):
            title_lbl = QLabel(f"{voice.label}  [{voice.speaker_name}, sid={voice.speaker_id}]")
            title_lbl.setStyleSheet("font-weight: 600; font-size: 12px;")
            meta_lbl = QLabel(f"{voice.accent} — {voice.style_note}")
            meta_lbl.setStyleSheet("font-size: 11px; color: #94a3b8;")

            info_col = QVBoxLayout()
            info_col.setSpacing(1)
            info_col.addWidget(title_lbl)
            info_col.addWidget(meta_lbl)

            play_btn = QPushButton("Play")
            play_btn.setProperty("voice_label", voice.label)
            play_btn.clicked.connect(
                lambda _checked=False, lbl=voice.label: self.controller.play_voice(lbl)
            )
            self.play_buttons[voice.label] = play_btn

            grid.addLayout(info_col, row_idx, 0)
            grid.addWidget(play_btn, row_idx, 1, Qt.AlignRight | Qt.AlignVCenter)

        vbox.addLayout(grid)
        vbox.addStretch(1)
        return card

    def _connect_signals(self) -> None:
        self.controller.model_ready.connect(self._on_model_ready)
        self.controller.status_changed.connect(self._on_status_changed)
        self.controller.current_voice_changed.connect(self._on_current_voice_changed)
        self.controller.playback_active_changed.connect(self._on_playback_active_changed)
        self.controller.error_occurred.connect(self._on_error)

    def _set_play_buttons_enabled(self, enabled: bool) -> None:
        for btn in self.play_buttons.values():
            btn.setEnabled(enabled)

    def _on_model_ready(self, ok: bool, message: str) -> None:
        self._model_loaded = ok
        self._set_play_buttons_enabled(ok)
        if ok:
            self.status_label.setStyleSheet("color: #86efac;")
        else:
            self.status_label.setStyleSheet("color: #fca5a5;")
        self.status_label.setText(message)

    def _on_status_changed(self, message: str) -> None:
        self.status_label.setStyleSheet("color: #cbd5e1;")
        self.status_label.setText(message)

    def _on_current_voice_changed(self, text: str) -> None:
        self.current_voice_label.setText(f"Current voice: {text}")

    def _on_playback_active_changed(self, active: bool) -> None:
        self.stop_button.setEnabled(active)

    def _on_error(self, message: str) -> None:
        self.status_label.setStyleSheet("color: #fca5a5;")
        self.status_label.setText(f"Error: {message}")

    def closeEvent(self, event) -> None:
        self.controller.shutdown()
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    win = VoiceAuditionWindow()
    app.aboutToQuit.connect(win.controller.shutdown)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
