import queue
import sys
import threading
import time

import numpy as np
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from audio_capture import AudioCapture
from command_executor import (
    CommandExecutor,
    PendingIntentAction,
    format_spoken_feedback,
    normalize_command_text,
)
from daily_routine import (
    BrowserRoutineLauncher,
    DailyRoutineCoordinator,
    OllamaStartupManager,
    PARTIAL_LAUNCH_ERROR_TEXT,
    resolve_chrome_executable,
)
from hotkey_monitor import LeftCtrlMonitor
from tts_service import TTSService, sanitize_spoken_text
from ui.tet_ui import TetUI
from wake_detector import SpeechSegment, SpeechSegmenter, normalize_and_match_wake_phrase
from whisper_loader import (
    COMMAND_INITIAL_PROMPT,
    DEFAULT_COMPUTE_TYPE,
    DEFAULT_DEVICE,
    DEFAULT_MODEL_NAME,
    WAKE_INITIAL_PROMPT,
    load_whisper_model,
    transcribe_utterance,
)


LISTENING_TIMEOUT_SECONDS = 15.0

_CONFIRM_YES_PHRASES: frozenset[str] = frozenset(
    {"yes", "yeah", "yep", "confirm", "do it", "proceed", "ok", "okay", "sure", "close it"}
)
_CONFIRM_NO_PHRASES: frozenset[str] = frozenset(
    {"no", "nope", "cancel", "stop", "never mind", "nevermind", "dont", "don t"}
)


# ============================================================
# SIGNALS
# ============================================================

class TetSignals(QObject):

    state_changed = Signal(str)
    model_error = Signal(str)
    hotkey_enabled = Signal(bool)
    response_level = Signal(float)


# ============================================================
# TET ASSISTANT
# ============================================================

class TetAssistant:

    def __init__(
        self,
        ui: TetUI,
        listening_timeout_seconds: float = LISTENING_TIMEOUT_SECONDS,
        hotkey_monitor: LeftCtrlMonitor | None = None,
        command_executor: CommandExecutor | None = None,
        tts_service: TTSService | None = None,
        enable_tts: bool = True,
        daily_routine: DailyRoutineCoordinator | None = None,
        enable_daily_routine: bool = True,
        ollama_startup_manager: OllamaStartupManager | None = None,
        enable_ollama_autostart: bool = True,
    ):
        self.ui = ui
        self.running = True
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self.state = "LOADING"
        self.model = None
        self.listening_timeout_seconds = listening_timeout_seconds
        self._listening_started_at: float | None = None
        self._last_processed_segment_id = 0
        self._pending_confirmation: PendingIntentAction | None = None
        self._pending_daily_routine = False
        self._speech_interrupted_during_turn = False
        self.command_executor = command_executor or CommandExecutor(enable_ai_intent=True)
        self.tts_service = tts_service if tts_service is not None else (TTSService() if enable_tts else None)
        self.enable_daily_routine = enable_daily_routine
        self.enable_ollama_autostart = enable_ollama_autostart
        shared_ollama = self._get_ollama_client()
        self.daily_routine = daily_routine or (
            DailyRoutineCoordinator(
                launcher=BrowserRoutineLauncher(
                    chrome_exe_resolver=lambda: resolve_chrome_executable(
                        catalog=(
                            self.command_executor.get_catalog()
                            if hasattr(self.command_executor, "get_catalog")
                            else None
                        )
                    )
                ),
                ollama_client=shared_ollama,
            )
            if enable_daily_routine
            else None
        )
        self.ollama_startup_manager = ollama_startup_manager or (
            OllamaStartupManager(client=shared_ollama)
            if (enable_ollama_autostart and shared_ollama is not None)
            else None
        )
        self._ollama_startup_thread: threading.Thread | None = None

        self.signals = TetSignals()
        self.signals.state_changed.connect(self.ui.set_state)
        self.signals.model_error.connect(self._handle_model_error)
        if hasattr(self.ui, "set_response_level"):
            self.signals.response_level.connect(self.ui.set_response_level)

        self.audio_capture = AudioCapture()
        self.audio_capture.signals.audio_level.connect(self.ui.set_audio_level)
        self.audio_capture.signals.error_occurred.connect(self._handle_audio_error)

        self.segmenter = SpeechSegmenter(
            preroll_provider=self.audio_capture.get_preroll_snapshot,
        )

        self.hotkey_monitor = hotkey_monitor or LeftCtrlMonitor(parent=self.ui)
        self.signals.hotkey_enabled.connect(self.hotkey_monitor.set_enabled)
        self.hotkey_monitor.holding_changed.connect(self._on_hotkey_holding_changed)
        self.hotkey_monitor.hold_progress.connect(self._on_hotkey_progress)
        self.hotkey_monitor.activated.connect(self._on_hotkey_activated)
        self.hotkey_monitor.start()

        self.ui.quit_requested.connect(self.stop)
        self._set_state("LOADING")

    def _get_ollama_client(self):
        if hasattr(self.command_executor, "_get_intent_router"):
            try:
                router = self.command_executor._get_intent_router()
                return getattr(router, "_client", None)
            except Exception:
                return None
        return None

    def _set_state(self, new_state: str, reset_listening_timer: bool = True):
        with self._state_lock:
            self.state = new_state
            if new_state == "LISTENING":
                if reset_listening_timer or self._listening_started_at is None:
                    self._listening_started_at = time.monotonic()
            elif new_state == "IDLE":
                self._listening_started_at = None
                self._pending_confirmation = None
                self._pending_daily_routine = False
        self.signals.state_changed.emit(new_state)

    def _handle_model_error(self, message: str):
        print(f"[ERROR] {message}", file=sys.stderr, flush=True)

    def _handle_audio_error(self, message: str):
        print(f"[AUDIO ERROR] {message}", file=sys.stderr, flush=True)

    def _on_hotkey_progress(self, progress: float):
        with self._state_lock:
            allow_update = self.state in ("IDLE", "ACTIVATING") or progress == 0.0
        if allow_update:
            self.ui.set_activation_progress(progress)

    def _on_hotkey_holding_changed(self, holding: bool):
        if holding:
            self.interrupt_speech()
        with self._state_lock:
            current_state = self.state
            if holding and current_state == "IDLE":
                self.state = "ACTIVATING"
                next_state = "ACTIVATING"
            elif not holding and current_state == "ACTIVATING":
                self.state = "IDLE"
                self._listening_started_at = None
                next_state = "IDLE"
            else:
                next_state = None

        if next_state is not None:
            if next_state == "IDLE":
                self.ui.set_activation_progress(0.0)
            self.signals.state_changed.emit(next_state)

    def _on_hotkey_activated(self):
        self.interrupt_speech()
        with self._state_lock:
            if self.model is None or self.state not in ("IDLE", "ACTIVATING"):
                return
            self.state = "LISTENING"
            self._listening_started_at = time.monotonic()

        self.ui.set_activation_progress(0.0)
        print("Left Ctrl held for 5s! Entering LISTENING.", flush=True)
        self.signals.state_changed.emit("ACTIVATED")
        self.signals.state_changed.emit("LISTENING")

    def initialize_model(self) -> bool:
        self._set_state("LOADING")

        print()
        print(
            f"Loading Whisper {DEFAULT_MODEL_NAME} ({DEFAULT_DEVICE}, {DEFAULT_COMPUTE_TYPE}, local_files_only=True)..."
        )

        try:
            self.model = load_whisper_model(
                model_name=DEFAULT_MODEL_NAME,
                device=DEFAULT_DEVICE,
                compute_type=DEFAULT_COMPUTE_TYPE,
                local_files_only=True,
            )
        except Exception as exc:
            self.signals.model_error.emit(
                f"Failed to load Whisper model '{DEFAULT_MODEL_NAME}': {exc}"
            )
            return False

        print(f"Whisper {DEFAULT_MODEL_NAME} loaded.")
        if self._stop_event.is_set():
            return False

        if self.tts_service is not None and not self.tts_service.is_available():
            if self.tts_service.initialize():
                print(f"TTS ready ({self.tts_service.voice_name}).")
            else:
                print(
                    f"[WARNING] TTS unavailable: {self.tts_service.last_error}",
                    file=sys.stderr,
                    flush=True,
                )

        self._set_state("IDLE")
        return True

    def start_audio(self) -> bool:
        if self._stop_event.is_set():
            return False

        self.segmenter.reset()
        self.audio_capture.set_frame_callback(self.segmenter.process_frame)
        ok = self.audio_capture.start()
        if ok:
            print(f"Microphone ready: {self.audio_capture.device_name}")
        else:
            self.audio_capture.set_frame_callback(None)
            print(
                f"Microphone unavailable: {self.audio_capture.last_error}",
                file=sys.stderr,
                flush=True,
            )
        return ok

    def transcribe_audio(
        self,
        audio: np.ndarray,
        initial_prompt: str | None = None,
    ) -> str:
        """Transcribe float32 16 kHz audio with the loaded Whisper model."""
        return transcribe_utterance(
            self.model,
            audio,
            initial_prompt=initial_prompt,
            normalize=True,
        )

    def interrupt_speech(self) -> None:
        """Immediately stop active TTS playback and restore microphone gating."""
        self._speech_interrupted_during_turn = True
        if self.tts_service is not None:
            self.tts_service.interrupt()
        self.signals.response_level.emit(0.0)
        self.audio_capture.clear_preroll()
        self.segmenter.set_muted(False)

    def _speak_response(self, text: str) -> bool:
        """Speak sanitized `text` aloud while gating the microphone and driving RESPONDING."""
        spoken = sanitize_spoken_text(text)
        if not spoken or self.tts_service is None or not self.tts_service.is_available():
            return False
        if self._stop_event.is_set():
            return False
        if self._speech_interrupted_during_turn or getattr(
            self.hotkey_monitor, "is_holding", False
        ):
            if getattr(self.hotkey_monitor, "is_holding", False):
                self.interrupt_speech()
            return False

        self.segmenter.set_muted(True)
        self.audio_capture.clear_preroll()
        started = {"value": False}

        def _on_start() -> None:
            if not started["value"]:
                started["value"] = True
                self.signals.state_changed.emit("RESPONDING")

        spoke_ok = False
        try:
            try:
                spoke_ok = bool(
                    self.tts_service.speak(
                        spoken,
                        on_start=_on_start,
                        on_level=self.signals.response_level.emit,
                        blocking=True,
                    )
                )
            except TypeError:
                spoke_ok = bool(
                    self.tts_service.speak(
                        spoken,
                        on_level=self.signals.response_level.emit,
                        blocking=True,
                    )
                )
            if spoke_ok and not started["value"]:
                started["value"] = True
                self.signals.state_changed.emit("RESPONDING")
        finally:
            self.signals.response_level.emit(0.0)
            self.audio_capture.clear_preroll()
            self.segmenter.set_muted(False)

        return spoke_ok

    def start_ollama_in_background(self) -> threading.Thread | None:
        """Ensure local Ollama + qwen3.5:4b starts asynchronously without blocking UI/startup."""
        if not self.enable_ollama_autostart or self.ollama_startup_manager is None:
            return None
        if self._ollama_startup_thread is not None and self._ollama_startup_thread.is_alive():
            return self._ollama_startup_thread

        def _worker():
            status = self.ollama_startup_manager.ensure_running(stop_event=self._stop_event)
            if status.server_running and status.model_available:
                origin = "started by Tet" if status.started_by_tet else "already running"
                print(
                    f"[OLLAMA] Ready ({origin}; model '{self.ollama_startup_manager.required_model}' available).",
                    flush=True,
                )
            elif status.server_running and not status.model_available:
                print(
                    f"[OLLAMA WARNING] {status.error}",
                    file=sys.stderr,
                    flush=True,
                )
            elif not self._stop_event.is_set():
                print(
                    f"[OLLAMA WARNING] Local Ollama unavailable ({status.error}). Deterministic commands remain active.",
                    file=sys.stderr,
                    flush=True,
                )

        t = threading.Thread(target=_worker, name="TetOllamaStartup", daemon=True)
        self._ollama_startup_thread = t
        t.start()
        return t

    def _clear_pending_audio_segments(self) -> None:
        q = self.segmenter.utterance_queue
        while True:
            try:
                seg = q.get_nowait()
                self._last_processed_segment_id = max(
                    self._last_processed_segment_id, seg.segment_id
                )
            except queue.Empty:
                break

    def run_startup_daily_routine_if_due(self) -> bool:
        """Greet once per calendar day after Whisper, mic, and TTS are ready."""
        if not self.enable_daily_routine or self.daily_routine is None:
            return False
        if not self.running or self._stop_event.is_set() or self.model is None:
            return False
        with self._state_lock:
            if self.state != "IDLE":
                return False

        should_ask, cfg_err = self.daily_routine.try_begin_startup_prompt()
        if cfg_err:
            print(f"[DAILY ROUTINE ERROR] {cfg_err}", file=sys.stderr, flush=True)
            return False
        if not should_ask:
            return False

        prompt_text = self.daily_routine.build_startup_speech()
        print(f"[DAILY ROUTINE] {prompt_text}", flush=True)
        if self.tts_service is None or not self.tts_service.is_available():
            print(
                "[DAILY ROUTINE WARNING] TTS unavailable; skipping spoken daily prompt.",
                file=sys.stderr,
                flush=True,
            )
            return False

        self._clear_pending_audio_segments()
        self._speech_interrupted_during_turn = False
        spoke_ok = self._speak_response(prompt_text)
        if not spoke_ok or self._stop_event.is_set():
            self._pending_daily_routine = False
            with self._state_lock:
                if self.state != "LISTENING":
                    self.state = "IDLE"
                    self._listening_started_at = None
            self.signals.state_changed.emit("IDLE")
            return False

        self._pending_daily_routine = True
        self._set_state("LISTENING", reset_listening_timer=True)
        return True

    def _emit_command_result(self, result):
        if result.ambiguous:
            print(f"[COMMAND AMBIGUOUS] {result.message}", flush=True)
        elif result.error:
            detail = (
                f"{result.message} ({result.error})"
                if result.error not in (result.message or "")
                else result.message
            )
            print(f"[COMMAND ERROR] {detail}", file=sys.stderr, flush=True)
        else:
            print(f"[COMMAND] {result.message}", flush=True)

    def process_segment(self, segment: SpeechSegment):
        """Process one queued audio segment according to the current assistant state."""
        if segment.segment_id <= self._last_processed_segment_id:
            return
        self._last_processed_segment_id = segment.segment_id

        with self._state_lock:
            current_state = self.state

        if current_state == "LISTENING":
            self._speech_interrupted_during_turn = False
            if self.tts_service is not None and hasattr(
                self.tts_service, "clear_pending_interrupt"
            ):
                self.tts_service.clear_pending_interrupt()
            self._set_state("THINKING")
            text = self.transcribe_audio(
                segment.audio,
                initial_prompt=COMMAND_INITIAL_PROMPT,
            )
            if self._stop_event.is_set():
                return
            if text:
                print(f"Command heard: {text}", flush=True)
                if self._pending_daily_routine and self.daily_routine is not None:
                    if (
                        self._ollama_startup_thread is not None
                        and self._ollama_startup_thread.is_alive()
                    ):
                        self._ollama_startup_thread.join(timeout=3.0)
                    outcome = self.daily_routine.evaluate_response(text)
                    if self._stop_event.is_set():
                        return
                    if outcome.keep_listening:
                        print(f"[DAILY ROUTINE] {outcome.spoken_text}", flush=True)
                        self._speak_response(outcome.spoken_text)
                        if self._stop_event.is_set():
                            return
                        self._set_state("LISTENING", reset_listening_timer=True)
                        return

                    self._pending_daily_routine = False
                    if outcome.decision == "YES":
                        print(f"[DAILY ROUTINE] {outcome.spoken_text}", flush=True)
                        spoke_ok = self._speak_response(outcome.spoken_text)
                        if self._stop_event.is_set():
                            return
                        summary = self.daily_routine.launch_daily_tasks()
                        if not summary.all_opened:
                            print(
                                f"[DAILY ROUTINE ERROR] {summary.error}",
                                file=sys.stderr,
                                flush=True,
                            )
                            err_spoke = self._speak_response(PARTIAL_LAUNCH_ERROR_TEXT)
                            spoke_ok = spoke_ok or err_spoke
                        opened_any = any(r.opened for r in summary.results)
                        with self._state_lock:
                            self.state = "IDLE"
                            self._listening_started_at = None
                            self._pending_confirmation = None
                        self.signals.state_changed.emit(
                            "COMPLETED" if (spoke_ok or opened_any) else "IDLE"
                        )
                        return

                    print(f"[DAILY ROUTINE] {outcome.spoken_text}", flush=True)
                    spoke_ok = self._speak_response(outcome.spoken_text)
                    if self._stop_event.is_set():
                        return
                    with self._state_lock:
                        self.state = "IDLE"
                        self._listening_started_at = None
                        self._pending_confirmation = None
                    self.signals.state_changed.emit("COMPLETED" if spoke_ok else "IDLE")
                    return

                pending = self._pending_confirmation
                if pending is not None:
                    norm = normalize_command_text(text)
                    self._pending_confirmation = None
                    if norm in _CONFIRM_YES_PHRASES:
                        result = self.command_executor.confirm_pending_action(pending)
                        if self._stop_event.is_set():
                            return
                        self._emit_command_result(result)
                        spoke_ok = self._speak_response(format_spoken_feedback(result))
                        if self._stop_event.is_set():
                            return
                        with self._state_lock:
                            self.state = "IDLE"
                            self._listening_started_at = None
                        self.signals.state_changed.emit(
                            "COMPLETED" if (spoke_ok or result.executed) else "IDLE"
                        )
                        return
                    if norm in _CONFIRM_NO_PHRASES:
                        cancel_msg = f"Cancelled closing {pending.target}."
                        print(f"[COMMAND] {cancel_msg}", flush=True)
                        spoke_ok = self._speak_response(cancel_msg)
                        if self._stop_event.is_set():
                            return
                        with self._state_lock:
                            self.state = "IDLE"
                            self._listening_started_at = None
                        self.signals.state_changed.emit("COMPLETED" if spoke_ok else "IDLE")
                        return

                result = self.command_executor.execute(text)
                if self._stop_event.is_set():
                    return
                if result.requires_confirmation and result.pending_action is not None:
                    self._pending_confirmation = result.pending_action
                    print(
                        f"[CONFIRMATION REQUIRED] {result.message} Say 'Yes' to confirm or 'No' to cancel.",
                        flush=True,
                    )
                    self._speak_response(format_spoken_feedback(result))
                    if self._stop_event.is_set():
                        return
                    self._set_state("LISTENING", reset_listening_timer=True)
                    return

                self._emit_command_result(result)
                spoke_ok = self._speak_response(format_spoken_feedback(result))
                if self._stop_event.is_set():
                    return
                with self._state_lock:
                    self.state = "IDLE"
                    self._listening_started_at = None
                    self._pending_confirmation = None
                self.signals.state_changed.emit(
                    "COMPLETED" if (spoke_ok or result.executed) else "IDLE"
                )
            else:
                print("No intelligible speech heard; still listening.", flush=True)
                self._set_state("LISTENING", reset_listening_timer=False)
            return

        if current_state not in ("IDLE", "ACTIVATING"):
            return

        # IDLE: transcribe silently without flashing THINKING on unrelated chatter.
        text = self.transcribe_audio(
            segment.audio,
            initial_prompt=WAKE_INITIAL_PROMPT,
        )
        if self._stop_event.is_set() or not text:
            return

        print(f"Heard: {text}", flush=True)
        detected, trailing = normalize_and_match_wake_phrase(text)
        if detected:
            print("Wake phrase detected! Entering LISTENING.", flush=True)
            if trailing:
                print(f"Trailing speech captured: {trailing}", flush=True)
            self.signals.state_changed.emit("ACTIVATED")
            self._set_state("LISTENING")

    def stop(self):
        self.running = False
        self._stop_event.set()
        if self.tts_service is not None:
            self.tts_service.shutdown()
        if hasattr(self.command_executor, "clear_conversation_history"):
            self.command_executor.clear_conversation_history()
        self.signals.hotkey_enabled.emit(False)
        self.hotkey_monitor.stop()
        self.audio_capture.set_frame_callback(None)
        self.segmenter.reset()
        self.audio_capture.stop()

    def run(self):
        self.start_ollama_in_background()

        if not self.initialize_model():
            return

        if not self.running or self._stop_event.is_set():
            return

        if hasattr(self.command_executor, "warmup"):
            try:
                self.command_executor.warmup()
            except Exception as exc:
                print(
                    f"[WARNING] Application catalog warmup skipped: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

        if not self.running or self._stop_event.is_set():
            return

        self.start_audio()
        self.signals.hotkey_enabled.emit(True)

        print()
        print("================================")
        print("          TET IS READY")
        print("================================")
        print('Say "Hey Tet" or "Hello Tet", or hold Left Ctrl for 5s.')
        print()

        self.run_startup_daily_routine_if_due()

        while self.running and not self._stop_event.is_set():
            try:
                segment = self.segmenter.utterance_queue.get(timeout=0.15)
            except queue.Empty:
                with self._state_lock:
                    in_listening = self.state == "LISTENING"
                    started_at = self._listening_started_at
                if (
                    in_listening
                    and started_at is not None
                    and (time.monotonic() - started_at) >= self.listening_timeout_seconds
                ):
                    print("Listening timeout reached. Returning to IDLE.", flush=True)
                    self._set_state("IDLE")
                continue

            if not self.running or self._stop_event.is_set():
                break

            self.process_segment(segment)


# ============================================================
# MAIN
# ============================================================

def main():
    app = QApplication(sys.argv)
    ui = TetUI()

    assistant = TetAssistant(ui)

    worker = threading.Thread(
        target=assistant.run,
        name="TetAssistantWorker",
        daemon=True,
    )

    def _on_quit():
        assistant.stop()
        if worker.is_alive():
            worker.join(timeout=2.0)

    app.aboutToQuit.connect(_on_quit)
    worker.start()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
