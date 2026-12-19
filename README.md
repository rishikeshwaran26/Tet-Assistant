# Tet — Personal AI Companion

Tet is a Windows desktop voice assistant prototype built with Python, PySide6, Faster-Whisper (`tiny.en` on NVIDIA CUDA), and `sounddevice`.

## Current Capabilities

### Phase 1 — Voice Activation & Taskbar Visualizer
- **GPU Speech Recognition:** Loads cached `Systran/faster-whisper-tiny.en` on CUDA (`float16`, `local_files_only=True`) in a background worker thread without freezing the UI (`my_assistant/whisper_loader.py`).
- **Central Taskbar Visualizer & System Tray:** Click-through translucent overlay centered along the Windows taskbar with distinct visual states (`LOADING`, `IDLE`, `ACTIVATING`, `LISTENING`, `THINKING`) and a system tray **Status / Quit** menu (`my_assistant/ui/tet_ui.py`).
- **Single-Stream Microphone Capture:** Persistent `16 kHz` mono `float32` `sounddevice.InputStream` on the Realtek microphone with a `0.7 s` rolling pre-roll buffer and live RMS audio levels (`my_assistant/audio_capture.py`).
- **Wake Phrase Detection:** Adaptive RMS `SpeechSegmenter` (`0.0008` quiet-room base floor / `4.0x` noise-floor multiplier, `min_speech_chunks=2`, `0.9 s` trailing silence) paired with `"Hey Tet"`, `"Hello Tet"`, and standalone `"Tet"` matching (rejecting `"Tet"` inside unrelated speech) (`my_assistant/wake_detector.py`).
- **Left Ctrl Activation:** Holding Left Ctrl continuously for `5.0 s` (via Win32 `GetAsyncKeyState(0xA2)`) activates `LISTENING` and remains active after the key is released (`my_assistant/hotkey_monitor.py`).

### Phase 2 (Steps 2–C) — Safe Command Execution, Segmentation & Decoding Tuning
- **Two-Step Execution Flow:** Activate with `"Hey Tet"` / `"Hello Tet"` (or `5 s` Left Ctrl hold), then speak a supported command (`my_assistant/command_executor.py`, `my_assistant/tet.py`).
- **Allowlisted Applications:**
  - `"Open Chrome"` / `"Open Google Chrome"`
  - `"Open Notepad"`
  - `"Open Calculator"`
- **Security:** Normalizes text, rejects shell metacharacters and unknown commands, and launches only pre-approved local executables with `subprocess.Popen(..., shell=False)`.
- **Step B Segmentation Improvement (Real-Voice Benchmark Replay on 17 WAVs):**
  - Speech segmentation improved from `7/15 (46.7%)` (`8` dropped) to **`15/15 (100.0%)` (`0` dropped)**.
  - Wake phrase detection improved from `0/6 (0.0%)` to **`5/6 (83.3%)`** (`Hello Tet`: `3/3`, `Hey Tet`: `2/3`).
- **Step C Normalization & Whisper Decoding Tuning (`my_assistant/whisper_loader.py`, `my_assistant/tet.py`):**
  - Added bounded utterance-level peak normalization (`target_peak=0.5`, `max_gain=8.0`, `min_peak=0.015` so noise and ultra-faint frames remain unamplified) and deterministic decoding (`temperature=0.0`, `vad_filter=True`, `no_repeat_ngram_size=3`, command `initial_prompt="Open Chrome. Open Notepad. Open Calculator."`).
  - Exact command recognition on the 9 recorded command WAVs improved from `1/9 (11.1%)` to **`9/9 (100.0%)`** (`Open Notepad`: `3/3`, `Open Calculator`: `3/3`, `Open Chrome`: `3/3`).
  - Wake recognition remained **`5/6 (83.3%)`** and room-noise false triggers remained **`0/2`**.
- **Phase 2 Reliability Step 1 (`my_assistant/whisper_loader.py`, `my_assistant/tet.py`):**
  - Reduced `DEFAULT_NO_REPEAT_NGRAM_SIZE` from `3` to `2` to prevent 2-token command repetitions (`"Open Chrome. Open Chrome"`, `"Open Calculator. Open Calculator"`), achieving **`9/9` clean** and **`9/9` noisy-tail** command accuracy while maintaining **`5/6` (`83.3%`)** wake recognition and **`0/2`** room-noise false triggers.
  - Updated `TetAssistant.process_segment()` and `_set_state(..., reset_listening_timer=False)` so empty/unintelligible speech segments during `LISTENING` keep listening until the existing 15-second timeout instead of returning prematurely to `IDLE` (**`14/14`** unit tests passing).

### Phase 2.5 (Steps 1B–2C+) — COMPLETE: Universal Discovery, Window Management & Virtual Desktop Control
- **Read-Only Multi-Source Discovery (`my_assistant/app_discovery.py`):** Builds an immutable, deduplicated `AppCatalog` using Windows COM and standard-library APIs with zero admin privileges and zero third-party packages (`core_builtin`, `system_curated`, `FOLDERID_AppsFolder`, Start Menu `.lnk` via COM `IShellLinkW`, and 32/64-bit Registry `App Paths`).
- **Command Recognition Tuning (`my_assistant/whisper_loader.py`):** Expanded `COMMAND_INITIAL_PROMPT` (`"Open Chrome. Open Notepad. Open Calculator. Launch VLC. Start WhatsApp. Open Visual Studio Code. Open VS Code. Close Firefox. Exit Settings. Minimize Chrome. Maximize Notepad. Restore Calculator. Switch to Chrome. Show desktops. Show Task View. Switch to desktop 1. Next desktop. Previous desktop."`) while keeping CUDA `tiny.en`, `9/9 (100.0%)` clean and noisy-tail baseline accuracy, `0` noise hallucinations, and untouched general English transcription.
- **Universal Voice Launching (`my_assistant/command_executor.py`, `my_assistant/tet.py`):**
  - Supports **`open`**, **`launch`**, **`start`**, and **`run`** against discovered `AppCatalog` entries and compact aliases (`V.L.C.`, `V.S. Code.`, `What's App.`).
  - Launches Win32 desktop binaries via `subprocess.Popen(..., shell=False)` and packaged Store/MSIX apps via COM `IApplicationActivationManager::ActivateApplication`; blocks ambiguous installs/aliases without guessing.
- **Safe Graceful Closing & Window Management (`my_assistant/window_controller.py`, `my_assistant/command_executor.py`):**
  - Supports **`close`**, **`exit`**, **`minimize`**, **`maximize`**, **`restore`**, and **`switch to`** commands across discovered desktop and packaged Windows apps (e.g., `Minimize Chrome`, `Maximize Chrome`, `Restore Chrome`, `Switch to Chrome`, `Switch to Notepad`, `Close VLC`).
  - Inspects visible, unowned, uncloaked windows via Win32 `EnumWindows` (tracking `IsIconic`/`IsZoomed` state and child `PackageFamilyName` / `AUMID` matching inside `ApplicationFrameHost.exe` for Store/UWP frames), uses async `ShowWindowAsync` / `WM_CLOSE` (allowing unsaved-work Save prompts without `TerminateProcess` or `taskkill /F`), restores minimized windows before switching without un-maximizing already-maximized windows, and verifies foreground focus via `SetForegroundWindow` + bounded `AttachThreadInput` fallback.
  - Protects Tet itself and critical OS processes/shells (`explorer.exe`, `taskmgr.exe`, `settings`, `cmd.exe`, `powershell.exe`), refuses ambiguous multi-window matches without guessing, defers bulk window operations (`"Minimize all windows"`), and reports Windows foreground/UIPI restrictions or missing windows clearly.
- **Windows 11 Virtual Desktop Control (`my_assistant/virtual_desktop_controller.py`, `my_assistant/command_executor.py`):**
  - Supports **`Show desktops`** / **`Show Task View`** (`Win+Tab`), **`Next desktop`** (`Ctrl+Win+Right`), **`Previous desktop`** (`Ctrl+Win+Left`), and **`Switch to desktop <N>`** (any valid desktop index `1..N`, parsed before app/window matching so desktop commands never trigger application window switching).
  - Enumerates exact ordered desktop GUIDs (`VirtualDesktopIDs`) and active desktop (`CurrentVirtualDesktop`) read-only from `HKCU\Software\Microsoft\Windows\CurrentVersion\Explorer\VirtualDesktops`, validates bounds before sending atomic `SendInput` shell hotkeys, verifies the resulting active desktop, and never creates or deletes virtual desktops.
- **Verification & Current Limitations:**
  - **Automated Tests & Offline Benchmarks:** Verified **`43/43`** unit tests passing (`tests/`, Win32 window/registry/`SendInput` controller hooks mocked in unit tests) and **`9/9 (100.0%)`** baseline command accuracy on the 17-WAV benchmark (`5/6` wake phrases, `0` noise false triggers).
  - **Physical Verification (Windows 11 Laptop — Verified):**
    - Universal application launching.
    - Application closing.
    - Minimize, maximize, restore, and switch application windows.
    - Multiple-window ambiguity protection.
    - Rejection of unsupported bulk window commands.
    - Windows Task View control.
    - Virtual Desktop numbered switching.
    - Next and previous desktop switching.
    - Updated Whisper command recognition.
    - Existing wake-word and application commands.
  - *Limitations:* Numbered desktop switching steps sequentially using `Ctrl+Win+Left/Right` verified against Explorer registry state because undocumented `IVirtualDesktopManagerInternal` COM IIDs returned `E_NOTIMPL` on Windows 11 build `26300`. `"Minimize all windows"` remains intentionally deferred, and multi-window/multi-install conflicts prompt the user to clarify rather than guessing.

### Phase 3 (Steps 2–3) — Local AI Natural-Language Intent Integration (`qwen3.5:4b`)
- **Hybrid Voice Execution Pipeline (`my_assistant/tet.py`, `my_assistant/command_executor.py`):**
  - **Rule-Based Fast-Path First:** Direct commands (`Open Chrome`, `Close Notepad`, `Minimize Calculator`, `Show desktops`, `Switch to desktop 2`) continue to match deterministically with **zero** Ollama calls and work even when Ollama is stopped.
  - **Local AI Fallback (`IntentRouter` + `OllamaIntentClient`):** Unmatched natural-language requests (e.g., `"I want to practise Python. Open my coding environment."`, `"Bring Notepad to the front."`, `"Make Chrome disappear for a while."`, `"I need Chrome full screen."`, `"Show me my desktops."`, `"Move to my second desktop."`) are classified via local `http://127.0.0.1:11434/api/chat` (`qwen3.5:4b`, `temperature=0.0`, `think=False`, `num_ctx=2048`, `keep_alive="10m"`), validated deterministically, and routed exclusively through existing `AppCatalog`, `WindowController`, and `VirtualDesktopController` APIs.
  - **Safety & Confirmation Flow:** `OllamaIntentClient` enforces single-flight non-overlapping requests (`25.0 s` configurable default timeout) and a `15 s` offline/timeout cooldown without blocking microphone capture (`AudioCapture` / `SpeechSegmenter`), recovering automatically once cooldown expires. `CommandExecutor._execute_ai_intent()` preserves fallback error details rather than masking them as unsupported commands, while `format_spoken_feedback()` speaks concise user-friendly messages (e.g., `"My local AI is taking too long. Please try again."`) without leaking raw exceptions. AI-inferred `CLOSE_APPLICATION` (e.g., `"I don't need Firefox anymore. Close it."`) requires explicit `"Yes"`/`"No"` confirmation in `TetAssistant` before calling `WM_CLOSE`; `GENERAL_CONVERSATION` returns a conversational reply and speaks it aloud via `TTSService`; `UNKNOWN`, low-confidence (`< 0.70`), ambiguous, bulk, shell, and protected OS targets are refused cleanly.
- **Phase 3 Step 4 — Voice Response & Conversational Intelligence:**
  - **Local Text-to-Speech (`tts_service.py` & `voice_audition.py`):** Synthesizes responses offline by default via **`SherpaKokoroBackend`** (`sherpa-onnx` + quantized CPU `kokoro-int8-multi-lang-v1_0`) using **`Female Voice 08` (`af_kore`, `speaker_id=5`, CPU, `speed=1.0`)**, while preserving Windows `System.Speech` (**`Microsoft Zira Desktop`** / `Microsoft David Desktop`) as an automatic fallback when the Kokoro model directory is unavailable. Streams PCM chunks through `sounddevice.OutputStream` with Left Ctrl interruption/`abort()`, `SpeechSegmenter` mic feedback gating, and single-playback protection, paired with the standalone PySide6 audition window (`voice_audition.py`) featuring **10 Female (`Female Voice 01–10`) + 10 Male (`Male Voice 01–10`)** offline English voices.
  - **Feedback Gating & Memory:** `SpeechSegmenter.set_muted()` + `AudioCapture.clear_preroll()` mute microphone wake/command segmentation during TTS playback without restarting the physical input stream. `IntentRouter` retains a bounded `3`-turn session-only in-memory conversation history for `GENERAL_CONVERSATION` follow-ups.
  - **UI `RESPONDING` Lifecycle:** `TetAssistant` emits `RESPONDING` only when `TTSService` actually begins playback (`response_level` drives the waveform), transitioning to `COMPLETED` only on completed playback or executed actions and returning cleanly to `IDLE` when speech is empty or TTS fails.
- **Ollama Startup Requirements (Automated):**
  - On startup, `OllamaStartupManager` (`daily_routine.py`) checks in the background whether local `http://127.0.0.1:11434` is already responding; if not, it launches `ollama serve` asynchronously without spawning duplicates, waits up to `15 s` cleanly (non-blocking to the Qt GUI), and verifies `qwen3.5:4b` is installed without downloading models. If Ollama is unreachable or missing `qwen3.5:4b`, Tet continues running deterministic commands safely.
- **Daily Startup Routine (`my_assistant/daily_routine.py`):**
  - **Greeting & Voice Prompt:** Once Whisper, microphone capture, and TTS (`Female Voice 08` / `af_kore`) are ready, Tet greets `"Hey, Boss! Good to have you back. All set here. What are we working on today?"` and asks `"Shall we begin our three daily tasks?"` **at most once per Windows local calendar day**.
  - **Crash-Safe Persistence:** `DailyRoutineStateStore` atomically persists today's local date (`daily_routine_state.json`, excluded from Git) **before** speaking the prompt so same-day restarts, crashes, YES acceptance, or NO declines never repeat the question or reopen tabs on restart.
  - **Natural YES/NO Interpretation & Chrome Profiles:** Uses local `qwen3.5:4b` structured JSON classification (with deterministic offline fallback for common YES/NO phrases and clarification prompts on ambiguity). On **YES** (`"Alright! Let's get started."`), opens sequential separate tabs without closing existing tabs or filling credentials/CAPTCHAs:
    - **`Profile 1` (`Rishikesh (rishi)`):** `https://leetcode.com/` and `https://2captcha.com/`
    - **`Profile 3` (`SHIVTECH`):** `https://studio.youtube.com/`
  - On **NO**, Tet responds `"No problem! We'll try next time."` and opens no websites.
- **Multi-Installation Disambiguation (`my_assistant/app_discovery.py`, `my_assistant/intent_router.py`):** Same-executable duplicates merge cleanly, while genuinely separate installations sharing a display name (such as per-user and system-wide `Visual Studio Code` installs) stay safely separate, display distinct `(User install)` / `(System install)` + path labels on ambiguity, and support explicit scoped aliases (e.g. `"Visual Studio Code user install"`, `"VS Code system"`).
- **Verification & Current Limitations:**
  - **Automated & Live Ollama Tests:** Verified **`96/96`** tests passing (`0` failed, `0` skipped), including **`7/7`** `tests/test_voice_audition.py` tests (`Female Voice 08` / `af_kore` `sid=5` default verification, real CPU synthesis across all 20 Kokoro INT8 English voices, PySide6 audition UI Play/Stop/switching without UI freeze or overlapping playback, automatic SAPI `Microsoft Zira Desktop` fallback, Left Ctrl interruption + mic gating on Kokoro backend, and missing-model failure handling), **`9/9`** `tests/test_daily_routine.py` tests (including updated greeting + daily routine order), **`13/13`** `tests/test_tts_service.py` tests, VS Code User/System disambiguation tests, standalone `"Tet"` / `"Hey Tet"` / `"Hello Tet"` wake-word tests, mocked `Phase3Step3PipelineIntegrationTests`, `IntentRecognitionUnitTests`, and live `qwen3.5:4b` integration tests, plus `9/9 (100.0%)` 17-WAV baseline command accuracy (`5/6` wake phrases, `0` noise false triggers). Measured `qwen3.5:4b` (`3.1 GB`, `100% GPU`, `num_ctx=2048`) alongside Faster-Whisper `tiny.en` on the RTX 5050 Laptop GPU (`6032 MiB / 8151 MiB` VRAM used, `~5.87 s` initial reload latency, `~1.45 s` subsequent average).
  - *Limitations:* Live speaker listening verification of Tet's new `Female Voice 08` (`af_kore`) greeting and end-to-end physical laptop verification of the daily startup voice prompt, real Chrome profile tab opening, voice interruption, standalone `"Tet"` wake activation, and multi-install Visual Studio Code disambiguation awaits manual user testing.

### Tet UI v3.0 (Step 1 + Visual Correction) — Borderless Holographic Shell & Global Window Switching
- **Implemented (`my_assistant/ui/tet_ui.py`, `my_assistant/tet.py`):**
  - Replaced the always-visible taskbar orb bar and removed all outer borders/cards/triangle logos so only floating holographic glow, orbital rings, moving particles, symmetric audio-reactive waveform bars, minimal state text, and the reserved `avatar_host` container (`QtQuick3D`-ready for Step 2) appear directly over the transparent Windows desktop.
  - **Lifecycle & Auto-Hide:** Starts **completely hidden** in `IDLE` (animation timer stopped); fades in smoothly (`QPropertyAnimation` on `windowOpacity`) on `ACTIVATED` / `ACTIVATING`; stays visible through `LISTENING`, `THINKING`, and `RESPONDING` (with `set_response_level()` prepared for future TTS); enters `COMPLETED` with a single-shot 3-second `QTimer` auto-hide back to hidden `IDLE` (immediately cancelled on re-activation).
  - **Click-Through & Tray Preserved:** Keeps Win32 `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE` (re-applied on every `showEvent()`), zero clickable controls on the floating overlay, and system tray **Status / Quit** menu.
- **Global Window Switching (`my_assistant/window_controller.py`, `my_assistant/command_executor.py`):**
  - Supports deterministic direct commands **`Switch tab`**, **`Switch tabs`**, and **`Next window`** (`Alt+Tab`), plus **`Previous window`** (`Alt+Shift+Tab`) via Win32 `SendInput` with guaranteed modifier key-up cleanup even on errors, bypassing `AppCatalog` and Ollama without altering app-specific `Switch to <app>` commands.
- **Automated vs. Physical Verification:**
  - **Automated:** Verified **`5/5`** `TetUIv3Step1Tests` (`tests/test_tet_ui_v3.py`, including Win32 extended click-through/translucent style assertions), new `SendInput` key-up & global switch tests, and **`65/65`** offline/UI tests passing in the full suite (`67` total with `2` live Ollama tests skipped when the local Ollama server is not running).
  - **Physical:** Live Windows 11 borderless transparency, focus-safety, wake/command 3-second auto-hide, rapid re-wake behavior, and live `Switch tab`/`Next window`/`Previous window` commands await manual user verification (actual 3D avatar geometry is scheduled for Step 2).

## Project Structure

```text
my_assistant/
├── tet.py                        # Main application & TetAssistant state machine
├── whisper_loader.py             # CUDA DLL setup, cache check, and Whisper loader
├── audio_capture.py              # Single-stream Realtek microphone capture
├── wake_detector.py              # Speech segmentation & wake-phrase matching
├── hotkey_monitor.py             # 5-second Left Ctrl monitor (VK_LCONTROL)
├── command_executor.py           # Safe catalog-driven app matcher, launcher & window commands
├── app_discovery.py              # Windows application discovery & AppCatalog builder
├── window_controller.py          # Win32 EnumWindows inspector, WM_CLOSE & async window controller
├── virtual_desktop_controller.py # Windows 11 virtual desktop state reader & SendInput controller
├── intent_schemas.py             # Phase 3 structured intent types & JSON schema validator
├── ollama_intent_client.py       # Phase 3 local-only Ollama HTTP JSON client
├── intent_router.py              # Phase 3 safety-gated natural-language intent router
├── tts_service.py                # Dual-backend TTS (Sherpa-ONNX Kokoro af_kore default + Windows SAPI Zira fallback)
├── voice_audition.py             # Standalone PySide6 20-voice offline CPU audition window
├── daily_routine.py              # Startup greeting, once-per-day persistence, Chrome tabs & Ollama autostart
├── record_baseline_samples.py    # Interactive 17-sample baseline WAV recorder
├── benchmark_baseline.py         # Offline segmenter + Whisper accuracy benchmark
├── ui/
│   ├── tet_ui.py                 # Click-through floating glass shell & tray controller (v3.0 Step 1)
│   └── tet_ui_backup.py          # Original standalone UI prototype
├── tests/
│   ├── test_app_discovery.py
│   ├── test_baseline_tools.py
│   ├── test_command_executor.py
│   ├── test_daily_routine.py
│   ├── test_intent_recognition.py
│   ├── test_tet_ui_v3.py
│   ├── test_tts_service.py
│   ├── test_virtual_desktop_controller.py
│   ├── test_voice_audition.py
│   └── test_window_controller.py
├── wifi/                   # Campus Wi-Fi & Sophos auto-login utilities
├── startup_greeting.ps1    # Windows startup greeting script
├── startup.py              # Startup launcher
└── start_assistant.vbs     # Hidden startup runner
```

## Running Tet

From `my_assistant/` using the project virtual environment:

```powershell
cd "C:\Projects\Ai Agent\my_assistant"
.\.venv\Scripts\python.exe tet.py
```

Or without a console window:

```powershell
cd "C:\Projects\Ai Agent\my_assistant"
.\.venv\Scripts\pythonw.exe tet.py
```

Right-click the glowing orb icon in the Windows system tray and choose **Quit** to shut down cleanly.

### Auditioning Offline Voices (20 Kokoro INT8 Voices)

```powershell
cd "C:\Projects\Ai Agent\my_assistant"
.\.venv\Scripts\python.exe voice_audition.py
```

- Uses `models/kokoro-int8-multi-lang-v1_0/` locally on CPU (`10` female + `10` male voices).
- Plays one voice at a time (`Stop` cancels cleanly; Tet's default voice is `Female Voice 08` / `af_kore`, `speaker_id=5`, with `Microsoft Zira Desktop` fallback).

## Running Automated Unit Tests

```powershell
cd "C:\Projects\Ai Agent\my_assistant"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
