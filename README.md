# Tet — Personal AI Companion

Tet is a Windows desktop voice assistant prototype built with Python, PySide6, Faster-Whisper (`tiny.en` on NVIDIA CUDA), and `sounddevice`.

## Current Capabilities

### Phase 1 — Voice Activation & Taskbar Visualizer
- **GPU Speech Recognition:** Loads cached `Systran/faster-whisper-tiny.en` on CUDA (`float16`, `local_files_only=True`) in a background worker thread without freezing the UI (`my_assistant/whisper_loader.py`).
- **Central Taskbar Visualizer & System Tray:** Click-through translucent overlay centered along the Windows taskbar with distinct visual states (`LOADING`, `IDLE`, `ACTIVATING`, `LISTENING`, `THINKING`) and a system tray **Status / Quit** menu (`my_assistant/ui/tet_ui.py`).
- **Single-Stream Microphone Capture:** Persistent `16 kHz` mono `float32` `sounddevice.InputStream` on the Realtek microphone with a `0.7 s` rolling pre-roll buffer and live RMS audio levels (`my_assistant/audio_capture.py`).
- **Wake Phrase Detection:** Adaptive RMS `SpeechSegmenter` (`0.0008` quiet-room base floor / `4.0x` noise-floor multiplier, `min_speech_chunks=2`, `0.9 s` trailing silence) paired with word-boundary `"Hey Tet"` / `"Hello Tet"` matching (`my_assistant/wake_detector.py`).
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

### Phase 3 (Step 2) — Isolated Natural-Language Intent Recognition (Not Yet Live-Integrated)
- **Structured Intent Schema (`my_assistant/intent_schemas.py`):** Defines `IntentType` (`OPEN_APPLICATION`, `CLOSE_APPLICATION`, `MINIMIZE_WINDOW`, `MAXIMIZE_WINDOW`, `RESTORE_WINDOW`, `SWITCH_APPLICATION`, `SHOW_TASK_VIEW`, `SWITCH_VIRTUAL_DESKTOP`, `NEXT_VIRTUAL_DESKTOP`, `PREVIOUS_VIRTUAL_DESKTOP`, `GENERAL_CONVERSATION`, `UNKNOWN`), `INTENT_JSON_SCHEMA`, and strict `parse_and_validate_intent_payload()` checks.
- **Local-Only Ollama Client (`my_assistant/ollama_intent_client.py`):** Communicates exclusively with `http://127.0.0.1:11434/api/chat` (`qwen3.5:4b`, `temperature=0.0`, `think=False`, `num_ctx=2048`, structured `format` JSON schema, configurable timeouts), handling server unavailable, timeouts, HTTP/model errors, and malformed JSON cleanly without external cloud calls or extra dependencies.
- **Safety-Gated Intent Router (`my_assistant/intent_router.py`):** Builds sanitized `AppCatalog` prompts (never exposing filesystem paths), validates predictions deterministically (blocking shell/bulk requests, low-confidence `< 0.70` results, ambiguous apps, and protected OS targets, gating `CLOSE_APPLICATION` behind `requires_confirmation=True`, and isolating `GENERAL_CONVERSATION` / `UNKNOWN` from actions), and never executes commands directly.
- **Verification & Limitations:**
  - Verified **`8/8`** mocked offline unit tests + **`1/1`** live `qwen3.5:4b` Ollama integration test across all 8 test phrases (`tests/test_intent_recognition.py`), and verified `qwen3.5:4b` (`3.1 GB`, `100% GPU`, `num_ctx=2048`) coexisting with Faster-Whisper `tiny.en` on the RTX 5050 Laptop GPU (`6032 MiB / 8151 MiB` VRAM used, `~5.87 s` initial load/first-call latency, `~1.45 s` subsequent average).
  - *Limitations:* Intentionally **not** wired into `my_assistant/tet.py` or `my_assistant/command_executor.py` yet (integration is Step 3); requires local Ollama running with `qwen3.5:4b` for AI intent classification; model-reported confidence is treated as an uncalibrated signal gated by deterministic Python validation.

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
├── record_baseline_samples.py    # Interactive 17-sample baseline WAV recorder
├── benchmark_baseline.py         # Offline segmenter + Whisper accuracy benchmark
├── ui/
│   ├── tet_ui.py                 # Click-through taskbar visualizer & tray icon
│   └── tet_ui_backup.py          # Original standalone UI prototype
├── tests/
│   ├── test_app_discovery.py
│   ├── test_baseline_tools.py
│   ├── test_command_executor.py
│   ├── test_intent_recognition.py
│   ├── test_virtual_desktop_controller.py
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

## Running Automated Unit Tests

```powershell
cd "C:\Projects\Ai Agent\my_assistant"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
