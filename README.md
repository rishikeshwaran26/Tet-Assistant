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

### Phase 2.5 (Step 1B & Step 2A) — Universal Application Discovery & Voice Launching
- **Read-Only Multi-Source Discovery (`my_assistant/app_discovery.py`):** Builds an immutable, deduplicated `AppCatalog` using Windows COM and standard-library APIs with zero admin privileges and zero third-party packages:
  - Preserved core allowlist (`Google Chrome`, `Notepad`, `Calculator`) and curated Windows OS apps (`File Explorer`, `Task Manager`, `Control Panel`, etc.).
  - `FOLDERID_AppsFolder` COM enumeration (`IShellItem2` + `PKEY_AppUserModel_ID`) discovering packaged Store/MSIX apps (`WhatsApp`, `Settings`, `Terminal`, `Paint`, `Snipping Tool`, `Firefox`, etc.) with native `IApplicationActivationManager` AUMID activation.
  - User and All-Users Start Menu `.lnk` resolution via COM `IShellLinkW` (`ctypes`) with strict executable and argument validation.
  - Registry `App Paths` scanning across `HKCU` and `HKLM` (64-bit and 32-bit views), rejecting shell interpreters, `cmd.exe /c` command strings, missing targets, and direct `WindowsApps` access.
- **Universal Voice Command Matching & Execution (`my_assistant/command_executor.py`, `my_assistant/tet.py`):**
  - Supports launch verbs **`open`**, **`launch`**, **`start`**, and **`run`** against discovered `AppCatalog` display names, curated aliases, and safe space-collapsed spellings (`V.L.C.`, `What's App`), while preserving core Chrome/Notepad/Calculator commands and keeping `TetAssistant` startup responsive via background catalog warmup.
  - **Ambiguity Safety:** Detects conflicting aliases/multiple installations (e.g., dual user + system `Visual Studio Code` installs or `Photos` providers) and refuses to guess silently, prompting the user to clarify (`[COMMAND AMBIGUOUS]`).
  - **Dual Safe Launch Backends:** Launches Win32 desktop binaries via `subprocess.Popen(..., shell=False)` and packaged Windows apps via Win32 COM `IApplicationActivationManager::ActivateApplication` after pre-launch entry re-validation; blocks shell interpreters, unsafe arguments, URL schemes, and missing binaries without crashing Tet.
- **Verification & Current Limitations:**
  - Verified **`25/25`** unit tests passing (`tests/`) and **`9/9 (100.0%)`** baseline command accuracy on the 17-WAV benchmark (`5/6` wake phrases, `0` noise false triggers); live laptop discovery cataloged `150` unique valid apps (`92` Win32 `.exe` + `58` AUMID, `8` ambiguous aliases, `0` scan errors).
  - *Limitations:* Whisper `COMMAND_INITIAL_PROMPT` (`tiny.en`) remains biased toward core commands (`Open Chrome. Open Notepad. Open Calculator.`); real-voice recognition on newly discovered third-party app names and interactive voice disambiguation for multi-install collisions (such as dual VS Code installs) require live physical testing and follow-up tuning.

## Project Structure

```text
my_assistant/
├── tet.py                  # Main application & TetAssistant state machine
├── whisper_loader.py       # CUDA DLL setup, cache check, and Whisper loader
├── audio_capture.py        # Single-stream Realtek microphone capture
├── wake_detector.py        # Speech segmentation & wake-phrase matching
├── hotkey_monitor.py       # 5-second Left Ctrl monitor (VK_LCONTROL)
├── command_executor.py     # Safe catalog-driven app matcher & dual launcher
├── app_discovery.py        # Windows application discovery & AppCatalog builder
├── record_baseline_samples.py # Interactive 17-sample baseline WAV recorder
├── benchmark_baseline.py   # Offline segmenter + Whisper accuracy benchmark
├── ui/
│   ├── tet_ui.py           # Click-through taskbar visualizer & tray icon
│   └── tet_ui_backup.py    # Original standalone UI prototype
├── tests/
│   ├── test_app_discovery.py
│   ├── test_baseline_tools.py
│   └── test_command_executor.py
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
