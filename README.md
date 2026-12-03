# Tet — Personal AI Companion

Tet is a Windows desktop voice assistant prototype built with Python, PySide6, Faster-Whisper (`tiny.en` on NVIDIA CUDA), and `sounddevice`.

## Current Capabilities

### Phase 1 — Voice Activation & Taskbar Visualizer
- **GPU Speech Recognition:** Loads cached `Systran/faster-whisper-tiny.en` on CUDA (`float16`, `local_files_only=True`) in a background worker thread without freezing the UI (`my_assistant/whisper_loader.py`).
- **Central Taskbar Visualizer & System Tray:** Click-through translucent overlay centered along the Windows taskbar with distinct visual states (`LOADING`, `IDLE`, `ACTIVATING`, `LISTENING`, `THINKING`) and a system tray **Status / Quit** menu (`my_assistant/ui/tet_ui.py`).
- **Single-Stream Microphone Capture:** Persistent `16 kHz` mono `float32` `sounddevice.InputStream` on the Realtek microphone with a `0.7 s` rolling pre-roll buffer and live RMS audio levels (`my_assistant/audio_capture.py`).
- **Wake Phrase Detection:** Adaptive RMS `SpeechSegmenter` (`0.0008` quiet-room base floor / `4.0x` noise-floor multiplier, `min_speech_chunks=2`, `0.9 s` trailing silence) paired with word-boundary `"Hey Tet"` / `"Hello Tet"` matching (`my_assistant/wake_detector.py`).
- **Left Ctrl Activation:** Holding Left Ctrl continuously for `5.0 s` (via Win32 `GetAsyncKeyState(0xA2)`) activates `LISTENING` and remains active after the key is released (`my_assistant/hotkey_monitor.py`).

### Phase 2 (Steps 2–B) — Safe Command Execution & Calibrated Segmentation
- **Two-Step Execution Flow:** Activate with `"Hey Tet"` / `"Hello Tet"` (or `5 s` Left Ctrl hold), then speak a supported command (`my_assistant/command_executor.py`, `my_assistant/tet.py`).
- **Allowlisted Applications:**
  - `"Open Chrome"` / `"Open Google Chrome"`
  - `"Open Notepad"`
  - `"Open Calculator"`
- **Security:** Normalizes text, rejects shell metacharacters and unknown commands, and launches only pre-approved local executables with `subprocess.Popen(..., shell=False)`.
- **Step B Segmentation Improvement (Real-Voice Benchmark Replay on 17 WAVs):**
  - Speech segmentation improved from `7/15 (46.7%)` (`8` dropped) to **`15/15 (100.0%)` (`0` dropped)**.
  - Wake phrase detection improved from `0/6 (0.0%)` to **`5/6 (83.3%)`** (`Hello Tet`: `3/3`, `Hey Tet`: `2/3`), while keeping Whisper `tiny.en` decoding settings unchanged (`1/9` command accuracy before Step C tuning).
  - Room-noise false triggers remained **`0/2`** (`0` wake / `0` command).

## Project Structure

```text
my_assistant/
├── tet.py                  # Main application & TetAssistant state machine
├── whisper_loader.py       # CUDA DLL setup, cache check, and Whisper loader
├── audio_capture.py        # Single-stream Realtek microphone capture
├── wake_detector.py        # Speech segmentation & wake-phrase matching
├── hotkey_monitor.py       # 5-second Left Ctrl monitor (VK_LCONTROL)
├── command_executor.py     # Safe allowlisted app launcher (shell=False)
├── record_baseline_samples.py # Interactive 17-sample baseline WAV recorder
├── benchmark_baseline.py   # Offline segmenter + Whisper accuracy benchmark
├── ui/
│   ├── tet_ui.py           # Click-through taskbar visualizer & tray icon
│   └── tet_ui_backup.py    # Original standalone UI prototype
├── tests/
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
