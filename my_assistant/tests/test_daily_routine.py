from datetime import date, timedelta
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import urllib.error

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app_discovery import AppCatalog, CatalogEntry, DiscoveryStats, validate_exe_path
from command_executor import CommandExecutor
from daily_routine import (
    ACCEPTED_TEXT,
    BrowserRoutineLauncher,
    CLARIFICATION_TEXT,
    DAILY_QUESTION_TEXT,
    DECLINED_TEXT,
    DailyRoutineCoordinator,
    DailyRoutineStateStore,
    DEFAULT_DAILY_TASKS,
    GREETING_TEXT,
    OllamaStartupManager,
    PARTIAL_LAUNCH_ERROR_TEXT,
    interpret_daily_routine_response,
    load_daily_tasks,
    resolve_chrome_executable,
)
from intent_router import IntentRouter
from ollama_intent_client import OllamaIntentClient
from tet import TetAssistant
from wake_detector import SpeechSegment


def _make_catalog(chrome_exe: Path = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")) -> AppCatalog:
    chrome = CatalogEntry(
        app_id="chrome",
        display_name="Google Chrome",
        aliases=("chrome", "google chrome"),
        launch_method="executable",
        executable_path=chrome_exe,
        shortcut_path=None,
        aumid=None,
        source="core_builtin",
        sources_seen=("core_builtin",),
    )
    return AppCatalog(
        entries=(chrome,),
        alias_index={"chrome": (chrome,), "google chrome": (chrome,)},
        rejected_entries=(),
        stats=DiscoveryStats(
            by_source={"core_builtin": 1},
            total_raw_candidates=1,
            total_catalog_entries=1,
            duplicates_merged=0,
            rejected_count=0,
            ambiguous_alias_count=0,
            elapsed_ms=1.0,
        ),
    )


def _make_fake_ui_and_hotkey():
    class _Sig:
        def connect(self, _cb):
            pass

    class _FakeUI:
        def __init__(self):
            self.states = []
            self.audio_levels = []
            self.response_levels = []
            self.quit_requested = _Sig()

        def set_state(self, state):
            self.states.append(state)

        def set_audio_level(self, level):
            self.audio_levels.append(level)

        def set_response_level(self, level):
            self.response_levels.append(level)

        def set_activation_progress(self, _p):
            pass

    class _FakeHotkey:
        def __init__(self):
            sig = _Sig()
            self.holding_changed = sig
            self.hold_progress = sig
            self.activated = sig

        def set_enabled(self, _e):
            pass

        def start(self):
            pass

        def stop(self):
            pass

    return _FakeUI(), _FakeHotkey()


class _FakeTTS:
    def __init__(self, *, available: bool = True, speak_succeeds: bool = True):
        self.available = available
        self.speak_succeeds = speak_succeeds
        self.voice_name = "Microsoft Zira Desktop"
        self.last_error = None if available else "Voice missing"
        self.spoken: list[str] = []

    def initialize(self) -> bool:
        return self.available

    def is_available(self) -> bool:
        return self.available

    def speak(self, text: str, *, on_start=None, on_level=None, blocking: bool = False, **_kw) -> bool:
        if not self.available or not self.speak_succeeds:
            return False
        self.spoken.append(text)
        if on_start is not None:
            on_start()
        if on_level is not None:
            on_level(0.5)
            on_level(0.0)
        return True

    def clear_pending_interrupt(self) -> None:
        pass

    def interrupt(self) -> None:
        pass

    def shutdown(self) -> None:
        self.available = False


def _fake_chat_response(payload: dict):
    class _Resp:
        def __init__(self, body: dict):
            self._raw = json.dumps({"message": {"content": json.dumps(body)}}).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    return _Resp(payload)


def _fake_tags_response(models: list[str]):
    class _Resp:
        def __init__(self, names: list[str]):
            self._raw = json.dumps({"models": [{"name": n} for n in names]}).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    return _Resp(models)


class DailyRoutineUnitTests(unittest.TestCase):
    """Tests for YES/NO/AMBIGUOUS interpretation, once-per-day state, Chrome profiles, and config."""

    def test_yes_no_and_ambiguous_variants_with_and_without_ollama(self):
        yes_variants = ["Yes", "Yeah", "Sure", "Let's go", "Let's get started", "Absolutely"]
        no_variants = ["No", "Not now", "Maybe later", "Skip today", "Not today"]
        ambig_variants = ["I'm not sure", "Maybe", "Yes maybe later", "What?", "Hold on"]

        # 1. Offline / fallback mode (Ollama unavailable)
        def offline_opener(_req, _timeout):
            raise urllib.error.URLError(ConnectionRefusedError("offline"))

        offline_client = OllamaIntentClient(opener_fn=offline_opener, cooldown_s=0.0)
        for phrase in yes_variants:
            res = interpret_daily_routine_response(phrase, ollama_client=offline_client)
            self.assertEqual(res.decision, "YES", msg=f"Failed offline YES for {phrase!r}")
        for phrase in no_variants:
            res = interpret_daily_routine_response(phrase, ollama_client=offline_client)
            self.assertEqual(res.decision, "NO", msg=f"Failed offline NO for {phrase!r}")
        for phrase in ambig_variants:
            res = interpret_daily_routine_response(phrase, ollama_client=offline_client)
            self.assertEqual(res.decision, "AMBIGUOUS", msg=f"Failed offline AMBIGUOUS for {phrase!r}")

        # 2. Ollama natural-language understanding + deterministic confidence/clarification gate
        def ai_opener(req, _timeout):
            body = json.loads(req.data.decode("utf-8"))
            text = body["messages"][-1]["content"].lower()
            if "count me in" in text:
                return _fake_chat_response(
                    {"decision": "YES", "confidence": 0.94, "needs_clarification": False, "reason": "eager"}
                )
            if "too busy" in text:
                return _fake_chat_response(
                    {"decision": "NO", "confidence": 0.91, "needs_clarification": False, "reason": "declined"}
                )
            if "low conf" in text:
                return _fake_chat_response(
                    {"decision": "YES", "confidence": 0.45, "needs_clarification": False, "reason": "unsure"}
                )
            return _fake_chat_response(
                {"decision": "AMBIGUOUS", "confidence": 0.85, "needs_clarification": True, "reason": "unclear"}
            )

        ai_client = OllamaIntentClient(opener_fn=ai_opener, cooldown_s=0.0)
        self.assertEqual(
            interpret_daily_routine_response("Count me in right now.", ollama_client=ai_client).decision,
            "YES",
        )
        self.assertEqual(
            interpret_daily_routine_response("I am too busy right now.", ollama_client=ai_client).decision,
            "NO",
        )
        # Low confidence from Qwen is rejected by deterministic validation -> AMBIGUOUS
        self.assertEqual(
            interpret_daily_routine_response("low conf phrase", ollama_client=ai_client).decision,
            "AMBIGUOUS",
        )

    def test_once_per_calendar_day_persistence_across_yes_no_crash_and_next_day(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "daily_state.json"
            user_data = Path(tmp) / "User Data"
            (user_data / "Profile 1").mkdir(parents=True)
            (user_data / "Profile 3").mkdir(parents=True)

            popen_calls = []
            current_day = {"d": date(2026, 12, 19)}

            def make_coord():
                store = DailyRoutineStateStore(
                    state_path=state_path,
                    date_provider=lambda: current_day["d"],
                )
                launcher = BrowserRoutineLauncher(
                    user_data_dir=user_data,
                    chrome_exe_resolver=lambda: Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
                    popen_fn=lambda argv, **kw: popen_calls.append((argv, kw)),
                    tab_delay_s=0.0,
                )
                return DailyRoutineCoordinator(state_store=store, launcher=launcher)

            # First startup of Day 1 -> must persist BEFORE speaking, accept YES, open all 3 tabs
            c1 = make_coord()
            should_ask, err = c1.try_begin_startup_prompt()
            self.assertTrue(should_ask)
            self.assertIsNone(err)
            # Duplicate call in same session blocked
            self.assertEqual(c1.try_begin_startup_prompt(), (False, None))
            # Simulated crash/restart BEFORE answer -> persisted last_prompted_date blocks re-prompt today
            c1_after_crash = make_coord()
            self.assertEqual(c1_after_crash.try_begin_startup_prompt(), (False, None))

            outcome = c1.handle_user_response("Let's get started")
            self.assertEqual(outcome.decision, "YES")
            self.assertEqual(outcome.spoken_text, ACCEPTED_TEXT)
            self.assertTrue(outcome.launch_summary.all_opened)
            self.assertEqual(len(popen_calls), 3)

            # Verify exact profile mapping and shell=False
            self.assertIn("--profile-directory=Profile 1", popen_calls[0][0])
            self.assertEqual(popen_calls[0][0][-1], "https://leetcode.com/")
            self.assertIn("--profile-directory=Profile 1", popen_calls[1][0])
            self.assertEqual(popen_calls[1][0][-1], "https://2captcha.com/")
            self.assertIn("--profile-directory=Profile 3", popen_calls[2][0])
            self.assertEqual(popen_calls[2][0][-1], "https://studio.youtube.com/")
            self.assertTrue(all(kw["shell"] is False for _, kw in popen_calls))

            # Restart Tet/Windows same calendar day after YES -> does NOT ask or reopen websites
            c2 = make_coord()
            self.assertEqual(c2.try_begin_startup_prompt(), (False, None))
            recheck = c2.launch_daily_tasks()
            self.assertTrue(recheck.all_opened)
            self.assertEqual(len(popen_calls), 3)

            # Advance to Day 2 -> asks again; user declines NO -> no websites opened; restart Day 2 stays silent
            current_day["d"] = current_day["d"] + timedelta(days=1)
            c3 = make_coord()
            self.assertEqual(c3.try_begin_startup_prompt(), (True, None))
            no_out = c3.handle_user_response("Maybe later")
            self.assertEqual(no_out.decision, "NO")
            self.assertEqual(no_out.spoken_text, DECLINED_TEXT)
            self.assertEqual(len(popen_calls), 3)

            c4 = make_coord()
            self.assertEqual(c4.try_begin_startup_prompt(), (False, None))

    def test_missing_chrome_profile_and_missing_website_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            user_data = Path(tmp) / "User Data"
            (user_data / "Profile 1").mkdir(parents=True)
            # Profile 3 intentionally missing

            popen_calls = []
            launcher = BrowserRoutineLauncher(
                user_data_dir=user_data,
                chrome_exe_resolver=lambda: Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
                popen_fn=lambda argv, **kw: popen_calls.append(argv),
                tab_delay_s=0.0,
            )
            summary = launcher.open_tasks(DEFAULT_DAILY_TASKS)
            self.assertFalse(summary.all_opened)
            self.assertEqual(len(popen_calls), 2)
            self.assertTrue(summary.results[0].opened)
            self.assertTrue(summary.results[1].opened)
            self.assertFalse(summary.results[2].opened)
            self.assertIn("Profile 3", summary.error or "")

            # Missing/invalid website URL config handled safely
            bad_cfg = Path(tmp) / "bad_routine.json"
            bad_cfg.write_text(
                json.dumps(
                    {
                        "tasks": [
                            {"name": "LeetCode", "url": "", "profile_directory": "Profile 1"}
                        ]
                    }
                ),
                encoding="utf-8",
            )
            tasks, cfg_err = load_daily_tasks(bad_cfg)
            self.assertEqual(tasks, ())
            self.assertIn("missing or invalid", (cfg_err or "").lower())

    def test_validate_exe_path_and_resolve_chrome_accept_str_and_path(self):
        chrome_str = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
        chrome_path = Path(chrome_str)

        p_from_str, err_str = validate_exe_path(chrome_str, file_exists_fn=lambda p: p == chrome_path)
        p_from_path, err_path = validate_exe_path(chrome_path, file_exists_fn=lambda p: p == chrome_path)
        self.assertEqual(p_from_str, chrome_path)
        self.assertIsNone(err_str)
        self.assertEqual(p_from_path, chrome_path)
        self.assertIsNone(err_path)

        # Security/validation rejections still apply to Path inputs as well as str
        bad_cmd, bad_err = validate_exe_path(Path(r"C:\Windows\System32\cmd.exe"), file_exists_fn=lambda _p: True)
        self.assertIsNone(bad_cmd)
        self.assertIn("blocked_shell_interpreter", bad_err or "")
        bad_txt, bad_txt_err = validate_exe_path(Path(r"C:\Apps\readme.txt"), file_exists_fn=lambda _p: True)
        self.assertIsNone(bad_txt)
        self.assertIn("non_executable_extension", bad_txt_err or "")

        # resolve_chrome_executable works both via AppCatalog (Path) and fallback standard path
        resolved_cat = resolve_chrome_executable(
            catalog=_make_catalog(chrome_path),
            file_exists_fn=lambda p: p == chrome_path,
        )
        self.assertEqual(resolved_cat, chrome_path)
        resolved_fallback = resolve_chrome_executable(
            catalog=None,
            file_exists_fn=lambda p: p == chrome_path,
        )
        self.assertEqual(resolved_fallback, chrome_path)


class OllamaStartupManagerTests(unittest.TestCase):
    """Tests for reusing running Ollama, launching `ollama serve`, timeouts, and missing model."""

    def test_reuses_already_running_ollama_without_spawning(self):
        def opener(req, _timeout):
            self.assertTrue(req.full_url.endswith("/api/tags"))
            return _fake_tags_response(["qwen3.5:4b"])

        popen_calls = []
        client = OllamaIntentClient(opener_fn=opener)
        mgr = OllamaStartupManager(
            client=client,
            exe_resolver=lambda: Path(r"C:\Ollama\ollama.exe"),
            popen_fn=lambda *a, **kw: popen_calls.append(a),
        )
        st = mgr.ensure_running()
        self.assertTrue(st.server_running)
        self.assertTrue(st.model_available)
        self.assertFalse(st.started_by_tet)
        self.assertEqual(len(popen_calls), 0)

    def test_starts_ollama_serve_once_when_not_running_and_handles_timeout_or_missing_model(self):
        # 1. Not running initially, starts `ollama serve`, waits cleanly, sees model
        state = {"poll": 0}
        popen_calls = []

        class _FakeProc:
            def poll(self):
                return None

        def opener_starts(_req, _timeout):
            state["poll"] += 1
            if state["poll"] < 3:
                raise urllib.error.URLError(ConnectionRefusedError("starting"))
            return _fake_tags_response(["qwen3.5:4b"])

        client = OllamaIntentClient(opener_fn=opener_starts)
        mgr = OllamaStartupManager(
            client=client,
            startup_timeout_s=2.0,
            poll_interval_s=0.01,
            exe_resolver=lambda: Path(r"C:\Ollama\ollama.exe"),
            popen_fn=lambda argv, **kw: (popen_calls.append((argv, kw)), _FakeProc())[1],
            sleep_fn=lambda _s: None,
        )
        st = mgr.ensure_running()
        self.assertTrue(st.server_running)
        self.assertTrue(st.model_available)
        self.assertTrue(st.started_by_tet)
        self.assertEqual(len(popen_calls), 1)
        self.assertEqual(popen_calls[0][0], [r"C:\Ollama\ollama.exe", "serve"])
        self.assertFalse(popen_calls[0][1]["shell"])

        # 2. Missing qwen3.5:4b model -> reports cleanly without downloading
        client_missing = OllamaIntentClient(opener_fn=lambda _r, _t: _fake_tags_response(["llama3:8b"]))
        mgr_missing = OllamaStartupManager(client=client_missing)
        st_missing = mgr_missing.ensure_running()
        self.assertTrue(st_missing.server_running)
        self.assertFalse(st_missing.model_available)
        self.assertIn("not installed", (st_missing.error or "").lower())

        # 3. Startup timeout -> reports cleanly without crashing
        clock = {"t": 0.0}

        def advance_sleep(_s):
            clock["t"] += 0.25

        def always_down(_req, _t):
            raise urllib.error.URLError(ConnectionRefusedError("still down"))

        mgr_timeout = OllamaStartupManager(
            client=OllamaIntentClient(opener_fn=always_down),
            startup_timeout_s=0.5,
            poll_interval_s=0.1,
            exe_resolver=lambda: Path(r"C:\Ollama\ollama.exe"),
            popen_fn=lambda *a, **kw: _FakeProc(),
            sleep_fn=advance_sleep,
            clock_fn=lambda: clock["t"],
        )
        st_to = mgr_timeout.ensure_running()
        self.assertFalse(st_to.server_running)
        self.assertFalse(st_to.model_available)
        self.assertIsNotNone(st_to.error)


class TetDailyRoutineIntegrationTests(unittest.TestCase):
    """End-to-end TetAssistant integration tests for daily routine, TTS failure, ambiguity, and deterministic fallback."""

    def test_ambiguous_clarification_then_yes_and_deterministic_commands_without_ollama(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            user_data = Path(tmp) / "User Data"
            (user_data / "Profile 1").mkdir(parents=True)
            (user_data / "Profile 3").mkdir(parents=True)

            browser_pops = []
            app_pops = []

            def offline_opener(_req, _timeout):
                raise urllib.error.URLError(ConnectionRefusedError("offline"))

            catalog = _make_catalog()
            ollama_client = OllamaIntentClient(opener_fn=offline_opener, cooldown_s=0.0)
            executor = CommandExecutor(
                catalog=catalog,
                popen_fn=lambda argv, **kw: app_pops.append(argv),
                file_exists_fn=lambda _p: True,
                intent_router=IntentRouter(client=ollama_client, catalog=catalog),
            )
            store = DailyRoutineStateStore(state_path=state_path, date_provider=lambda: date(2026, 12, 19))
            launcher = BrowserRoutineLauncher(
                user_data_dir=user_data,
                chrome_exe_resolver=lambda: Path(r"C:\Apps\chrome.exe"),
                popen_fn=lambda argv, **kw: browser_pops.append(argv),
                tab_delay_s=0.0,
            )
            routine = DailyRoutineCoordinator(
                state_store=store,
                launcher=launcher,
                ollama_client=ollama_client,
                max_clarifications=1,
            )

            fake_ui, fake_hotkey = _make_fake_ui_and_hotkey()
            fake_tts = _FakeTTS(available=True, speak_succeeds=True)
            assistant = TetAssistant(
                ui=fake_ui,
                hotkey_monitor=fake_hotkey,
                command_executor=executor,
                tts_service=fake_tts,
                daily_routine=routine,
                enable_daily_routine=True,
                enable_ollama_autostart=False,
            )
            assistant.model = object()
            assistant._set_state("IDLE")

            transcripts = iter(["Maybe", "Absolutely", "Open Chrome."])
            assistant.transcribe_audio = lambda _a, initial_prompt=None: next(transcripts)

            # 1. Startup greeting + question runs once in exact order
            self.assertEqual(
                GREETING_TEXT,
                "Hey, Boss! Good to have you back. All set here. What are we working on today?",
            )
            self.assertEqual(DAILY_QUESTION_TEXT, "Shall we begin our three daily tasks?")
            self.assertTrue(assistant.run_startup_daily_routine_if_due())
            self.assertFalse(assistant.run_startup_daily_routine_if_due())
            self.assertEqual(fake_tts.spoken[0], f"{GREETING_TEXT} {DAILY_QUESTION_TEXT}")
            self.assertLess(
                fake_tts.spoken[0].index(GREETING_TEXT),
                fake_tts.spoken[0].index(DAILY_QUESTION_TEXT),
            )
            self.assertEqual(assistant.state, "LISTENING")

            # 2. Ambiguous reply -> clarifies without opening any websites and stays LISTENING
            assistant.process_segment(SpeechSegment(1, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1))
            self.assertEqual(fake_tts.spoken[-1], CLARIFICATION_TEXT)
            self.assertEqual(len(browser_pops), 0)
            self.assertEqual(assistant.state, "LISTENING")

            # 3. Affirmative reply -> speaks ACCEPTED_TEXT, opens all 3 tabs in Profile 1 & Profile 3
            assistant.process_segment(SpeechSegment(2, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1))
            self.assertEqual(fake_tts.spoken[-1], ACCEPTED_TEXT)
            self.assertEqual(len(browser_pops), 3)
            self.assertEqual(assistant.state, "IDLE")

            # 4. Deterministic command ("Open Chrome.") still succeeds even with Ollama unavailable
            assistant._set_state("LISTENING")
            assistant.process_segment(SpeechSegment(3, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1))
            self.assertEqual(len(app_pops), 1)
            self.assertIn("chrome.exe", app_pops[0][0].lower())
            assistant.stop()

    def test_tts_unavailable_does_not_crash_or_hang_listening(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = DailyRoutineStateStore(
                state_path=Path(tmp) / "state.json",
                date_provider=lambda: date(2026, 12, 19),
            )
            routine = DailyRoutineCoordinator(
                state_store=store,
                launcher=BrowserRoutineLauncher(popen_fn=lambda *_a, **_kw: None),
            )
            fake_ui, fake_hotkey = _make_fake_ui_and_hotkey()
            fake_tts = _FakeTTS(available=False)
            assistant = TetAssistant(
                ui=fake_ui,
                hotkey_monitor=fake_hotkey,
                command_executor=CommandExecutor(catalog=_make_catalog(), popen_fn=lambda *_a, **_kw: None),
                tts_service=fake_tts,
                daily_routine=routine,
                enable_daily_routine=True,
                enable_ollama_autostart=False,
            )
            assistant.model = object()
            assistant._set_state("IDLE")

            self.assertFalse(assistant.run_startup_daily_routine_if_due())
            self.assertEqual(assistant.state, "IDLE")
            self.assertFalse(store.should_prompt_today())
            assistant.stop()

    def test_declining_routine_with_no_opens_nothing_and_skips_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            user_data = Path(tmp) / "User Data"
            (user_data / "Profile 1").mkdir(parents=True)
            (user_data / "Profile 3").mkdir(parents=True)
            browser_pops = []

            def build_assistant():
                store = DailyRoutineStateStore(
                    state_path=state_path,
                    date_provider=lambda: date(2026, 12, 19),
                )
                launcher = BrowserRoutineLauncher(
                    user_data_dir=user_data,
                    chrome_exe_resolver=lambda: Path(r"C:\Apps\chrome.exe"),
                    popen_fn=lambda argv, **kw: browser_pops.append(argv),
                    tab_delay_s=0.0,
                )
                routine = DailyRoutineCoordinator(state_store=store, launcher=launcher)
                fake_ui, fake_hotkey = _make_fake_ui_and_hotkey()
                fake_tts = _FakeTTS(available=True, speak_succeeds=True)
                asst = TetAssistant(
                    ui=fake_ui,
                    hotkey_monitor=fake_hotkey,
                    command_executor=CommandExecutor(catalog=_make_catalog(), popen_fn=lambda *_a, **_kw: None),
                    tts_service=fake_tts,
                    daily_routine=routine,
                    enable_daily_routine=True,
                    enable_ollama_autostart=False,
                )
                asst.model = object()
                asst._set_state("IDLE")
                return asst, fake_tts, store

            a1, tts1, store1 = build_assistant()
            a1.transcribe_audio = lambda _a, initial_prompt=None: "Skip today"
            self.assertTrue(a1.run_startup_daily_routine_if_due())
            a1.process_segment(SpeechSegment(1, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1))
            self.assertEqual(tts1.spoken[-1], DECLINED_TEXT)
            self.assertEqual(len(browser_pops), 0)
            self.assertFalse(store1.should_prompt_today())
            a1.stop()

            a2, tts2, _store2 = build_assistant()
            self.assertFalse(a2.run_startup_daily_routine_if_due())
            self.assertEqual(len(tts2.spoken), 0)
            a2.stop()


if __name__ == "__main__":
    unittest.main()
