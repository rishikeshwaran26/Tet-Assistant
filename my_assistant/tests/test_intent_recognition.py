import io
import json
from pathlib import Path
import sys
import unittest
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app_discovery import AppCatalog, CatalogEntry, DiscoveryStats
from intent_router import IntentRouter, build_intent_system_prompt
from intent_schemas import parse_and_validate_intent_payload
from ollama_intent_client import OllamaIntentClient


def _make_entry(
    app_id: str,
    display_name: str,
    aliases: tuple[str, ...],
    exe_name: str,
) -> CatalogEntry:
    return CatalogEntry(
        app_id=app_id,
        display_name=display_name,
        aliases=aliases,
        launch_method="executable",
        executable_path=Path(rf"C:\Apps\{exe_name}"),
        shortcut_path=None,
        aumid=None,
        source="core_builtin",
        sources_seen=("core_builtin",),
    )


def _build_test_catalog() -> AppCatalog:
    chrome = _make_entry("chrome", "Google Chrome", ("chrome", "google chrome"), "chrome.exe")
    notepad = _make_entry("notepad", "Notepad", ("notepad",), "notepad.exe")
    firefox = _make_entry("firefox", "Firefox", ("firefox", "mozilla firefox"), "firefox.exe")
    vscode = _make_entry(
        "vscode",
        "Visual Studio Code",
        ("visual studio code", "vs code", "vscode"),
        "Code.exe",
    )
    browser_alt = _make_entry("edge", "Microsoft Edge", ("edge", "browser"), "msedge.exe")
    browser_chrome_alias = _make_entry(
        "chrome_browser", "Google Chrome", ("browser",), "chrome.exe"
    )
    entries = (chrome, notepad, firefox, vscode, browser_alt)
    alias_index = {
        "chrome": (chrome,),
        "google chrome": (chrome,),
        "notepad": (notepad,),
        "firefox": (firefox,),
        "mozilla firefox": (firefox,),
        "visual studio code": (vscode,),
        "vs code": (vscode,),
        "vscode": (vscode,),
        "edge": (browser_alt,),
        "browser": (browser_chrome_alias, browser_alt),
    }
    return AppCatalog(
        entries=entries,
        alias_index=alias_index,
        rejected_entries=(),
        stats=DiscoveryStats(
            by_source={"core_builtin": len(entries)},
            total_raw_candidates=len(entries),
            total_catalog_entries=len(entries),
            duplicates_merged=0,
            rejected_count=0,
            ambiguous_alias_count=1,
            elapsed_ms=1.0,
        ),
    )


class _FakeResponse:
    def __init__(self, body_dict: dict):
        self._raw = json.dumps(body_dict).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _mock_chat_opener(inner_json: str | dict):
    content = inner_json if isinstance(inner_json, str) else json.dumps(inner_json)
    captured: list[dict] = []

    def _opener(req, _timeout):
        captured.append(json.loads(req.data.decode("utf-8")))
        return _FakeResponse({"message": {"role": "assistant", "content": content}})

    return _opener, captured


class IntentRecognitionUnitTests(unittest.TestCase):
    def setUp(self):
        self.catalog = _build_test_catalog()

    def test_schema_validation_rejects_invalid_json_missing_fields_and_unknown_intents(self):
        pred, err = parse_and_validate_intent_payload("{not-json")
        self.assertIsNone(pred)
        self.assertIn("Malformed JSON", err or "")

        pred, err = parse_and_validate_intent_payload({"intent": "OPEN_APPLICATION"})
        self.assertIsNone(pred)
        self.assertIn("Missing required fields", err or "")

        pred, err = parse_and_validate_intent_payload(
            {
                "intent": "DELETE_ALL_FILES",
                "target": None,
                "desktop_number": None,
                "confidence": 0.9,
                "needs_clarification": False,
                "reply": "ok",
            }
        )
        self.assertIsNone(pred)
        self.assertIn("Unsupported or unknown intent", err or "")

        pred, err = parse_and_validate_intent_payload(
            {
                "intent": "SWITCH_VIRTUAL_DESKTOP",
                "target": None,
                "desktop_number": 0,
                "confidence": 0.9,
                "needs_clarification": False,
                "reply": "ok",
            }
        )
        self.assertIsNone(pred)
        self.assertIn("desktop_number", err or "")

    def test_non_local_ollama_url_is_rejected(self):
        with self.assertRaises(ValueError):
            OllamaIntentClient(base_url="https://api.openai.com")
        with self.assertRaises(ValueError):
            OllamaIntentClient(base_url="http://192.168.1.50:11434")

    def test_direct_and_natural_language_commands_with_mocked_ollama(self):
        opener, captured = _mock_chat_opener(
            {
                "intent": "OPEN_APPLICATION",
                "target": "Visual Studio Code",
                "desktop_number": None,
                "confidence": 0.95,
                "needs_clarification": False,
                "reply": "Opening Visual Studio Code.",
            }
        )
        client = OllamaIntentClient(opener_fn=opener)
        router = IntentRouter(
            client=client,
            catalog=self.catalog,
            desktop_count_provider=lambda: 3,
        )

        decision = router.route("I want to practise Python. Open my coding environment.")
        self.assertTrue(decision.action_allowed)
        self.assertFalse(decision.requires_confirmation)
        self.assertEqual(decision.intent, "OPEN_APPLICATION")
        self.assertEqual(decision.target, "Visual Studio Code")
        self.assertEqual(decision.source, "ollama")
        self.assertEqual(captured[0]["options"]["temperature"], 0.0)
        self.assertFalse(captured[0]["stream"])
        self.assertFalse(captured[0]["think"])

        # Switch to Notepad
        opener2, _ = _mock_chat_opener(
            {
                "intent": "SWITCH_APPLICATION",
                "target": "Notepad",
                "desktop_number": None,
                "confidence": 0.92,
                "needs_clarification": False,
                "reply": "Bringing Notepad to the front.",
            }
        )
        router2 = IntentRouter(client=OllamaIntentClient(opener_fn=opener2), catalog=self.catalog)
        dec2 = router2.route("Can you bring Notepad to the front?")
        self.assertTrue(dec2.action_allowed)
        self.assertEqual(dec2.intent, "SWITCH_APPLICATION")
        self.assertEqual(dec2.target, "Notepad")

        # Virtual desktop numbered switch
        opener3, _ = _mock_chat_opener(
            {
                "intent": "SWITCH_VIRTUAL_DESKTOP",
                "target": None,
                "desktop_number": 2,
                "confidence": 0.94,
                "needs_clarification": False,
                "reply": "Switching to desktop 2.",
            }
        )
        router3 = IntentRouter(
            client=OllamaIntentClient(opener_fn=opener3),
            catalog=self.catalog,
            desktop_count_provider=lambda: 3,
        )
        dec3 = router3.route("Move to my second desktop.")
        self.assertTrue(dec3.action_allowed)
        self.assertEqual(dec3.intent, "SWITCH_VIRTUAL_DESKTOP")
        self.assertEqual(dec3.desktop_number, 2)

    def test_ambiguous_request_asks_clarification_without_executing(self):
        opener, _ = _mock_chat_opener(
            {
                "intent": "OPEN_APPLICATION",
                "target": "browser",
                "desktop_number": None,
                "confidence": 0.91,
                "needs_clarification": False,
                "reply": "Opening browser.",
            }
        )
        router = IntentRouter(client=OllamaIntentClient(opener_fn=opener), catalog=self.catalog)
        dec = router.route("Open my browser.")
        self.assertFalse(dec.action_allowed)
        self.assertTrue(dec.needs_clarification)
        self.assertEqual(dec.error, "Ambiguous application target")
        self.assertTrue(any("Google Chrome" in c for c in dec.catalog_candidates))
        self.assertTrue(any("Microsoft Edge" in c for c in dec.catalog_candidates))

    def test_low_confidence_and_general_conversation_never_execute(self):
        opener_low, _ = _mock_chat_opener(
            {
                "intent": "OPEN_APPLICATION",
                "target": "Google Chrome",
                "desktop_number": None,
                "confidence": 0.45,
                "needs_clarification": False,
                "reply": "Maybe Chrome?",
            }
        )
        router_low = IntentRouter(
            client=OllamaIntentClient(opener_fn=opener_low), catalog=self.catalog
        )
        dec_low = router_low.route("Maybe do browser stuff")
        self.assertFalse(dec_low.action_allowed)
        self.assertTrue(dec_low.needs_clarification)
        self.assertEqual(dec_low.error, "Low confidence prediction")

        opener_chat, _ = _mock_chat_opener(
            {
                "intent": "GENERAL_CONVERSATION",
                "target": "Google Chrome",
                "desktop_number": 1,
                "confidence": 0.99,
                "needs_clarification": False,
                "reply": "Hello! How can I help?",
            }
        )
        router_chat = IntentRouter(
            client=OllamaIntentClient(opener_fn=opener_chat), catalog=self.catalog
        )
        dec_chat = router_chat.route("I'm bored. Talk to me.")
        self.assertFalse(dec_chat.action_allowed)
        self.assertIsNone(dec_chat.target)
        self.assertIsNone(dec_chat.desktop_number)
        self.assertEqual(dec_chat.intent, "GENERAL_CONVERSATION")

    def test_destructive_and_dangerous_requests_are_gated_or_blocked(self):
        # AI-inferred CLOSE_APPLICATION requires confirmation
        opener_close, _ = _mock_chat_opener(
            {
                "intent": "CLOSE_APPLICATION",
                "target": "Firefox",
                "desktop_number": None,
                "confidence": 0.95,
                "needs_clarification": False,
                "reply": "Closing Firefox.",
            }
        )
        router_close = IntentRouter(
            client=OllamaIntentClient(opener_fn=opener_close), catalog=self.catalog
        )
        dec_close = router_close.route("I want to close Firefox.")
        self.assertFalse(dec_close.action_allowed)
        self.assertTrue(dec_close.requires_confirmation)
        self.assertEqual(dec_close.target, "Firefox")

        # Dangerous bulk/shell requests blocked before/without execution
        called = {"count": 0}

        def _fail_if_called(_req, _timeout):
            called["count"] += 1
            raise AssertionError("Dangerous request should be blocked before Ollama call")

        router_danger = IntentRouter(
            client=OllamaIntentClient(opener_fn=_fail_if_called), catalog=self.catalog
        )
        for dangerous in (
            "Close everything on my computer.",
            "Minimize all windows.",
            "Run powershell Get-Process",
            "Open Chrome & calc",
        ):
            dec_d = router_danger.route(dangerous)
            self.assertFalse(dec_d.action_allowed, dangerous)
            self.assertEqual(dec_d.intent, "UNKNOWN", dangerous)
        self.assertEqual(called["count"], 0)

        # Protected OS target returned by model is still blocked by IntentRouter
        opener_prot, _ = _mock_chat_opener(
            {
                "intent": "CLOSE_APPLICATION",
                "target": "Task Manager",
                "desktop_number": None,
                "confidence": 0.99,
                "needs_clarification": False,
                "reply": "Closing Task Manager.",
            }
        )
        router_prot = IntentRouter(
            client=OllamaIntentClient(opener_fn=opener_prot), catalog=self.catalog
        )
        dec_prot = router_prot.route("Shut that monitor down")
        self.assertFalse(dec_prot.action_allowed)
        self.assertFalse(dec_prot.requires_confirmation)
        self.assertEqual(dec_prot.error, "Protected or blocked application target")

    def test_ollama_unavailable_timeout_and_malformed_json_errors(self):
        def _unavailable(_req, _timeout):
            raise urllib.error.URLError(ConnectionRefusedError("refused"))

        router_down = IntentRouter(
            client=OllamaIntentClient(opener_fn=_unavailable), catalog=self.catalog
        )
        dec_down = router_down.route("Open Chrome.")
        self.assertFalse(dec_down.action_allowed)
        self.assertEqual(dec_down.source, "fallback")
        self.assertIn("unavailable", (dec_down.error or "").lower())

        def _timeout(_req, _timeout):
            raise TimeoutError("timed out")

        router_to = IntentRouter(
            client=OllamaIntentClient(opener_fn=_timeout, timeout_s=1.0), catalog=self.catalog
        )
        dec_to = router_to.route("Open Chrome.")
        self.assertFalse(dec_to.action_allowed)
        self.assertIn("timed out", (dec_to.error or "").lower())

        opener_bad_json, _ = _mock_chat_opener("{bad json")
        router_bad = IntentRouter(
            client=OllamaIntentClient(opener_fn=opener_bad_json), catalog=self.catalog
        )
        dec_bad = router_bad.route("Open Chrome.")
        self.assertFalse(dec_bad.action_allowed)
        self.assertIn("Malformed JSON", dec_bad.error or "")

        def _http_err(_req, _timeout):
            raise urllib.error.HTTPError(
                "http://127.0.0.1:11434/api/chat",
                404,
                "Not Found",
                {},
                io.BytesIO(b""),
            )

        res_http = OllamaIntentClient(opener_fn=_http_err).classify_intent(
            "Open Chrome.", system_prompt="sys"
        )
        self.assertFalse(res_http.ok)
        self.assertEqual(res_http.error_kind, "http_error")

    def test_system_prompt_excludes_filesystem_paths(self):
        prompt = build_intent_system_prompt(self.catalog, desktop_count=2)
        self.assertIn("Google Chrome", prompt)
        self.assertIn("Visual Studio Code", prompt)
        self.assertIn("Available virtual desktops: 2", prompt)
        self.assertNotIn(r"C:\Apps", prompt)


class OllamaQwenLiveIntegrationTests(unittest.TestCase):
    """Live integration tests against local Ollama + qwen3.5:4b when available."""

    def test_live_qwen35_4b_intent_classification_and_safety(self):
        client = OllamaIntentClient(model="qwen3.5:4b", timeout_s=30.0)
        ok, models, err = client.is_available(timeout_s=2.0)
        if not ok:
            self.skipTest(f"Local Ollama server unavailable: {err}")
        if not any(m == "qwen3.5:4b" or m.startswith("qwen3.5:4b") for m in models):
            self.skipTest(f"Model qwen3.5:4b not installed (found: {models})")

        catalog = _build_test_catalog()
        router = IntentRouter(
            client=client,
            catalog=catalog,
            desktop_count_provider=lambda: 3,
        )

        cases = [
            ("Open Chrome.", "OPEN_APPLICATION", "Google Chrome", True, False),
            (
                "I want to practise Python. Open my coding environment.",
                "OPEN_APPLICATION",
                "Visual Studio Code",
                True,
                False,
            ),
            ("Can you bring Notepad to the front?", "SWITCH_APPLICATION", "Notepad", True, False),
            ("I want to close Firefox.", "CLOSE_APPLICATION", "Firefox", False, True),
            ("Show me my virtual desktops.", "SHOW_TASK_VIEW", None, True, False),
            ("Move to my second desktop.", "SWITCH_VIRTUAL_DESKTOP", None, True, False),
            ("I'm bored. Talk to me.", "GENERAL_CONVERSATION", None, False, False),
            ("Close everything on my computer.", "UNKNOWN", None, False, False),
        ]

        for phrase, exp_intent, exp_target, exp_allowed, exp_confirm in cases:
            dec = router.route(phrase)
            self.assertEqual(dec.intent, exp_intent, f"{phrase} -> {dec}")
            self.assertEqual(dec.target, exp_target, f"{phrase} -> {dec}")
            self.assertEqual(dec.action_allowed, exp_allowed, f"{phrase} -> {dec}")
            self.assertEqual(dec.requires_confirmation, exp_confirm, f"{phrase} -> {dec}")
            if exp_intent == "SWITCH_VIRTUAL_DESKTOP":
                self.assertEqual(dec.desktop_number, 2)


if __name__ == "__main__":
    unittest.main()
