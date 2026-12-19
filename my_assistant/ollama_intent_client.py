"""Local-only HTTP client for Ollama structured JSON intent classification."""

from dataclasses import dataclass
import json
import threading
import time
from typing import Any, Callable, Literal, Sequence
import urllib.error
from urllib.parse import urlparse
import urllib.request

from intent_schemas import (
    INTENT_JSON_SCHEMA,
    IntentPrediction,
    parse_and_validate_intent_payload,
)


DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen3.5:4b"
DEFAULT_OLLAMA_TIMEOUT_S = 25.0
DEFAULT_NUM_CTX = 2048
DEFAULT_NUM_PREDICT = 160
DEFAULT_KEEP_ALIVE = "10m"

_ALLOWED_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

OllamaErrorKind = Literal[
    "none",
    "unavailable",
    "timeout",
    "http_error",
    "invalid_json",
    "invalid_schema",
    "model_error",
]


@dataclass(frozen=True)
class OllamaClientResult:
    """Result of a local Ollama structured intent classification call."""

    ok: bool
    prediction: IntentPrediction | None = None
    raw_text: str | None = None
    error: str | None = None
    error_kind: OllamaErrorKind = "none"
    latency_ms: float = 0.0


def _validate_local_ollama_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme != "http" or (parsed.hostname or "").lower() not in _ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing non-local Ollama URL '{base_url}'. Only local loopback HTTP endpoints are allowed."
        )
    return cleaned


class OllamaIntentClient:
    """Communicates exclusively with a local Ollama server over HTTP JSON."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        model: str = DEFAULT_OLLAMA_MODEL,
        timeout_s: float = DEFAULT_OLLAMA_TIMEOUT_S,
        num_ctx: int = DEFAULT_NUM_CTX,
        num_predict: int = DEFAULT_NUM_PREDICT,
        keep_alive: str = DEFAULT_KEEP_ALIVE,
        cooldown_s: float = 15.0,
        opener_fn: Callable[[urllib.request.Request, float], Any] | None = None,
    ):
        self.base_url = _validate_local_ollama_url(base_url)
        self.model = model
        self.timeout_s = max(0.5, float(timeout_s))
        self.num_ctx = int(num_ctx)
        self.num_predict = int(num_predict)
        self.keep_alive = keep_alive
        self.cooldown_s = max(0.0, float(cooldown_s))
        self._request_lock = threading.Lock()
        self._cooldown_until = 0.0
        self._opener = opener_fn or (
            lambda req, timeout: urllib.request.urlopen(req, timeout=timeout)
        )

    def is_available(self, *, timeout_s: float = 2.0) -> tuple[bool, list[str], str | None]:
        """Check whether the local Ollama server is reachable and list installed models."""
        req = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
        try:
            with self._opener(req, timeout_s) as resp:
                body = resp.read().decode("utf-8")
            data = json.loads(body)
            models = [
                str(m.get("name", ""))
                for m in data.get("models", [])
                if isinstance(m, dict) and m.get("name")
            ]
            return True, models, None
        except TimeoutError as exc:
            return False, [], f"Ollama health check timed out: {exc}"
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            return False, [], f"Ollama unavailable: {exc}"

    def reset_cooldown(self) -> None:
        """Clear any active error cooldown (e.g., after background Ollama startup succeeds)."""
        self._cooldown_until = 0.0

    def query_structured_json(
        self,
        utterance: str,
        *,
        system_prompt: str,
        json_schema: dict[str, Any],
        model: str | None = None,
        timeout_s: float | None = None,
    ) -> OllamaClientResult:
        """Request an arbitrary validated JSON payload string in `raw_text` from local Ollama."""
        cleaned_utterance = utterance.strip()
        if not cleaned_utterance:
            return OllamaClientResult(
                ok=False,
                error="Empty utterance",
                error_kind="invalid_schema",
            )

        if self.cooldown_s > 0.0 and time.monotonic() < self._cooldown_until:
            return OllamaClientResult(
                ok=False,
                error="Ollama in cooldown after recent connection/timeout failure",
                error_kind="unavailable",
            )

        if not self._request_lock.acquire(blocking=False):
            return OllamaClientResult(
                ok=False,
                error="Another Ollama intent request is already in progress",
                error_kind="unavailable",
            )

        try:
            content, err_res, latency_ms = self._post_chat_locked(
                cleaned_utterance,
                system_prompt=system_prompt,
                json_schema=json_schema,
                model=model,
                timeout_s=timeout_s,
            )
            if err_res is not None:
                return err_res
            self._cooldown_until = 0.0
            return OllamaClientResult(ok=True, raw_text=content, latency_ms=latency_ms)
        finally:
            self._request_lock.release()

    def classify_intent(
        self,
        utterance: str,
        *,
        system_prompt: str,
        history_messages: Sequence[dict[str, str]] | None = None,
        model: str | None = None,
        timeout_s: float | None = None,
    ) -> OllamaClientResult:
        """Request a deterministic temperature=0 structured JSON intent from local Ollama."""
        cleaned_utterance = utterance.strip()
        if not cleaned_utterance:
            return OllamaClientResult(
                ok=False,
                error="Empty utterance",
                error_kind="invalid_schema",
            )

        if self.cooldown_s > 0.0 and time.monotonic() < self._cooldown_until:
            return OllamaClientResult(
                ok=False,
                error="Ollama in cooldown after recent connection/timeout failure",
                error_kind="unavailable",
            )

        if not self._request_lock.acquire(blocking=False):
            return OllamaClientResult(
                ok=False,
                error="Another Ollama intent request is already in progress",
                error_kind="unavailable",
            )

        try:
            return self._classify_intent_locked(
                cleaned_utterance,
                system_prompt=system_prompt,
                history_messages=history_messages,
                model=model,
                timeout_s=timeout_s,
            )
        finally:
            self._request_lock.release()

    def _classify_intent_locked(
        self,
        cleaned_utterance: str,
        *,
        system_prompt: str,
        history_messages: Sequence[dict[str, str]] | None = None,
        model: str | None = None,
        timeout_s: float | None = None,
    ) -> OllamaClientResult:
        content, err_res, latency_ms = self._post_chat_locked(
            cleaned_utterance,
            system_prompt=system_prompt,
            json_schema=INTENT_JSON_SCHEMA,
            history_messages=history_messages,
            model=model,
            timeout_s=timeout_s,
        )
        if err_res is not None:
            return err_res
        assert content is not None

        prediction, schema_err = parse_and_validate_intent_payload(content)
        if prediction is None:
            kind: OllamaErrorKind = (
                "invalid_json"
                if schema_err and schema_err.startswith("Malformed JSON")
                else "invalid_schema"
            )
            return OllamaClientResult(
                ok=False,
                raw_text=content,
                error=schema_err,
                error_kind=kind,
                latency_ms=latency_ms,
            )

        self._cooldown_until = 0.0
        return OllamaClientResult(
            ok=True,
            prediction=prediction,
            raw_text=content,
            latency_ms=latency_ms,
        )

    def _post_chat_locked(
        self,
        cleaned_utterance: str,
        *,
        system_prompt: str,
        json_schema: dict[str, Any],
        history_messages: Sequence[dict[str, str]] | None = None,
        model: str | None = None,
        timeout_s: float | None = None,
    ) -> tuple[str | None, OllamaClientResult | None, float]:
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if history_messages:
            for item in history_messages:
                if (
                    isinstance(item, dict)
                    and item.get("role") in ("user", "assistant")
                    and isinstance(item.get("content"), str)
                    and item["content"].strip()
                ):
                    messages.append({"role": item["role"], "content": item["content"].strip()})
        messages.append({"role": "user", "content": cleaned_utterance})

        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "format": json_schema,
            "options": {
                "temperature": 0.0,
                "num_predict": self.num_predict,
                "num_ctx": self.num_ctx,
            },
            "keep_alive": self.keep_alive,
        }

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        effective_timeout = self.timeout_s if timeout_s is None else max(0.5, float(timeout_s))
        t0 = time.perf_counter()

        try:
            with self._opener(req, effective_timeout) as resp:
                raw_body = resp.read().decode("utf-8")
        except TimeoutError as exc:
            if self.cooldown_s > 0.0:
                self._cooldown_until = time.monotonic() + self.cooldown_s
            return (
                None,
                OllamaClientResult(
                    ok=False,
                    error=f"Ollama request timed out after {effective_timeout:.1f}s: {exc}",
                    error_kind="timeout",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                ),
                (time.perf_counter() - t0) * 1000.0,
            )
        except urllib.error.HTTPError as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return (
                None,
                OllamaClientResult(
                    ok=False,
                    error=f"Ollama HTTP {exc.code}: {exc.reason}",
                    error_kind="http_error",
                    latency_ms=latency_ms,
                ),
                latency_ms,
            )
        except urllib.error.URLError as exc:
            reason = getattr(exc, "reason", exc)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if self.cooldown_s > 0.0:
                self._cooldown_until = time.monotonic() + self.cooldown_s
            if isinstance(reason, TimeoutError):
                return (
                    None,
                    OllamaClientResult(
                        ok=False,
                        error=f"Ollama request timed out: {reason}",
                        error_kind="timeout",
                        latency_ms=latency_ms,
                    ),
                    latency_ms,
                )
            return (
                None,
                OllamaClientResult(
                    ok=False,
                    error=f"Ollama server unavailable: {reason}",
                    error_kind="unavailable",
                    latency_ms=latency_ms,
                ),
                latency_ms,
            )
        except OSError as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if self.cooldown_s > 0.0:
                self._cooldown_until = time.monotonic() + self.cooldown_s
            return (
                None,
                OllamaClientResult(
                    ok=False,
                    error=f"Ollama connection error: {exc}",
                    error_kind="unavailable",
                    latency_ms=latency_ms,
                ),
                latency_ms,
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0

        try:
            envelope = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            return (
                None,
                OllamaClientResult(
                    ok=False,
                    raw_text=raw_body,
                    error=f"Invalid JSON envelope from Ollama: {exc}",
                    error_kind="invalid_json",
                    latency_ms=latency_ms,
                ),
                latency_ms,
            )

        if not isinstance(envelope, dict):
            return (
                None,
                OllamaClientResult(
                    ok=False,
                    raw_text=raw_body,
                    error="Ollama response envelope must be a JSON object",
                    error_kind="invalid_json",
                    latency_ms=latency_ms,
                ),
                latency_ms,
            )

        if envelope.get("error"):
            return (
                None,
                OllamaClientResult(
                    ok=False,
                    raw_text=raw_body,
                    error=f"Ollama model error: {envelope['error']}",
                    error_kind="model_error",
                    latency_ms=latency_ms,
                ),
                latency_ms,
            )

        message_obj = envelope.get("message")
        content = message_obj.get("content") if isinstance(message_obj, dict) else None
        if not isinstance(content, str) or not content.strip():
            return (
                None,
                OllamaClientResult(
                    ok=False,
                    raw_text=raw_body,
                    error="Missing message.content in Ollama response",
                    error_kind="invalid_schema",
                    latency_ms=latency_ms,
                ),
                latency_ms,
            )

        return content, None, latency_ms
