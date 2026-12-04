"""Structured intent types, JSON schema, and deterministic payload validation."""

from dataclasses import dataclass
import json
from typing import Any, Literal


IntentType = Literal[
    "OPEN_APPLICATION",
    "CLOSE_APPLICATION",
    "MINIMIZE_WINDOW",
    "MAXIMIZE_WINDOW",
    "RESTORE_WINDOW",
    "SWITCH_APPLICATION",
    "SHOW_TASK_VIEW",
    "SWITCH_VIRTUAL_DESKTOP",
    "NEXT_VIRTUAL_DESKTOP",
    "PREVIOUS_VIRTUAL_DESKTOP",
    "GENERAL_CONVERSATION",
    "UNKNOWN",
]

ALLOWED_INTENTS: tuple[IntentType, ...] = (
    "OPEN_APPLICATION",
    "CLOSE_APPLICATION",
    "MINIMIZE_WINDOW",
    "MAXIMIZE_WINDOW",
    "RESTORE_WINDOW",
    "SWITCH_APPLICATION",
    "SHOW_TASK_VIEW",
    "SWITCH_VIRTUAL_DESKTOP",
    "NEXT_VIRTUAL_DESKTOP",
    "PREVIOUS_VIRTUAL_DESKTOP",
    "GENERAL_CONVERSATION",
    "UNKNOWN",
)
ALLOWED_INTENT_SET: frozenset[str] = frozenset(ALLOWED_INTENTS)

APP_TARGET_INTENTS: frozenset[str] = frozenset(
    {
        "OPEN_APPLICATION",
        "CLOSE_APPLICATION",
        "MINIMIZE_WINDOW",
        "MAXIMIZE_WINDOW",
        "RESTORE_WINDOW",
        "SWITCH_APPLICATION",
    }
)

WINDOW_CONTROL_INTENTS: frozenset[str] = frozenset(
    {
        "CLOSE_APPLICATION",
        "MINIMIZE_WINDOW",
        "MAXIMIZE_WINDOW",
        "RESTORE_WINDOW",
        "SWITCH_APPLICATION",
    }
)

DESTRUCTIVE_OR_SENSITIVE_INTENTS: frozenset[str] = frozenset({"CLOSE_APPLICATION"})

VIRTUAL_DESKTOP_INTENTS: frozenset[str] = frozenset(
    {
        "SHOW_TASK_VIEW",
        "SWITCH_VIRTUAL_DESKTOP",
        "NEXT_VIRTUAL_DESKTOP",
        "PREVIOUS_VIRTUAL_DESKTOP",
    }
)

NON_ACTION_INTENTS: frozenset[str] = frozenset({"GENERAL_CONVERSATION", "UNKNOWN"})

REQUIRED_INTENT_FIELDS: tuple[str, ...] = (
    "intent",
    "target",
    "desktop_number",
    "confidence",
    "needs_clarification",
    "reply",
)

INTENT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": list(REQUIRED_INTENT_FIELDS),
    "properties": {
        "intent": {
            "type": "string",
            "enum": list(ALLOWED_INTENTS),
        },
        "target": {"type": ["string", "null"]},
        "desktop_number": {"type": ["integer", "null"], "minimum": 1},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "needs_clarification": {"type": "boolean"},
        "reply": {"type": "string"},
    },
}


@dataclass(frozen=True)
class IntentPrediction:
    """Validated structured prediction returned by an intent classifier."""

    intent: IntentType
    target: str | None
    desktop_number: int | None
    confidence: float
    needs_clarification: bool
    reply: str


@dataclass(frozen=True)
class IntentRoutingDecision:
    """Safety-validated routing decision ready for a future execution layer."""

    original_text: str
    intent: IntentType
    target: str | None
    desktop_number: int | None
    confidence: float
    action_allowed: bool
    requires_confirmation: bool
    needs_clarification: bool
    message: str
    source: Literal["ollama", "fallback"]
    error: str | None = None
    catalog_candidates: tuple[str, ...] = ()
    raw_json: str | None = None
    latency_ms: float = 0.0


def parse_and_validate_intent_payload(
    raw_payload: str | dict[str, Any],
) -> tuple[IntentPrediction | None, str | None]:
    """Parse and strictly validate a JSON string or dict against INTENT_JSON_SCHEMA."""
    if isinstance(raw_payload, str):
        stripped = raw_payload.strip()
        if not stripped:
            return None, "Empty JSON response from model"
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return None, f"Malformed JSON: {exc}"
    elif isinstance(raw_payload, dict):
        data = raw_payload
    else:
        return None, f"Unsupported payload type: {type(raw_payload).__name__}"

    if not isinstance(data, dict):
        return None, "Intent payload must be a JSON object"

    missing = [field for field in REQUIRED_INTENT_FIELDS if field not in data]
    if missing:
        return None, f"Missing required fields: {', '.join(missing)}"

    extra = [key for key in data if key not in REQUIRED_INTENT_FIELDS]
    if extra:
        return None, f"Unexpected fields in intent payload: {', '.join(extra)}"

    intent_val = data["intent"]
    if not isinstance(intent_val, str) or intent_val not in ALLOWED_INTENT_SET:
        return None, f"Unsupported or unknown intent: {intent_val!r}"

    target_val = data["target"]
    if target_val is not None:
        if not isinstance(target_val, str):
            return None, "Field 'target' must be a string or null"
        target_val = target_val.strip() or None

    desktop_val = data["desktop_number"]
    if desktop_val is not None:
        if isinstance(desktop_val, bool) or not isinstance(desktop_val, int):
            return None, "Field 'desktop_number' must be an integer or null"
        if desktop_val < 1:
            return None, f"Field 'desktop_number' must be >= 1 (got {desktop_val})"

    conf_val = data["confidence"]
    if isinstance(conf_val, bool) or not isinstance(conf_val, (int, float)):
        return None, "Field 'confidence' must be a number"
    conf_float = float(conf_val)
    if not (0.0 <= conf_float <= 1.0):
        return None, f"Field 'confidence' must be between 0.0 and 1.0 (got {conf_float})"

    clarify_val = data["needs_clarification"]
    if not isinstance(clarify_val, bool):
        return None, "Field 'needs_clarification' must be a boolean"

    reply_val = data["reply"]
    if not isinstance(reply_val, str):
        return None, "Field 'reply' must be a string"

    return (
        IntentPrediction(
            intent=intent_val,  # type: ignore[arg-type]
            target=target_val,
            desktop_number=desktop_val,
            confidence=conf_float,
            needs_clarification=clarify_val,
            reply=reply_val.strip(),
        ),
        None,
    )
