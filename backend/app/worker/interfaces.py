"""Protocols, hashing, and sanitization helpers for the M4.3 turn worker."""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Protocol
from uuid import UUID

from app.models.enums import ToolSideEffectClass

_MAX_ERROR_CODE_LENGTH = 100
_MAX_ERROR_DETAIL_LENGTH = 1000
_SAFE_CODE_RE = re.compile(r"[^a-z0-9_]+")

# Canonical classification for the known Twiggy Genie commerce tools.
TOOL_SIDE_EFFECT_CLASSES: dict[str, ToolSideEffectClass] = {
    "search_restaurants": ToolSideEffectClass.READ_ONLY,
    "get_menu": ToolSideEffectClass.READ_ONLY,
    "view_cart": ToolSideEffectClass.READ_ONLY,
    "track_order": ToolSideEffectClass.READ_ONLY,
    "add_to_cart": ToolSideEffectClass.MUTATING,
    "cancel_order": ToolSideEffectClass.MUTATING,
    "preview_order": ToolSideEffectClass.READ_ONLY,
    "place_order": ToolSideEffectClass.IRREVERSIBLE,
}


def classify_tool_side_effect(tool_name: str) -> ToolSideEffectClass:
    """Default unknown tools to IRREVERSIBLE so they are never blindly retried."""
    return TOOL_SIDE_EFFECT_CLASSES.get(tool_name, ToolSideEffectClass.IRREVERSIBLE)


def canonical_json(value: Any) -> str:
    """Serialize JSON deterministically for hashing."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def compute_arguments_hash(arguments: Mapping[str, Any]) -> str:
    """Return the lowercase SHA-256 hex digest of canonical JSON tool arguments."""
    return hashlib.sha256(canonical_json(dict(arguments)).encode("utf-8")).hexdigest()


def build_step_key(step_index: int, tool_name: str, arguments_hash: str) -> str:
    """Return a deterministic logical step key within a conversation turn."""
    key = f"{step_index}:{tool_name}:{arguments_hash[:16]}"
    return key[:128]


def sanitize_error_code(raw: str | None, fallback: str = "internal_error") -> str:
    if not raw:
        return fallback
    cleaned = _SAFE_CODE_RE.sub("_", raw.strip().lower()).strip("_")
    if not cleaned:
        return fallback
    return cleaned[:_MAX_ERROR_CODE_LENGTH]


def sanitize_error_detail(raw: str | None, fallback: str = "Turn processing failed.") -> str:
    """Normalize and truncate user-safe failure text without exposing stack traces."""
    if not raw:
        return fallback
    first_line = raw.strip().splitlines()[0].strip() if raw.strip() else ""
    if not first_line:
        return fallback
    return first_line[:_MAX_ERROR_DETAIL_LENGTH]


class ProviderError(RuntimeError):
    """Raised when the turn provider fails to produce a valid plan or response."""

    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = sanitize_error_code(code, "provider_error")
        self.message = sanitize_error_detail(message, "Assistant provider failed.")
        self.retryable = retryable


class ToolExecutionError(RuntimeError):
    """Definitive tool failure where the tool did not leave an ambiguous side effect."""

    def __init__(self, code: str, summary: str) -> None:
        super().__init__(summary)
        self.code = sanitize_error_code(code, "tool_failed")
        self.summary = sanitize_error_detail(summary, "Tool execution failed.")


class AmbiguousToolOutcomeError(RuntimeError):
    """Raised when a tool call times out or disconnects with an unknown outcome."""

    def __init__(self, code: str = "tool_timeout", summary: str = "Tool outcome is unknown.") -> None:
        super().__init__(summary)
        self.code = sanitize_error_code(code, "tool_timeout")
        self.summary = sanitize_error_detail(summary, "Tool outcome is unknown.")


@dataclass(frozen=True)
class ToolCallPlan:
    step_index: int
    tool_name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    side_effect_class: ToolSideEffectClass | None = None
    call_id: str | None = None

    @property
    def resolved_side_effect_class(self) -> ToolSideEffectClass:
        return (
            self.side_effect_class
            if self.side_effect_class is not None
            else classify_tool_side_effect(self.tool_name)
        )

    @property
    def arguments_hash(self) -> str:
        return compute_arguments_hash(self.arguments)

    @property
    def step_key(self) -> str:
        return build_step_key(self.step_index, self.tool_name, self.arguments_hash)


@dataclass(frozen=True)
class CartUpdateInfo:
    cart_id: UUID | None
    item_count: int
    subtotal: Decimal


@dataclass(frozen=True)
class ToolExecutionRecord:
    """Completed tool invocation passed back to the provider across agent rounds."""

    call_id: str
    tool_name: str
    arguments: dict[str, Any]
    result_payload: dict[str, Any]
    is_error: bool = False
    error_code: str | None = None


@dataclass(frozen=True)
class ToolExecutionResult:
    summary: str
    result_payload: dict[str, Any]
    cart_update: CartUpdateInfo | None = None
    model_facing_payload: dict[str, Any] | None = None


@dataclass(frozen=True)
class TurnContext:
    conversation_id: UUID
    turn_id: UUID
    user_id: UUID
    user_message_content: str
    cached_tool_results: Mapping[str, dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class ProviderPlan:
    tool_calls: tuple[ToolCallPlan, ...] = ()
    assistant_text: str | None = None
    message_deltas: tuple[str, ...] = ()
    provider_response_id: str | None = None


@dataclass(frozen=True)
class ProviderFinalResponse:
    assistant_text: str
    message_deltas: tuple[str, ...] = ()
    provider_response_id: str | None = None


class TurnProvider(Protocol):
    def next_step(
        self,
        context: TurnContext,
        tool_history: Sequence[ToolExecutionRecord],
        *,
        step_offset: int = 0,
    ) -> ProviderPlan:
        """Return the next model step (tool calls or final text) for one agent round.

        Providers that implement this method drive the multi-round loop: the worker
        replays every durable tool result back to the model until the model answers
        without requesting tools or ``WORKER_MAX_AGENT_ITERATIONS`` is reached.
        """
        ...

    def plan_turn(self, context: TurnContext) -> ProviderPlan:
        """Return the tool-call plan (or direct response) for a claimed turn."""
        ...

    def finalize_turn(
        self,
        context: TurnContext,
        tool_results: Sequence[tuple[str, dict[str, Any]]],
    ) -> ProviderFinalResponse:
        """Generate the final assistant message from completed durable tool results."""
        ...


class ToolExecutor(Protocol):
    def execute(
        self,
        *,
        tool_call_id: UUID,
        tool_name: str,
        arguments: Mapping[str, Any],
        user_id: UUID | None = None,
    ) -> ToolExecutionResult:
        """Execute one tool call outside any database transaction."""
        ...
