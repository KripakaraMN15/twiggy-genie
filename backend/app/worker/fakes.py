"""Deterministic fake provider and tool executor for M4.3 testing and development."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from app.worker.interfaces import (
    AmbiguousToolOutcomeError,
    ProviderError,
    ProviderFinalResponse,
    ProviderPlan,
    ToolCallPlan,
    ToolExecutionError,
    ToolExecutionRecord,
    ToolExecutionResult,
    TurnContext,
)


@dataclass
class FakeTurnProvider:
    """Predictable in-memory provider with configurable failures and hooks."""

    planned_calls: tuple[ToolCallPlan, ...] = ()
    assistant_text: str = "Here is the update for your request."
    message_deltas: tuple[str, ...] = ()
    provider_response_id: str | None = "fake-resp-1"
    round_plans: tuple[ProviderPlan, ...] | None = None
    round_errors: dict[int, ProviderError] = field(default_factory=dict)
    plan_error: ProviderError | None = None
    finalize_error: ProviderError | None = None
    plan_hook: Callable[[TurnContext], None] | None = None
    finalize_hook: Callable[[TurnContext, Sequence[tuple[str, dict[str, Any]]]], None] | None = None
    plan_call_count: int = 0
    finalize_call_count: int = 0
    round_call_count: int = 0
    received_histories: list[tuple[ToolExecutionRecord, ...]] = field(default_factory=list)

    def next_step(
        self,
        context: TurnContext,
        tool_history: Sequence[ToolExecutionRecord],
        *,
        step_offset: int = 0,
    ) -> ProviderPlan:
        del step_offset
        round_index = self.round_call_count
        self.round_call_count += 1
        self.received_histories.append(tuple(tool_history))
        if round_index in self.round_errors:
            raise self.round_errors[round_index]
        if self.round_plans is not None:
            if round_index < len(self.round_plans):
                return self.round_plans[round_index]
            return ProviderPlan(
                tool_calls=(),
                assistant_text=self.assistant_text,
                message_deltas=self.message_deltas,
                provider_response_id=self.provider_response_id,
            )
        if not tool_history:
            return self.plan_turn(context)
        final = self.finalize_turn(
            context,
            [(r.tool_name, r.result_payload) for r in tool_history],
        )
        return ProviderPlan(
            tool_calls=(),
            assistant_text=final.assistant_text,
            message_deltas=final.message_deltas,
            provider_response_id=final.provider_response_id,
        )

    def plan_turn(self, context: TurnContext) -> ProviderPlan:
        self.plan_call_count += 1
        if self.plan_hook is not None:
            self.plan_hook(context)
        if self.plan_error is not None:
            raise self.plan_error
        if not self.planned_calls:
            return ProviderPlan(
                tool_calls=(),
                assistant_text=self.assistant_text,
                message_deltas=self.message_deltas,
                provider_response_id=self.provider_response_id,
            )
        return ProviderPlan(
            tool_calls=self.planned_calls,
            provider_response_id=self.provider_response_id,
        )

    def finalize_turn(
        self,
        context: TurnContext,
        tool_results: Sequence[tuple[str, dict[str, Any]]],
    ) -> ProviderFinalResponse:
        self.finalize_call_count += 1
        if self.finalize_hook is not None:
            self.finalize_hook(context, tool_results)
        if self.finalize_error is not None:
            raise self.finalize_error
        return ProviderFinalResponse(
            assistant_text=self.assistant_text,
            message_deltas=self.message_deltas,
            provider_response_id=self.provider_response_id,
        )


@dataclass
class FakeToolExecutor:
    """Predictable in-memory tool executor with invocation counting and failure injection."""

    results: dict[str, ToolExecutionResult] = field(default_factory=dict)
    errors: dict[str, ToolExecutionError | AmbiguousToolOutcomeError] = field(default_factory=dict)
    hooks: dict[str, Callable[[UUID, str, Mapping[str, Any]], None]] = field(default_factory=dict)
    invocation_counts: dict[str, int] = field(default_factory=dict)
    invocations: list[tuple[UUID, str, dict[str, Any]]] = field(default_factory=list)

    def execute(
        self,
        *,
        tool_call_id: UUID,
        tool_name: str,
        arguments: Mapping[str, Any],
        user_id: UUID | None = None,
    ) -> ToolExecutionResult:
        del user_id
        self.invocation_counts[tool_name] = self.invocation_counts.get(tool_name, 0) + 1
        self.invocations.append((tool_call_id, tool_name, dict(arguments)))

        hook = self.hooks.get(tool_name)
        if hook is not None:
            hook(tool_call_id, tool_name, arguments)

        error = self.errors.get(tool_name)
        if error is not None:
            raise error

        if tool_name in self.results:
            return self.results[tool_name]

        return ToolExecutionResult(
            summary=f"Completed {tool_name}.",
            result_payload={"tool_name": tool_name, "ok": True},
        )
