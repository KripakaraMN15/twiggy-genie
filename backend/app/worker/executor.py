"""Turn execution orchestrator keeping DB transactions strictly short-lived."""

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models.enums import ToolCallStatus, ToolSideEffectClass
from app.services.conversation_notifications import publish_notifications
from app.services.conversations import pop_committed_event_notifications
from app.services.order_approvals import (
    ApprovalPreviewInvalidError,
    PendingApprovalRequest,
    build_pending_approval_request,
)
from app.worker.config import WorkerConfig
from app.worker.interfaces import (
    AmbiguousToolOutcomeError,
    ProviderError,
    ProviderPlan,
    ToolCallPlan,
    ToolExecutionError,
    ToolExecutionRecord,
    ToolExecutor,
    TurnContext,
    TurnProvider,
    sanitize_error_code,
    sanitize_error_detail,
)
from app.worker.service import (
    ClaimedTurn,
    LeaseLostError,
    ToolCallDecision,
    UncertainToolOutcomeError,
    UNKNOWN_CART_MESSAGE,
    UNKNOWN_ORDER_MESSAGE,
    append_message_delta,
    begin_tool_call,
    claim_next_queued_turn,
    complete_turn_atomically,
    fail_turn_atomically,
    load_cached_tool_results,
    record_tool_result,
    recover_stale_turns,
    renew_turn_lease,
)
from app.worker.untrusted_data import safe_model_tool_result

_MAX_COMPLETION_COMMIT_ATTEMPTS = 2

# Deterministic terminal response used when a high-value preview created a
# pending approval. The turn must stop before the model can call place_order.
HIGH_VALUE_CONFIRMATION_MESSAGE = (
    "This order total is above ₹2,000 and needs your confirmation in the app "
    "before it can be placed. Please confirm it, then let me know to continue."
)


@dataclass(frozen=True)
class _ToolStep:
    """Outcome of one ledger-fenced tool call inside a turn.

    ``result`` carries the durable record to feed back to the model (or to the
    single-round finalizer); ``turn_failed`` and ``aborted`` end the turn, and
    ``confirmation_required`` stops the turn because the user must confirm a
    high-value order before any further tool can be executed.
    """

    kind: Literal["result", "turn_failed", "aborted", "confirmation_required"]
    record: ToolExecutionRecord | None = None


def _unknown_outcome_messages(side_effect_class: ToolSideEffectClass) -> tuple[str, str]:
    if side_effect_class is ToolSideEffectClass.IRREVERSIBLE:
        return "order_outcome_unknown", UNKNOWN_ORDER_MESSAGE
    return "tool_outcome_unknown", UNKNOWN_CART_MESSAGE


def _history_record(
    *,
    call_id: str,
    tool_plan: ToolCallPlan,
    result_payload: dict[str, Any],
    model_facing_payload: dict[str, Any] | None = None,
    is_error: bool = False,
    error_code: str | None = None,
) -> ToolExecutionRecord:
    model_payload = safe_model_tool_result(
        tool_plan.tool_name,
        result_payload if is_error else (
            model_facing_payload if model_facing_payload is not None else result_payload
        ),
        trusted_worker_error=is_error,
    )
    return ToolExecutionRecord(
        call_id=call_id,
        tool_name=tool_plan.tool_name,
        arguments=dict(tool_plan.arguments),
        result_payload=model_payload,
        is_error=is_error,
        error_code=error_code,
    )


class _LeaseHeartbeat:
    """Background lease-renewal thread using independent DB sessions."""

    def __init__(
        self,
        *,
        session_factory: Callable[[], Session],
        claimed: ClaimedTurn,
        lease_ttl_seconds: float,
        interval_seconds: float,
    ) -> None:
        self._session_factory = session_factory
        self._claimed = claimed
        self._lease_ttl_seconds = lease_ttl_seconds
        self._interval_seconds = interval_seconds
        self._stop_event = threading.Event()
        self.lease_lost = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name=f"turn-heartbeat-{claimed.turn_id}",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=max(2.0, self._interval_seconds + 1.0))

    def _run(self) -> None:
        while not self._stop_event.wait(self._interval_seconds):
            session = self._session_factory()
            try:
                ok = renew_turn_lease(
                    session,
                    conversation_id=self._claimed.conversation_id,
                    turn_id=self._claimed.turn_id,
                    lease_token=self._claimed.lease_token,
                    lease_ttl_seconds=self._lease_ttl_seconds,
                )
                if not ok:
                    session.rollback()
                    self.lease_lost.set()
                    return
                session.commit()
            except Exception:
                session.rollback()
                self.lease_lost.set()
                return
            finally:
                session.close()


class TurnExecutionService:
    """Executes queued conversation turns using injected provider and tool executor."""

    def __init__(
        self,
        *,
        session_factory: Callable[[], Session],
        config: WorkerConfig,
        provider: TurnProvider,
        tool_executor: ToolExecutor,
    ) -> None:
        self._session_factory = session_factory
        self._config = config
        self._provider = provider
        self._tool_executor = tool_executor

    def recover_stale(self):
        session = self._session_factory()
        try:
            summary = recover_stale_turns(session, max_attempts=self._config.max_attempts)
            session.commit()
            publish_notifications(pop_committed_event_notifications(session))
            return summary
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def process_next_turn(self, *, conversation_id: UUID | None = None) -> bool:
        """Claim and execute one QUEUED turn. Returns True if a turn was claimed."""
        claimed = self._claim_one(conversation_id=conversation_id)
        if claimed is None:
            return False
        self.execute_claimed_turn(claimed)
        return True

    def _claim_one(self, *, conversation_id: UUID | None = None) -> ClaimedTurn | None:
        session = self._session_factory()
        try:
            claimed = claim_next_queued_turn(
                session,
                config=self._config,
                conversation_id=conversation_id,
            )
            session.commit()
            publish_notifications(pop_committed_event_notifications(session))
            return claimed
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def _load_cached(self, turn_id: UUID) -> dict[str, dict[str, Any]]:
        with self._session_factory() as session:
            return load_cached_tool_results(session, turn_id=turn_id)

    def _heartbeat(self, claimed: ClaimedTurn) -> None:
        session = self._session_factory()
        try:
            ok = renew_turn_lease(
                session,
                conversation_id=claimed.conversation_id,
                turn_id=claimed.turn_id,
                lease_token=claimed.lease_token,
                lease_ttl_seconds=self._config.lease_ttl_seconds,
            )
            if not ok:
                session.rollback()
                raise LeaseLostError("Turn lease has been lost or replaced.")
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def _safe_fail(
        self,
        claimed: ClaimedTurn,
        *,
        code: str,
        detail: str,
        retryable: bool = False,
    ) -> None:
        session = self._session_factory()
        try:
            fail_turn_atomically(
                session,
                conversation_id=claimed.conversation_id,
                turn_id=claimed.turn_id,
                lease_token=claimed.lease_token,
                failure_code=code,
                failure_detail=detail,
                retryable=retryable,
            )
            session.commit()
            publish_notifications(pop_committed_event_notifications(session))
        except LeaseLostError:
            session.rollback()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()


    def _record_unknown_outcome_best_effort(
        self,
        claimed: ClaimedTurn,
        *,
        tool_call_id: UUID,
        side_effect_class: ToolSideEffectClass,
    ) -> None:
        """Best-effort recording of UNKNOWN_OUTCOME after post-dispatch persistence failure.

        If the database remains unavailable, leaves STARTED intact for stale-turn recovery.
        """
        code, message = _unknown_outcome_messages(side_effect_class)

        session = self._session_factory()
        try:
            record_tool_result(
                session,
                conversation_id=claimed.conversation_id,
                turn_id=claimed.turn_id,
                lease_token=claimed.lease_token,
                tool_call_id=tool_call_id,
                status=ToolCallStatus.UNKNOWN_OUTCOME,
                summary=message,
                error_code=code,
            )
            fail_turn_atomically(
                session,
                conversation_id=claimed.conversation_id,
                turn_id=claimed.turn_id,
                lease_token=claimed.lease_token,
                failure_code=code,
                failure_detail=message,
                retryable=False,
            )
            session.commit()
            publish_notifications(pop_committed_event_notifications(session))
        except Exception:
            session.rollback()
        finally:
            session.close()

    def _commit_completion(
        self,
        claimed: ClaimedTurn,
        *,
        assistant_text: str,
        deltas: tuple[str, ...],
        provider_response_id: str | None,
    ) -> None:
        for delta in deltas:
            session = self._session_factory()
            try:
                append_message_delta(
                    session,
                    conversation_id=claimed.conversation_id,
                    turn_id=claimed.turn_id,
                    lease_token=claimed.lease_token,
                    delta=delta,
                )
                session.commit()
                publish_notifications(pop_committed_event_notifications(session))
            except Exception:
                session.rollback()
                raise
            finally:
                session.close()

        for attempt in range(1, _MAX_COMPLETION_COMMIT_ATTEMPTS + 1):
            session = self._session_factory()
            try:
                complete_turn_atomically(
                    session,
                    conversation_id=claimed.conversation_id,
                    turn_id=claimed.turn_id,
                    lease_token=claimed.lease_token,
                    assistant_text=assistant_text,
                    provider_response_id=provider_response_id,
                )
                session.commit()
                publish_notifications(pop_committed_event_notifications(session))
                return
            except LeaseLostError:
                session.rollback()
                return
            except SQLAlchemyError:
                session.rollback()
                if attempt >= _MAX_COMPLETION_COMMIT_ATTEMPTS:
                    return
            finally:
                session.close()


    def _begin_tool_call(
        self,
        claimed: ClaimedTurn,
        tool_plan: ToolCallPlan,
    ) -> ToolCallDecision:
        """Record STARTED + TOOL_STARTED for one call, or find its cached result."""
        session = self._session_factory()
        try:
            decision = begin_tool_call(
                session,
                conversation_id=claimed.conversation_id,
                turn_id=claimed.turn_id,
                lease_token=claimed.lease_token,
                plan=tool_plan,
            )
            session.commit()
            publish_notifications(pop_committed_event_notifications(session))
            return decision
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def _record_tool_failure(
        self,
        claimed: ClaimedTurn,
        *,
        tool_call_id: UUID,
        status: ToolCallStatus,
        summary: str,
        error_code: str,
    ) -> None:
        """Persist a failed or uncertain tool outcome in its own short transaction."""
        session = self._session_factory()
        try:
            record_tool_result(
                session,
                conversation_id=claimed.conversation_id,
                turn_id=claimed.turn_id,
                lease_token=claimed.lease_token,
                tool_call_id=tool_call_id,
                status=status,
                summary=summary,
                error_code=error_code,
            )
            session.commit()
            publish_notifications(pop_committed_event_notifications(session))
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    @staticmethod
    def _pending_approval_request(
        tool_name: str,
        result_payload: dict[str, Any] | None,
    ) -> PendingApprovalRequest | None:
        """Return the high-value approval request for a successful preview."""
        if tool_name != "preview_order" or result_payload is None:
            return None
        return build_pending_approval_request(result_payload)


    def _dispatch_tool_call(
        self,
        claimed: ClaimedTurn,
        tool_plan: ToolCallPlan,
        *,
        recover_from_tool_errors: bool,
    ) -> _ToolStep:
        """Execute one ledger-fenced tool call and persist its outcome.

        A previously SUCCEEDED step key is never redispatched; its cached payload
        is replayed instead. ``recover_from_tool_errors`` decides the policy for a
        definitive tool failure: the multi-round loop hands it back to the model so
        it can recover, while the single-round contract fails the turn immediately.
        Uncertain outcomes of mutating calls always fail the turn without retry.
        """
        self._heartbeat(claimed)
        decision = self._begin_tool_call(claimed, tool_plan)
        call_id = tool_plan.call_id or str(decision.tool_call_id)
        if not decision.should_dispatch:
            cached_payload = decision.cached_result or {}
            record = _history_record(
                call_id=call_id,
                tool_plan=tool_plan,
                result_payload=cached_payload,
            )
            # A recovered worker replays the successful preview from the
            # ledger; a high-value preview must still stop the turn.
            if self._pending_approval_request(tool_plan.tool_name, cached_payload):
                return _ToolStep(
                    kind="confirmation_required",
                    record=record,
                )
            return _ToolStep(kind="result", record=record)

        side_effect = tool_plan.resolved_side_effect_class
        heartbeat = _LeaseHeartbeat(
            session_factory=self._session_factory,
            claimed=claimed,
            lease_ttl_seconds=self._config.lease_ttl_seconds,
            interval_seconds=self._config.heartbeat_interval_seconds,
        )
        heartbeat.start()
        try:
            result = self._tool_executor.execute(
                tool_call_id=decision.tool_call_id,
                tool_name=tool_plan.tool_name,
                arguments=tool_plan.arguments,
                user_id=claimed.user_id,
            )
        except AmbiguousToolOutcomeError as error:
            heartbeat.stop()
            self._record_tool_failure(
                claimed,
                tool_call_id=decision.tool_call_id,
                status=ToolCallStatus.UNKNOWN_OUTCOME,
                summary=error.summary,
                error_code=error.code,
            )
            code, message = _unknown_outcome_messages(side_effect)
            self._safe_fail(claimed, code=code, detail=message, retryable=False)
            return _ToolStep(kind="turn_failed")
        except ToolExecutionError as error:
            heartbeat.stop()
            self._record_tool_failure(
                claimed,
                tool_call_id=decision.tool_call_id,
                status=ToolCallStatus.FAILED,
                summary=error.summary,
                error_code=error.code,
            )
            if not recover_from_tool_errors:
                self._safe_fail(
                    claimed,
                    code=error.code,
                    detail=error.summary,
                    retryable=False,
                )
                return _ToolStep(kind="turn_failed")
            # Feed the definitive tool error back to the model so it can recover.
            return _ToolStep(
                kind="result",
                record=_history_record(
                    call_id=call_id,
                    tool_plan=tool_plan,
                    result_payload={"error": error.code, "message": error.summary},
                    is_error=True,
                    error_code=error.code,
                ),
            )
        finally:
            heartbeat.stop()

        if heartbeat.lease_lost.is_set():
            if side_effect is not ToolSideEffectClass.READ_ONLY:
                self._record_unknown_outcome_best_effort(
                    claimed,
                    tool_call_id=decision.tool_call_id,
                    side_effect_class=side_effect,
                )
            return _ToolStep(kind="aborted")

        try:
            pending_approval = self._pending_approval_request(
                tool_plan.tool_name,
                result.result_payload,
            )
        except ApprovalPreviewInvalidError as error:
            # The preview tool reported success but its result cannot authorize
            # a high-value flow; record it as a definitive failure.
            self._record_tool_failure(
                claimed,
                tool_call_id=decision.tool_call_id,
                status=ToolCallStatus.FAILED,
                summary=str(error),
                error_code=error.code,
            )
            if not recover_from_tool_errors:
                self._safe_fail(
                    claimed,
                    code=error.code,
                    detail=str(error),
                    retryable=False,
                )
                return _ToolStep(kind="turn_failed")
            return _ToolStep(
                kind="result",
                record=_history_record(
                    call_id=call_id,
                    tool_plan=tool_plan,
                    result_payload={"error": error.code, "message": str(error)},
                    is_error=True,
                    error_code=error.code,
                ),
            )

        session = self._session_factory()
        try:
            record_tool_result(
                session,
                conversation_id=claimed.conversation_id,
                turn_id=claimed.turn_id,
                lease_token=claimed.lease_token,
                tool_call_id=decision.tool_call_id,
                status=ToolCallStatus.SUCCEEDED,
                summary=result.summary,
                result_payload=result.result_payload,
                cart_update=result.cart_update,
                pending_approval=pending_approval,
            )
            session.commit()
            publish_notifications(pop_committed_event_notifications(session))
        except LeaseLostError:
            session.rollback()
            return _ToolStep(kind="aborted")
        except Exception:
            session.rollback()
            if side_effect is not ToolSideEffectClass.READ_ONLY:
                self._record_unknown_outcome_best_effort(
                    claimed,
                    tool_call_id=decision.tool_call_id,
                    side_effect_class=side_effect,
                )
                return _ToolStep(kind="aborted")
            raise
        finally:
            session.close()

        record = _history_record(
            call_id=call_id,
            tool_plan=tool_plan,
            result_payload=result.result_payload,
            model_facing_payload=result.model_facing_payload,
        )
        if pending_approval is not None:
            # The tool result, PENDING approval and CONFIRMATION_REQUIRED event
            # committed together; the turn must now stop before place_order.
            return _ToolStep(kind="confirmation_required", record=record)
        return _ToolStep(kind="result", record=record)

    def _run_iterative_loop(
        self,
        claimed: ClaimedTurn,
        context: TurnContext,
        next_step_fn: Callable[..., ProviderPlan],
    ) -> None:
        """Run sequential model/tool rounds until a final answer or the iteration limit.

        Every tool outcome is durably recorded and replayed back to the model before
        the next model round starts. ``WORKER_MAX_AGENT_ITERATIONS`` bounds the number
        of rounds so a model cannot loop on tool calls indefinitely.
        """
        tool_history: list[ToolExecutionRecord] = []
        step_offset = 0

        for _round_index in range(self._config.max_agent_iterations):
            plan = next_step_fn(context, tool_history, step_offset=step_offset)
            # Fence the lease after the model round and before acting on its plan.
            self._heartbeat(claimed)

            if not plan.tool_calls:
                if not plan.assistant_text:
                    raise ProviderError(
                        "malformed_response",
                        "Assistant service returned an empty response.",
                    )
                self._commit_completion(
                    claimed,
                    assistant_text=plan.assistant_text,
                    deltas=plan.message_deltas,
                    provider_response_id=plan.provider_response_id,
                )
                return

            for tool_plan in plan.tool_calls:
                step = self._dispatch_tool_call(
                    claimed,
                    tool_plan,
                    recover_from_tool_errors=True,
                )
                if step.kind == "confirmation_required":
                    # Stop the turn deterministically: the model must not be
                    # allowed to continue to place_order automatically.
                    self._commit_completion(
                        claimed,
                        assistant_text=HIGH_VALUE_CONFIRMATION_MESSAGE,
                        deltas=(HIGH_VALUE_CONFIRMATION_MESSAGE,),
                        provider_response_id=plan.provider_response_id,
                    )
                    return
                if step.kind != "result":
                    return
                if step.record is not None:
                    tool_history.append(step.record)

            step_offset += len(plan.tool_calls)

        self._safe_fail(
            claimed,
            code="max_agent_iterations_exceeded",
            detail="Assistant reached the maximum number of tool iterations for this turn.",
            retryable=False,
        )

    def _run_single_round_turn(self, claimed: ClaimedTurn, context: TurnContext) -> None:
        """Single-round contract for providers that do not implement ``next_step``."""
        plan = self._provider.plan_turn(context)
        if len(plan.tool_calls) > self._config.max_agent_iterations:
            raise ProviderError(
                "max_agent_iterations_exceeded",
                "Assistant exceeded the maximum allowed tool calls for this turn.",
                retryable=False,
            )
        self._heartbeat(claimed)

        collected_results: list[tuple[str, dict[str, Any]]] = []
        for tool_plan in plan.tool_calls:
            step = self._dispatch_tool_call(
                claimed,
                tool_plan,
                recover_from_tool_errors=False,
            )
            if step.kind == "confirmation_required":
                # Legacy single-round providers stop before place_order too.
                self._commit_completion(
                    claimed,
                    assistant_text=HIGH_VALUE_CONFIRMATION_MESSAGE,
                    deltas=(HIGH_VALUE_CONFIRMATION_MESSAGE,),
                    provider_response_id=plan.provider_response_id,
                )
                return
            if step.kind != "result":
                return
            if step.record is not None:
                collected_results.append(
                    (step.record.tool_name, step.record.result_payload)
                )

        if plan.tool_calls or plan.assistant_text is None:
            final = self._provider.finalize_turn(context, collected_results)
            assistant_text = final.assistant_text
            deltas = final.message_deltas
            provider_response_id = final.provider_response_id
        else:
            assistant_text = plan.assistant_text
            deltas = plan.message_deltas
            provider_response_id = plan.provider_response_id

        self._commit_completion(
            claimed,
            assistant_text=assistant_text,
            deltas=deltas,
            provider_response_id=provider_response_id,
        )

    def execute_claimed_turn(self, claimed: ClaimedTurn) -> None:
        """Process a single already-claimed turn without holding DB transactions across I/O."""
        try:
            cached = self._load_cached(claimed.turn_id)
            context = TurnContext(
                conversation_id=claimed.conversation_id,
                turn_id=claimed.turn_id,
                user_id=claimed.user_id,
                user_message_content=claimed.user_message_content,
                cached_tool_results=cached,
            )

            next_step_fn = getattr(self._provider, "next_step", None)
            if callable(next_step_fn):
                self._run_iterative_loop(claimed, context, next_step_fn)
                return

            self._run_single_round_turn(claimed, context)
        except LeaseLostError:
            # Another worker or archive operation owns this turn; abort silently.
            return
        except UncertainToolOutcomeError as error:
            self._safe_fail(
                claimed,
                code=error.code,
                detail=error.message,
                retryable=False,
            )
        except ProviderError as error:
            self._safe_fail(
                claimed,
                code=error.code,
                detail=error.message,
                retryable=error.retryable,
            )
        except Exception:
            self._safe_fail(
                claimed,
                code=sanitize_error_code("internal_error"),
                detail=sanitize_error_detail("Turn processing failed."),
                retryable=False,
            )






