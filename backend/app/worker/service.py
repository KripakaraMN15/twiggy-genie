"""PostgreSQL-backed claiming, fencing, tool-ledger, terminal, and recovery primitives."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.models import (
    Conversation,
    ConversationEventType,
    ConversationMessage,
    ConversationMessageRole,
    ConversationOrderApproval,
    ConversationStatus,
    ConversationToolCall,
    ConversationTurn,
    ConversationTurnStatus,
    ToolCallStatus,
    ToolSideEffectClass,
)
from app.models.common import utc_now
from app.schemas.conversations import (
    CartUpdatedPayload,
    CompletedPayload,
    ConfirmationRequiredPayload,
    ErrorPayload,
    MessageDeltaPayload,
    ToolResultPayload,
    ToolStartedPayload,
)
from app.services.conversations import append_conversation_event
from app.services.order_approvals import (
    PendingApprovalRequest,
    create_pending_for_preview,
)
from app.worker.config import WorkerConfig
from app.worker.interfaces import (
    CartUpdateInfo,
    ToolCallPlan,
    sanitize_error_code,
    sanitize_error_detail,
)

_CLAIM_SCAN_BATCH_SIZE = 10
_RECOVERY_SCAN_BATCH_SIZE = 20

UNKNOWN_CART_MESSAGE = (
    "The cart update outcome could not be confirmed. Please check your cart before retrying."
)
UNKNOWN_ORDER_MESSAGE = (
    "The order placement outcome could not be confirmed and will not be retried automatically. "
    "Please verify your orders before trying again."
)


class LeaseLostError(RuntimeError):
    """Raised when a worker no longer owns the active RUNNING lease for a turn."""


class UncertainToolOutcomeError(RuntimeError):
    """Raised when a non-read-only tool call is already in STARTED or UNKNOWN_OUTCOME."""

    def __init__(self, *, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ClaimedTurn:
    turn_id: UUID
    conversation_id: UUID
    user_id: UUID
    user_message_id: UUID
    user_message_content: str
    lease_token: UUID
    worker_id: str
    attempt_count: int
    lease_expires_at: datetime


@dataclass(frozen=True)
class ToolCallDecision:
    """Result of begin_tool_call()."""

    tool_call_id: UUID
    should_dispatch: bool
    cached_result: dict[str, Any] | None = None


@dataclass(frozen=True)
class RecoverySummary:
    requeued: int = 0
    failed_unknown_outcome: int = 0
    failed_max_attempts: int = 0
    cancelled_archived: int = 0


def _clear_lease_fields(turn: ConversationTurn) -> None:
    turn.worker_id = None
    turn.lease_token = None
    turn.lease_expires_at = None
    turn.heartbeat_at = None


def _unknown_outcome_error(side_effect_class: ToolSideEffectClass) -> tuple[str, str]:
    if side_effect_class is ToolSideEffectClass.IRREVERSIBLE:
        return ("order_outcome_unknown", UNKNOWN_ORDER_MESSAGE)
    return ("tool_outcome_unknown", UNKNOWN_CART_MESSAGE)


def _lock_conversation_and_fenced_turn(
    session: Session,
    *,
    conversation_id: UUID,
    turn_id: UUID,
    lease_token: UUID,
) -> tuple[Conversation, ConversationTurn]:
    """Acquire canonical lock order: conversations -> conversation_turns, verifying lease."""
    conversation = session.scalar(
        select(Conversation)
        .where(Conversation.id == conversation_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if conversation is None:
        raise LeaseLostError("Conversation no longer exists.")

    turn = session.scalar(
        select(ConversationTurn)
        .where(
            ConversationTurn.id == turn_id,
            ConversationTurn.conversation_id == conversation_id,
        )
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if (
        turn is None
        or turn.status is not ConversationTurnStatus.RUNNING
        or turn.lease_token != lease_token
    ):
        raise LeaseLostError("Turn lease has been lost or replaced.")

    return conversation, turn


def claim_next_queued_turn(
    session: Session,
    *,
    config: WorkerConfig,
    conversation_id: UUID | None = None,
    now: datetime | None = None,
) -> ClaimedTurn | None:
    """Atomically claim the oldest eligible QUEUED turn using canonical lock ordering.

    Caller owns commit/rollback. Returns None if no eligible turn could be claimed.
    """
    current_time = now or utc_now()
    conditions = [ConversationTurn.status == ConversationTurnStatus.QUEUED]
    if conversation_id is not None:
        conditions.append(ConversationTurn.conversation_id == conversation_id)
    candidates = session.execute(
        select(ConversationTurn.conversation_id, ConversationTurn.id)
        .where(*conditions)
        .order_by(ConversationTurn.created_at.asc(), ConversationTurn.id.asc())
        .limit(_CLAIM_SCAN_BATCH_SIZE)
    ).all()

    for candidate_conversation_id, turn_id in candidates:
        conversation = session.scalar(
            select(Conversation)
            .where(Conversation.id == candidate_conversation_id)
            .with_for_update(skip_locked=True)
            .execution_options(populate_existing=True)
        )
        if conversation is None:
            continue

        turn = session.scalar(
            select(ConversationTurn)
            .where(
                ConversationTurn.id == turn_id,
                ConversationTurn.conversation_id == candidate_conversation_id,
                ConversationTurn.status == ConversationTurnStatus.QUEUED,
            )
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        if turn is None:
            continue

        if conversation.status is ConversationStatus.ARCHIVED:
            turn.status = ConversationTurnStatus.CANCELLED
            turn.cancel_requested_at = turn.cancel_requested_at or current_time
            turn.completed_at = current_time
            turn.failure_code = "turn_cancelled"
            turn.failure_detail = "Turn was cancelled because the conversation was archived."
            _clear_lease_fields(turn)
            session.flush()
            append_conversation_event(
                session,
                conversation=conversation,
                event_type=ConversationEventType.ERROR,
                payload=ErrorPayload(
                    code="turn_cancelled",
                    message="Turn was cancelled because the conversation was archived.",
                    retryable=False,
                ),
                turn_id=turn.id,
                message_id=turn.user_message_id,
                allow_archived=True,
            )
            continue

        lease_token = uuid4()
        lease_expires_at = current_time + timedelta(seconds=config.lease_ttl_seconds)
        turn.status = ConversationTurnStatus.RUNNING
        turn.attempt_count += 1
        if turn.started_at is None:
            turn.started_at = current_time
        turn.worker_id = config.worker_id
        turn.lease_token = lease_token
        turn.lease_expires_at = lease_expires_at
        turn.heartbeat_at = current_time
        session.flush()

        user_message_content = session.scalar(
            select(ConversationMessage.content).where(
                ConversationMessage.id == turn.user_message_id
            )
        )
        return ClaimedTurn(
            turn_id=turn.id,
            conversation_id=conversation.id,
            user_id=conversation.user_id,
            user_message_id=turn.user_message_id,
            user_message_content=user_message_content or "",
            lease_token=lease_token,
            worker_id=config.worker_id,
            attempt_count=turn.attempt_count,
            lease_expires_at=lease_expires_at,
        )

    return None


def renew_turn_lease(
    session: Session,
    *,
    turn_id: UUID,
    lease_token: UUID,
    lease_ttl_seconds: float,
    conversation_id: UUID | None = None,
    now: datetime | None = None,
) -> bool:
    """Conditionally extend a RUNNING turn's lease. Returns False if lease was lost.

    When ``conversation_id`` is provided, enforces the canonical
    ``conversations -> conversation_turns`` lock order. Without it, callers must
    run this update in an independent standalone transaction.
    """
    current_time = now or utc_now()
    new_expiry = current_time + timedelta(seconds=lease_ttl_seconds)
    if conversation_id is not None:
        try:
            _, turn = _lock_conversation_and_fenced_turn(
                session,
                conversation_id=conversation_id,
                turn_id=turn_id,
                lease_token=lease_token,
            )
        except LeaseLostError:
            return False
        turn.lease_expires_at = new_expiry
        turn.heartbeat_at = current_time
        turn.updated_at = current_time
        session.flush()
        return True

    result = session.execute(
        update(ConversationTurn)
        .where(
            ConversationTurn.id == turn_id,
            ConversationTurn.status == ConversationTurnStatus.RUNNING,
            ConversationTurn.lease_token == lease_token,
        )
        .values(
            lease_expires_at=new_expiry,
            heartbeat_at=current_time,
            updated_at=current_time,
        )
    )
    return (result.rowcount or 0) == 1


def load_cached_tool_results(
    session: Session,
    *,
    turn_id: UUID,
) -> dict[str, dict[str, Any]]:
    """Return step_key -> result_payload for all SUCCEEDED tool calls on a turn."""
    rows = session.scalars(
        select(ConversationToolCall)
        .where(
            ConversationToolCall.turn_id == turn_id,
            ConversationToolCall.status == ToolCallStatus.SUCCEEDED,
        )
        .order_by(ConversationToolCall.dispatched_at.asc(), ConversationToolCall.id.asc())
    ).all()
    return {
        row.step_key: dict(row.result_payload or {})
        for row in rows
        if row.result_payload is not None
    }


def begin_tool_call(
    session: Session,
    *,
    conversation_id: UUID,
    turn_id: UUID,
    lease_token: UUID,
    plan: ToolCallPlan,
    now: datetime | None = None,
) -> ToolCallDecision:
    """Record STARTED + TOOL_STARTED before external dispatch, or return cached result.

    Enforces canonical lock order and lease fencing. Caller owns commit/rollback.
    """
    current_time = now or utc_now()
    conversation, turn = _lock_conversation_and_fenced_turn(
        session,
        conversation_id=conversation_id,
        turn_id=turn_id,
        lease_token=lease_token,
    )
    if conversation.status is ConversationStatus.ARCHIVED or turn.cancel_requested_at is not None:
        raise LeaseLostError("Turn cancellation was requested before tool dispatch.")

    step_key = plan.step_key
    side_effect_class = plan.resolved_side_effect_class
    arguments_hash = plan.arguments_hash

    existing = session.scalar(
        select(ConversationToolCall)
        .where(
            ConversationToolCall.turn_id == turn.id,
            ConversationToolCall.step_key == step_key,
        )
        .with_for_update()
    )
    if existing is not None:
        if existing.status is ToolCallStatus.SUCCEEDED:
            return ToolCallDecision(
                tool_call_id=existing.id,
                should_dispatch=False,
                cached_result=dict(existing.result_payload or {}),
            )
        if existing.status is ToolCallStatus.UNKNOWN_OUTCOME:
            code, message = _unknown_outcome_error(existing.side_effect_class)
            raise UncertainToolOutcomeError(code=code, message=message)
        if existing.side_effect_class is not ToolSideEffectClass.READ_ONLY:
            existing.status = ToolCallStatus.UNKNOWN_OUTCOME
            existing.completed_at = current_time
            session.flush()
            code, message = _unknown_outcome_error(existing.side_effect_class)
            raise UncertainToolOutcomeError(code=code, message=message)

        # Safe retry for a READ_ONLY call.
        existing.attempt_count += 1
        existing.status = ToolCallStatus.STARTED
        existing.error_code = None
        existing.dispatched_at = current_time
        existing.completed_at = None
        session.flush()
        append_conversation_event(
            session,
            conversation=conversation,
            event_type=ConversationEventType.TOOL_STARTED,
            payload=ToolStartedPayload(
                tool_call_id=existing.id,
                tool_name=existing.tool_name,
            ),
            turn_id=turn.id,
            message_id=turn.user_message_id,
        )
        return ToolCallDecision(tool_call_id=existing.id, should_dispatch=True)

    tool_call = ConversationToolCall(
        id=uuid4(),
        conversation_id=conversation.id,
        turn_id=turn.id,
        step_key=step_key,
        tool_name=plan.tool_name,
        side_effect_class=side_effect_class,
        arguments_hash=arguments_hash,
        status=ToolCallStatus.STARTED,
        attempt_count=1,
        dispatched_at=current_time,
    )
    session.add(tool_call)
    session.flush()
    append_conversation_event(
        session,
        conversation=conversation,
        event_type=ConversationEventType.TOOL_STARTED,
        payload=ToolStartedPayload(
            tool_call_id=tool_call.id,
            tool_name=tool_call.tool_name,
        ),
        turn_id=turn.id,
        message_id=turn.user_message_id,
    )
    return ToolCallDecision(tool_call_id=tool_call.id, should_dispatch=True)


def record_tool_result(
    session: Session,
    *,
    conversation_id: UUID,
    turn_id: UUID,
    lease_token: UUID,
    tool_call_id: UUID,
    status: ToolCallStatus,
    summary: str,
    result_payload: dict[str, Any] | None = None,
    error_code: str | None = None,
    cart_update: CartUpdateInfo | None = None,
    pending_approval: PendingApprovalRequest | None = None,
    now: datetime | None = None,
) -> ConversationOrderApproval | None:
    """Persist a tool outcome, its event, and (optionally) a pending approval.

    When ``pending_approval`` is supplied for a successful high-value preview,
    the PENDING ``ConversationOrderApproval`` and the CONFIRMATION_REQUIRED
    event are persisted atomically with the tool result, under the same lease
    fence. Idempotency inside ``create_pending_for_preview`` prevents a retried
    or recovered worker from duplicating either row.
    """
    current_time = now or utc_now()
    conversation, turn = _lock_conversation_and_fenced_turn(
        session,
        conversation_id=conversation_id,
        turn_id=turn_id,
        lease_token=lease_token,
    )
    tool_call = session.scalar(
        select(ConversationToolCall)
        .where(
            ConversationToolCall.id == tool_call_id,
            ConversationToolCall.turn_id == turn.id,
        )
        .with_for_update()
    )
    if tool_call is None:
        raise LookupError("Tool call record not found for turn.")

    tool_call.status = status
    tool_call.completed_at = current_time
    if status is ToolCallStatus.SUCCEEDED:
        tool_call.result_payload = result_payload
        tool_call.error_code = None
    else:
        tool_call.error_code = sanitize_error_code(error_code, "tool_failed")
    session.flush()

    result_event = append_conversation_event(
        session,
        conversation=conversation,
        event_type=ConversationEventType.TOOL_RESULT,
        payload=ToolResultPayload(
            tool_call_id=tool_call.id,
            tool_name=tool_call.tool_name,
            success=status is ToolCallStatus.SUCCEEDED,
            summary=sanitize_error_detail(summary, "Tool completed."),
        ),
        turn_id=turn.id,
        message_id=turn.user_message_id,
        allow_archived=True,
    )
    if cart_update is not None and status is ToolCallStatus.SUCCEEDED:
        append_conversation_event(
            session,
            conversation=conversation,
            event_type=ConversationEventType.CART_UPDATED,
            payload=CartUpdatedPayload(
                cart_id=cart_update.cart_id,
                item_count=cart_update.item_count,
                subtotal=cart_update.subtotal,
            ),
            turn_id=turn.id,
            message_id=turn.user_message_id,
            allow_archived=True,
        )

    approval: ConversationOrderApproval | None = None
    if (
        pending_approval is not None
        and status is ToolCallStatus.SUCCEEDED
        and conversation.status is ConversationStatus.ACTIVE
        and turn.cancel_requested_at is None
    ):
        outcome = create_pending_for_preview(
            session,
            conversation=conversation,
            turn=turn,
            preview_event=result_event,
            confirmation_token_hash=pending_approval.confirmation_token_hash,
            total_amount=pending_approval.total_amount,
            now=current_time,
        )
        approval = outcome.approval
        if outcome.created:
            append_conversation_event(
                session,
                conversation=conversation,
                event_type=ConversationEventType.CONFIRMATION_REQUIRED,
                payload=ConfirmationRequiredPayload(
                    approval_id=approval.id,
                    total_amount=approval.total_amount,
                    expires_at=approval.expires_at,
                    requires_high_value_confirmation=True,
                ),
                turn_id=turn.id,
                message_id=turn.user_message_id,
                allow_archived=True,
            )
    return approval


def append_message_delta(
    session: Session,
    *,
    conversation_id: UUID,
    turn_id: UUID,
    lease_token: UUID,
    delta: str,
) -> None:
    """Append a streamed assistant text delta under the active lease fence."""
    conversation, turn = _lock_conversation_and_fenced_turn(
        session,
        conversation_id=conversation_id,
        turn_id=turn_id,
        lease_token=lease_token,
    )
    append_conversation_event(
        session,
        conversation=conversation,
        event_type=ConversationEventType.MESSAGE_DELTA,
        payload=MessageDeltaPayload(delta=delta[:4096]),
        turn_id=turn.id,
        message_id=turn.user_message_id,
    )


def complete_turn_atomically(
    session: Session,
    *,
    conversation_id: UUID,
    turn_id: UUID,
    lease_token: UUID,
    assistant_text: str,
    provider_response_id: str | None = None,
    now: datetime | None = None,
) -> ConversationMessage:
    """Insert assistant message, link it to the turn, clear lease, and emit COMPLETED atomically."""
    current_time = now or utc_now()
    conversation, turn = _lock_conversation_and_fenced_turn(
        session,
        conversation_id=conversation_id,
        turn_id=turn_id,
        lease_token=lease_token,
    )
    assistant_message = ConversationMessage(
        id=uuid4(),
        conversation_id=conversation.id,
        role=ConversationMessageRole.ASSISTANT,
        content=assistant_text,
        provider_response_id=provider_response_id,
        created_at=current_time,
    )
    session.add(assistant_message)
    session.flush()

    turn.assistant_message_id = assistant_message.id
    turn.provider_response_id = provider_response_id
    turn.status = ConversationTurnStatus.COMPLETED
    turn.completed_at = current_time
    _clear_lease_fields(turn)
    session.flush()

    append_conversation_event(
        session,
        conversation=conversation,
        event_type=ConversationEventType.COMPLETED,
        payload=CompletedPayload(),
        turn_id=turn.id,
        message_id=assistant_message.id,
    )
    return assistant_message


def fail_turn_atomically(
    session: Session,
    *,
    conversation_id: UUID,
    turn_id: UUID,
    lease_token: UUID,
    failure_code: str,
    failure_detail: str,
    retryable: bool = False,
    now: datetime | None = None,
) -> None:
    """Transition a fenced RUNNING turn to FAILED and emit a sanitized ERROR event."""
    current_time = now or utc_now()
    conversation, turn = _lock_conversation_and_fenced_turn(
        session,
        conversation_id=conversation_id,
        turn_id=turn_id,
        lease_token=lease_token,
    )
    safe_code = sanitize_error_code(failure_code)
    safe_detail = sanitize_error_detail(failure_detail)

    turn.status = ConversationTurnStatus.FAILED
    turn.failure_code = safe_code
    turn.failure_detail = safe_detail
    turn.completed_at = current_time
    _clear_lease_fields(turn)
    session.flush()

    append_conversation_event(
        session,
        conversation=conversation,
        event_type=ConversationEventType.ERROR,
        payload=ErrorPayload(
            code=safe_code,
            message=safe_detail,
            retryable=retryable,
        ),
        turn_id=turn.id,
        message_id=turn.user_message_id,
        allow_archived=True,
    )


def cancel_turn_atomically(
    session: Session,
    *,
    conversation_id: UUID,
    turn_id: UUID,
    lease_token: UUID,
    detail: str = "Turn was cancelled.",
    now: datetime | None = None,
) -> None:
    """Transition a fenced RUNNING turn to CANCELLED and emit ERROR(code='turn_cancelled')."""
    current_time = now or utc_now()
    conversation, turn = _lock_conversation_and_fenced_turn(
        session,
        conversation_id=conversation_id,
        turn_id=turn_id,
        lease_token=lease_token,
    )
    safe_detail = sanitize_error_detail(detail, "Turn was cancelled.")

    turn.status = ConversationTurnStatus.CANCELLED
    turn.cancel_requested_at = turn.cancel_requested_at or current_time
    turn.failure_code = "turn_cancelled"
    turn.failure_detail = safe_detail
    turn.completed_at = current_time
    _clear_lease_fields(turn)
    session.flush()

    append_conversation_event(
        session,
        conversation=conversation,
        event_type=ConversationEventType.ERROR,
        payload=ErrorPayload(
            code="turn_cancelled",
            message=safe_detail,
            retryable=False,
        ),
        turn_id=turn.id,
        message_id=turn.user_message_id,
        allow_archived=True,
    )


def recover_stale_turns(
    session: Session,
    *,
    max_attempts: int,
    conversation_id: UUID | None = None,
    now: datetime | None = None,
) -> RecoverySummary:
    """Recover expired RUNNING turns using canonical lock order and side-effect safety policy."""
    current_time = now or utc_now()
    conditions = [
        ConversationTurn.status == ConversationTurnStatus.RUNNING,
        ConversationTurn.lease_expires_at.is_not(None),
        ConversationTurn.lease_expires_at < current_time,
    ]
    if conversation_id is not None:
        conditions.append(ConversationTurn.conversation_id == conversation_id)
    candidates = session.execute(
        select(ConversationTurn.conversation_id, ConversationTurn.id)
        .where(*conditions)
        .order_by(ConversationTurn.lease_expires_at.asc(), ConversationTurn.id.asc())
        .limit(_RECOVERY_SCAN_BATCH_SIZE)
    ).all()

    requeued = 0
    failed_unknown = 0
    failed_max = 0
    cancelled = 0

    for candidate_conversation_id, turn_id in candidates:
        conversation = session.scalar(
            select(Conversation)
            .where(Conversation.id == candidate_conversation_id)
            .with_for_update(skip_locked=True)
            .execution_options(populate_existing=True)
        )
        if conversation is None:
            continue

        turn = session.scalar(
            select(ConversationTurn)
            .where(
                ConversationTurn.id == turn_id,
                ConversationTurn.conversation_id == candidate_conversation_id,
                ConversationTurn.status == ConversationTurnStatus.RUNNING,
                ConversationTurn.lease_expires_at.is_not(None),
                ConversationTurn.lease_expires_at < current_time,
            )
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        if turn is None:
            continue

        tool_calls = session.scalars(
            select(ConversationToolCall)
            .where(ConversationToolCall.turn_id == turn.id)
            .order_by(ConversationToolCall.step_key.asc(), ConversationToolCall.id.asc())
            .with_for_update()
        ).all()

        uncertain_call: ConversationToolCall | None = None
        for call in tool_calls:
            if call.side_effect_class is ToolSideEffectClass.READ_ONLY:
                continue
            if call.status in (ToolCallStatus.STARTED, ToolCallStatus.UNKNOWN_OUTCOME):
                call.status = ToolCallStatus.UNKNOWN_OUTCOME
                call.completed_at = call.completed_at or current_time
                if uncertain_call is None or (
                    call.side_effect_class is ToolSideEffectClass.IRREVERSIBLE
                ):
                    uncertain_call = call

        if uncertain_call is not None:
            code, message = _unknown_outcome_error(uncertain_call.side_effect_class)
            turn.status = ConversationTurnStatus.FAILED
            turn.failure_code = code
            turn.failure_detail = message
            turn.completed_at = current_time
            _clear_lease_fields(turn)
            session.flush()
            append_conversation_event(
                session,
                conversation=conversation,
                event_type=ConversationEventType.ERROR,
                payload=ErrorPayload(code=code, message=message, retryable=False),
                turn_id=turn.id,
                message_id=turn.user_message_id,
                allow_archived=True,
            )
            failed_unknown += 1
            continue

        if conversation.status is ConversationStatus.ARCHIVED or turn.cancel_requested_at is not None:
            turn.status = ConversationTurnStatus.CANCELLED
            turn.cancel_requested_at = turn.cancel_requested_at or current_time
            turn.failure_code = "turn_cancelled"
            turn.failure_detail = "Turn was cancelled during recovery because the conversation was archived."
            turn.completed_at = current_time
            _clear_lease_fields(turn)
            session.flush()
            append_conversation_event(
                session,
                conversation=conversation,
                event_type=ConversationEventType.ERROR,
                payload=ErrorPayload(
                    code="turn_cancelled",
                    message="Turn was cancelled.",
                    retryable=False,
                ),
                turn_id=turn.id,
                message_id=turn.user_message_id,
                allow_archived=True,
            )
            cancelled += 1
            continue

        if turn.attempt_count < max_attempts:
            turn.status = ConversationTurnStatus.QUEUED
            _clear_lease_fields(turn)
            session.flush()
            requeued += 1
        else:
            turn.status = ConversationTurnStatus.FAILED
            turn.failure_code = "max_attempts_exceeded"
            turn.failure_detail = "Turn exceeded maximum processing attempts."
            turn.completed_at = current_time
            _clear_lease_fields(turn)
            session.flush()
            append_conversation_event(
                session,
                conversation=conversation,
                event_type=ConversationEventType.ERROR,
                payload=ErrorPayload(
                    code="max_attempts_exceeded",
                    message="Turn exceeded maximum processing attempts.",
                    retryable=False,
                ),
                turn_id=turn.id,
                message_id=turn.user_message_id,
            )
            failed_max += 1

    return RecoverySummary(
        requeued=requeued,
        failed_unknown_outcome=failed_unknown,
        failed_max_attempts=failed_max,
        cancelled_archived=cancelled,
    )
