"""High-value order approval lifecycle (M5.3).

Approvals bind one ``preview_order`` result to the user, conversation, turn,
preview event, M3 confirmation token and quote fingerprint. The model and MCP
tools can never create or transition an approval: the only confirmed state is
produced by the authenticated confirmation endpoint.
"""

import hashlib
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.models import (
    Conversation,
    ConversationApprovalStatus,
    ConversationEvent,
    ConversationEventType,
    ConversationOrderApproval,
    ConversationStatus,
    ConversationToolCall,
    ConversationTurn,
    OrderConfirmation,
    ToolCallStatus,
    User,
)
from app.models.common import utc_now
from app.schemas.conversations import ApprovalConfirmedPayload
from app.services.conversations import (
    ConversationNotFoundError,
    append_conversation_event,
    get_owned_conversation,
)
from app.services.guardrails import requires_high_value_confirmation

_ACTIVE_APPROVAL_STATUSES = (
    ConversationApprovalStatus.PENDING,
    ConversationApprovalStatus.FIRST_CONFIRMED,
    ConversationApprovalStatus.HIGH_VALUE_CONFIRMED,
)

_CONFIRMABLE_STATUSES = (
    ConversationApprovalStatus.PENDING,
    ConversationApprovalStatus.FIRST_CONFIRMED,
)


class OrderApprovalError(ValueError):
    """Base class for approval failures with a stable machine-readable code."""

    code = "order_approval_error"
    # Errors carrying a persisted approval status change: the API layer
    # commits the session for these instead of rolling the mutation back.
    persists_state = False


class ApprovalNotFoundError(OrderApprovalError):
    code = "approval_not_found"


class ApprovalPreviewInvalidError(OrderApprovalError):
    code = "approval_preview_invalid"


class ApprovalNotConfirmableError(OrderApprovalError):
    code = "approval_not_confirmable"


class ApprovalExpiredError(ApprovalNotConfirmableError):
    code = "approval_expired"
    persists_state = True


class ApprovalInvalidatedError(ApprovalNotConfirmableError):
    code = "approval_invalidated"
    persists_state = True


class ApprovalStaleError(ApprovalNotConfirmableError):
    code = "approval_stale"
    persists_state = True


class ApprovalConsumedError(ApprovalNotConfirmableError):
    code = "approval_consumed"


class ApprovalAlreadyConfirmedError(ApprovalNotConfirmableError):
    code = "approval_already_confirmed"


@dataclass(frozen=True)
class PendingApprovalRequest:
    """Server-derived high-value preview inputs for a pending approval."""

    total_amount: Decimal
    confirmation_token_hash: str


@dataclass(frozen=True)
class PendingApprovalOutcome:
    approval: ConversationOrderApproval
    created: bool


def _now_or(value: datetime | None) -> datetime:
    return value if value is not None else utc_now()


def _lock_user(session: Session, user_id: UUID) -> None:
    """Serialize confirmation with order placement and cart mutations."""
    found_user_id = session.scalar(
        select(User.id).where(User.id == user_id).with_for_update()
    )
    if found_user_id is None:
        raise ApprovalNotFoundError("Order approval not found.")


def _token_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _parse_total(value: Any) -> Decimal | None:
    if isinstance(value, Decimal):
        total = value
    elif isinstance(value, str) and value.strip():
        try:
            total = Decimal(value.strip())
        except InvalidOperation:
            return None
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            total = Decimal(str(value))
        except InvalidOperation:
            return None
    else:
        return None
    if not total.is_finite():
        return None
    return total


def build_pending_approval_request(
    result_payload: Any,
) -> PendingApprovalRequest | None:
    """Derive a pending-approval request from a successful ``preview_order`` payload.

    Returns ``None`` when the preview is not high-value. High-value results
    must carry a confirmation token; anything else is an invalid preview
    outcome rather than a silently ignored one.
    """
    if not isinstance(result_payload, dict):
        return None
    total = _parse_total(result_payload.get("total"))
    if total is None or not requires_high_value_confirmation(total):
        return None
    token = result_payload.get("confirmation_token")
    if not isinstance(token, str) or not token.strip():
        raise ApprovalPreviewInvalidError(
            "High-value order preview is missing its confirmation token."
        )
    return PendingApprovalRequest(
        total_amount=total,
        confirmation_token_hash=_token_hash(token.strip()),
    )


def approval_is_expired(
    approval: ConversationOrderApproval,
    now: datetime,
) -> bool:
    return (
        approval.expires_at <= now
        or approval.m3_confirmation_expires_at <= now
    )


def _quote_state_matches(
    approval: ConversationOrderApproval,
    quote: Any,
    now: datetime,
) -> bool:
    return (
        not approval_is_expired(approval, now)
        and approval.displayed_preview_hash == quote.fingerprint
        and approval.address_id == quote.address.id
        and approval.total_amount == quote.subtotal
        and requires_high_value_confirmation(quote.subtotal)
    )


def quote_matches_approval(
    approval: ConversationOrderApproval,
    quote: Any,
    now: datetime,
) -> bool:
    """Return whether a confirmed approval still authorizes this exact quote."""
    return _quote_state_matches(approval, quote, now) and (
        approval.high_value_confirmed_at is not None
    )


def validate_approval_for_confirmation(
    approval: ConversationOrderApproval,
    *,
    quote: Any,
    now: datetime,
    user_id: UUID,
    conversation_id: UUID,
) -> None:
    """Raise a typed approval error when the approval cannot be confirmed."""
    if approval.user_id != user_id or approval.conversation_id != conversation_id:
        raise ApprovalNotFoundError("Order approval not found.")
    if approval.status is ConversationApprovalStatus.EXPIRED:
        raise ApprovalExpiredError("Order approval has expired.")
    if approval.status is ConversationApprovalStatus.INVALIDATED:
        raise ApprovalInvalidatedError("Order approval was invalidated.")
    if approval.status is ConversationApprovalStatus.CONSUMED:
        raise ApprovalConsumedError("Order approval has already been used.")
    if approval.status is ConversationApprovalStatus.HIGH_VALUE_CONFIRMED:
        raise ApprovalAlreadyConfirmedError(
            "Order approval has already been confirmed."
        )
    if approval.status not in _CONFIRMABLE_STATUSES:
        raise ApprovalNotConfirmableError(
            "Order approval cannot be confirmed in its current state."
        )
    if approval_is_expired(approval, now):
        raise ApprovalExpiredError("Order approval has expired.")
    if not _quote_state_matches(approval, quote, now):
        raise ApprovalStaleError(
            "Order preview is stale; create a new preview."
        )



def create_pending_for_preview(
    session: Session,
    *,
    conversation: Conversation,
    turn: ConversationTurn,
    preview_event: ConversationEvent,
    confirmation_token_hash: str,
    total_amount: Decimal,
    now: datetime | None = None,
) -> PendingApprovalOutcome:
    """Create (idempotently) a PENDING approval for one high-value preview."""
    current_time = _now_or(now)
    if not requires_high_value_confirmation(total_amount):
        raise ValueError("Preview total does not require high-value confirmation.")
    if (
        not isinstance(confirmation_token_hash, str)
        or len(confirmation_token_hash) != 64
    ):
        raise ApprovalPreviewInvalidError("Invalid confirmation token hash.")
    if (
        preview_event.conversation_id != conversation.id
        or preview_event.turn_id != turn.id
        or preview_event.event_type is not ConversationEventType.TOOL_RESULT
    ):
        raise ApprovalPreviewInvalidError("Invalid preview event.")

    existing = session.scalar(
        select(ConversationOrderApproval)
        .where(
            ConversationOrderApproval.conversation_id == conversation.id,
            ConversationOrderApproval.user_id == conversation.user_id,
            ConversationOrderApproval.m3_confirmation_token_hash
            == confirmation_token_hash,
        )
        .with_for_update()
    )
    if existing is not None:
        # A retried or recovered worker never duplicates the approval.
        return PendingApprovalOutcome(existing, created=False)

    confirmation = session.scalar(
        select(OrderConfirmation)
        .where(
            OrderConfirmation.user_id == conversation.user_id,
            OrderConfirmation.token_hash == confirmation_token_hash,
        )
        .with_for_update()
    )
    if (
        confirmation is None
        or confirmation.used_at is not None
        or confirmation.order_id is not None
        or confirmation.expires_at <= current_time
        or confirmation.preview_fingerprint is None
        or len(confirmation.preview_fingerprint) != 64
    ):
        raise ApprovalPreviewInvalidError(
            "Order preview confirmation is invalid or expired."
        )

    approval = ConversationOrderApproval(
        id=uuid4(),
        conversation_id=conversation.id,
        user_id=conversation.user_id,
        turn_id=turn.id,
        preview_event_id=preview_event.id,
        displayed_preview_hash=confirmation.preview_fingerprint,
        m3_confirmation_token_hash=confirmation.token_hash,
        m3_confirmation_expires_at=confirmation.expires_at,
        address_id=confirmation.address_id,
        total_amount=total_amount,
        status=ConversationApprovalStatus.PENDING,
        first_confirmed_at=current_time,
        expires_at=confirmation.expires_at,
    )
    session.add(approval)
    session.flush()
    return PendingApprovalOutcome(approval, created=True)


def _invalidate(approval: ConversationOrderApproval) -> None:
    approval.status = ConversationApprovalStatus.INVALIDATED


def _load_preview_tool_result(
    session: Session,
    *,
    approval: ConversationOrderApproval,
    conversation: Conversation,
) -> dict[str, Any]:
    """Load the authoritative persisted ``preview_order`` tool result."""
    event = session.scalar(
        select(ConversationEvent).where(
            ConversationEvent.id == approval.preview_event_id,
            ConversationEvent.conversation_id == conversation.id,
        )
    )
    if event is None or event.turn_id != approval.turn_id:
        _invalidate(approval)
        raise ApprovalInvalidatedError("Order approval no longer matches its preview.")
    payload = event.payload
    if (
        not isinstance(payload, dict)
        or payload.get("tool_name") != "preview_order"
        or payload.get("success") is not True
        or "tool_call_id" not in payload
    ):
        _invalidate(approval)
        raise ApprovalInvalidatedError("Order approval preview event is invalid.")
    try:
        tool_call_id = UUID(str(payload["tool_call_id"]))
    except (TypeError, ValueError):
        _invalidate(approval)
        raise ApprovalInvalidatedError("Order approval preview event is invalid.")

    tool_call = session.get(ConversationToolCall, tool_call_id)
    if (
        tool_call is None
        or tool_call.conversation_id != conversation.id
        or tool_call.turn_id != approval.turn_id
        or tool_call.tool_name != "preview_order"
        or tool_call.status is not ToolCallStatus.SUCCEEDED
        or not isinstance(tool_call.result_payload, dict)
    ):
        _invalidate(approval)
        raise ApprovalInvalidatedError("Order approval preview result is invalid.")

    result_payload = dict(tool_call.result_payload)
    total = _parse_total(result_payload.get("total"))
    if total is None or total != approval.total_amount:
        _invalidate(approval)
        raise ApprovalInvalidatedError("Order approval total no longer matches.")
    token = result_payload.get("confirmation_token")
    if (
        not isinstance(token, str)
        or not token.strip()
        or _token_hash(token.strip()) != approval.m3_confirmation_token_hash
    ):
        _invalidate(approval)
        raise ApprovalInvalidatedError("Order approval token no longer matches.")
    return result_payload



def confirm_high_value(
    session: Session,
    *,
    conversation_id: UUID,
    user_id: UUID,
    approval_id: UUID,
    now: datetime | None = None,
) -> ConversationOrderApproval:
    """Atomically transition a PENDING approval to HIGH_VALUE_CONFIRMED."""
    # Local import keeps the modules importable regardless of import order.
    from app.services.orders import OrderServiceError, _load_quote

    current_time = _now_or(now)
    _lock_user(session, user_id)
    try:
        conversation = get_owned_conversation(
            session,
            conversation_id=conversation_id,
            user_id=user_id,
            lock=True,
        )
    except ConversationNotFoundError as error:
        raise ApprovalNotFoundError("Order approval not found.") from error
    if conversation.status is not ConversationStatus.ACTIVE:
        raise ApprovalNotConfirmableError(
            "Order approval cannot be confirmed for an archived conversation."
        )

    approval = session.scalar(
        select(ConversationOrderApproval)
        .where(
            ConversationOrderApproval.id == approval_id,
            ConversationOrderApproval.conversation_id == conversation.id,
            ConversationOrderApproval.user_id == user_id,
        )
        .with_for_update()
    )
    if approval is None:
        raise ApprovalNotFoundError("Order approval not found.")

    turn = session.get(ConversationTurn, approval.turn_id)
    if turn is None or turn.conversation_id != conversation.id:
        raise ApprovalNotFoundError("Order approval not found.")

    result_payload = _load_preview_tool_result(
        session,
        approval=approval,
        conversation=conversation,
    )
    notes = result_payload.get("notes")
    if notes is not None and not isinstance(notes, str):
        _invalidate(approval)
        raise ApprovalInvalidatedError("Order approval preview notes are invalid.")

    try:
        quote = _load_quote(
            session,
            user_id=user_id,
            address_id=approval.address_id,
            notes=notes,
            lock_user=False,
        )
    except OrderServiceError as error:
        _invalidate(approval)
        raise ApprovalStaleError(
            "Order preview is stale; create a new preview."
        ) from error

    try:
        validate_approval_for_confirmation(
            approval,
            quote=quote,
            now=current_time,
            user_id=user_id,
            conversation_id=conversation.id,
        )
    except ApprovalExpiredError:
        approval.status = ConversationApprovalStatus.EXPIRED
        raise
    except ApprovalInvalidatedError:
        raise
    except ApprovalStaleError:
        _invalidate(approval)
        raise

    confirmation = session.scalar(
        select(OrderConfirmation)
        .where(
            OrderConfirmation.user_id == user_id,
            OrderConfirmation.token_hash == approval.m3_confirmation_token_hash,
        )
        .with_for_update()
    )
    if (
        confirmation is None
        or confirmation.used_at is not None
        or confirmation.order_id is not None
        or confirmation.expires_at <= current_time
        or confirmation.expires_at != approval.m3_confirmation_expires_at
        or confirmation.preview_fingerprint != quote.fingerprint
        or confirmation.address_id != approval.address_id
        or confirmation.cart_id != quote.cart.id
        or confirmation.cart_revision != quote.cart.revision
    ):
        _invalidate(approval)
        raise ApprovalInvalidatedError(
            "Order preview confirmation is invalid or expired."
        )

    approval.status = ConversationApprovalStatus.HIGH_VALUE_CONFIRMED
    approval.first_confirmed_at = approval.first_confirmed_at or current_time
    approval.high_value_confirmed_at = current_time
    session.flush()

    append_conversation_event(
        session,
        conversation=conversation,
        event_type=ConversationEventType.CONFIRMATION_REQUIRED,
        payload=ApprovalConfirmedPayload(
            approval_id=approval.id,
            status=ConversationApprovalStatus.HIGH_VALUE_CONFIRMED,
            total_amount=approval.total_amount,
            confirmed_at=current_time,
            expires_at=approval.expires_at,
        ),
        turn_id=turn.id,
        message_id=turn.user_message_id,
    )
    return approval



def find_approved_for_quote(
    session: Session,
    *,
    user_id: UUID,
    confirmation_token_hash: str,
    quote: Any,
    now: datetime | None = None,
) -> ConversationOrderApproval | None:
    """Return the still-valid HIGH_VALUE_CONFIRMED approval for this quote."""
    current_time = _now_or(now)
    approvals = session.scalars(
        select(ConversationOrderApproval)
        .where(
            ConversationOrderApproval.user_id == user_id,
            ConversationOrderApproval.m3_confirmation_token_hash
            == confirmation_token_hash,
            ConversationOrderApproval.status
            == ConversationApprovalStatus.HIGH_VALUE_CONFIRMED,
        )
        .order_by(ConversationOrderApproval.created_at.desc())
        .with_for_update()
    ).all()
    for approval in approvals:
        if quote_matches_approval(approval, quote, current_time):
            return approval
    return None


def consume(
    session: Session,
    *,
    approval: ConversationOrderApproval,
    now: datetime | None = None,
) -> None:
    """Mark a confirmed approval CONSUMED inside the placement transaction."""
    current_time = _now_or(now)
    if approval.status is not ConversationApprovalStatus.HIGH_VALUE_CONFIRMED:
        raise ApprovalNotConfirmableError("Order approval has not been confirmed.")
    if approval_is_expired(approval, current_time):
        raise ApprovalExpiredError("Order approval has expired.")
    approval.status = ConversationApprovalStatus.CONSUMED
    session.flush()


def invalidate_for_user(
    session: Session,
    *,
    user_id: UUID,
    now: datetime | None = None,
) -> int:
    """Invalidate all still-active approvals after cart/profile/address changes."""
    current_time = _now_or(now)
    result = session.execute(
        update(ConversationOrderApproval)
        .where(
            ConversationOrderApproval.user_id == user_id,
            ConversationOrderApproval.status.in_(_ACTIVE_APPROVAL_STATUSES),
            ConversationOrderApproval.expires_at > current_time,
        )
        .values(status=ConversationApprovalStatus.INVALIDATED)
    )
    return result.rowcount or 0


def invalidate_for_confirmation_token_hash(
    session: Session,
    *,
    user_id: UUID,
    confirmation_token_hash: str,
    now: datetime | None = None,
) -> int:
    """Invalidate the approvals bound to one preview token (stale preview)."""
    current_time = _now_or(now)
    result = session.execute(
        update(ConversationOrderApproval)
        .where(
            ConversationOrderApproval.user_id == user_id,
            ConversationOrderApproval.m3_confirmation_token_hash
            == confirmation_token_hash,
            ConversationOrderApproval.status.in_(_ACTIVE_APPROVAL_STATUSES),
            ConversationOrderApproval.expires_at > current_time,
        )
        .values(status=ConversationApprovalStatus.INVALIDATED)
    )
    return result.rowcount or 0

