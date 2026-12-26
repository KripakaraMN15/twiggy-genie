import json
from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import (
    Conversation,
    ConversationEvent,
    ConversationEventType,
    ConversationMessage,
    ConversationMessageRole,
    ConversationStatus,
    ConversationTurn,
    ConversationTurnStatus,
)
from app.models.common import utc_now
from app.schemas.conversations import ConversationEventPayload, TurnQueuedPayload
from app.services.conversation_notifications import ConversationEventNotification


class ConversationNotFoundError(LookupError):
    pass


class ConversationArchivedError(ValueError):
    pass


class ConversationTurnInProgressError(ValueError):
    pass


def get_owned_conversation(
    session: Session,
    *,
    conversation_id: UUID,
    user_id: UUID,
    lock: bool = False,
) -> Conversation:
    statement = select(Conversation).where(
        Conversation.id == conversation_id,
        Conversation.user_id == user_id,
    )
    if lock:
        statement = statement.with_for_update()
    conversation = session.scalar(statement)
    if conversation is None:
        raise ConversationNotFoundError("Conversation not found.")
    return conversation


def append_conversation_event(
    session: Session,
    *,
    conversation: Conversation,
    event_type: ConversationEventType,
    payload: ConversationEventPayload,
    turn_id: UUID | None = None,
    message_id: UUID | None = None,
    allow_archived: bool = False,
) -> ConversationEvent:
    """Append one validated event inside the caller-owned transaction."""
    if _payload_event_type(payload) is not event_type:
        raise ValueError("Event type does not match payload kind.")
    encoded_payload = payload.model_dump(mode="json")
    if len(json.dumps(encoded_payload, separators=(",", ":")).encode("utf-8")) > 32_768:
        raise ValueError("Event payload exceeds the 32 KiB limit.")

    locked_conversation = session.scalar(
        select(Conversation)
        .where(Conversation.id == conversation.id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if locked_conversation is None:
        raise ConversationNotFoundError("Conversation not found.")
    if locked_conversation.status is ConversationStatus.ARCHIVED and not allow_archived:
        raise ConversationArchivedError("Archived conversations cannot accept events.")

    sequence_number = locked_conversation.next_event_sequence
    locked_conversation.next_event_sequence += 1
    event = ConversationEvent(
        id=uuid4(),
        conversation_id=locked_conversation.id,
        turn_id=turn_id,
        message_id=message_id,
        sequence_number=sequence_number,
        event_type=event_type,
        payload=encoded_payload,
        created_at=utc_now(),
    )
    session.add(event)
    session.flush()
    session.info.setdefault("conversation_event_notifications", []).append(
        ConversationEventNotification(
            conversation_id=locked_conversation.id,
            sequence_number=sequence_number,
        )
    )
    return event


def pop_committed_event_notifications(session: Session) -> tuple[ConversationEventNotification, ...]:
    """Return pending wake-ups after, and only after, the caller commits its transaction."""
    notifications = session.info.pop("conversation_event_notifications", ())
    return tuple(notifications)


def accept_user_message(
    session: Session,
    *,
    conversation_id: UUID,
    user_id: UUID,
    content: str,
    client_request_id: UUID,
) -> tuple[ConversationMessage, ConversationTurn, bool]:
    """Persist a user turn and its queue event in one caller-owned transaction."""
    conversation = get_owned_conversation(
        session,
        conversation_id=conversation_id,
        user_id=user_id,
        lock=True,
    )
    existing_turn = session.scalar(
        select(ConversationTurn)
        .where(
            ConversationTurn.conversation_id == conversation.id,
            ConversationTurn.client_request_id == client_request_id,
        )
        .with_for_update()
    )
    if existing_turn is not None:
        return existing_turn.user_message, existing_turn, True

    if conversation.status is ConversationStatus.ARCHIVED:
        raise ConversationArchivedError("Archived conversations cannot accept messages.")

    active_turn = session.scalar(
        select(ConversationTurn.id).where(
            ConversationTurn.conversation_id == conversation.id,
            ConversationTurn.status.in_(
                (ConversationTurnStatus.QUEUED, ConversationTurnStatus.RUNNING)
            ),
        )
    )
    if active_turn is not None:
        raise ConversationTurnInProgressError("Conversation already has an active turn.")

    now = utc_now()
    message = ConversationMessage(
        id=uuid4(),
        conversation_id=conversation.id,
        role=ConversationMessageRole.USER,
        content=content,
        created_at=now,
    )
    turn = ConversationTurn(
        id=uuid4(),
        conversation_id=conversation.id,
        user_message_id=message.id,
        client_request_id=client_request_id,
        status=ConversationTurnStatus.QUEUED,
    )
    session.add_all((message, turn))
    session.flush()
    append_conversation_event(
        session,
        conversation=conversation,
        event_type=ConversationEventType.TURN_QUEUED,
        payload=TurnQueuedPayload(turn_id=turn.id),
        turn_id=turn.id,
        message_id=message.id,
    )
    return message, turn, False


def _payload_event_type(payload: ConversationEventPayload) -> ConversationEventType:
    event_types = {
        "turn_queued": ConversationEventType.TURN_QUEUED,
        "message_delta": ConversationEventType.MESSAGE_DELTA,
        "tool_started": ConversationEventType.TOOL_STARTED,
        "tool_result": ConversationEventType.TOOL_RESULT,
        "cart_updated": ConversationEventType.CART_UPDATED,
        "confirmation_required": ConversationEventType.CONFIRMATION_REQUIRED,
        "approval_confirmed": ConversationEventType.CONFIRMATION_REQUIRED,
        "error": ConversationEventType.ERROR,
        "completed": ConversationEventType.COMPLETED,
    }
    return event_types[payload.kind]
