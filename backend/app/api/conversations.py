import json
import time
from collections.abc import AsyncIterator
from typing import Annotated
from uuid import UUID, uuid4

import anyio
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app import database
from app.database import get_db
from app.models import (
    Conversation,
    ConversationEvent,
    ConversationEventType,
    ConversationMessage,
    ConversationStatus,
    ConversationToolCall,
    ConversationTurn,
    ConversationTurnStatus,
    ToolCallStatus,
    ToolSideEffectClass,
    User,
)
from app.models.common import utc_now
from app.schemas.conversations import (
    ConversationApprovalRead,
    ConversationDetailResponse,
    ConversationEventRead,
    ConversationEventsResponse,
    ConversationListResponse,
    ConversationMessagesResponse,
    ConversationRead,
    ConversationTurnRead,
    CreateConversationRequest,
    ErrorPayload,
    MessageAcceptedResponse,
    SendConversationMessageRequest,
)
from app.security.dependencies import get_current_user
from app.services.conversations import (
    ConversationArchivedError,
    ConversationNotFoundError,
    ConversationTurnInProgressError,
    accept_user_message,
    append_conversation_event,
    get_owned_conversation,
    pop_committed_event_notifications,
)
from app.services.conversation_notifications import open_subscription, publish_notifications
from app.services.order_approvals import (
    ApprovalNotFoundError,
    OrderApprovalError,
    confirm_high_value,
)
from app.worker.service import UNKNOWN_CART_MESSAGE, UNKNOWN_ORDER_MESSAGE

router = APIRouter(prefix="/api/genie/conversations", tags=["genie conversations"])
_EVENT_PAGE_LIMIT = 200
_STREAM_POLL_SECONDS = 1.0
_STREAM_HEARTBEAT_SECONDS = 15.0


def _not_found() -> HTTPException:
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")


@router.post("", response_model=ConversationRead, status_code=status.HTTP_201_CREATED)
def create_conversation(
    request: CreateConversationRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> Conversation:
    conversation = Conversation(
        id=uuid4(),
        user_id=current_user.id,
        title=request.title,
        status=ConversationStatus.ACTIVE,
    )
    try:
        db.add(conversation)
        db.commit()
        db.refresh(conversation)
    except Exception:
        db.rollback()
        raise
    return conversation


@router.get("", response_model=ConversationListResponse)
def list_conversations(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    include_archived: bool = False,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ConversationListResponse:
    conditions = [Conversation.user_id == current_user.id]
    if not include_archived:
        conditions.append(Conversation.status == ConversationStatus.ACTIVE)
    total = db.scalar(select(func.count()).select_from(Conversation).where(*conditions)) or 0
    conversations = db.scalars(
        select(Conversation)
        .where(*conditions)
        .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
        .offset(offset)
        .limit(limit)
    ).all()
    return ConversationListResponse(
        items=[ConversationRead.model_validate(item) for item in conversations],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{conversation_id}", response_model=ConversationDetailResponse)
def read_conversation(
    conversation_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ConversationDetailResponse:
    try:
        conversation = get_owned_conversation(db, conversation_id=conversation_id, user_id=current_user.id)
    except ConversationNotFoundError as error:
        raise _not_found() from error
    conditions = [ConversationMessage.conversation_id == conversation.id]
    total = db.scalar(select(func.count()).select_from(ConversationMessage).where(*conditions)) or 0
    messages = db.scalars(
        select(ConversationMessage)
        .where(*conditions)
        .order_by(ConversationMessage.created_at.asc(), ConversationMessage.id.asc())
        .offset(offset)
        .limit(limit)
    ).all()
    return ConversationDetailResponse(
        **ConversationRead.model_validate(conversation).model_dump(),
        messages=ConversationMessagesResponse(
            items=messages,
            total=total,
            limit=limit,
            offset=offset,
        ),
    )


@router.post("/{conversation_id}/messages", response_model=MessageAcceptedResponse, status_code=status.HTTP_202_ACCEPTED)
def send_message(
    conversation_id: UUID,
    request: SendConversationMessageRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> MessageAcceptedResponse:
    try:
        message, turn, duplicate = accept_user_message(
            db,
            conversation_id=conversation_id,
            user_id=current_user.id,
            content=request.content,
            client_request_id=request.client_request_id,
        )
        db.commit()
        publish_notifications(pop_committed_event_notifications(db))
        return MessageAcceptedResponse(message=message, turn=turn, duplicate=duplicate)
    except ConversationNotFoundError as error:
        db.rollback()
        raise _not_found() from error
    except ConversationArchivedError as error:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error)) from error
    except ConversationTurnInProgressError as error:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error)) from error
    except IntegrityError as error:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Conversation message could not be queued.",
        ) from error


@router.get("/{conversation_id}/events", response_model=ConversationEventsResponse)
def replay_events(
    conversation_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    after_sequence: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=_EVENT_PAGE_LIMIT)] = _EVENT_PAGE_LIMIT,
) -> ConversationEventsResponse:
    try:
        conversation = get_owned_conversation(
            db,
            conversation_id=conversation_id,
            user_id=current_user.id,
        )
    except ConversationNotFoundError as error:
        raise _not_found() from error
    events = db.scalars(
        select(ConversationEvent)
        .where(
            ConversationEvent.conversation_id == conversation.id,
            ConversationEvent.sequence_number > after_sequence,
        )
        .order_by(ConversationEvent.sequence_number.asc())
        .limit(limit + 1)
    ).all()
    has_more = len(events) > limit
    page = events[:limit]
    next_after_sequence = page[-1].sequence_number if has_more and page else None
    return ConversationEventsResponse(
        items=[ConversationEventRead.model_validate(event) for event in page],
        limit=limit,
        after_sequence=after_sequence,
        next_after_sequence=next_after_sequence,
        has_more=has_more,
    )


def _parse_last_event_id(last_event_id: str | None, fallback: int) -> int:
    if last_event_id is None:
        return fallback
    try:
        value = int(last_event_id)
    except ValueError:
        return fallback
    return value if value >= 0 else fallback


def _load_durable_events(conversation_id: UUID, user_id: UUID, after_sequence: int) -> list[ConversationEventRead]:
    """Open and close a short-lived session for one durable stream poll."""
    with database.SessionLocal() as session:
        get_owned_conversation(
            session,
            conversation_id=conversation_id,
            user_id=user_id,
        )
        events = session.scalars(
            select(ConversationEvent)
            .where(
                ConversationEvent.conversation_id == conversation_id,
                ConversationEvent.sequence_number > after_sequence,
            )
            .order_by(ConversationEvent.sequence_number.asc())
        ).all()
        return [ConversationEventRead.model_validate(event) for event in events]


def _format_sse_event(event: ConversationEventRead) -> str:
    payload = event.payload.model_dump(mode="json")
    return (
        f"id: {event.sequence_number}\n"
        f"event: {payload['kind']}\n"
        f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"
    )


async def _event_stream(
    request: Request,
    *,
    conversation_id: UUID,
    user_id: UUID,
    after_sequence: int,
) -> AsyncIterator[str]:
    """Subscribe first, then replay and periodically reconcile from PostgreSQL."""
    subscription = await anyio.to_thread.run_sync(open_subscription, conversation_id)
    cursor = after_sequence
    last_heartbeat = time.monotonic()
    try:
        while not await request.is_disconnected():
            try:
                events = await anyio.to_thread.run_sync(
                    _load_durable_events,
                    conversation_id,
                    user_id,
                    cursor,
                )
            except ConversationNotFoundError:
                return
            for event in events:
                if event.sequence_number <= cursor:
                    continue
                cursor = event.sequence_number
                yield _format_sse_event(event)

            now = time.monotonic()
            if now - last_heartbeat >= _STREAM_HEARTBEAT_SECONDS:
                yield ": heartbeat\n\n"
                last_heartbeat = now
            await anyio.to_thread.run_sync(subscription.wait, _STREAM_POLL_SECONDS)
    finally:
        await anyio.to_thread.run_sync(subscription.close)


@router.get("/{conversation_id}/stream")
async def stream_events(
    conversation_id: UUID,
    request: Request,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    after_sequence: Annotated[int, Query(ge=0)] = 0,
) -> StreamingResponse:
    authenticated_user_id = current_user.id
    try:
        get_owned_conversation(
            db,
            conversation_id=conversation_id,
            user_id=authenticated_user_id,
        )
    except ConversationNotFoundError as error:
        raise _not_found() from error
    finally:
        # Release the request session before the stream starts. Every stream poll opens its own session.
        db.rollback()

    cursor = _parse_last_event_id(request.headers.get("Last-Event-ID"), after_sequence)
    return StreamingResponse(
        _event_stream(
            request,
            conversation_id=conversation_id,
            user_id=authenticated_user_id,
            after_sequence=cursor,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/{conversation_id}/turns/{turn_id}", response_model=ConversationTurnRead)
def read_turn(
    conversation_id: UUID,
    turn_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> ConversationTurn:
    turn = db.scalar(
        select(ConversationTurn)
        .join(Conversation)
        .where(
            ConversationTurn.id == turn_id,
            ConversationTurn.conversation_id == conversation_id,
            Conversation.user_id == current_user.id,
        )
    )
    if turn is None:
        raise _not_found()
    return turn


@router.post(
    "/{conversation_id}/approvals/{approval_id}/confirm",
    response_model=ConversationApprovalRead,
)
def confirm_order_approval(
    conversation_id: UUID,
    approval_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> ConversationApprovalRead:
    """Confirm one high-value order approval owned by the authenticated user.

    All authoritative values (user, conversation, approval, quote fingerprint,
    totals, token state) are loaded server-side; the request body is ignored.
    """
    try:
        approval = confirm_high_value(
            db,
            conversation_id=conversation_id,
            user_id=current_user.id,
            approval_id=approval_id,
        )
        db.commit()
        publish_notifications(pop_committed_event_notifications(db))
        return ConversationApprovalRead.model_validate(approval)
    except ApprovalNotFoundError as error:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Order approval not found.",
        ) from error
    except OrderApprovalError as error:
        if getattr(error, "persists_state", False):
            # Persist the EXPIRED/INVALIDATED state transition, mirroring the
            # stale-preview handling of the order checkout endpoint.
            db.commit()
        else:
            db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error
    except Exception:
        db.rollback()
        raise


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def archive_conversation(
    conversation_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> Response:
    try:
        conversation = get_owned_conversation(
            db,
            conversation_id=conversation_id,
            user_id=current_user.id,
            lock=True,
        )
    except ConversationNotFoundError as error:
        raise _not_found() from error
    try:
        active_turn = db.scalar(
            select(ConversationTurn)
            .where(
                ConversationTurn.conversation_id == conversation.id,
                ConversationTurn.status.in_(
                    (ConversationTurnStatus.QUEUED, ConversationTurnStatus.RUNNING)
                ),
            )
            .with_for_update()
        )
        if active_turn is not None:
            now = utc_now()
            tool_calls = db.scalars(
                select(ConversationToolCall)
                .where(ConversationToolCall.turn_id == active_turn.id)
                .order_by(ConversationToolCall.step_key.asc(), ConversationToolCall.id.asc())
                .with_for_update()
            ).all()

            uncertain_call: ConversationToolCall | None = None
            for call in tool_calls:
                if call.side_effect_class is ToolSideEffectClass.READ_ONLY:
                    continue
                if call.status in (ToolCallStatus.STARTED, ToolCallStatus.UNKNOWN_OUTCOME):
                    call.status = ToolCallStatus.UNKNOWN_OUTCOME
                    call.completed_at = call.completed_at or now
                    if uncertain_call is None or (
                        call.side_effect_class is ToolSideEffectClass.IRREVERSIBLE
                    ):
                        uncertain_call = call

            active_turn.cancel_requested_at = active_turn.cancel_requested_at or now
            active_turn.completed_at = now
            active_turn.worker_id = None
            active_turn.lease_token = None
            active_turn.lease_expires_at = None
            active_turn.heartbeat_at = None

            if uncertain_call is not None:
                if uncertain_call.side_effect_class is ToolSideEffectClass.IRREVERSIBLE:
                    code, message = "order_outcome_unknown", UNKNOWN_ORDER_MESSAGE
                else:
                    code, message = "tool_outcome_unknown", UNKNOWN_CART_MESSAGE
                active_turn.status = ConversationTurnStatus.FAILED
                active_turn.failure_code = code
                active_turn.failure_detail = message
            else:
                code = "turn_cancelled"
                message = "Turn was cancelled because the conversation was archived."
                active_turn.status = ConversationTurnStatus.CANCELLED
                active_turn.failure_code = code
                active_turn.failure_detail = message

            db.flush()
            append_conversation_event(
                db,
                conversation=conversation,
                event_type=ConversationEventType.ERROR,
                payload=ErrorPayload(
                    code=code,
                    message=message,
                    retryable=False,
                ),
                turn_id=active_turn.id,
                message_id=active_turn.user_message_id,
                allow_archived=True,
            )
        conversation.status = ConversationStatus.ARCHIVED
        db.commit()
        publish_notifications(pop_committed_event_notifications(db))
    except Exception:
        db.rollback()
        raise
    return Response(status_code=status.HTTP_204_NO_CONTENT)
