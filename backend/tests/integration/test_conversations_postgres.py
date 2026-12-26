from concurrent.futures import ThreadPoolExecutor
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.models import (
    Conversation,
    ConversationEvent,
    ConversationEventType,
    ConversationMessage,
    ConversationMessageRole,
    ConversationToolCall,
    ConversationTurn,
    ConversationTurnStatus,
    ToolCallStatus,
    ToolSideEffectClass,
)
from app.schemas.conversations import TurnQueuedPayload
from app.services.conversations import append_conversation_event, get_owned_conversation

pytestmark = pytest.mark.integration


def _signup(client, label: str) -> tuple[UUID, str]:
    email = f"{label}-{uuid4().hex}@example.com"
    password = "conversation-test-password"
    response = client.post(
        "/api/auth/signup",
        json={
            "email": email,
            "password": password,
            "first_name": "Conversation",
            "diet_type": "veg",
            "dietary_preferences": [],
            "allergens": [],
        },
    )
    assert response.status_code == 201
    login = client.post("/api/auth/login", json={"email": email, "password": password})
    assert login.status_code == 200
    return UUID(response.json()["id"]), login.json()["token"]


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_conversation_crud_archive_and_user_isolation(evaluator_integration_client):
    client, _ = evaluator_integration_client
    _, token = _signup(client, "conversation-owner")
    _, other_token = _signup(client, "conversation-other")
    created = client.post(
        "/api/genie/conversations",
        headers=_headers(token),
        json={"title": "Dinner"},
    )
    assert created.status_code == 201
    conversation_id = created.json()["id"]

    assert client.get(
        f"/api/genie/conversations/{conversation_id}", headers=_headers(other_token)
    ).status_code == 404
    assert client.get("/api/genie/conversations", headers=_headers(token)).json()["total"] == 1
    assert client.delete(
        f"/api/genie/conversations/{conversation_id}", headers=_headers(token)
    ).status_code == 204
    assert client.post(
        f"/api/genie/conversations/{conversation_id}/messages",
        headers=_headers(token),
        json={"content": "Hello", "client_request_id": str(uuid4())},
    ).status_code == 409


def test_message_acceptance_is_idempotent_and_persists_queue_event(evaluator_integration_client):
    client, database = evaluator_integration_client
    _, token = _signup(client, "conversation-message")
    created = client.post("/api/genie/conversations", headers=_headers(token), json={})
    conversation_id = created.json()["id"]
    request_id = str(uuid4())
    payload = {"content": "Find dinner", "client_request_id": request_id}

    first = client.post(
        f"/api/genie/conversations/{conversation_id}/messages", headers=_headers(token), json=payload
    )
    second = client.post(
        f"/api/genie/conversations/{conversation_id}/messages", headers=_headers(token), json=payload
    )
    assert first.status_code == second.status_code == 202
    assert first.json()["duplicate"] is False
    assert second.json()["duplicate"] is True
    assert first.json()["turn"]["id"] == second.json()["turn"]["id"]
    with database.session_factory() as session:
        conversation = session.get(Conversation, UUID(conversation_id))
        assert conversation is not None
        assert conversation.next_event_sequence == 2
        turns = session.scalars(
            select(ConversationTurn).where(ConversationTurn.conversation_id == conversation.id)
        ).all()
        events = session.scalars(
            select(ConversationEvent).where(ConversationEvent.conversation_id == conversation.id)
        ).all()
        assert len(turns) == len(events) == 1
        assert events[0].sequence_number == 1
        assert events[0].payload == {"kind": "turn_queued", "turn_id": str(turns[0].id)}


def test_active_turn_blocks_new_message(evaluator_integration_client):
    client, _ = evaluator_integration_client
    _, token = _signup(client, "conversation-active-turn")
    conversation_id = client.post(
        "/api/genie/conversations", headers=_headers(token), json={}
    ).json()["id"]
    assert client.post(
        f"/api/genie/conversations/{conversation_id}/messages",
        headers=_headers(token),
        json={"content": "First", "client_request_id": str(uuid4())},
    ).status_code == 202
    assert client.post(
        f"/api/genie/conversations/{conversation_id}/messages",
        headers=_headers(token),
        json={"content": "Second", "client_request_id": str(uuid4())},
    ).status_code == 409


def test_event_replay_orders_events_and_respects_cursor(evaluator_integration_client):
    client, _ = evaluator_integration_client
    _, token = _signup(client, "conversation-event-replay")
    conversation_id = client.post(
        "/api/genie/conversations", headers=_headers(token), json={}
    ).json()["id"]
    accepted = client.post(
        f"/api/genie/conversations/{conversation_id}/messages",
        headers=_headers(token),
        json={"content": "First", "client_request_id": str(uuid4())},
    )
    assert accepted.status_code == 202

    replay = client.get(
        f"/api/genie/conversations/{conversation_id}/events?after_sequence=0&limit=200",
        headers=_headers(token),
    )
    assert replay.status_code == 200
    assert [event["sequence_number"] for event in replay.json()["items"]] == [1]
    assert replay.json()["items"][0]["payload"]["kind"] == "turn_queued"
    assert client.get(
        f"/api/genie/conversations/{conversation_id}/events?after_sequence=1",
        headers=_headers(token),
    ).json()["items"] == []


def test_concurrent_event_appends_allocate_unique_ordered_sequences(
    evaluator_integration_client,
):
    client, database = evaluator_integration_client
    user_id, token = _signup(client, "conversation-event-sequences")
    conversation_id = UUID(
        client.post("/api/genie/conversations", headers=_headers(token), json={}).json()["id"]
    )

    def append_one() -> int:
        with database.session_factory.begin() as session:
            conversation = get_owned_conversation(
                session,
                conversation_id=conversation_id,
                user_id=user_id,
            )
            event = append_conversation_event(
                session,
                conversation=conversation,
                event_type=ConversationEventType.TURN_QUEUED,
                payload=TurnQueuedPayload(turn_id=uuid4()),
            )
            return event.sequence_number

    with ThreadPoolExecutor(max_workers=2) as executor:
        sequences = list(executor.map(lambda _: append_one(), range(2)))

    assert sorted(sequences) == [1, 2]
    with database.session_factory() as session:
        events = session.scalars(
            select(ConversationEvent)
            .where(ConversationEvent.conversation_id == conversation_id)
            .order_by(ConversationEvent.sequence_number)
        ).all()
        assert [event.sequence_number for event in events] == [1, 2]


def test_rolled_back_event_append_leaves_no_event_or_sequence_increment(
    evaluator_integration_client,
):
    client, database = evaluator_integration_client
    user_id, token = _signup(client, "conversation-event-rollback")
    conversation_id = UUID(
        client.post("/api/genie/conversations", headers=_headers(token), json={}).json()["id"]
    )
    session = database.session_factory()
    try:
        conversation = get_owned_conversation(
            session,
            conversation_id=conversation_id,
            user_id=user_id,
        )
        append_conversation_event(
            session,
            conversation=conversation,
            event_type=ConversationEventType.TURN_QUEUED,
            payload=TurnQueuedPayload(turn_id=uuid4()),
        )
        session.rollback()
    finally:
        session.close()

    with database.session_factory() as verification_session:
        conversation = verification_session.get(Conversation, conversation_id)
        assert conversation is not None
        assert conversation.next_event_sequence == 1
        assert verification_session.scalars(
            select(ConversationEvent).where(ConversationEvent.conversation_id == conversation_id)
        ).all() == []


def test_tool_call_and_assistant_message_constraints(evaluator_integration_client):
    client, database = evaluator_integration_client
    _, token = _signup(client, "conversation-tool-constraints")
    conversation_id = UUID(
        client.post("/api/genie/conversations", headers=_headers(token), json={}).json()["id"]
    )

    with database.session_factory.begin() as session:
        user_msg_1 = ConversationMessage(
            id=uuid4(),
            conversation_id=conversation_id,
            role=ConversationMessageRole.USER,
            content="First",
        )
        user_msg_2 = ConversationMessage(
            id=uuid4(),
            conversation_id=conversation_id,
            role=ConversationMessageRole.USER,
            content="Second",
        )
        assistant_msg = ConversationMessage(
            id=uuid4(),
            conversation_id=conversation_id,
            role=ConversationMessageRole.ASSISTANT,
            content="Done",
        )
        session.add_all((user_msg_1, user_msg_2, assistant_msg))
        session.flush()
        turn_1 = ConversationTurn(
            id=uuid4(),
            conversation_id=conversation_id,
            user_message_id=user_msg_1.id,
            assistant_message_id=assistant_msg.id,
            client_request_id=uuid4(),
            status=ConversationTurnStatus.COMPLETED,
        )
        turn_2 = ConversationTurn(
            id=uuid4(),
            conversation_id=conversation_id,
            user_message_id=user_msg_2.id,
            client_request_id=uuid4(),
            status=ConversationTurnStatus.COMPLETED,
        )
        session.add_all((turn_1, turn_2))
        session.flush()
        turn_1_id = turn_1.id
        turn_2_id = turn_2.id
        user_msg_2_id = user_msg_2.id
        assistant_msg_id = assistant_msg.id
        session.add(
            ConversationToolCall(
                id=uuid4(),
                conversation_id=conversation_id,
                turn_id=turn_1_id,
                step_key="0:search_restaurants:abc123",
                tool_name="search_restaurants",
                side_effect_class=ToolSideEffectClass.READ_ONLY,
                arguments_hash="a" * 64,
                status=ToolCallStatus.STARTED,
                attempt_count=1,
            )
        )

    # Duplicate (turn_id, step_key) must fail.
    with pytest.raises(IntegrityError):
        with database.session_factory.begin() as session:
            session.add(
                ConversationToolCall(
                    id=uuid4(),
                    conversation_id=conversation_id,
                    turn_id=turn_1_id,
                    step_key="0:search_restaurants:abc123",
                    tool_name="search_restaurants",
                    side_effect_class=ToolSideEffectClass.READ_ONLY,
                    arguments_hash="a" * 64,
                    status=ToolCallStatus.STARTED,
                    attempt_count=1,
                )
            )

    # Non-positive attempt_count must fail.
    with pytest.raises(IntegrityError):
        with database.session_factory.begin() as session:
            session.add(
                ConversationToolCall(
                    id=uuid4(),
                    conversation_id=conversation_id,
                    turn_id=turn_1_id,
                    step_key="1:view_cart:def456",
                    tool_name="view_cart",
                    side_effect_class=ToolSideEffectClass.READ_ONLY,
                    arguments_hash="b" * 64,
                    status=ToolCallStatus.STARTED,
                    attempt_count=0,
                )
            )

    # Reusing the same assistant_message_id across two turns must fail.
    with pytest.raises(IntegrityError):
        with database.session_factory.begin() as session:
            turn_2_row = session.get(ConversationTurn, turn_2_id)
            assert turn_2_row is not None
            turn_2_row.assistant_message_id = assistant_msg_id

    # assistant_message_id == user_message_id must fail.
    with pytest.raises(IntegrityError):
        with database.session_factory.begin() as session:
            turn_2_row = session.get(ConversationTurn, turn_2_id)
            assert turn_2_row is not None
            turn_2_row.assistant_message_id = user_msg_2_id




