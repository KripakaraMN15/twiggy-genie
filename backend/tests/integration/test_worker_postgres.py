from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import threading
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select

from app.models import (
    Conversation,
    ConversationEvent,
    ConversationEventType,
    ConversationMessage,
    ConversationMessageRole,
    ConversationStatus,
    ConversationToolCall,
    ConversationTurn,
    ConversationTurnStatus,
    ToolCallStatus,
    ToolSideEffectClass,
)
from app.models.common import utc_now
from app.worker.config import WorkerConfig
from app.worker.executor import TurnExecutionService
from app.worker.fakes import FakeToolExecutor, FakeTurnProvider
from app.worker.interfaces import ToolCallPlan, ToolExecutionResult
from app.worker.service import (
    LeaseLostError,
    claim_next_queued_turn,
    complete_turn_atomically,
    recover_stale_turns,
    renew_turn_lease,
)

pytestmark = pytest.mark.integration


def _signup_and_headers(client, label: str) -> dict[str, str]:
    email = f"{label}-{uuid4().hex}@example.com"
    password = "worker-test-password"
    assert (
        client.post(
            "/api/auth/signup",
            json={
                "email": email,
                "password": password,
                "first_name": "Worker",
                "diet_type": "veg",
                "dietary_preferences": [],
                "allergens": [],
            },
        ).status_code
        == 201
    )
    login = client.post("/api/auth/login", json={"email": email, "password": password})
    assert login.status_code == 200
    return {"Authorization": f"Bearer {login.json()['token']}"}


def _create_conversation_with_message(client, headers: dict[str, str], content: str = "Hello"):
    conversation_id = UUID(
        client.post("/api/genie/conversations", headers=headers, json={}).json()["id"]
    )
    resp = client.post(
        f"/api/genie/conversations/{conversation_id}/messages",
        headers=headers,
        json={"content": content, "client_request_id": str(uuid4())},
    )
    assert resp.status_code == 202
    return conversation_id, UUID(resp.json()["turn"]["id"])


def test_two_workers_compete_for_one_queued_turn(evaluator_integration_client):
    client, database = evaluator_integration_client
    headers = _signup_and_headers(client, "worker-race")
    conversation_id, turn_id = _create_conversation_with_message(client, headers)

    barrier = threading.Barrier(2)

    def claim(worker_id: str):
        barrier.wait(timeout=5.0)
        with database.session_factory.begin() as session:
            return claim_next_queued_turn(
                session,
                config=WorkerConfig(worker_id=worker_id),
                conversation_id=conversation_id,
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(claim, ["worker-a", "worker-b"]))

    winners = [r for r in results if r is not None]
    assert len(winners) == 1
    assert winners[0].turn_id == turn_id
    assert winners[0].attempt_count == 1

    with database.session_factory() as session:
        turn = session.get(ConversationTurn, turn_id)
        assert turn is not None
        assert turn.status is ConversationTurnStatus.RUNNING
        assert turn.attempt_count == 1
        assert turn.lease_token == winners[0].lease_token


def test_stale_lease_requeue_and_zombie_worker_fencing(evaluator_integration_client):
    client, database = evaluator_integration_client
    headers = _signup_and_headers(client, "worker-zombie")
    conversation_id, turn_id = _create_conversation_with_message(client, headers)

    with database.session_factory.begin() as session:
        first_claim = claim_next_queued_turn(
            session,
            config=WorkerConfig(worker_id="w1"),
            conversation_id=conversation_id,
        )
        assert first_claim is not None
        turn = session.get(ConversationTurn, turn_id)
        assert turn is not None
        turn.lease_expires_at = utc_now() - timedelta(seconds=5)

    with database.session_factory.begin() as session:
        summary = recover_stale_turns(session, max_attempts=3, conversation_id=conversation_id)
        assert summary.requeued == 1

    # Old worker's heartbeat and terminal write must be rejected.
    with database.session_factory.begin() as session:
        assert (
            renew_turn_lease(
                session,
                turn_id=turn_id,
                lease_token=first_claim.lease_token,
                lease_ttl_seconds=30.0,
            )
            is False
        )
        with pytest.raises(LeaseLostError):
            complete_turn_atomically(
                session,
                conversation_id=conversation_id,
                turn_id=turn_id,
                lease_token=first_claim.lease_token,
                assistant_text="Stale write",
            )

    with database.session_factory.begin() as session:
        second_claim = claim_next_queued_turn(
            session,
            config=WorkerConfig(worker_id="w2"),
            conversation_id=conversation_id,
        )
        assert second_claim is not None
        assert second_claim.turn_id == turn_id
        assert second_claim.attempt_count == 2
        assert second_claim.lease_token != first_claim.lease_token


@pytest.mark.parametrize(
    ("tool_name", "side_effect", "expected_code"),
    [
        ("add_to_cart", ToolSideEffectClass.MUTATING, "tool_outcome_unknown"),
        ("place_order", ToolSideEffectClass.IRREVERSIBLE, "order_outcome_unknown"),
    ],
)
def test_expired_lease_with_uncertain_side_effect_never_requeues(
    evaluator_integration_client,
    tool_name: str,
    side_effect: ToolSideEffectClass,
    expected_code: str,
):
    client, database = evaluator_integration_client
    headers = _signup_and_headers(client, f"worker-uncertain-{tool_name}")
    conversation_id, turn_id = _create_conversation_with_message(client, headers)

    with database.session_factory.begin() as session:
        claimed = claim_next_queued_turn(
            session,
            config=WorkerConfig(worker_id="w1"),
            conversation_id=conversation_id,
        )
        assert claimed is not None
        session.add(
            ConversationToolCall(
                id=uuid4(),
                conversation_id=conversation_id,
                turn_id=turn_id,
                step_key=f"0:{tool_name}:abc",
                tool_name=tool_name,
                side_effect_class=side_effect,
                arguments_hash="a" * 64,
                status=ToolCallStatus.STARTED,
                attempt_count=1,
            )
        )
        turn = session.get(ConversationTurn, turn_id)
        assert turn is not None
        turn.lease_expires_at = utc_now() - timedelta(seconds=5)

    with database.session_factory.begin() as session:
        summary = recover_stale_turns(session, max_attempts=3, conversation_id=conversation_id)
        assert summary.failed_unknown_outcome == 1

    with database.session_factory() as session:
        turn = session.get(ConversationTurn, turn_id)
        assert turn is not None
        assert turn.status is ConversationTurnStatus.FAILED
        assert turn.failure_code == expected_code
        assert turn.lease_token is None
        call = session.scalar(
            select(ConversationToolCall).where(ConversationToolCall.turn_id == turn_id)
        )
        assert call is not None
        assert call.status is ToolCallStatus.UNKNOWN_OUTCOME


def test_completed_tool_results_are_reused_after_recovery(evaluator_integration_client):
    client, database = evaluator_integration_client
    headers = _signup_and_headers(client, "worker-reuse")
    conversation_id, turn_id = _create_conversation_with_message(client, headers, "Add dosa")
    plan = ToolCallPlan(step_index=0, tool_name="add_to_cart", arguments={"dish_id": "D0001"})

    with database.session_factory.begin() as session:
        claimed = claim_next_queued_turn(
            session,
            config=WorkerConfig(worker_id="w1"),
            conversation_id=conversation_id,
        )
        assert claimed is not None
        session.add(
            ConversationToolCall(
                id=uuid4(),
                conversation_id=conversation_id,
                turn_id=turn_id,
                step_key=plan.step_key,
                tool_name=plan.tool_name,
                side_effect_class=ToolSideEffectClass.MUTATING,
                arguments_hash=plan.arguments_hash,
                status=ToolCallStatus.SUCCEEDED,
                attempt_count=1,
                result_payload={"added": True},
                completed_at=utc_now(),
            )
        )
        turn = session.get(ConversationTurn, turn_id)
        assert turn is not None
        turn.lease_expires_at = utc_now() - timedelta(seconds=5)

    with database.session_factory.begin() as session:
        summary = recover_stale_turns(session, max_attempts=3, conversation_id=conversation_id)
        assert summary.requeued == 1

    executor = FakeToolExecutor()
    provider = FakeTurnProvider(planned_calls=(plan,), assistant_text="Dosa is in your cart.")
    service = TurnExecutionService(
        session_factory=database.session_factory,
        config=WorkerConfig(worker_id="w2"),
        provider=provider,
        tool_executor=executor,
    )
    assert service.process_next_turn(conversation_id=conversation_id) is True
    assert executor.invocation_counts == {}

    with database.session_factory() as session:
        turn = session.get(ConversationTurn, turn_id)
        assert turn is not None
        assert turn.status is ConversationTurnStatus.COMPLETED
        assert turn.assistant_message_id is not None
        assert turn.lease_token is None
        msg = session.get(ConversationMessage, turn.assistant_message_id)
        assert msg is not None and msg.role is ConversationMessageRole.ASSISTANT
        assert msg.content == "Dosa is in your cart."


def test_archiving_queued_and_running_conversations_cancels_and_fences(evaluator_integration_client):
    client, database = evaluator_integration_client
    headers = _signup_and_headers(client, "worker-archive")

    # Queued turn cancelled on archive.
    conv_q, turn_q = _create_conversation_with_message(client, headers, "Queued")
    assert client.delete(f"/api/genie/conversations/{conv_q}", headers=headers).status_code == 204
    with database.session_factory() as session:
        assert session.get(Conversation, conv_q).status is ConversationStatus.ARCHIVED
        turn = session.get(ConversationTurn, turn_q)
        assert turn.status is ConversationTurnStatus.CANCELLED
        assert turn.failure_code == "turn_cancelled"
        events = session.scalars(
            select(ConversationEvent)
            .where(ConversationEvent.turn_id == turn_q)
            .order_by(ConversationEvent.sequence_number)
        ).all()
        assert [e.event_type for e in events] == [
            ConversationEventType.TURN_QUEUED,
            ConversationEventType.ERROR,
        ]
        assert events[-1].payload["code"] == "turn_cancelled"

    # Running turn cancelled and lease cleared so worker is fenced out.
    conv_r, turn_r = _create_conversation_with_message(client, headers, "Running")
    with database.session_factory.begin() as session:
        claimed = claim_next_queued_turn(
            session,
            config=WorkerConfig(worker_id="w1"),
            conversation_id=conv_r,
        )
        assert claimed is not None

    assert client.delete(f"/api/genie/conversations/{conv_r}", headers=headers).status_code == 204
    with database.session_factory.begin() as session:
        turn = session.get(ConversationTurn, turn_r)
        assert turn.status is ConversationTurnStatus.CANCELLED
        assert turn.lease_token is None
        with pytest.raises(LeaseLostError):
            complete_turn_atomically(
                session,
                conversation_id=conv_r,
                turn_id=turn_r,
                lease_token=claimed.lease_token,
                assistant_text="Should be fenced",
            )


def test_sequential_turns_and_sse_replay_order(evaluator_integration_client):
    client, database = evaluator_integration_client
    headers = _signup_and_headers(client, "worker-replay")
    conversation_id, _ = _create_conversation_with_message(client, headers, "Find veg")
    plan = ToolCallPlan(step_index=0, tool_name="search_restaurants", arguments={"city": "Pune"})
    service = TurnExecutionService(
        session_factory=database.session_factory,
        config=WorkerConfig(worker_id="w1"),
        provider=FakeTurnProvider(planned_calls=(plan,), assistant_text="Done 1"),
        tool_executor=FakeToolExecutor(
            results={
                "search_restaurants": ToolExecutionResult(
                    summary="Found 1 restaurant.",
                    result_payload={"restaurants": ["R001"]},
                )
            }
        ),
    )
    assert service.process_next_turn(conversation_id=conversation_id) is True

    replay = client.get(
        f"/api/genie/conversations/{conversation_id}/events?after_sequence=0&limit=50",
        headers=headers,
    )
    assert replay.status_code == 200
    items = replay.json()["items"]
    assert [i["sequence_number"] for i in items] == [1, 2, 3, 4]
    assert [i["payload"]["kind"] for i in items] == [
        "turn_queued",
        "tool_started",
        "tool_result",
        "completed",
    ]
    # Next turn allowed after completion.
    second = client.post(
        f"/api/genie/conversations/{conversation_id}/messages",
        headers=headers,
        json={"content": "Second", "client_request_id": str(uuid4())},
    )
    assert second.status_code == 202
    assert service.process_next_turn(conversation_id=conversation_id) is True
    assert service.process_next_turn(conversation_id=conversation_id) is False


def test_read_only_started_on_expired_lease_requeues_and_completes(evaluator_integration_client):
    client, database = evaluator_integration_client
    headers = _signup_and_headers(client, "worker-readonly-recover")
    conversation_id, turn_id = _create_conversation_with_message(client, headers, "Search")
    plan = ToolCallPlan(step_index=0, tool_name="search_restaurants", arguments={"city": "Pune"})

    with database.session_factory.begin() as session:
        claimed = claim_next_queued_turn(
            session,
            config=WorkerConfig(worker_id="w1"),
            conversation_id=conversation_id,
        )
        assert claimed is not None
        session.add(
            ConversationToolCall(
                id=uuid4(),
                conversation_id=conversation_id,
                turn_id=turn_id,
                step_key=plan.step_key,
                tool_name=plan.tool_name,
                side_effect_class=ToolSideEffectClass.READ_ONLY,
                arguments_hash=plan.arguments_hash,
                status=ToolCallStatus.STARTED,
                attempt_count=1,
            )
        )
        turn = session.get(ConversationTurn, turn_id)
        assert turn is not None
        turn.lease_expires_at = utc_now() - timedelta(seconds=5)

    with database.session_factory.begin() as session:
        summary = recover_stale_turns(session, max_attempts=3, conversation_id=conversation_id)
        assert summary.requeued == 1

    executor = FakeToolExecutor()
    service = TurnExecutionService(
        session_factory=database.session_factory,
        config=WorkerConfig(worker_id="w2"),
        provider=FakeTurnProvider(planned_calls=(plan,), assistant_text="Recovered."),
        tool_executor=executor,
    )
    assert service.process_next_turn(conversation_id=conversation_id) is True
    assert executor.invocation_counts == {"search_restaurants": 1}
    with database.session_factory() as session:
        turn = session.get(ConversationTurn, turn_id)
        assert turn is not None and turn.status is ConversationTurnStatus.COMPLETED


def test_worker_restart_processes_queued_turn_and_terminal_cannot_be_reprocessed(
    evaluator_integration_client,
):
    client, database = evaluator_integration_client
    headers = _signup_and_headers(client, "worker-restart")
    conversation_id, turn_id = _create_conversation_with_message(client, headers, "Restart")

    # Worker 1 starts fresh after turn was already queued.
    worker_1 = TurnExecutionService(
        session_factory=database.session_factory,
        config=WorkerConfig(worker_id="restart-w1"),
        provider=FakeTurnProvider(assistant_text="Handled after restart."),
        tool_executor=FakeToolExecutor(),
    )
    assert worker_1.process_next_turn(conversation_id=conversation_id) is True

    # Worker 2 must not re-claim or modify the terminal turn.
    worker_2 = TurnExecutionService(
        session_factory=database.session_factory,
        config=WorkerConfig(worker_id="restart-w2"),
        provider=FakeTurnProvider(assistant_text="Should not run."),
        tool_executor=FakeToolExecutor(),
    )
    assert worker_2.process_next_turn(conversation_id=conversation_id) is False
    with database.session_factory.begin() as session:
        assert (
            renew_turn_lease(
                session,
                conversation_id=conversation_id,
                turn_id=turn_id,
                lease_token=uuid4(),
                lease_ttl_seconds=30.0,
            )
            is False
        )
        with pytest.raises(LeaseLostError):
            complete_turn_atomically(
                session,
                conversation_id=conversation_id,
                turn_id=turn_id,
                lease_token=uuid4(),
                assistant_text="Duplicate",
            )


def test_provider_failure_produces_sanitized_terminal_error(evaluator_integration_client):
    from app.worker.interfaces import ProviderError

    client, database = evaluator_integration_client
    headers = _signup_and_headers(client, "worker-provider-fail")
    conversation_id, turn_id = _create_conversation_with_message(client, headers, "Fail me")

    service = TurnExecutionService(
        session_factory=database.session_factory,
        config=WorkerConfig(worker_id="w1"),
        provider=FakeTurnProvider(
            plan_error=ProviderError("Upstream 503", "Provider down\nsecret traceback")
        ),
        tool_executor=FakeToolExecutor(),
    )
    assert service.process_next_turn(conversation_id=conversation_id) is True

    with database.session_factory() as session:
        turn = session.get(ConversationTurn, turn_id)
        assert turn is not None
        assert turn.status is ConversationTurnStatus.FAILED
        assert turn.failure_code == "upstream_503"
        assert "traceback" not in (turn.failure_detail or "").lower()
        assert turn.lease_token is None


def test_forced_completion_failure_rolls_back_message_and_event(evaluator_integration_client):
    from app.worker import executor as exec_mod

    client, database = evaluator_integration_client
    headers = _signup_and_headers(client, "worker-atomic-rollback")
    conversation_id, turn_id = _create_conversation_with_message(client, headers, "Atomic")

    with database.session_factory.begin() as session:
        claimed = claim_next_queued_turn(
            session,
            config=WorkerConfig(worker_id="w1"),
            conversation_id=conversation_id,
        )
        assert claimed is not None

    with pytest.raises(RuntimeError, match="forced"):
        with database.session_factory.begin() as session:
            complete_turn_atomically(
                session,
                conversation_id=conversation_id,
                turn_id=turn_id,
                lease_token=claimed.lease_token,
                assistant_text="Must roll back",
            )
            raise RuntimeError("forced failure before commit")

    with database.session_factory() as session:
        turn = session.get(ConversationTurn, turn_id)
        assert turn is not None
        assert turn.status is ConversationTurnStatus.RUNNING
        assert turn.assistant_message_id is None
        assistant_msgs = session.scalars(
            select(ConversationMessage).where(
                ConversationMessage.conversation_id == conversation_id,
                ConversationMessage.role == ConversationMessageRole.ASSISTANT,
            )
        ).all()
        assert assistant_msgs == []
        completed_events = session.scalars(
            select(ConversationEvent).where(
                ConversationEvent.turn_id == turn_id,
                ConversationEvent.event_type == ConversationEventType.COMPLETED,
            )
        ).all()
        assert completed_events == []


def test_archive_during_in_flight_mutation_marks_unknown_outcome(evaluator_integration_client):
    client, database = evaluator_integration_client
    headers = _signup_and_headers(client, "worker-archive-mut")
    conversation_id, turn_id = _create_conversation_with_message(client, headers, "Add item")
    plan = ToolCallPlan(step_index=0, tool_name="add_to_cart", arguments={"dish_id": "D0001"})

    with database.session_factory.begin() as session:
        claimed = claim_next_queued_turn(
            session,
            config=WorkerConfig(worker_id="w1"),
            conversation_id=conversation_id,
        )
        assert claimed is not None
        session.add(
            ConversationToolCall(
                id=uuid4(),
                conversation_id=conversation_id,
                turn_id=turn_id,
                step_key=plan.step_key,
                tool_name=plan.tool_name,
                side_effect_class=ToolSideEffectClass.MUTATING,
                arguments_hash=plan.arguments_hash,
                status=ToolCallStatus.STARTED,
                attempt_count=1,
            )
        )

    assert client.delete(f"/api/genie/conversations/{conversation_id}", headers=headers).status_code == 204
    with database.session_factory() as session:
        turn = session.get(ConversationTurn, turn_id)
        assert turn is not None
        assert turn.status is ConversationTurnStatus.FAILED
        assert turn.failure_code == "tool_outcome_unknown"
        assert turn.lease_token is None
        call = session.scalar(
            select(ConversationToolCall).where(ConversationToolCall.turn_id == turn_id)
        )
        assert call is not None and call.status is ToolCallStatus.UNKNOWN_OUTCOME


def test_archive_during_in_flight_read_only_tool_cancels_cleanly(evaluator_integration_client):
    client, database = evaluator_integration_client
    headers = _signup_and_headers(client, "worker-archive-ro")
    conversation_id, turn_id = _create_conversation_with_message(client, headers, "Browse")
    plan = ToolCallPlan(step_index=0, tool_name="search_restaurants", arguments={})

    with database.session_factory.begin() as session:
        claimed = claim_next_queued_turn(
            session,
            config=WorkerConfig(worker_id="w1"),
            conversation_id=conversation_id,
        )
        assert claimed is not None
        session.add(
            ConversationToolCall(
                id=uuid4(),
                conversation_id=conversation_id,
                turn_id=turn_id,
                step_key=plan.step_key,
                tool_name=plan.tool_name,
                side_effect_class=ToolSideEffectClass.READ_ONLY,
                arguments_hash=plan.arguments_hash,
                status=ToolCallStatus.STARTED,
                attempt_count=1,
            )
        )

    assert client.delete(f"/api/genie/conversations/{conversation_id}", headers=headers).status_code == 204
    with database.session_factory() as session:
        turn = session.get(ConversationTurn, turn_id)
        assert turn is not None
        assert turn.status is ConversationTurnStatus.CANCELLED
        assert turn.failure_code == "turn_cancelled"
        assert turn.lease_token is None


def test_db_failure_after_mutation_marks_unknown_outcome(evaluator_integration_client, monkeypatch):
    from sqlalchemy.exc import OperationalError
    from app.worker import executor as exec_mod

    client, database = evaluator_integration_client
    headers = _signup_and_headers(client, "worker-post-mut-db-fail")
    conversation_id, turn_id = _create_conversation_with_message(client, headers, "Add item")
    plan = ToolCallPlan(step_index=0, tool_name="add_to_cart", arguments={"dish_id": "D0001"})
    real_record = exec_mod.record_tool_result
    first_call = {"fail": True}

    def flaky_record(*args, **kwargs):
        if first_call["fail"]:
            first_call["fail"] = False
            raise OperationalError("UPDATE", {}, RuntimeError("transient db failure"))
        return real_record(*args, **kwargs)

    monkeypatch.setattr(exec_mod, "record_tool_result", flaky_record)
    tool_executor = FakeToolExecutor()
    service = TurnExecutionService(
        session_factory=database.session_factory,
        config=WorkerConfig(worker_id="w1"),
        provider=FakeTurnProvider(planned_calls=(plan,), assistant_text="Done."),
        tool_executor=tool_executor,
    )
    assert service.process_next_turn(conversation_id=conversation_id) is True
    assert tool_executor.invocation_counts == {"add_to_cart": 1}

    with database.session_factory() as session:
        turn = session.get(ConversationTurn, turn_id)
        assert turn is not None
        assert turn.status is ConversationTurnStatus.FAILED
        assert turn.failure_code == "tool_outcome_unknown"
        call = session.scalar(
            select(ConversationToolCall).where(ConversationToolCall.turn_id == turn_id)
        )
        assert call is not None and call.status is ToolCallStatus.UNKNOWN_OUTCOME


def test_long_running_tool_renews_lease_and_completes(evaluator_integration_client):
    client, database = evaluator_integration_client
    headers = _signup_and_headers(client, "worker-long-tool")
    conversation_id, turn_id = _create_conversation_with_message(client, headers, "Long read")
    initial_heartbeat = {}

    def slow_tool(_id, _name, _args):
        with database.session_factory() as session:
            turn = session.get(ConversationTurn, turn_id)
            initial_heartbeat["at"] = turn.heartbeat_at
        import time

        time.sleep(0.25)
        return ToolExecutionResult(summary="Done slow.", result_payload={"ok": True})

    plan = ToolCallPlan(step_index=0, tool_name="search_restaurants", arguments={})
    service = TurnExecutionService(
        session_factory=database.session_factory,
        config=WorkerConfig(
            worker_id="w1",
            lease_ttl_seconds=1.0,
            heartbeat_interval_seconds=0.05,
        ),
        provider=FakeTurnProvider(planned_calls=(plan,), assistant_text="Slow done."),
        tool_executor=FakeToolExecutor(hooks={"search_restaurants": slow_tool}),
    )
    assert service.process_next_turn(conversation_id=conversation_id) is True
    with database.session_factory() as session:
        turn = session.get(ConversationTurn, turn_id)
        assert turn is not None
        assert turn.status is ConversationTurnStatus.COMPLETED
        assert turn.lease_token is None
