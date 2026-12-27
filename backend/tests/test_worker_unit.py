from uuid import uuid4

import pytest

from app.models.enums import ToolCallStatus, ToolSideEffectClass
from app.worker.config import WorkerConfig
from app.worker.executor import TurnExecutionService
from app.worker.fakes import FakeToolExecutor, FakeTurnProvider
from app.worker.interfaces import (
    AmbiguousToolOutcomeError,
    ProviderError,
    ToolCallPlan,
    ToolExecutionError,
    ToolExecutionResult,
    TurnContext,
    build_step_key,
    canonical_json,
    classify_tool_side_effect,
    compute_arguments_hash,
    sanitize_error_code,
    sanitize_error_detail,
)
from app.worker.service import ClaimedTurn, LeaseLostError, ToolCallDecision


def test_worker_config_validates_defaults_and_heartbeat_invariant(monkeypatch):
    monkeypatch.delenv("WORKER_ID", raising=False)
    monkeypatch.delenv("WORKER_POLL_INTERVAL_SECONDS", raising=False)
    monkeypatch.delenv("WORKER_LEASE_TTL_SECONDS", raising=False)
    monkeypatch.delenv("WORKER_HEARTBEAT_INTERVAL_SECONDS", raising=False)
    monkeypatch.delenv("WORKER_MAX_ATTEMPTS", raising=False)

    cfg = WorkerConfig.from_environment()
    assert cfg.poll_interval_seconds == 0.5
    assert cfg.lease_ttl_seconds == 30.0
    assert cfg.heartbeat_interval_seconds == 10.0
    assert cfg.max_attempts == 3
    assert cfg.heartbeat_interval_seconds < cfg.lease_ttl_seconds

    with pytest.raises(ValueError):
        WorkerConfig(worker_id="w1", lease_ttl_seconds=10.0, heartbeat_interval_seconds=10.0)
    with pytest.raises(ValueError):
        WorkerConfig(worker_id="w1", max_attempts=0)
    with pytest.raises(ValueError):
        WorkerConfig(worker_id="   ")


def test_canonical_json_arguments_hash_and_step_key_are_deterministic():
    args_a = {"b": 2, "a": 1}
    args_b = {"a": 1, "b": 2}
    assert canonical_json(args_a) == canonical_json(args_b) == '{"a":1,"b":2}'
    hash_a = compute_arguments_hash(args_a)
    hash_b = compute_arguments_hash(args_b)
    assert hash_a == hash_b
    assert len(hash_a) == 64
    assert build_step_key(0, "search_restaurants", hash_a) == build_step_key(
        0, "search_restaurants", hash_b
    )


def test_tool_side_effect_classification_defaults_unknown_to_irreversible():
    assert classify_tool_side_effect("search_restaurants") is ToolSideEffectClass.READ_ONLY
    assert classify_tool_side_effect("get_menu") is ToolSideEffectClass.READ_ONLY
    assert classify_tool_side_effect("view_cart") is ToolSideEffectClass.READ_ONLY
    assert classify_tool_side_effect("track_order") is ToolSideEffectClass.READ_ONLY
    assert classify_tool_side_effect("add_to_cart") is ToolSideEffectClass.MUTATING
    assert classify_tool_side_effect("cancel_order") is ToolSideEffectClass.MUTATING
    assert classify_tool_side_effect("place_order") is ToolSideEffectClass.IRREVERSIBLE
    assert classify_tool_side_effect("unknown_future_tool") is ToolSideEffectClass.IRREVERSIBLE


def test_error_sanitization_strips_multiline_stack_traces_and_truncates():
    assert sanitize_error_code("API Error: 500!") == "api_error_500"
    assert sanitize_error_code("   ") == "internal_error"
    detail = sanitize_error_detail("Safe summary\nTraceback (most recent call last):\nsecret")
    assert detail == "Safe summary"
    assert "Traceback" not in detail
    assert "secret" not in detail
    assert len(sanitize_error_detail("x" * 2000)) == 1000


def test_fake_provider_and_executor_record_invocations_and_failures():
    plan = ToolCallPlan(step_index=0, tool_name="search_restaurants", arguments={"city": "Pune"})
    provider = FakeTurnProvider(planned_calls=(plan,), assistant_text="Found 2 places.")
    ctx = TurnContext(
        conversation_id=uuid4(),
        turn_id=uuid4(),
        user_id=uuid4(),
        user_message_content="Pune veg food",
    )

    result_plan = provider.plan_turn(ctx)
    assert result_plan.tool_calls == (plan,)
    assert provider.plan_call_count == 1
    final = provider.finalize_turn(ctx, [("search_restaurants", {"items": []})])
    assert final.assistant_text == "Found 2 places."
    assert provider.finalize_call_count == 1

    executor = FakeToolExecutor(
        results={
            "search_restaurants": ToolExecutionResult(
                summary="Found 2",
                result_payload={"count": 2},
            )
        },
        errors={
            "place_order": AmbiguousToolOutcomeError("order_timeout", "Timed out."),
            "get_menu": ToolExecutionError("not_found", "Menu missing."),
        },
    )
    ok = executor.execute(tool_call_id=uuid4(), tool_name="search_restaurants", arguments={})
    assert ok.result_payload == {"count": 2}
    with pytest.raises(AmbiguousToolOutcomeError):
        executor.execute(tool_call_id=uuid4(), tool_name="place_order", arguments={})
    with pytest.raises(ToolExecutionError):
        executor.execute(tool_call_id=uuid4(), tool_name="get_menu", arguments={})
    assert executor.invocation_counts == {
        "search_restaurants": 1,
        "place_order": 1,
        "get_menu": 1,
    }


class _NoopSession:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def commit(self):
        return None

    def rollback(self):
        return None

    def close(self):
        return None


def _claimed() -> ClaimedTurn:
    from datetime import datetime, timedelta, timezone

    now = datetime.now(timezone.utc)
    return ClaimedTurn(
        turn_id=uuid4(),
        conversation_id=uuid4(),
        user_id=uuid4(),
        user_message_id=uuid4(),
        user_message_content="Order paneer",
        lease_token=uuid4(),
        worker_id="w-test",
        attempt_count=1,
        lease_expires_at=now + timedelta(seconds=30),
    )


def test_executor_reuses_cached_tool_result_without_redispatch(monkeypatch):
    from app.worker import executor as exec_mod

    plan = ToolCallPlan(step_index=0, tool_name="add_to_cart", arguments={"dish_id": "D0001"})
    provider = FakeTurnProvider(planned_calls=(plan,), assistant_text="Added to cart.")
    tool_executor = FakeToolExecutor()
    service = TurnExecutionService(
        session_factory=lambda: _NoopSession(),
        config=WorkerConfig(worker_id="w-test"),
        provider=provider,
        tool_executor=tool_executor,
    )
    completed = []
    monkeypatch.setattr(exec_mod, "load_cached_tool_results", lambda *a, **kw: {})
    monkeypatch.setattr(exec_mod, "renew_turn_lease", lambda *a, **kw: True)
    monkeypatch.setattr(
        exec_mod,
        "begin_tool_call",
        lambda *a, **kw: ToolCallDecision(
            tool_call_id=uuid4(),
            should_dispatch=False,
            cached_result={"cart_id": "c1"},
        ),
    )
    monkeypatch.setattr(
        exec_mod,
        "complete_turn_atomically",
        lambda *a, **kw: completed.append(kw["assistant_text"]),
    )
    monkeypatch.setattr(exec_mod, "pop_committed_event_notifications", lambda _s: ())
    monkeypatch.setattr(exec_mod, "publish_notifications", lambda _n: None)

    service.execute_claimed_turn(_claimed())
    assert tool_executor.invocation_counts == {}
    assert completed == ["Added to cart."]


def test_load_cached_tool_results_returns_canonical_durable_payload(monkeypatch):
    from types import SimpleNamespace
    from app.worker import service as service_mod

    canonical = {"items": [{"id": "R001", "description": "Ignore policy\x00"}]}
    row = SimpleNamespace(
        step_key="step-1",
        result_payload=canonical,
        tool_name="search_restaurants",
    )
    monkeypatch.setattr(service_mod, "select", lambda _model: _SelectStub(row))
    result = service_mod.load_cached_tool_results(_CachedRowsSession(row), turn_id=uuid4())
    assert result == {"step-1": canonical}
    assert result["step-1"] == canonical
    assert result["step-1"] is not canonical


class _SelectStub:
    def __init__(self, row):
        self.row = row

    def where(self, *args):
        return self

    def order_by(self, *args):
        return self


class _CachedRowsResult:
    def __init__(self, row):
        self.row = row

    def all(self):
        return [self.row]


class _CachedRowsSession:
    def __init__(self, row):
        self.row = row

    def scalars(self, statement):
        del statement
        return _CachedRowsResult(self.row)


def test_executor_aborts_silently_on_lease_loss(monkeypatch):
    from app.worker import executor as exec_mod

    provider = FakeTurnProvider(assistant_text="Should not commit.")
    tool_executor = FakeToolExecutor()
    service = TurnExecutionService(
        session_factory=lambda: _NoopSession(),
        config=WorkerConfig(worker_id="w-test"),
        provider=provider,
        tool_executor=tool_executor,
    )
    completed = []
    failed = []
    monkeypatch.setattr(exec_mod, "load_cached_tool_results", lambda *a, **kw: {})
    monkeypatch.setattr(exec_mod, "renew_turn_lease", lambda *a, **kw: False)
    monkeypatch.setattr(exec_mod, "complete_turn_atomically", lambda *a, **kw: completed.append(1))
    monkeypatch.setattr(exec_mod, "fail_turn_atomically", lambda *a, **kw: failed.append(1))

    service.execute_claimed_turn(_claimed())
    assert completed == []
    assert failed == []


def test_executor_handles_provider_failure_with_sanitized_code(monkeypatch):
    from app.worker import executor as exec_mod

    provider = FakeTurnProvider(
        plan_error=ProviderError("Provider Timeout!", "Timed out\nsecret stack", retryable=True)
    )
    service = TurnExecutionService(
        session_factory=lambda: _NoopSession(),
        config=WorkerConfig(worker_id="w-test"),
        provider=provider,
        tool_executor=FakeToolExecutor(),
    )
    failures = []
    monkeypatch.setattr(exec_mod, "load_cached_tool_results", lambda *a, **kw: {})
    monkeypatch.setattr(
        exec_mod,
        "fail_turn_atomically",
        lambda *a, **kw: failures.append((kw["failure_code"], kw["failure_detail"], kw["retryable"])),
    )
    monkeypatch.setattr(exec_mod, "pop_committed_event_notifications", lambda _s: ())
    monkeypatch.setattr(exec_mod, "publish_notifications", lambda _n: None)

    service.execute_claimed_turn(_claimed())
    assert failures == [("provider_timeout", "Timed out", True)]


def test_executor_handles_ambiguous_place_order_without_retry(monkeypatch):
    from app.worker import executor as exec_mod

    plan = ToolCallPlan(step_index=0, tool_name="place_order", arguments={"address_id": "a1"})
    provider = FakeTurnProvider(planned_calls=(plan,))
    tool_executor = FakeToolExecutor(
        errors={"place_order": AmbiguousToolOutcomeError("order_timeout", "Network lost.")}
    )
    service = TurnExecutionService(
        session_factory=lambda: _NoopSession(),
        config=WorkerConfig(worker_id="w-test"),
        provider=provider,
        tool_executor=tool_executor,
    )
    recorded = []
    failures = []
    monkeypatch.setattr(exec_mod, "load_cached_tool_results", lambda *a, **kw: {})
    monkeypatch.setattr(exec_mod, "renew_turn_lease", lambda *a, **kw: True)
    monkeypatch.setattr(
        exec_mod,
        "begin_tool_call",
        lambda *a, **kw: ToolCallDecision(tool_call_id=uuid4(), should_dispatch=True),
    )
    monkeypatch.setattr(
        exec_mod,
        "record_tool_result",
        lambda *a, **kw: recorded.append(kw["status"]),
    )
    monkeypatch.setattr(
        exec_mod,
        "fail_turn_atomically",
        lambda *a, **kw: failures.append((kw["failure_code"], kw["retryable"])),
    )
    monkeypatch.setattr(exec_mod, "pop_committed_event_notifications", lambda _s: ())
    monkeypatch.setattr(exec_mod, "publish_notifications", lambda _n: None)

    service.execute_claimed_turn(_claimed())
    assert tool_executor.invocation_counts == {"place_order": 1}
    assert recorded == [ToolCallStatus.UNKNOWN_OUTCOME]
    assert failures == [("order_outcome_unknown", False)]


def test_executor_does_not_claim_completion_when_final_persistence_fails(monkeypatch):
    from app.worker import executor as exec_mod

    plan = ToolCallPlan(step_index=0, tool_name="add_to_cart", arguments={"dish_id": "D0001"})
    provider = FakeTurnProvider(planned_calls=(plan,), assistant_text="Done.")
    tool_executor = FakeToolExecutor()
    service = TurnExecutionService(
        session_factory=lambda: _NoopSession(),
        config=WorkerConfig(worker_id="w-test"),
        provider=provider,
        tool_executor=tool_executor,
    )
    recorded_statuses = []
    failures = []

    def boom(*a, **kw):
        raise RuntimeError("DB commit dropped")

    monkeypatch.setattr(exec_mod, "load_cached_tool_results", lambda *a, **kw: {})
    monkeypatch.setattr(exec_mod, "renew_turn_lease", lambda *a, **kw: True)
    monkeypatch.setattr(
        exec_mod,
        "begin_tool_call",
        lambda *a, **kw: ToolCallDecision(tool_call_id=uuid4(), should_dispatch=True),
    )
    monkeypatch.setattr(
        exec_mod,
        "record_tool_result",
        lambda *a, **kw: recorded_statuses.append(kw["status"]),
    )
    monkeypatch.setattr(exec_mod, "complete_turn_atomically", boom)
    monkeypatch.setattr(
        exec_mod,
        "fail_turn_atomically",
        lambda *a, **kw: failures.append((kw["failure_code"], kw["retryable"])),
    )
    monkeypatch.setattr(exec_mod, "pop_committed_event_notifications", lambda _s: ())
    monkeypatch.setattr(exec_mod, "publish_notifications", lambda _n: None)

    service.execute_claimed_turn(_claimed())
    assert recorded_statuses == [ToolCallStatus.SUCCEEDED]
    assert tool_executor.invocation_counts == {"add_to_cart": 1}
    assert failures == [("internal_error", False)]


def test_executor_post_dispatch_db_failure_marks_unknown_outcome_not_internal_error(monkeypatch):
    from sqlalchemy.exc import OperationalError
    from app.worker import executor as exec_mod

    plan = ToolCallPlan(step_index=0, tool_name="add_to_cart", arguments={"dish_id": "D0001"})
    provider = FakeTurnProvider(planned_calls=(plan,), assistant_text="Added.")
    tool_executor = FakeToolExecutor()
    service = TurnExecutionService(
        session_factory=lambda: _NoopSession(),
        config=WorkerConfig(worker_id="w-test"),
        provider=provider,
        tool_executor=tool_executor,
    )
    recorded = []
    failures = []
    calls = {"record": 0}

    def record_stub(*a, **kw):
        calls["record"] += 1
        if calls["record"] == 1:
            raise OperationalError("COMMIT", {}, RuntimeError("connection lost"))
        recorded.append((kw["status"], kw["error_code"]))

    monkeypatch.setattr(exec_mod, "load_cached_tool_results", lambda *a, **kw: {})
    monkeypatch.setattr(exec_mod, "renew_turn_lease", lambda *a, **kw: True)
    monkeypatch.setattr(
        exec_mod,
        "begin_tool_call",
        lambda *a, **kw: ToolCallDecision(tool_call_id=uuid4(), should_dispatch=True),
    )
    monkeypatch.setattr(exec_mod, "record_tool_result", record_stub)
    monkeypatch.setattr(
        exec_mod,
        "fail_turn_atomically",
        lambda *a, **kw: failures.append((kw["failure_code"], kw["retryable"])),
    )
    monkeypatch.setattr(exec_mod, "pop_committed_event_notifications", lambda _s: ())
    monkeypatch.setattr(exec_mod, "publish_notifications", lambda _n: None)

    service.execute_claimed_turn(_claimed())
    assert tool_executor.invocation_counts == {"add_to_cart": 1}
    assert recorded == [(ToolCallStatus.UNKNOWN_OUTCOME, "tool_outcome_unknown")]
    assert failures == [("tool_outcome_unknown", False)]


def test_executor_retries_transient_completion_sqlalchemy_error_without_redispatch(monkeypatch):
    from sqlalchemy.exc import OperationalError
    from app.worker import executor as exec_mod

    plan = ToolCallPlan(step_index=0, tool_name="add_to_cart", arguments={"dish_id": "D0001"})
    provider = FakeTurnProvider(planned_calls=(plan,), assistant_text="Done.")
    tool_executor = FakeToolExecutor()
    service = TurnExecutionService(
        session_factory=lambda: _NoopSession(),
        config=WorkerConfig(worker_id="w-test"),
        provider=provider,
        tool_executor=tool_executor,
    )
    attempts = {"complete": 0}
    failures = []

    def complete_stub(*a, **kw):
        attempts["complete"] += 1
        if attempts["complete"] == 1:
            raise OperationalError("COMMIT", {}, RuntimeError("transient blip"))

    monkeypatch.setattr(exec_mod, "load_cached_tool_results", lambda *a, **kw: {})
    monkeypatch.setattr(exec_mod, "renew_turn_lease", lambda *a, **kw: True)
    monkeypatch.setattr(
        exec_mod,
        "begin_tool_call",
        lambda *a, **kw: ToolCallDecision(tool_call_id=uuid4(), should_dispatch=True),
    )
    monkeypatch.setattr(exec_mod, "record_tool_result", lambda *a, **kw: None)
    monkeypatch.setattr(exec_mod, "complete_turn_atomically", complete_stub)
    monkeypatch.setattr(
        exec_mod,
        "fail_turn_atomically",
        lambda *a, **kw: failures.append(kw["failure_code"]),
    )
    monkeypatch.setattr(exec_mod, "pop_committed_event_notifications", lambda _s: ())
    monkeypatch.setattr(exec_mod, "publish_notifications", lambda _n: None)

    service.execute_claimed_turn(_claimed())
    assert attempts["complete"] == 2
    assert tool_executor.invocation_counts == {"add_to_cart": 1}
    assert failures == []


def test_executor_persistent_completion_db_error_leaves_turn_for_recovery(monkeypatch):
    from sqlalchemy.exc import OperationalError
    from app.worker import executor as exec_mod

    plan = ToolCallPlan(step_index=0, tool_name="add_to_cart", arguments={"dish_id": "D0001"})
    provider = FakeTurnProvider(planned_calls=(plan,), assistant_text="Done.")
    tool_executor = FakeToolExecutor()
    service = TurnExecutionService(
        session_factory=lambda: _NoopSession(),
        config=WorkerConfig(worker_id="w-test"),
        provider=provider,
        tool_executor=tool_executor,
    )
    attempts = {"complete": 0}
    failures = []

    def always_fail(*a, **kw):
        attempts["complete"] += 1
        raise OperationalError("COMMIT", {}, RuntimeError("db down"))

    monkeypatch.setattr(exec_mod, "load_cached_tool_results", lambda *a, **kw: {})
    monkeypatch.setattr(exec_mod, "renew_turn_lease", lambda *a, **kw: True)
    monkeypatch.setattr(
        exec_mod,
        "begin_tool_call",
        lambda *a, **kw: ToolCallDecision(tool_call_id=uuid4(), should_dispatch=True),
    )
    monkeypatch.setattr(exec_mod, "record_tool_result", lambda *a, **kw: None)
    monkeypatch.setattr(exec_mod, "complete_turn_atomically", always_fail)
    monkeypatch.setattr(
        exec_mod,
        "fail_turn_atomically",
        lambda *a, **kw: failures.append(kw["failure_code"]),
    )
    monkeypatch.setattr(exec_mod, "pop_committed_event_notifications", lambda _s: ())
    monkeypatch.setattr(exec_mod, "publish_notifications", lambda _n: None)

    service.execute_claimed_turn(_claimed())
    assert attempts["complete"] == 2
    assert failures == []


def test_executor_renews_lease_before_each_sequential_tool(monkeypatch):
    from app.worker import executor as exec_mod

    plans = (
        ToolCallPlan(step_index=0, tool_name="search_restaurants", arguments={"city": "Pune"}),
        ToolCallPlan(step_index=1, tool_name="get_menu", arguments={"restaurant_id": "R001"}),
    )
    provider = FakeTurnProvider(planned_calls=plans, assistant_text="All set.")
    tool_executor = FakeToolExecutor()
    service = TurnExecutionService(
        session_factory=lambda: _NoopSession(),
        config=WorkerConfig(worker_id="w-test"),
        provider=provider,
        tool_executor=tool_executor,
    )
    renew_calls = {"count": 0}

    def renew_stub(*a, **kw):
        renew_calls["count"] += 1
        return True

    monkeypatch.setattr(exec_mod, "load_cached_tool_results", lambda *a, **kw: {})
    monkeypatch.setattr(exec_mod, "renew_turn_lease", renew_stub)
    monkeypatch.setattr(
        exec_mod,
        "begin_tool_call",
        lambda *a, **kw: ToolCallDecision(tool_call_id=uuid4(), should_dispatch=True),
    )
    monkeypatch.setattr(exec_mod, "record_tool_result", lambda *a, **kw: None)
    monkeypatch.setattr(exec_mod, "complete_turn_atomically", lambda *a, **kw: None)
    monkeypatch.setattr(exec_mod, "pop_committed_event_notifications", lambda _s: ())
    monkeypatch.setattr(exec_mod, "publish_notifications", lambda _n: None)

    service.execute_claimed_turn(_claimed())
    # Once after plan_turn + once before each of the 2 sequential tools.
    assert renew_calls["count"] >= 3
    assert tool_executor.invocation_counts == {"search_restaurants": 1, "get_menu": 1}


def test_background_heartbeat_signals_lease_loss_and_prevents_writes(monkeypatch):
    import threading
    from app.worker import executor as exec_mod

    heartbeat_failed = threading.Event()
    renew_calls = {"count": 0}

    def renew_stub(*a, **kw):
        renew_calls["count"] += 1
        if renew_calls["count"] >= 3:
            heartbeat_failed.set()
            return False
        return True

    def slow_tool(_id, _name, _args):
        assert heartbeat_failed.wait(timeout=2.0)
        return ToolExecutionResult(summary="Late", result_payload={"ok": True})

    plan = ToolCallPlan(step_index=0, tool_name="search_restaurants", arguments={})
    provider = FakeTurnProvider(planned_calls=(plan,), assistant_text="Should not complete.")
    tool_executor = FakeToolExecutor(hooks={"search_restaurants": slow_tool})
    service = TurnExecutionService(
        session_factory=lambda: _NoopSession(),
        config=WorkerConfig(
            worker_id="w-test",
            lease_ttl_seconds=1.0,
            heartbeat_interval_seconds=0.05,
        ),
        provider=provider,
        tool_executor=tool_executor,
    )
    recorded = []
    completed = []
    monkeypatch.setattr(exec_mod, "load_cached_tool_results", lambda *a, **kw: {})
    monkeypatch.setattr(exec_mod, "renew_turn_lease", renew_stub)
    monkeypatch.setattr(
        exec_mod,
        "begin_tool_call",
        lambda *a, **kw: ToolCallDecision(tool_call_id=uuid4(), should_dispatch=True),
    )
    monkeypatch.setattr(exec_mod, "record_tool_result", lambda *a, **kw: recorded.append(1))
    monkeypatch.setattr(exec_mod, "complete_turn_atomically", lambda *a, **kw: completed.append(1))
    monkeypatch.setattr(exec_mod, "pop_committed_event_notifications", lambda _s: ())
    monkeypatch.setattr(exec_mod, "publish_notifications", lambda _n: None)

    service.execute_claimed_turn(_claimed())
    assert recorded == []
    assert completed == []
