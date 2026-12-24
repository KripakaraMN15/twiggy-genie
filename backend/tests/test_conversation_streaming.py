import asyncio
import threading
from datetime import datetime, timezone
from uuid import uuid4

import pytest
from redis.exceptions import RedisError

from app.api import conversations as conversations_api
from app.api.conversations import _event_stream, _format_sse_event, _parse_last_event_id
from app.models.enums import ConversationEventType
from app.schemas.conversations import ConversationEventRead, TurnQueuedPayload
from app.services import conversation_notifications as notifications


def _event(sequence_number: int) -> ConversationEventRead:
    return ConversationEventRead(
        id=uuid4(),
        sequence_number=sequence_number,
        turn_id=uuid4(),
        message_id=uuid4(),
        event_type=ConversationEventType.TURN_QUEUED,
        payload=TurnQueuedPayload(turn_id=uuid4()),
        created_at=datetime.now(timezone.utc),
    )


class _FakeRequest:
    def __init__(self, disconnect_after_checks: int) -> None:
        self._remaining = disconnect_after_checks

    async def is_disconnected(self) -> bool:
        if self._remaining <= 0:
            return True
        self._remaining -= 1
        return False


class _FakePubSub:
    def __init__(
        self,
        *,
        on_subscribe=None,
        get_message_fn=None,
        subscribe_error: Exception | None = None,
    ) -> None:
        self.subscribed_channels: list[str] = []
        self.ignore_subscribe_messages: bool | None = None
        self.closed = False
        self.get_message_calls: list[tuple[bool, float]] = []
        self._on_subscribe = on_subscribe
        self._get_message_fn = get_message_fn
        self._subscribe_error = subscribe_error

    def subscribe(self, channel: str) -> None:
        self.subscribed_channels.append(channel)
        if self._subscribe_error is not None:
            raise self._subscribe_error
        if self._on_subscribe is not None:
            self._on_subscribe(channel)

    def get_message(
        self,
        *,
        ignore_subscribe_messages: bool = False,
        timeout: float = 0.0,
    ):
        self.get_message_calls.append((ignore_subscribe_messages, timeout))
        if self._get_message_fn is None:
            return None
        return self._get_message_fn(ignore_subscribe_messages, timeout)

    def close(self) -> None:
        self.closed = True


class _FakeRedisClient:
    def __init__(
        self,
        pubsub: _FakePubSub | None = None,
        *,
        publish_error: Exception | None = None,
    ) -> None:
        self._pubsub = pubsub
        self._publish_error = publish_error
        self.published: list[tuple[str, str]] = []
        self.closed = False

    def pubsub(self, *, ignore_subscribe_messages: bool = False) -> _FakePubSub:
        assert self._pubsub is not None
        self._pubsub.ignore_subscribe_messages = ignore_subscribe_messages
        return self._pubsub

    def publish(self, channel: str, message: str) -> int:
        self.published.append((channel, message))
        if self._publish_error is not None:
            raise self._publish_error
        return 1

    def close(self) -> None:
        self.closed = True


def _subscribe_ack(channel: str, count: int | bool = 1) -> dict:
    return {
        "type": "subscribe",
        "pattern": None,
        "channel": channel.encode("utf-8"),
        "data": count,
    }


def test_last_event_id_uses_valid_header_and_falls_back_for_invalid_values():
    assert _parse_last_event_id("17", 3) == 17
    assert _parse_last_event_id("-1", 3) == 3
    assert _parse_last_event_id("not-an-id", 3) == 3
    assert _parse_last_event_id(None, 3) == 3


def test_sse_event_uses_durable_sequence_event_kind_and_json_payload():
    event = _event(7)

    frame = _format_sse_event(event)

    assert frame.startswith("id: 7\nevent: turn_queued\ndata: {")
    assert '"kind":"turn_queued"' in frame
    assert frame.endswith("\n\n")


def test_open_subscription_awaits_matching_ack_and_enables_ignore_after_ready(monkeypatch):
    conversation_id = uuid4()
    expected_channel = notifications._channel(conversation_id)
    pubsub = _FakePubSub(
        get_message_fn=lambda ignore, timeout: _subscribe_ack(expected_channel)
    )
    client = _FakeRedisClient(pubsub)
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    monkeypatch.setattr(notifications.redis.Redis, "from_url", lambda *args, **kwargs: client)

    subscription = notifications.open_subscription(conversation_id)

    assert isinstance(subscription, notifications._RedisSubscription)
    assert pubsub.subscribed_channels == [expected_channel]
    assert len(pubsub.get_message_calls) == 1
    assert pubsub.get_message_calls[0][0] is False
    assert pubsub.get_message_calls[0][1] > 0
    assert pubsub.ignore_subscribe_messages is True
    subscription.close()
    assert pubsub.closed is True
    assert client.closed is True


def test_initial_replay_waits_for_delayed_subscription_ack(monkeypatch):
    conversation_id = uuid4()
    expected_channel = notifications._channel(conversation_id)
    user_id = uuid4()
    events_order: list[str] = []
    subscribe_sent = threading.Event()
    release_ack = threading.Event()
    replay_started = threading.Event()

    def on_subscribe(channel: str) -> None:
        assert channel == expected_channel
        events_order.append("subscribe_sent")
        subscribe_sent.set()

    def get_message_fn(ignore: bool, timeout: float):
        if ignore:
            return None
        assert release_ack.wait(timeout=2.0)
        events_order.append("ack_processed")
        return _subscribe_ack(expected_channel)

    pubsub = _FakePubSub(on_subscribe=on_subscribe, get_message_fn=get_message_fn)
    client = _FakeRedisClient(pubsub)
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    monkeypatch.setattr(notifications.redis.Redis, "from_url", lambda *args, **kwargs: client)

    def load_events(_conversation_id, _user_id, _cursor):
        events_order.append("replay_started")
        replay_started.set()
        return []

    monkeypatch.setattr(conversations_api, "_load_durable_events", load_events)

    async def run_stream() -> list[str]:
        stream = _event_stream(
            _FakeRequest(disconnect_after_checks=1),
            conversation_id=conversation_id,
            user_id=user_id,
            after_sequence=0,
        )
        stream_task = asyncio.create_task(stream.__anext__())
        await asyncio.to_thread(subscribe_sent.wait, 2.0)
        assert subscribe_sent.is_set()
        assert not replay_started.is_set()
        release_ack.set()
        with pytest.raises(StopAsyncIteration):
            await stream_task
        return events_order

    order = asyncio.run(run_stream())
    assert order == ["subscribe_sent", "ack_processed", "replay_started"]
    assert pubsub.closed is True
    assert client.closed is True


def test_event_committed_between_subscribe_and_ack_is_replayed(monkeypatch):
    conversation_id = uuid4()
    expected_channel = notifications._channel(conversation_id)
    user_id = uuid4()
    durable_store: list[ConversationEventRead] = []

    def get_message_fn(ignore: bool, timeout: float):
        if ignore:
            return None
        # Event commits after SUBSCRIBE was sent, before the ack is processed.
        durable_store.append(_event(1))
        return _subscribe_ack(expected_channel)

    pubsub = _FakePubSub(get_message_fn=get_message_fn)
    client = _FakeRedisClient(pubsub)
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    monkeypatch.setattr(notifications.redis.Redis, "from_url", lambda *args, **kwargs: client)
    monkeypatch.setattr(
        conversations_api,
        "_load_durable_events",
        lambda _cid, _uid, cursor: [ev for ev in durable_store if ev.sequence_number > cursor],
    )

    async def collect() -> list[str]:
        frames: list[str] = []
        async for frame in _event_stream(
            _FakeRequest(disconnect_after_checks=1),
            conversation_id=conversation_id,
            user_id=user_id,
            after_sequence=0,
        ):
            frames.append(frame)
        return frames

    frames = asyncio.run(collect())
    assert len(frames) == 1
    assert frames[0].startswith("id: 1\nevent: turn_queued\n")
    assert pubsub.closed is True
    assert client.closed is True


def test_subscription_timeout_falls_back_to_null_subscription_and_closes_resources(monkeypatch):
    conversation_id = uuid4()
    pubsub = _FakePubSub(get_message_fn=lambda ignore, timeout: None)
    client = _FakeRedisClient(pubsub)
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    monkeypatch.setattr(notifications.redis.Redis, "from_url", lambda *args, **kwargs: client)

    subscription = notifications.open_subscription(conversation_id)

    assert isinstance(subscription, notifications._NullSubscription)
    assert pubsub.closed is True
    assert client.closed is True


def test_redis_setup_failure_falls_back_safely_and_closes_partial_resources(monkeypatch):
    conversation_id = uuid4()
    pubsub = _FakePubSub(subscribe_error=RedisError("connection dropped"))
    client = _FakeRedisClient(pubsub)
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    monkeypatch.setattr(notifications.redis.Redis, "from_url", lambda *args, **kwargs: client)

    subscription = notifications.open_subscription(conversation_id)

    assert isinstance(subscription, notifications._NullSubscription)
    assert pubsub.closed is True
    assert client.closed is True


@pytest.mark.parametrize(
    "unexpected_message",
    [
        {"type": "subscribe", "pattern": None, "channel": b"wrong-channel", "data": 1},
        {"type": "subscribe", "pattern": None, "channel": b"expected", "data": 0},
        {"type": "subscribe", "pattern": None, "channel": b"expected", "data": True},
        "unexpected-payload",
    ],
)
def test_unexpected_ack_does_not_create_ready_subscription(monkeypatch, unexpected_message):
    conversation_id = uuid4()
    expected_channel = notifications._channel(conversation_id)
    if isinstance(unexpected_message, dict) and unexpected_message.get("channel") == b"expected":
        unexpected_message = {
            **unexpected_message,
            "channel": expected_channel.encode("utf-8"),
        }
    pubsub = _FakePubSub(get_message_fn=lambda ignore, timeout: unexpected_message)
    client = _FakeRedisClient(pubsub)
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    monkeypatch.setattr(notifications.redis.Redis, "from_url", lambda *args, **kwargs: client)

    subscription = notifications.open_subscription(conversation_id)

    assert isinstance(subscription, notifications._NullSubscription)
    assert pubsub.closed is True
    assert client.closed is True


def test_publisher_closes_client_after_success(monkeypatch):
    client = _FakeRedisClient()
    conversation_id = uuid4()
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    monkeypatch.setattr(notifications.redis.Redis, "from_url", lambda *args, **kwargs: client)

    notifications.publish_notifications(
        (notifications.ConversationEventNotification(conversation_id, 4),)
    )

    assert len(client.published) == 1
    assert client.published[0][0] == notifications._channel(conversation_id)
    assert client.closed is True


def test_publisher_closes_client_and_swallows_redis_error(monkeypatch):
    client = _FakeRedisClient(publish_error=RedisError("publish failed"))
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    monkeypatch.setattr(notifications.redis.Redis, "from_url", lambda *args, **kwargs: client)

    notifications.publish_notifications(
        (notifications.ConversationEventNotification(uuid4(), 4),)
    )

    assert len(client.published) == 1
    assert client.closed is True


def test_event_stream_skips_duplicate_notifications_and_advances_cursor(monkeypatch):
    conversation_id = uuid4()
    user_id = uuid4()
    wait_calls = 0

    class _ImmediateSub(notifications.ConversationEventSubscription):
        def wait(self, timeout_seconds: float) -> None:
            nonlocal wait_calls
            wait_calls += 1

        def close(self) -> None:
            return None

    poll_batches = [
        [_event(1), _event(2)],
        [_event(2), _event(3)],
    ]
    poll_index = 0

    def load_events(_cid, _uid, cursor: int):
        nonlocal poll_index
        batch = poll_batches[poll_index]
        poll_index += 1
        return batch

    monkeypatch.setattr(conversations_api, "open_subscription", lambda _cid: _ImmediateSub())
    monkeypatch.setattr(conversations_api, "_load_durable_events", load_events)

    async def collect() -> list[str]:
        frames: list[str] = []
        async for frame in _event_stream(
            _FakeRequest(disconnect_after_checks=2),
            conversation_id=conversation_id,
            user_id=user_id,
            after_sequence=0,
        ):
            frames.append(frame)
        return frames

    frames = asyncio.run(collect())
    assert [frame.splitlines()[0] for frame in frames] == ["id: 1", "id: 2", "id: 3"]
    assert wait_calls == 2
