"""Best-effort Redis wake-ups for durable conversation events."""

import json
import os
import time
from collections.abc import Iterable
from dataclasses import dataclass
from uuid import UUID

import redis
from redis.exceptions import RedisError

_CHANNEL_PREFIX = "twiggy-genie:conversation-events:"
_SUBSCRIPTION_READY_TIMEOUT_SECONDS = 1.0


def _channel(conversation_id: UUID) -> str:
    return f"{_CHANNEL_PREFIX}{conversation_id}"


@dataclass(frozen=True)
class ConversationEventNotification:
    conversation_id: UUID
    sequence_number: int


class ConversationEventSubscription:
    """A best-effort notification subscription; durable reads provide correctness."""

    def wait(self, timeout_seconds: float) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class _NullSubscription(ConversationEventSubscription):
    def wait(self, timeout_seconds: float) -> None:
        import time

        time.sleep(timeout_seconds)

    def close(self) -> None:
        return None


class _RedisSubscription(ConversationEventSubscription):
    def __init__(self, client: redis.Redis, pubsub: redis.client.PubSub) -> None:
        self._client = client
        self._pubsub = pubsub

    def wait(self, timeout_seconds: float) -> None:
        try:
            self._pubsub.get_message(ignore_subscribe_messages=True, timeout=timeout_seconds)
        except RedisError:
            # The stream's durable polling loop recovers events if Redis is unavailable.
            return None

    def close(self) -> None:
        try:
            self._pubsub.close()
        except RedisError:
            pass
        finally:
            try:
                self._client.close()
            except RedisError:
                pass


def _as_text(value: object) -> str | None:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value if isinstance(value, str) else None


def _await_subscription_ready(pubsub: redis.client.PubSub, expected_channel: str) -> bool:
    """Process the Redis SUBSCRIBE acknowledgement before durable replay starts."""
    deadline = time.monotonic() + _SUBSCRIPTION_READY_TIMEOUT_SECONDS
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        message = pubsub.get_message(
            ignore_subscribe_messages=False,
            timeout=remaining,
        )
        if message is None:
            return False
        if not isinstance(message, dict):
            return False
        if message.get("type") == "subscribe":
            data = message.get("data")
            return (
                _as_text(message.get("channel")) == expected_channel
                and isinstance(data, int)
                and not isinstance(data, bool)
                and data >= 1
            )


def publish_notifications(notifications: Iterable[ConversationEventNotification]) -> None:
    """Publish only after the database transaction containing events has committed."""
    values = tuple(notifications)
    if not values:
        return
    redis_url = os.getenv("REDIS_URL")
    if not redis_url:
        return
    client: redis.Redis | None = None
    try:
        client = redis.Redis.from_url(redis_url, socket_connect_timeout=1, socket_timeout=1)
        for notification in values:
            client.publish(
                _channel(notification.conversation_id),
                json.dumps({"sequence_number": notification.sequence_number}),
            )
    except (RedisError, ValueError):
        # Notifications are accelerators only. Event replay always reads PostgreSQL.
        return
    finally:
        if client is not None:
            try:
                client.close()
            except RedisError:
                pass


def open_subscription(conversation_id: UUID) -> ConversationEventSubscription:
    """Subscribe before replay; callers must still perform durable polling."""
    redis_url = os.getenv("REDIS_URL")
    if not redis_url:
        return _NullSubscription()
    client: redis.Redis | None = None
    pubsub: redis.client.PubSub | None = None
    try:
        client = redis.Redis.from_url(redis_url, socket_connect_timeout=1, socket_timeout=1)
        # redis-py only sends SUBSCRIBE in subscribe(); get_message() processes its reply.
        pubsub = client.pubsub(ignore_subscribe_messages=False)
        channel = _channel(conversation_id)
        pubsub.subscribe(channel)
        if not _await_subscription_ready(pubsub, channel):
            raise RedisError("Conversation event subscription was not acknowledged.")
        pubsub.ignore_subscribe_messages = True
        return _RedisSubscription(client, pubsub)
    except (RedisError, ValueError):
        if pubsub is not None:
            try:
                pubsub.close()
            except RedisError:
                pass
        if client is not None:
            try:
                client.close()
            except RedisError:
                pass
        return _NullSubscription()
