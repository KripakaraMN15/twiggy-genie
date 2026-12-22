import hashlib

import pytest
from fastapi import HTTPException, status
from redis.exceptions import ConnectionError

from app.security.rate_limits import LoginRateLimiter, get_login_rate_limiter


class FakeRedis:
    def __init__(self, response):
        self.response = response
        self.eval_args = None

    def eval(self, *args):
        self.eval_args = args
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class FakeClock:
    def __init__(self):
        self.now = 0


class ExpiringFakeRedis:
    def __init__(self, clock):
        self.clock = clock
        self.entries = {}

    def eval(self, script, key_count, key, window_seconds):
        assert key_count == 1
        assert "INCR" in script
        assert "EXPIRE" in script
        attempts, expires_at = self.entries.get(key, (0, None))
        if expires_at is not None and expires_at <= self.clock.now:
            attempts = 0
        attempts += 1
        if attempts == 1:
            expires_at = self.clock.now + window_seconds
        self.entries[key] = (attempts, expires_at)
        return attempts


@pytest.mark.parametrize(
    ("attempts", "allowed"),
    [(1, True), (5, True), (6, False)],
)
def test_login_limiter_uses_atomic_expiring_ip_key(attempts, allowed):
    client = FakeRedis(attempts)
    limiter = LoginRateLimiter(client)

    assert limiter.allow("203.0.113.7") is allowed
    script, key_count, key, window_seconds = client.eval_args
    expected_digest = hashlib.sha256(b"203.0.113.7").hexdigest()
    assert key_count == 1
    assert key == f"twiggy-genie:login:ip:{expected_digest}"
    assert "INCR" in script
    assert "EXPIRE" in script
    assert window_seconds == 900


def test_login_limiter_allows_five_requests_then_rejects_sixth():
    client = ExpiringFakeRedis(FakeClock())
    limiter = LoginRateLimiter(client)

    assert [limiter.allow("203.0.113.7") for _ in range(5)] == [True] * 5
    assert limiter.allow("203.0.113.7") is False


def test_login_limiter_resets_after_fixed_window_expires():
    clock = FakeClock()
    client = ExpiringFakeRedis(clock)
    limiter = LoginRateLimiter(client)

    assert [limiter.allow("203.0.113.7") for _ in range(5)] == [True] * 5
    assert limiter.allow("203.0.113.7") is False
    clock.now = 899
    assert limiter.allow("203.0.113.7") is False
    clock.now = 900
    assert limiter.allow("203.0.113.7") is True


def test_login_limiter_fails_closed_when_redis_is_unavailable():
    limiter = LoginRateLimiter(FakeRedis(ConnectionError("unavailable")))

    with pytest.raises(HTTPException) as error:
        limiter.allow("203.0.113.7")

    assert error.value.status_code == 503
    assert error.value.detail == "Authentication is temporarily unavailable."


def test_login_limiter_requires_redis_configuration(monkeypatch):
    get_login_rate_limiter.cache_clear()
    monkeypatch.delenv("REDIS_URL", raising=False)

    with pytest.raises(HTTPException) as error:
        get_login_rate_limiter()

    assert error.value.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    assert error.value.detail == "Authentication is temporarily unavailable."


def test_login_limiter_rejects_invalid_redis_configuration(monkeypatch):
    get_login_rate_limiter.cache_clear()
    monkeypatch.setenv("REDIS_URL", "http://invalid-redis-url")

    with pytest.raises(HTTPException) as error:
        get_login_rate_limiter()

    assert error.value.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    assert error.value.detail == "Authentication is temporarily unavailable."
