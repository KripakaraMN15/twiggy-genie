import hashlib
import os
import time
from ipaddress import IPv6Address
from pathlib import Path
from uuid import uuid4

import pytest
import redis
from dotenv import dotenv_values

from app.security import rate_limits
from app.security.rate_limits import LoginRateLimiter
from tests.redis_integration_guard import (
    UnsafeTestRedisError,
    parse_expected_redis_run_id,
    validate_test_redis_url,
    verify_redis_run_id,
)

pytestmark = pytest.mark.redis_integration

BACKEND_DIR = Path(__file__).resolve().parents[2]
RUN_REDIS_INTEGRATION_FLAG = "TWIGGY_RUN_REDIS_INTEGRATION_TESTS"


@pytest.fixture(scope="module")
def isolated_redis_client():
    if os.getenv(RUN_REDIS_INTEGRATION_FLAG) != "1":
        pytest.skip(
            f"Set {RUN_REDIS_INTEGRATION_FLAG}=1 to opt into isolated Redis integration tests."
        )

    dotenv_settings = dotenv_values(BACKEND_DIR / ".env")
    test_redis_url = validate_test_redis_url(
        os.getenv("TEST_REDIS_URL") or dotenv_settings.get("TEST_REDIS_URL"),
        os.getenv("REDIS_URL") or dotenv_settings.get("REDIS_URL"),
    )
    expected_run_id = os.getenv("EXPECTED_TEST_REDIS_RUN_ID") or dotenv_settings.get(
        "EXPECTED_TEST_REDIS_RUN_ID"
    )
    expected_run_id = parse_expected_redis_run_id(expected_run_id)
    client = None
    try:
        client = redis.Redis.from_url(
            test_redis_url,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        client.ping()
        actual_run_id = client.info("server").get("run_id")
        verify_redis_run_id(actual_run_id, expected_run_id)
    except (redis.RedisError, UnsafeTestRedisError, ValueError):
        if client is not None:
            client.close()
        raise RuntimeError(
            "Could not verify the isolated Redis integration-test server."
        ) from None

    try:
        yield client
    finally:
        client.close()


def test_real_redis_limiter_enforces_limit_and_window_expiry(
    isolated_redis_client,
    monkeypatch: pytest.MonkeyPatch,
):
    client = isolated_redis_client
    monkeypatch.setattr(rate_limits, "_LOGIN_WINDOW_SECONDS", 2)
    client_ip = str(IPv6Address(uuid4().int))
    key = (
        f"{rate_limits._LOGIN_KEY_PREFIX}"
        f"{hashlib.sha256(client_ip.encode('utf-8')).hexdigest()}"
    )
    limiter = LoginRateLimiter(client)

    try:
        assert [limiter.allow(client_ip) for _ in range(5)] == [True] * 5
        assert limiter.allow(client_ip) is False
        assert 0 < client.ttl(key) <= 2

        time.sleep(2.2)
        assert client.exists(key) == 0
        assert limiter.allow(client_ip) is True
    finally:
        client.delete(key)
