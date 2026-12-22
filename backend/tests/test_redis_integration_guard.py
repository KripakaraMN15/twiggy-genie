import pytest

from tests.redis_integration_guard import (
    UnsafeTestRedisError,
    parse_expected_redis_run_id,
    validate_test_redis_url,
    verify_redis_run_id,
)

_TEST_URL = "redis://test-user:test-password@127.0.0.1:6379/15"
_APPLICATION_URL = "rediss://app-user:app-password@redis.example.net:6379/0"
_RUN_ID = "a" * 40


def test_redis_guard_accepts_loopback_test_database_distinct_from_application():
    assert (
        validate_test_redis_url(_TEST_URL, _APPLICATION_URL)
        == _TEST_URL
    )


@pytest.mark.parametrize(
    ("test_url", "application_url"),
    [
        (None, _APPLICATION_URL),
        ("redis://test-user:test-password@redis.example.net:6379/15", None),
        ("redis://test-user:test-password@localhost:6379/0", None),
        ("redis://test-user:test-password@localhost:6379/15?db=0", None),
        (_TEST_URL, "redis://other-user:other-password@localhost:6379/15"),
        (
            _TEST_URL,
            "redis://other-user:other-password@localhost:6379/0?db=15",
        ),
    ],
)
def test_redis_guard_rejects_missing_remote_default_or_shared_targets(
    test_url,
    application_url,
):
    with pytest.raises(UnsafeTestRedisError):
        validate_test_redis_url(test_url, application_url)


@pytest.mark.parametrize("run_id", [None, "", "not-a-run-id", "g" * 40])
def test_redis_guard_rejects_invalid_expected_run_id(run_id):
    with pytest.raises(UnsafeTestRedisError):
        parse_expected_redis_run_id(run_id)


def test_redis_guard_rejects_mismatched_actual_run_id():
    with pytest.raises(UnsafeTestRedisError):
        verify_redis_run_id("b" * 40, _RUN_ID)


def test_redis_guard_accepts_matching_actual_run_id():
    verify_redis_run_id(_RUN_ID.upper(), _RUN_ID)
