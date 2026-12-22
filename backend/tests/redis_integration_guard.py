import ipaddress
import re
from urllib.parse import parse_qs, urlsplit


class UnsafeTestRedisError(RuntimeError):
    """Raised when a Redis integration-test target is not isolated."""


def parse_expected_redis_run_id(value: str | None) -> str:
    if value is None or re.fullmatch(r"[0-9a-fA-F]{40}", value.strip()) is None:
        raise UnsafeTestRedisError(
            "EXPECTED_TEST_REDIS_RUN_ID must be a 40-character Redis run ID."
        )
    return value.strip().lower()


def _target(value: str | None, label: str, *, require_loopback: bool) -> tuple[str, int, int]:
    if not value or not value.strip():
        raise UnsafeTestRedisError(f"{label} is required.")
    try:
        parsed = urlsplit(value)
        host = parsed.hostname
        port = parsed.port if parsed.port is not None else 6379
    except ValueError as error:
        raise UnsafeTestRedisError(f"{label} is not a valid Redis URL.") from error

    if parsed.scheme not in {"redis", "rediss"} or host is None:
        raise UnsafeTestRedisError(f"{label} must be a TCP Redis URL.")
    if parsed.fragment:
        raise UnsafeTestRedisError(f"{label} must not contain a URL fragment.")
    query = parse_qs(parsed.query, keep_blank_values=True)
    if require_loopback and query:
        raise UnsafeTestRedisError(
            "TEST_REDIS_URL must not contain query or fragment target overrides."
        )
    if not 1 <= port <= 65535:
        raise UnsafeTestRedisError(f"{label} has an invalid port.")

    database_path = parsed.path.removeprefix("/")
    if not database_path:
        database_index = 0
    elif database_path.isdigit():
        database_index = int(database_path)
    else:
        raise UnsafeTestRedisError(f"{label} must specify a Redis database index.")
    if not require_loopback and "db" in query:
        query_database = query["db"]
        if len(query_database) != 1 or not query_database[0].isdigit():
            raise UnsafeTestRedisError(f"{label} has an invalid database override.")
        database_index = int(query_database[0])
    if require_loopback and database_index == 0:
        raise UnsafeTestRedisError(
            "TEST_REDIS_URL must use a non-zero, dedicated Redis database index."
        )

    normalized_host = host.rstrip(".").casefold()
    try:
        is_loopback = ipaddress.ip_address(normalized_host).is_loopback
    except ValueError:
        is_loopback = normalized_host == "localhost"
    if require_loopback and not is_loopback:
        raise UnsafeTestRedisError("TEST_REDIS_URL must point to a loopback Redis host.")

    if is_loopback:
        normalized_host = "loopback"
    else:
        try:
            normalized_host = ipaddress.ip_address(normalized_host).compressed
        except ValueError:
            pass
    return normalized_host, port, database_index


def validate_test_redis_url(
    test_redis_url: str | None,
    application_redis_url: str | None,
) -> str:
    test_target = _target(
        test_redis_url,
        "TEST_REDIS_URL",
        require_loopback=True,
    )
    if application_redis_url:
        application_target = _target(
            application_redis_url,
            "REDIS_URL",
            require_loopback=False,
        )
        if test_target == application_target:
            raise UnsafeTestRedisError(
                "TEST_REDIS_URL must not target the configured application Redis database."
            )
    return test_redis_url


def verify_redis_run_id(actual_run_id: str | None, expected_run_id: str | None) -> None:
    expected = parse_expected_redis_run_id(expected_run_id)
    if actual_run_id is None or actual_run_id.strip().lower() != expected:
        raise UnsafeTestRedisError(
            "Connected Redis run ID does not match the configured test server."
        )
