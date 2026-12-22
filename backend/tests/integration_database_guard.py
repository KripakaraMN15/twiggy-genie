import ipaddress
import re
from collections.abc import Mapping
from pathlib import Path

from sqlalchemy.engine import URL, make_url
from sqlalchemy import text
from sqlalchemy.exc import ArgumentError, SQLAlchemyError

_TARGET_OVERRIDE_PARAMETERS = {
    "database",
    "dbname",
    "host",
    "hostaddr",
    "port",
    "service",
}


class UnsafeTestDatabaseError(RuntimeError):
    """Raised when an integration-test database target is not safely isolated."""


def resolve_test_database_settings(
    environment: Mapping[str, str],
    dotenv_settings: Mapping[str, str | None],
) -> dict[str, str | None]:
    names = (
        "TEST_DATABASE_URL",
        "EXPECTED_TEST_PG_SYSTEM_IDENTIFIER",
        "DATABASE_URL",
    )
    return {
        name: environment.get(name) or dotenv_settings.get(name)
        for name in names
    }


def parse_expected_system_identifier(value: str | None) -> int:
    if value is None or not re.fullmatch(r"[0-9]+", value.strip()):
        raise UnsafeTestDatabaseError(
            "EXPECTED_TEST_PG_SYSTEM_IDENTIFIER must be configured as a positive integer."
        )
    identifier = int(value)
    if identifier <= 0:
        raise UnsafeTestDatabaseError(
            "EXPECTED_TEST_PG_SYSTEM_IDENTIFIER must be configured as a positive integer."
        )
    return identifier


def verify_postgres_system_identifier(connection, expected_identifier: int) -> None:
    try:
        actual_identifier = connection.execute(
            text("SELECT system_identifier FROM pg_control_system()")
        ).scalar_one()
        actual_identifier = int(actual_identifier)
    except (SQLAlchemyError, TypeError, ValueError) as error:
        raise UnsafeTestDatabaseError(
            "Could not verify the PostgreSQL system identifier."
        ) from None

    if actual_identifier != expected_identifier:
        raise UnsafeTestDatabaseError(
            "PostgreSQL system identifier does not match the configured test server."
        )


def build_alembic_environment(
    test_url: URL,
    parent_environment: Mapping[str, str],
    backend_dir: Path,
) -> dict[str, str]:
    environment = {
        name: parent_environment[name]
        for name in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP")
        if name in parent_environment
    }
    environment["PYTHONPATH"] = str(backend_dir)
    environment["DATABASE_URL"] = test_url.render_as_string(hide_password=False)
    environment["PYTHON_DOTENV_DISABLED"] = "1"
    return environment


def _parse_url(value: str, label: str) -> URL:
    try:
        return make_url(value)
    except ArgumentError as error:
        raise UnsafeTestDatabaseError(f"{label} is not a valid SQLAlchemy URL.") from error


def _is_loopback_host(host: str) -> bool:
    if host.rstrip(".").casefold() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _normalized_host(host: str) -> str:
    if _is_loopback_host(host):
        return "loopback"
    try:
        return ipaddress.ip_address(host).compressed
    except ValueError:
        return host.rstrip(".").casefold()


def _target_key(url: URL) -> tuple[str | None, int, str | None]:
    host = _normalized_host(url.host) if url.host else "loopback"
    return host, url.port or 5432, url.database


def _reject_target_overrides(url: URL, label: str) -> None:
    if _TARGET_OVERRIDE_PARAMETERS.intersection(
        key.casefold() for key in url.query
    ):
        raise UnsafeTestDatabaseError(
            f"{label} must not use connection parameters that override its database target."
        )


def validate_test_database_url(
    test_database_url: str | None,
    application_database_url: str | None,
) -> URL:
    if not test_database_url or not test_database_url.strip():
        raise UnsafeTestDatabaseError("TEST_DATABASE_URL is required for integration tests.")

    test_url = _parse_url(test_database_url, "TEST_DATABASE_URL")
    if test_url.drivername != "postgresql+psycopg":
        raise UnsafeTestDatabaseError(
            "TEST_DATABASE_URL must use PostgreSQL with the Psycopg 3 driver."
        )
    _reject_target_overrides(test_url, "TEST_DATABASE_URL")

    host = (test_url.host or "").rstrip(".").casefold()
    if host == "neon.tech" or host.endswith(".neon.tech"):
        raise UnsafeTestDatabaseError("Neon hosts are not allowed for integration tests.")
    if not test_url.host or not _is_loopback_host(test_url.host):
        raise UnsafeTestDatabaseError(
            "TEST_DATABASE_URL must point to a loopback PostgreSQL host."
        )
    if not test_url.database or not test_url.database.casefold().endswith("_test"):
        raise UnsafeTestDatabaseError(
            "The integration-test database name must end with '_test'."
        )

    if application_database_url:
        app_url = _parse_url(application_database_url, "DATABASE_URL")
        _reject_target_overrides(app_url, "DATABASE_URL")
        if _target_key(test_url) == _target_key(app_url):
            raise UnsafeTestDatabaseError(
                "TEST_DATABASE_URL must not target the configured application database."
            )

    return test_url
