import os
from pathlib import Path

import pytest
from dotenv import load_dotenv
from sqlalchemy.engine import make_url

from tests.integration_database_guard import (
    UnsafeTestDatabaseError,
    build_alembic_environment,
    parse_expected_system_identifier,
    resolve_test_database_settings,
    validate_test_database_url,
    verify_postgres_system_identifier,
)

_APP_URL = "postgresql+psycopg://app:secret@db.example.com/twiggy"
_LOCAL_TEST_URL = "postgresql+psycopg://test:test@127.0.0.1/twiggy_test"


def test_guard_accepts_separate_loopback_test_database():
    url = validate_test_database_url(_LOCAL_TEST_URL, _APP_URL)

    assert url.database == "twiggy_test"
    assert url.host == "127.0.0.1"


def test_hostless_application_url_matches_loopback_alias():
    app_url = "postgresql+psycopg://app:secret@/twiggy_test"

    with pytest.raises(UnsafeTestDatabaseError, match="configured application database"):
        validate_test_database_url(_LOCAL_TEST_URL, app_url)


def test_expected_system_identifier_is_required_and_positive():
    with pytest.raises(UnsafeTestDatabaseError, match="must be configured"):
        parse_expected_system_identifier(None)
    with pytest.raises(UnsafeTestDatabaseError, match="positive integer"):
        parse_expected_system_identifier("0")

    assert parse_expected_system_identifier(" 123456 ") == 123456


def test_database_settings_use_environment_before_dotenv_and_only_expose_required_values():
    settings = resolve_test_database_settings(
        {
            "TEST_DATABASE_URL": _LOCAL_TEST_URL,
            "DATABASE_URL": _APP_URL,
        },
        {
            "TEST_DATABASE_URL": "dotenv-test-url",
            "EXPECTED_TEST_PG_SYSTEM_IDENTIFIER": "123456",
            "DATABASE_URL": "dotenv-app-url",
            "OPENAI_API_KEY": "must-not-be-used",
        },
    )

    assert settings == {
        "TEST_DATABASE_URL": _LOCAL_TEST_URL,
        "EXPECTED_TEST_PG_SYSTEM_IDENTIFIER": "123456",
        "DATABASE_URL": _APP_URL,
    }


class FakeResult:
    def __init__(self, value):
        self.value = value

    def scalar_one(self):
        return self.value


class FakeConnection:
    def __init__(self, value):
        self.value = value
        self.statements = []

    def execute(self, statement):
        self.statements.append(str(statement))
        return FakeResult(self.value)


def test_system_identifier_must_match_actual_postgres_server():
    connection = FakeConnection(123456)

    verify_postgres_system_identifier(connection, 123456)

    assert connection.statements == [
        "SELECT system_identifier FROM pg_control_system()"
    ]


def test_system_identifier_mismatch_is_rejected():
    with pytest.raises(UnsafeTestDatabaseError, match="does not match"):
        verify_postgres_system_identifier(FakeConnection(987654), 123456)


def test_alembic_environment_contains_only_approved_variables():
    test_url = make_url(_LOCAL_TEST_URL)
    parent_environment = {
        "PATH": "system-path",
        "SYSTEMROOT": "C:\\Windows",
        "TEMP": "C:\\Temp",
        "PYTHONPATH": "untrusted-import-path",
        "PYTHON_DOTENV_DISABLED": "0",
        "DATABASE_URL": _APP_URL,
        "TEST_DATABASE_URL": _LOCAL_TEST_URL,
        "EXPECTED_TEST_PG_SYSTEM_IDENTIFIER": "123456",
        "PGHOST": "unexpected-host",
        "OPENAI_API_KEY": "do-not-pass",
        "JWT_SECRET": "do-not-pass",
    }

    environment = build_alembic_environment(
        test_url,
        parent_environment,
        Path("C:\\twiggy\\backend"),
    )

    assert set(environment) == {
        "PATH",
        "SYSTEMROOT",
        "TEMP",
        "PYTHONPATH",
        "DATABASE_URL",
        "PYTHON_DOTENV_DISABLED",
    }
    assert environment["DATABASE_URL"] == _LOCAL_TEST_URL
    assert environment["PYTHONPATH"] == "C:\\twiggy\\backend"
    assert environment["PYTHON_DOTENV_DISABLED"] == "1"
    assert "do-not-pass" not in repr(environment)
    assert "unexpected-host" not in repr(environment)


def test_python_dotenv_disabled_flag_prevents_loading_files(monkeypatch, tmp_path):
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text("TWIGGY_DOTENV_SHOULD_NOT_LOAD=unexpected\n", encoding="utf-8")
    monkeypatch.delenv("TWIGGY_DOTENV_SHOULD_NOT_LOAD", raising=False)
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")

    assert load_dotenv(dotenv_path=dotenv_file) is False
    assert "TWIGGY_DOTENV_SHOULD_NOT_LOAD" not in os.environ


@pytest.mark.parametrize(
    ("test_url", "app_url", "message"),
    [
        (None, _APP_URL, "TEST_DATABASE_URL is required"),
        (
            "postgresql+psycopg://test:secret@ep-test.neon.tech/twiggy_test",
            _APP_URL,
            "Neon hosts are not allowed",
        ),
        (
            "postgresql+psycopg://test:secret@localhost/twiggy_test",
            "postgresql+psycopg://app:secret@127.0.0.1/twiggy_test",
            "must not target the configured application database",
        ),
        (
            "postgresql+psycopg://test:secret@db.example.com/twiggy_test",
            _APP_URL,
            "loopback PostgreSQL host",
        ),
        (
            "postgresql+psycopg://test:secret@localhost/twiggy",
            _APP_URL,
            "must end with '_test'",
        ),
        (
            "postgresql+psycopg2://test:test@localhost/twiggy_test",
            _APP_URL,
            "Psycopg 3 driver",
        ),
        (
            "postgresql+psycopg://test:test@localhost/twiggy_test?hostaddr=203.0.113.1",
            _APP_URL,
            "override its database target",
        ),
        ("sqlite:///twiggy_test.db", _APP_URL, "must use PostgreSQL"),
    ],
)
def test_guard_rejects_unsafe_database_urls(test_url, app_url, message):
    with pytest.raises(UnsafeTestDatabaseError, match=message):
        validate_test_database_url(test_url, app_url)


def test_guard_errors_do_not_include_credentials():
    url = "postgresql+psycopg://test:do-not-print@ep-test.neon.tech/twiggy_test"

    with pytest.raises(UnsafeTestDatabaseError) as error:
        validate_test_database_url(url, _APP_URL)

    assert "do-not-print" not in str(error.value)
