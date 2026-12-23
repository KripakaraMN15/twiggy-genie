import os
import secrets
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
from uuid import UUID, uuid4

import pytest
from dotenv import dotenv_values
from sqlalchemy import create_engine, delete, event, select, text
from sqlalchemy.engine import Engine, URL
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from tests.integration_database_guard import (
    build_alembic_environment,
    parse_expected_system_identifier,
    resolve_test_database_settings,
    validate_test_database_url,
    verify_postgres_system_identifier,
)
from tests.integration_user_tracking import (
    TRACKING_INFO_KEY,
    track_fixture_users,
)

BACKEND_DIR = Path(__file__).resolve().parents[2]
RUN_INTEGRATION_FLAG = "TWIGGY_RUN_PG_INTEGRATION_TESTS"
TEST_DATABASE_ENV = "TEST_DATABASE_URL"
TEST_SYSTEM_IDENTIFIER_ENV = "EXPECTED_TEST_PG_SYSTEM_IDENTIFIER"


class IntegrationSession(Session):
    pass


@dataclass(frozen=True)
class PostgresTestDatabase:
    url: URL
    engine: Engine
    session_factory: sessionmaker[Session]


@pytest.fixture(scope="session")
def postgres_test_database() -> Iterator[PostgresTestDatabase]:
    if os.getenv(RUN_INTEGRATION_FLAG) != "1":
        pytest.skip(f"Set {RUN_INTEGRATION_FLAG}=1 to opt into PostgreSQL integration tests.")

    dotenv_settings = dotenv_values(BACKEND_DIR / ".env")
    database_settings = resolve_test_database_settings(os.environ, dotenv_settings)
    expected_system_identifier = parse_expected_system_identifier(
        database_settings[TEST_SYSTEM_IDENTIFIER_ENV]
    )
    test_url = validate_test_database_url(
        database_settings[TEST_DATABASE_ENV],
        database_settings["DATABASE_URL"],
    )

    engine = create_engine(test_url, pool_pre_ping=True, pool_size=5, max_overflow=0)
    try:
        try:
            with engine.connect() as connection:
                actual_database = connection.execute(
                    text("SELECT current_database()")
                ).scalar_one()
                verify_postgres_system_identifier(
                    connection,
                    expected_system_identifier,
                )
        except SQLAlchemyError:
            raise RuntimeError(
                "Could not verify TEST_DATABASE_URL; no migrations were run."
            ) from None

        if actual_database != test_url.database:
            raise RuntimeError(
                "Connected database name does not match TEST_DATABASE_URL; no migrations were run."
            )

        migration_environment = build_alembic_environment(
            test_url,
            os.environ,
            BACKEND_DIR,
        )

        result = subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            cwd=BACKEND_DIR,
            env=migration_environment,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "Alembic upgrade failed for the isolated PostgreSQL test database "
                f"(exit code {result.returncode}); command output was suppressed."
            )

        session_factory = sessionmaker(
            bind=engine,
            class_=IntegrationSession,
            autoflush=False,
            expire_on_commit=False,
        )
        yield PostgresTestDatabase(
            url=test_url,
            engine=engine,
            session_factory=session_factory,
        )
    finally:
        engine.dispose()


@pytest.fixture
def evaluator_integration_client(
    postgres_test_database: PostgresTestDatabase,
    monkeypatch: pytest.MonkeyPatch,
):
    from app import database as database_module
    from app import main as main_module
    from app.database import get_db
    from app.main import app
    from app.models import Order, User, UserProfile
    from app.security.rate_limits import get_login_rate_limiter
    from fastapi.testclient import TestClient

    test_database = postgres_test_database
    monkeypatch.setenv("JWT_SECRET", f"integration-test-{secrets.token_hex(32)}")
    monkeypatch.setenv("JWT_ALGORITHM", "HS256")
    monkeypatch.setenv("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", "15")
    monkeypatch.setattr(database_module, "engine", test_database.engine)
    monkeypatch.setattr(database_module, "SessionLocal", test_database.session_factory)
    monkeypatch.setattr(main_module, "engine", test_database.engine)

    previous_overrides = app.dependency_overrides.copy()
    tracking_run_id = uuid4()

    class AllowPostgresIntegrationLoginRateLimiter:
        def allow(self, client_ip: str) -> bool:
            return True

    def override_get_db():
        with test_database.session_factory() as session:
            session.info[TRACKING_INFO_KEY] = tracking_run_id
            yield session

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_login_rate_limiter] = (
        lambda: AllowPostgresIntegrationLoginRateLimiter()
    )

    created_user_ids: set[UUID] = set()
    created_user_ids_lock = threading.Lock()

    def track_test_users(session: Session, flush_context: object) -> None:
        track_fixture_users(
            session,
            flush_context,
            run_id=tracking_run_id,
            user_type=User,
            tracked_user_ids=created_user_ids,
            lock=created_user_ids_lock,
        )

    session_class = test_database.session_factory.class_
    event.listen(session_class, "after_flush", track_test_users)
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            yield client, test_database
    finally:
        event.remove(session_class, "after_flush", track_test_users)
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)

        with created_user_ids_lock:
            ids_to_clean = tuple(created_user_ids)
        if ids_to_clean:
            with test_database.session_factory.begin() as session:
                session.execute(delete(Order).where(Order.user_id.in_(ids_to_clean)))
                session.execute(
                    delete(UserProfile).where(UserProfile.user_id.in_(ids_to_clean))
                )
                session.execute(delete(User).where(User.id.in_(ids_to_clean)))

            with test_database.session_factory() as session:
                remaining = session.scalars(
                    select(User.id).where(User.id.in_(ids_to_clean))
                ).all()
            if remaining:
                raise RuntimeError(
                    "Integration-test cleanup left test-created users in the test database."
                )
