from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
from threading import Lock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from jose import jwt

from app.api import evaluator as evaluator_endpoint
from app.database import get_db
from app.main import app
from app.models import User, UserProfile
from app.security.passwords import hash_password, verify_password
from app.security.dependencies import get_current_user
from app.security.tokens import (
    InvalidTokenError,
    create_access_token,
    decode_access_token,
)
from app.schemas.evaluator import EvaluatorTokenRequest

_TEST_JWT_SECRET = "test-secret-for-jwt-signing-only-32-bytes"
_VALID_REQUEST = {
    "diet": "veg",
    "allergens": ["dairy"],
    "city": "Bengaluru",
    "budget": 500,
}


class FakeSession:
    def __init__(self, fail_on_commit: bool = False) -> None:
        self.pending: list[object] = []
        self.committed_batches: list[list[object]] = []
        self.fail_on_commit = fail_on_commit

    @contextmanager
    def begin(self):
        batch: list[object] = []
        self.pending = batch
        try:
            yield self
        except Exception:
            self.pending = []
            raise
        else:
            self.pending = []
            if self.fail_on_commit:
                raise RuntimeError("simulated commit failure")
            self.committed_batches.append(batch)

    def add(self, entity: object) -> None:
        self.pending.append(entity)


class ConcurrentFakeDatabase:
    def __init__(self) -> None:
        self.committed_batches: list[list[object]] = []
        self.lock = Lock()

    def session(self):
        return ConcurrentFakeSession(self)


class ConcurrentFakeSession:
    def __init__(self, database: ConcurrentFakeDatabase) -> None:
        self.database = database
        self.pending: list[object] = []

    @contextmanager
    def begin(self):
        batch: list[object] = []
        self.pending = batch
        try:
            yield self
        except Exception:
            self.pending = []
            raise
        else:
            with self.database.lock:
                self.database.committed_batches.append(batch)
            self.pending = []

    def add(self, entity: object) -> None:
        self.pending.append(entity)


class UserLookupSession:
    def __init__(self, user: User | None) -> None:
        self.user = user

    def get(self, model: type[User], user_id: UUID) -> User | None:
        if self.user is not None and model is User and self.user.id == user_id:
            return self.user
        return None


@pytest.fixture
def evaluator_client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("JWT_SECRET", _TEST_JWT_SECRET)
    monkeypatch.setenv("JWT_ALGORITHM", "HS256")
    monkeypatch.setenv("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", "60")
    session = FakeSession()
    app.dependency_overrides[get_db] = lambda: session
    try:
        with TestClient(app) as client:
            yield client, session
    finally:
        app.dependency_overrides.clear()


def test_password_hashing_and_verification():
    password = "test-password"
    password_hash = hash_password(password)

    assert password_hash.startswith("$argon2")
    assert verify_password(password, password_hash)
    assert not verify_password("incorrect-password", password_hash)


def test_jwt_contains_user_subject_expiration_and_unique_jti(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", _TEST_JWT_SECRET)
    user_id = UUID("885455ad-4591-43fa-956a-967de8d9ce29")

    token = create_access_token(user_id)
    claims = jwt.decode(token, _TEST_JWT_SECRET, algorithms=["HS256"])

    assert claims["sub"] == str(user_id)
    assert claims["exp"] > datetime.now(timezone.utc).timestamp()
    assert UUID(claims["jti"])
    assert decode_access_token(token) == user_id
    second_token = create_access_token(user_id)
    second_claims = jwt.decode(second_token, _TEST_JWT_SECRET, algorithms=["HS256"])
    assert second_claims["jti"] != claims["jti"]


@pytest.mark.parametrize("token_kind", ["malformed", "expired", "tampered", "invalid-subject"])
def test_invalid_access_tokens_are_rejected(token_kind, monkeypatch):
    monkeypatch.setenv("JWT_SECRET", _TEST_JWT_SECRET)
    now = datetime.now(timezone.utc)
    claims = {
        "sub": str(UUID("885455ad-4591-43fa-956a-967de8d9ce29")),
        "iat": now,
        "exp": now.timestamp() - 1 if token_kind == "expired" else now.timestamp() + 60,
        "jti": "f69bb861-4a33-4ff0-b5b6-216fd95f2da9",
    }
    token = "not.a.jwt"
    if token_kind != "malformed":
        if token_kind == "invalid-subject":
            claims["sub"] = "not-a-uuid"
        token = jwt.encode(claims, _TEST_JWT_SECRET, algorithm="HS256")
        if token_kind == "tampered":
            header, payload, signature = token.split(".")
            changed_signature = ("A" if signature[0] != "A" else "B") + signature[1:]
            token = f"{header}.{payload}.{changed_signature}"

    with pytest.raises(InvalidTokenError):
        decode_access_token(token)


@pytest.mark.parametrize("user_state", ["missing", "inactive"])
def test_current_user_rejects_missing_or_inactive_users(user_state, monkeypatch):
    monkeypatch.setenv("JWT_SECRET", _TEST_JWT_SECRET)
    user_id = UUID("885455ad-4591-43fa-956a-967de8d9ce29")
    token = create_access_token(user_id)
    user = None
    if user_state == "inactive":
        user = User(
            id=user_id,
            email="inactive@example.invalid",
            password_hash="unused-test-hash",
            is_active=False,
        )

    with pytest.raises(HTTPException) as error:
        get_current_user(
            HTTPAuthorizationCredentials(scheme="Bearer", credentials=token),
            UserLookupSession(user),
        )

    assert error.value.status_code == 401
    assert error.value.headers == {"WWW-Authenticate": "Bearer"}


def test_current_user_returns_401_for_missing_and_invalid_credentials(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", _TEST_JWT_SECRET)
    session = UserLookupSession(None)
    credentials_to_test = [
        None,
        HTTPAuthorizationCredentials(scheme="Bearer", credentials="malformed"),
    ]

    for credentials in credentials_to_test:
        with pytest.raises(HTTPException) as error:
            get_current_user(credentials, session)
        assert error.value.status_code == 401


def test_evaluator_creates_fresh_user_and_profile_after_commit(
    evaluator_client,
    monkeypatch: pytest.MonkeyPatch,
):
    client, session = evaluator_client
    monkeypatch.setattr(
        evaluator_endpoint.secrets,
        "token_urlsafe",
        lambda _: "random-test-password",
    )
    original_issuer = evaluator_endpoint.create_access_token

    def issue_after_commit(user_id: UUID) -> str:
        assert session.committed_batches
        return original_issuer(user_id)

    monkeypatch.setattr(evaluator_endpoint, "create_access_token", issue_after_commit)

    first = client.post("/api/eval/token", json=_VALID_REQUEST)
    second = client.post("/api/eval/token", json=_VALID_REQUEST)

    assert first.status_code == second.status_code == 200
    assert set(first.json()) == {"token"}
    assert first.json()["token"] != second.json()["token"]
    assert len(session.committed_batches) == 2

    users = [
        entity
        for batch in session.committed_batches
        for entity in batch
        if isinstance(entity, User)
    ]
    profiles = [
        entity
        for batch in session.committed_batches
        for entity in batch
        if isinstance(entity, UserProfile)
    ]
    assert len(users) == len(profiles) == 2
    assert users[0].id != users[1].id
    assert users[0].email != users[1].email
    assert all(user.email.endswith("@twiggy-genie.invalid") for user in users)
    assert all(verify_password("random-test-password", user.password_hash) for user in users)
    assert all(profile.first_name == "Evaluator" for profile in profiles)
    assert all(profile.diet_type.value == "veg" for profile in profiles)
    assert all(profile.allergens == ["dairy"] for profile in profiles)
    assert all(profile.city == "Bengaluru" for profile in profiles)
    assert all(profile.budget == Decimal("500") for profile in profiles)
    assert all(profile.user_id == user.id for profile, user in zip(profiles, users, strict=True))

    claims = jwt.decode(first.json()["token"], _TEST_JWT_SECRET, algorithms=["HS256"])
    assert claims["sub"] == str(users[0].id)


@pytest.mark.parametrize(
    "override",
    [
        {"diet": "pescatarian"},
        {"allergens": ["x" * 101]},
        {"allergens": ["dairy"] * 51},
        {"city": "Unknown City"},
        {"budget": 0},
        {"budget": 1.234},
        {"unexpected": True},
    ],
)
def test_evaluator_rejects_invalid_request_fields(evaluator_client, override):
    client, session = evaluator_client
    request = {**_VALID_REQUEST, **override}

    response = client.post("/api/eval/token", json=request)

    assert response.status_code == 422
    assert not session.committed_batches


def test_evaluator_normalizes_city_and_deduplicates_allergens(evaluator_client):
    client, session = evaluator_client
    request = {
        **_VALID_REQUEST,
        "allergens": ["dairy", " Dairy "],
        "city": "  bengaluru ",
    }

    response = client.post("/api/eval/token", json=request)

    assert response.status_code == 200
    profile = next(
        entity
        for entity in session.committed_batches[0]
        if isinstance(entity, UserProfile)
    )
    assert profile.city == "Bengaluru"
    assert profile.allergens == ["dairy"]


def test_evaluator_commit_failure_rolls_back_and_does_not_issue_token(
    evaluator_client,
    monkeypatch: pytest.MonkeyPatch,
):
    client, session = evaluator_client
    session.fail_on_commit = True

    def unexpected_token_issue(_: UUID) -> str:
        raise AssertionError("JWT must not be issued when persistence fails.")

    monkeypatch.setattr(evaluator_endpoint, "create_access_token", unexpected_token_issue)

    with pytest.raises(RuntimeError, match="simulated commit failure"):
        client.post("/api/eval/token", json=_VALID_REQUEST)

    assert not session.committed_batches
    assert not session.pending


def test_concurrent_evaluator_requests_create_distinct_user_profile_pairs(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("JWT_SECRET", _TEST_JWT_SECRET)
    database = ConcurrentFakeDatabase()
    request = EvaluatorTokenRequest.model_validate(_VALID_REQUEST)

    def create_one():
        return evaluator_endpoint.create_evaluator_token(request, database.session())

    with ThreadPoolExecutor(max_workers=4) as executor:
        responses = list(executor.map(lambda _: create_one(), range(4)))

    batches = database.committed_batches
    assert len(batches) == 4
    assert all(len(batch) == 2 for batch in batches)
    users = [next(item for item in batch if isinstance(item, User)) for batch in batches]
    profiles = [
        next(item for item in batch if isinstance(item, UserProfile))
        for batch in batches
    ]
    assert len({user.id for user in users}) == 4
    assert len({user.email for user in users}) == 4
    assert all(profile.user_id == user.id for profile, user in zip(profiles, users, strict=True))
    token_subjects = {
        decode_access_token(response.token)
        for response in responses
    }
    assert token_subjects == {user.id for user in users}
