from contextlib import contextmanager
from decimal import Decimal
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from jose import jwt

from app.database import get_db
from app.main import app
from app.models import Address, DietType, User, UserProfile
from app.security.dependencies import get_current_user
from app.security.passwords import hash_password, verify_password
from app.security.rate_limits import get_login_rate_limiter

_JWT_SECRET = "account-api-unit-test-secret-32-bytes"
_PROFILE = {
    "first_name": "Asha",
    "last_name": None,
    "diet_type": "veg",
    "dietary_preferences": ["low-spice"],
    "allergens": [],
    "city": None,
    "budget": None,
}
_ADDRESS = {
    "recipient_name": "Asha Rao",
    "phone": "+14155550123",
    "address_line_1": "1 Test Street",
    "city": "Bengaluru",
    "state": "Karnataka",
    "postal_code": "560001",
    "country": "India",
}


class FakeScalars:
    def __init__(self, values):
        self.values = values

    def all(self):
        return self.values


class FakeSession:
    def __init__(self, scalar_values=(), scalars_values=()):
        self.scalar_values = list(scalar_values)
        self.scalars_values = list(scalars_values)
        self.scalar_statements = []
        self.scalars_statements = []
        self.added = []
        self.deleted = []
        self.commit_count = 0
        self.rollback_count = 0
        self.flush_count = 0

    @contextmanager
    def begin(self):
        try:
            yield self
        except Exception:
            self.rollback()
            raise
        else:
            self.commit()

    def scalar(self, statement):
        self.scalar_statements.append(statement)
        if not self.scalar_values:
            raise AssertionError("Unexpected scalar query.")
        return self.scalar_values.pop(0)

    def scalars(self, statement):
        self.scalars_statements.append(statement)
        if not self.scalars_values:
            raise AssertionError("Unexpected scalars query.")
        return FakeScalars(self.scalars_values.pop(0))

    def add(self, entity):
        self.added.append(entity)

    def flush(self):
        self.flush_count += 1

    def commit(self):
        self.commit_count += 1

    def rollback(self):
        self.rollback_count += 1

    def delete(self, entity):
        self.deleted.append(entity)


class AllowAllLoginRateLimiter:
    def allow(self, client_ip):
        return True


def _new_user(*, email="asha@example.com", active=True, password="valid-password"):
    user = User(
        id=uuid4(),
        email=email,
        password_hash=hash_password(password),
        phone="+14155550123",
        is_active=active,
    )
    return user


@pytest.fixture
def api_client(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", _JWT_SECRET)
    monkeypatch.setenv("JWT_ALGORITHM", "HS256")
    monkeypatch.setenv("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", "30")
    session = FakeSession()
    current_user = _new_user()
    previous_overrides = app.dependency_overrides.copy()
    app.dependency_overrides[get_db] = lambda: session
    app.dependency_overrides[get_current_user] = lambda: current_user
    app.dependency_overrides[get_login_rate_limiter] = (
        lambda: AllowAllLoginRateLimiter()
    )
    try:
        with TestClient(app) as client:
            yield client, session, current_user
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)


def test_signup_creates_user_and_profile_atomically_without_credentials(api_client):
    client, session, _ = api_client
    session.scalar_values.append(None)
    response = client.post(
        "/api/auth/signup",
        json={
            "email": "  ASHA@Example.com ",
            "password": "a-strong-password",
            "phone": "+1 (415) 555-0100",
            "first_name": "Asha",
            "diet_type": "veg",
            "allergens": ["dairy"],
        },
    )

    assert response.status_code == 201
    body = response.json()
    assert body["email"] == "asha@example.com"
    assert body["phone"] == "+14155550100"
    assert "password" not in body
    assert "password_hash" not in body
    assert body["profile"]["allergens"] == ["dairy"]
    assert session.commit_count == 1
    assert len(session.added) == 2
    user = next(entity for entity in session.added if isinstance(entity, User))
    profile = next(entity for entity in session.added if isinstance(entity, UserProfile))
    assert verify_password("a-strong-password", user.password_hash)
    assert profile.user_id == user.id


@pytest.mark.parametrize(
    "payload",
    [
        {
            "email": "asha@example.com",
            "password": "a-strong-password",
            "first_name": "Asha",
            "diet_type": "veg",
        },
        {
            "email": "other@example.com",
            "password": "a-strong-password",
            "phone": "+14155550123",
            "first_name": "Asha",
            "diet_type": "veg",
        },
    ],
)
def test_signup_rejects_existing_email_or_phone(api_client, payload):
    client, session, _ = api_client
    session.scalar_values.append(uuid4())

    response = client.post("/api/auth/signup", json=payload)

    assert response.status_code == 409
    assert session.added == []
    assert session.rollback_count == 1


def test_login_normalizes_email_and_returns_user_scoped_jwt(api_client):
    client, session, _ = api_client
    user = _new_user(email="asha@example.com")
    session.scalar_values.append(user)

    response = client.post(
        "/api/auth/login",
        json={"email": "  ASHA@EXAMPLE.COM ", "password": "valid-password"},
    )

    assert response.status_code == 200
    assert set(response.json()) == {"token"}
    claims = jwt.decode(response.json()["token"], _JWT_SECRET, algorithms=["HS256"])
    assert claims["sub"] == str(user.id)


def test_login_uses_dummy_password_hash_for_unknown_user(api_client, monkeypatch):
    client, session, _ = api_client
    session.scalar_values.append(None)
    verified_hashes = []

    def record_verification(password, password_hash):
        verified_hashes.append(password_hash)
        return False

    monkeypatch.setattr("app.api.auth.verify_password", record_verification)
    response = client.post(
        "/api/auth/login",
        json={"email": "unknown@example.com", "password": "valid-password"},
    )

    assert response.status_code == 401
    assert len(verified_hashes) == 1
    assert verified_hashes[0]


def test_login_rate_limit_rejects_before_authentication_query(api_client):
    client, session, _ = api_client

    class DenyLoginRateLimiter:
        def allow(self, client_ip):
            return False

    app.dependency_overrides[get_login_rate_limiter] = (
        lambda: DenyLoginRateLimiter()
    )
    response = client.post(
        "/api/auth/login",
        json={"email": "asha@example.com", "password": "valid-password"},
    )

    assert response.status_code == 429
    assert session.scalar_statements == []


def test_login_rate_limit_ignores_forwarded_for_header(api_client):
    client, session, _ = api_client
    session.scalar_values.append(None)

    class RecordingLoginRateLimiter:
        def __init__(self):
            self.client_ips = []

        def allow(self, client_ip):
            self.client_ips.append(client_ip)
            return True

    limiter = RecordingLoginRateLimiter()
    app.dependency_overrides[get_login_rate_limiter] = lambda: limiter
    response = client.post(
        "/api/auth/login",
        headers={"X-Forwarded-For": "198.51.100.42"},
        json={"email": "unknown@example.com", "password": "valid-password"},
    )

    assert response.status_code == 401
    assert limiter.client_ips
    assert limiter.client_ips[0] != "198.51.100.42"


@pytest.mark.parametrize(
    ("active", "password", "expected_status"),
    [(False, "valid-password", 401), (True, "wrong-password", 401)],
)
def test_login_rejects_inactive_users_and_wrong_password(
    api_client,
    active,
    password,
    expected_status,
):
    client, session, _ = api_client
    session.scalar_values.append(_new_user(active=active))

    response = client.post(
        "/api/auth/login",
        json={"email": "asha@example.com", "password": password},
    )

    assert response.status_code == expected_status
    assert response.json()["detail"] == "Invalid email or password."


def test_auth_me_returns_safe_account_and_profile(api_client):
    client, session, user = api_client
    profile = UserProfile(
        id=uuid4(),
        user_id=user.id,
        first_name="Asha",
        diet_type=DietType.VEG,
        dietary_preferences=["low-spice"],
        allergens=[],
    )
    session.scalar_values.append(profile)

    response = client.get("/api/auth/me")

    assert response.status_code == 200
    body = response.json()
    assert body["id"] == str(user.id)
    assert body["profile"]["first_name"] == "Asha"
    assert "password_hash" not in body


def test_profile_get_and_partial_patch_are_scoped_to_current_user(api_client):
    client, session, user = api_client
    profile = UserProfile(
        id=uuid4(),
        user_id=user.id,
        first_name="Asha",
        diet_type=DietType.VEG,
        dietary_preferences=[],
        allergens=[],
    )
    session.scalar_values.extend([profile, profile])

    get_response = client.get("/api/users/me/profile")
    patch_response = client.patch(
        "/api/users/me/profile",
        json={"city": "Pune", "budget": 500},
    )

    assert get_response.status_code == 200
    assert patch_response.status_code == 200
    assert patch_response.json()["city"] == "Pune"
    assert patch_response.json()["budget"] == "500"
    assert profile.first_name == "Asha"
    assert session.commit_count == 1


def test_profile_patch_preserves_omitted_fields_and_clears_nullable_fields(api_client):
    client, session, user = api_client
    profile = UserProfile(
        id=uuid4(),
        user_id=user.id,
        first_name="Asha",
        last_name="Rao",
        diet_type=DietType.VEG,
        dietary_preferences=["low-spice"],
        allergens=["dairy"],
        city="Bengaluru",
        budget=Decimal("650.00"),
    )
    session.scalar_values.extend([profile, profile])

    omitted = client.patch("/api/users/me/profile", json={"first_name": "Asha"})
    cleared = client.patch(
        "/api/users/me/profile",
        json={"last_name": None, "city": None, "budget": None},
    )

    assert omitted.status_code == 200
    assert omitted.json()["last_name"] == "Rao"
    assert omitted.json()["city"] == "Bengaluru"
    assert omitted.json()["budget"] == "650.00"
    assert cleared.status_code == 200
    assert cleared.json()["last_name"] is None
    assert cleared.json()["city"] is None
    assert cleared.json()["budget"] is None
    assert session.commit_count == 2


@pytest.mark.parametrize(
    "field_name",
    ["first_name", "diet_type", "dietary_preferences", "allergens"],
)
def test_profile_patch_rejects_null_for_required_fields(api_client, field_name):
    client, session, _ = api_client

    response = client.patch(
        "/api/users/me/profile",
        json={field_name: None},
    )

    assert response.status_code == 422
    assert session.commit_count == 0
    assert session.scalar_statements == []


def test_address_list_and_create_are_user_scoped(api_client):
    client, session, user = api_client
    address = Address(id=uuid4(), user_id=user.id, is_default=False, **_ADDRESS)
    session.scalars_values.append([address])

    list_response = client.get("/api/users/me/addresses")
    create_response = client.post("/api/users/me/addresses", json=_ADDRESS)

    assert list_response.status_code == 200
    assert [item["id"] for item in list_response.json()] == [str(address.id)]
    assert create_response.status_code == 201
    created = session.added[-1]
    assert isinstance(created, Address)
    assert created.user_id == user.id
    assert session.commit_count == 1


@pytest.mark.parametrize("method", ["post", "patch"])
def test_address_label_accepts_model_max_length(api_client, method):
    client, session, user = api_client
    label = "x" * 50

    if method == "post":
        response = client.post(
            "/api/users/me/addresses",
            json={**_ADDRESS, "label": label},
        )
        expected_status = 201
    else:
        address = Address(
            id=uuid4(),
            user_id=user.id,
            is_default=False,
            **_ADDRESS,
        )
        session.scalar_values.extend([user.id, address])
        response = client.patch(
            f"/api/users/me/addresses/{address.id}",
            json={"label": label},
        )
        expected_status = 200

    assert response.status_code == expected_status
    assert response.json()["label"] == label


@pytest.mark.parametrize("method", ["post", "patch"])
def test_address_label_over_model_max_length_returns_422_without_database_write(
    api_client,
    method,
):
    client, session, _ = api_client
    label = "x" * 51

    if method == "post":
        response = client.post(
            "/api/users/me/addresses",
            json={**_ADDRESS, "label": label},
        )
    else:
        response = client.patch(
            f"/api/users/me/addresses/{uuid4()}",
            json={"label": label},
        )

    assert response.status_code == 422
    assert session.added == []
    assert session.flush_count == 0
    assert session.scalar_statements == []


@pytest.mark.parametrize(
    ("latitude", "longitude"),
    [
        (-90, -180),
        (90, 180),
        (12.971599, 77.594566),
    ],
)
def test_address_create_accepts_paired_valid_coordinates(
    api_client,
    latitude,
    longitude,
):
    client, _, user = api_client

    response = client.post(
        "/api/users/me/addresses",
        json={**_ADDRESS, "latitude": latitude, "longitude": longitude},
    )

    assert response.status_code == 201
    assert response.json()["latitude"] == str(Decimal(str(latitude)))
    assert response.json()["longitude"] == str(Decimal(str(longitude)))


@pytest.mark.parametrize(
    "coordinates",
    [
        {"latitude": 12.9},
        {"longitude": 77.6},
        {"latitude": None},
        {"longitude": None},
        {"latitude": 90.000001, "longitude": 0},
        {"latitude": 0, "longitude": 180.000001},
        {"latitude": 12.1234567, "longitude": 77},
    ],
)
def test_address_create_rejects_unpaired_or_out_of_range_coordinates(
    api_client,
    coordinates,
):
    client, session, _ = api_client

    response = client.post(
        "/api/users/me/addresses",
        json={**_ADDRESS, **coordinates},
    )

    assert response.status_code == 422
    assert session.added == []
    assert session.flush_count == 0


def test_address_patch_requires_paired_coordinates_and_allows_clearing_pair(
    api_client,
):
    client, session, user = api_client
    address = Address(
        id=uuid4(),
        user_id=user.id,
        is_default=False,
        latitude=Decimal("12.900000"),
        longitude=Decimal("77.600000"),
        **_ADDRESS,
    )
    session.scalar_values.extend([user.id, address, user.id, address])

    partial = client.patch(
        f"/api/users/me/addresses/{address.id}",
        json={"latitude": None},
    )
    cleared = client.patch(
        f"/api/users/me/addresses/{address.id}",
        json={"latitude": None, "longitude": None},
    )

    assert partial.status_code == 422
    assert cleared.status_code == 200
    assert cleared.json()["latitude"] is None
    assert cleared.json()["longitude"] is None


def test_address_patch_demotes_existing_default_before_setting_new_default(api_client):
    client, session, user = api_client
    old_default = Address(
        id=uuid4(),
        user_id=user.id,
        is_default=True,
        **_ADDRESS,
    )
    target = Address(
        id=uuid4(),
        user_id=user.id,
        is_default=False,
        **_ADDRESS,
    )
    session.scalar_values.extend([user.id, target])
    session.scalars_values.append([old_default])

    response = client.patch(
        f"/api/users/me/addresses/{target.id}",
        json={"is_default": True},
    )

    assert response.status_code == 200
    assert target.is_default is True
    assert old_default.is_default is False
    assert session.flush_count == 2
    assert session.commit_count == 1


@pytest.mark.parametrize("method", ["patch", "delete"])
def test_address_mutations_require_both_address_and_user_ownership(
    api_client,
    method,
):
    client, session, user = api_client
    address_id = uuid4()
    session.scalar_values.extend([user.id, None])

    if method == "patch":
        response = client.patch(
            f"/api/users/me/addresses/{address_id}",
            json={"city": "Pune"},
        )
    else:
        response = client.delete(f"/api/users/me/addresses/{address_id}")

    assert response.status_code == 404
    query = str(session.scalar_statements[-1])
    assert "addresses.id" in query
    assert "addresses.user_id" in query
    assert str(user.id) not in query


def test_profile_patch_rejects_attempted_user_id_change(api_client):
    client, _, _ = api_client

    response = client.patch(
        "/api/users/me/profile",
        json={"city": "Pune", "user_id": str(uuid4())},
    )

    assert response.status_code == 422
