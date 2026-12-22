from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from threading import Barrier, Lock
from uuid import UUID, uuid4

import pytest
from jose import jwt
from sqlalchemy import event, func, select
from sqlalchemy.orm import Session

pytestmark = pytest.mark.integration

_PASSWORD = "integration-test-password"
_ADDRESS = {
    "recipient_name": "Twiggy Test",
    "phone": "+14155550123",
    "address_line_1": "1 Integration Street",
    "city": "Bengaluru",
    "state": "Karnataka",
    "postal_code": "560001",
}


def _signup(client, *, phone=None):
    email = f"m1+{uuid4().hex}@example.com"
    payload = {
        "email": email,
        "password": _PASSWORD,
        "first_name": "Test",
        "last_name": "Account",
        "diet_type": "veg",
        "dietary_preferences": ["low-spice"],
        "allergens": ["dairy"],
    }
    if phone is not None:
        payload["phone"] = phone

    response = client.post("/api/auth/signup", json=payload)
    assert response.status_code == 201
    return email, payload, response


def _login(client, email):
    response = client.post(
        "/api/auth/login",
        json={"email": email, "password": _PASSWORD},
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['token']}"}


def test_signup_login_and_me_persist_safe_user_and_profile(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import User, UserProfile

    client, database = evaluator_integration_client
    email, payload, signup = _signup(client)
    body = signup.json()
    assert body["email"] == email
    assert body["profile"]["first_name"] == "Test"
    assert body["profile"]["dietary_preferences"] == ["low-spice"]
    assert "password" not in body
    assert "password_hash" not in body

    headers = _login(client, email.upper())
    claims = jwt.get_unverified_claims(
        headers["Authorization"].removeprefix("Bearer ")
    )
    me = client.get("/api/auth/me", headers=headers)

    assert me.status_code == 200
    assert me.json()["id"] == claims["sub"]
    assert me.json()["email"] == email
    assert "password_hash" not in me.json()
    with database.session_factory() as session:
        user = session.get(User, UUID(claims["sub"]))
        profile = session.scalar(
            select(UserProfile).where(UserProfile.user_id == UUID(claims["sub"]))
        )
    assert user is not None
    assert user.email == payload["email"]
    assert user.password_hash.startswith("$argon2")
    assert profile is not None
    assert profile.budget is None


def test_signup_rejects_duplicate_normalized_email_and_phone(
    evaluator_integration_client,
):
    client, _ = evaluator_integration_client
    email, payload, _ = _signup(client, phone="+1 (415) 555-0100")

    duplicate_email = {**payload, "email": email.upper()}
    duplicate_phone = {
        **payload,
        "email": f"m1+{uuid4().hex}@example.com",
        "phone": "+14155550100",
    }

    assert client.post("/api/auth/signup", json=duplicate_email).status_code == 409
    assert client.post("/api/auth/signup", json=duplicate_phone).status_code == 409


def test_concurrent_signup_for_same_email_creates_only_one_account(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import User, UserProfile

    client, database = evaluator_integration_client
    email = f"m1+{uuid4().hex}@example.com"
    payload = {
        "email": email,
        "password": _PASSWORD,
        "first_name": "Race",
        "diet_type": "veg",
    }
    barrier = Barrier(2)
    check_lock = Lock()
    checks_seen = 0

    def synchronize_duplicate_checks(
        connection,
        cursor,
        statement,
        parameters,
        context,
        executemany,
    ):
        nonlocal checks_seen
        normalized_statement = statement.upper()
        if not normalized_statement.lstrip().startswith("SELECT"):
            return
        if "FROM USERS" not in normalized_statement:
            return
        with check_lock:
            checks_seen += 1
            should_wait = checks_seen <= 2
        if should_wait:
            barrier.wait(timeout=10)

    event.listen(database.engine, "before_cursor_execute", synchronize_duplicate_checks)
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            responses = list(
                executor.map(
                    lambda _: client.post("/api/auth/signup", json=payload),
                    range(2),
                )
            )
    finally:
        event.remove(database.engine, "before_cursor_execute", synchronize_duplicate_checks)

    assert checks_seen == 2
    assert sorted(response.status_code for response in responses) == [201, 409]
    with database.session_factory() as session:
        user = session.scalar(select(User).where(User.email == email))
        assert user is not None
        assert session.scalar(
            select(func.count()).select_from(UserProfile).where(
                UserProfile.user_id == user.id
            )
        ) == 1


def test_signup_flush_failure_rolls_back_user_and_profile(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import User, UserProfile

    client, database = evaluator_integration_client
    email = f"m1+{uuid4().hex}@example.com"
    inserted_user_ids: list[UUID] = []
    failure_injected = False

    def fail_after_signup_flush(session: Session, flush_context: object) -> None:
        nonlocal failure_injected
        if failure_injected:
            return
        users = [entity for entity in session.new if isinstance(entity, User)]
        profiles = [entity for entity in session.new if isinstance(entity, UserProfile)]
        if users and profiles:
            inserted_user_ids.extend(user.id for user in users)
            failure_injected = True
            raise RuntimeError("simulated post-flush signup failure")

    session_class = database.session_factory.class_
    event.listen(session_class, "after_flush", fail_after_signup_flush)
    try:
        response = client.post(
            "/api/auth/signup",
            json={
                "email": email,
                "password": _PASSWORD,
                "first_name": "Rollback",
                "diet_type": "veg",
            },
        )
    finally:
        event.remove(session_class, "after_flush", fail_after_signup_flush)

    assert failure_injected
    assert response.status_code == 500
    assert inserted_user_ids
    with database.session_factory() as session:
        assert session.scalar(
            select(func.count()).select_from(User).where(
                User.id.in_(inserted_user_ids)
            )
        ) == 0
        assert session.scalar(
            select(func.count()).select_from(UserProfile).where(
                UserProfile.user_id.in_(inserted_user_ids)
            )
        ) == 0


def test_profile_get_and_partial_update_only_change_authenticated_profile(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import User, UserProfile

    client, database = evaluator_integration_client
    email, _, _ = _signup(client)
    headers = _login(client, email)

    before = client.get("/api/users/me/profile", headers=headers)
    updated = client.patch(
        "/api/users/me/profile",
        headers=headers,
        json={"city": "Pune", "budget": 725},
    )

    assert before.status_code == 200
    assert updated.status_code == 200
    assert updated.json()["city"] == "Pune"
    assert Decimal(updated.json()["budget"]) == Decimal("725.00")
    assert updated.json()["first_name"] == "Test"
    with database.session_factory() as session:
        user = session.scalar(select(User).where(User.email == email))
        profile = session.scalar(
            select(UserProfile).where(UserProfile.user_id == user.id)
        )
    assert profile.city == "Pune"
    assert profile.budget == Decimal("725.00")


def test_address_crud_enforces_single_default_transactionally(
    evaluator_integration_client,
):
    client, _ = evaluator_integration_client
    email, _, _ = _signup(client)
    headers = _login(client, email)

    first = client.post(
        "/api/users/me/addresses",
        headers=headers,
        json={**_ADDRESS, "label": "Home", "is_default": True},
    )
    second = client.post(
        "/api/users/me/addresses",
        headers=headers,
        json={**_ADDRESS, "label": "Office", "is_default": True},
    )

    assert first.status_code == second.status_code == 201
    first_id = first.json()["id"]
    second_id = second.json()["id"]
    addresses = client.get("/api/users/me/addresses", headers=headers).json()
    assert len(addresses) == 2
    assert [address["id"] for address in addresses if address["is_default"]] == [
        second_id
    ]

    updated = client.patch(
        f"/api/users/me/addresses/{first_id}",
        headers=headers,
        json={"is_default": True, "address_line_2": "Unit 4"},
    )
    assert updated.status_code == 200
    assert updated.json()["address_line_2"] == "Unit 4"
    addresses = client.get("/api/users/me/addresses", headers=headers).json()
    assert [address["id"] for address in addresses if address["is_default"]] == [
        first_id
    ]

    deleted = client.delete(
        f"/api/users/me/addresses/{second_id}",
        headers=headers,
    )
    assert deleted.status_code == 204
    assert [
        address["id"]
        for address in client.get("/api/users/me/addresses", headers=headers).json()
    ] == [first_id]


def test_concurrent_default_address_creation_keeps_one_default(
    evaluator_integration_client,
):
    client, _ = evaluator_integration_client
    email, _, _ = _signup(client)
    headers = _login(client, email)

    with ThreadPoolExecutor(max_workers=2) as executor:
        responses = list(
            executor.map(
                lambda label: client.post(
                    "/api/users/me/addresses",
                    headers=headers,
                    json={**_ADDRESS, "label": label, "is_default": True},
                ),
                ("Home", "Office"),
            )
        )

    assert all(response.status_code == 201 for response in responses)
    addresses = client.get("/api/users/me/addresses", headers=headers).json()
    assert len(addresses) == 2
    assert sum(address["is_default"] for address in addresses) == 1


def test_users_cannot_read_or_mutate_another_users_address_or_profile(
    evaluator_integration_client,
):
    client, _ = evaluator_integration_client
    first_email, _, _ = _signup(client)
    second_email, _, _ = _signup(client)
    first_headers = _login(client, first_email)
    second_headers = _login(client, second_email)

    address = client.post(
        "/api/users/me/addresses",
        headers=first_headers,
        json=_ADDRESS,
    )
    address_id = address.json()["id"]

    assert client.get("/api/users/me/addresses", headers=second_headers).json() == []
    assert (
        client.patch(
            f"/api/users/me/addresses/{address_id}",
            headers=second_headers,
            json={"city": "Pune"},
        ).status_code
        == 404
    )
    assert (
        client.delete(
            f"/api/users/me/addresses/{address_id}",
            headers=second_headers,
        ).status_code
        == 404
    )

    assert (
        client.patch(
            "/api/users/me/profile",
            headers=second_headers,
            json={"city": "Chennai"},
        ).status_code
        == 200
    )
    first_profile = client.get("/api/users/me/profile", headers=first_headers)
    second_profile = client.get("/api/users/me/profile", headers=second_headers)
    assert first_profile.json()["city"] is None
    assert second_profile.json()["city"] == "Chennai"
