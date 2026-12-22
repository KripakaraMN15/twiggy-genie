from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from uuid import UUID

import pytest
from jose import jwt
from sqlalchemy import event, func, select
from sqlalchemy.orm import Session

pytestmark = pytest.mark.integration

_VALID_REQUEST = {
    "diet": "veg",
    "allergens": ["dairy"],
    "city": "Bengaluru",
    "budget": 500,
}


def _count_rows(session: Session, model: type) -> int:
    return session.scalar(select(func.count()).select_from(model)) or 0


def test_evaluator_persists_user_profile_and_returns_scoped_token(
    evaluator_integration_client,
    postgres_test_database,
    monkeypatch: pytest.MonkeyPatch,
):
    from app.models import User, UserProfile

    client, database = evaluator_integration_client
    monkeypatch.setenv("JWT_SECRET", "integration-test-secret-" + "x" * 32)
    with database.session_factory() as session:
        before_users = _count_rows(session, User)
        before_profiles = _count_rows(session, UserProfile)

    response = client.post("/api/eval/token", json=_VALID_REQUEST)

    assert response.status_code == 200
    assert set(response.json()) == {"token"}
    token = response.json()["token"]
    claims = jwt.decode(
        token,
        "integration-test-secret-" + "x" * 32,
        algorithms=["HS256"],
    )
    user_id = UUID(claims["sub"])

    with database.session_factory() as session:
        user = session.get(User, user_id)
        profile = session.scalar(
            select(UserProfile).where(UserProfile.user_id == user_id)
        )
        assert _count_rows(session, User) == before_users + 1
        assert _count_rows(session, UserProfile) == before_profiles + 1

    assert user is not None
    assert profile is not None
    assert user.email.endswith("@twiggy-genie.invalid")
    assert user.password_hash.startswith("$argon2")
    assert user.is_active
    assert profile.first_name == "Evaluator"
    assert profile.diet_type.value == "veg"
    assert profile.allergens == ["dairy"]
    assert profile.city == "Bengaluru"
    assert profile.budget == Decimal("500.00")
    assert user.email not in response.text
    assert user.password_hash not in response.text


@pytest.mark.parametrize(
    "override",
    [
        {"diet": "pescatarian"},
        {"allergens": ["x" * 101]},
        {"allergens": ["dairy"] * 51},
        {"city": "Unknown City"},
        {"budget": 0},
        {"budget": 1.234},
    ],
)
def test_invalid_evaluator_requests_write_no_rows(
    evaluator_integration_client,
    postgres_test_database,
    override,
):
    from app.models import User, UserProfile

    client, database = evaluator_integration_client
    request = {**_VALID_REQUEST, **override}
    with database.session_factory() as session:
        before_users = _count_rows(session, User)
        before_profiles = _count_rows(session, UserProfile)

    response = client.post("/api/eval/token", json=request)

    assert response.status_code == 422
    with database.session_factory() as session:
        assert _count_rows(session, User) == before_users
        assert _count_rows(session, UserProfile) == before_profiles


def test_repeated_evaluator_requests_create_distinct_database_accounts(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import User, UserProfile

    client, database = evaluator_integration_client
    first = client.post("/api/eval/token", json=_VALID_REQUEST)
    second = client.post("/api/eval/token", json=_VALID_REQUEST)

    assert first.status_code == second.status_code == 200
    first_claims = jwt.get_unverified_claims(first.json()["token"])
    second_claims = jwt.get_unverified_claims(second.json()["token"])
    first_id = UUID(first_claims["sub"])
    second_id = UUID(second_claims["sub"])
    assert first_id != second_id
    assert first_claims["jti"] != second_claims["jti"]

    with database.session_factory() as session:
        assert session.get(User, first_id) is not None
        assert session.get(User, second_id) is not None
        assert session.scalar(
            select(func.count())
            .select_from(UserProfile)
            .where(UserProfile.user_id.in_((first_id, second_id)))
        ) == 2


def test_concurrent_evaluator_requests_create_distinct_persisted_accounts(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import User, UserProfile

    client, database = evaluator_integration_client
    request_count = 4
    with ThreadPoolExecutor(max_workers=request_count) as executor:
        responses = list(
            executor.map(
                lambda _: client.post("/api/eval/token", json=_VALID_REQUEST),
                range(request_count),
            )
        )

    assert all(response.status_code == 200 for response in responses)
    user_ids = {
        UUID(jwt.get_unverified_claims(response.json()["token"])["sub"])
        for response in responses
    }
    assert len(user_ids) == request_count

    with database.session_factory() as session:
        users = session.scalars(select(User).where(User.id.in_(user_ids))).all()
        profiles = session.scalars(
            select(UserProfile).where(UserProfile.user_id.in_(user_ids))
        ).all()
    assert len(users) == request_count
    assert len(profiles) == request_count
    assert len({user.email for user in users}) == request_count


def test_profile_flush_failure_rolls_back_user_and_does_not_return_token(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import User, UserProfile

    client, database = evaluator_integration_client
    session_class = database.session_factory.class_
    inserted_user_ids: list[UUID] = []
    failure_injected = False

    def fail_after_user_profile_flush(session: Session, flush_context: object) -> None:
        nonlocal failure_injected
        if failure_injected:
            return
        users = [entity for entity in session.new if isinstance(entity, User)]
        profiles = [entity for entity in session.new if isinstance(entity, UserProfile)]
        if users and profiles:
            inserted_user_ids.extend(user.id for user in users)
            failure_injected = True
            raise RuntimeError("simulated post-flush failure")

    event.listen(session_class, "after_flush", fail_after_user_profile_flush)
    try:
        response = client.post("/api/eval/token", json=_VALID_REQUEST)
    finally:
        event.remove(session_class, "after_flush", fail_after_user_profile_flush)

    assert failure_injected
    assert response.status_code == 500
    assert inserted_user_ids
    with database.session_factory() as session:
        assert session.scalar(
            select(func.count())
            .select_from(User)
            .where(User.id.in_(inserted_user_ids))
        ) == 0
        assert session.scalar(
            select(func.count())
            .select_from(UserProfile)
            .where(UserProfile.user_id.in_(inserted_user_ids))
        ) == 0
