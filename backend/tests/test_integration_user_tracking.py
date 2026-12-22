from threading import Lock
from uuid import uuid4

from tests.integration_user_tracking import (
    TRACKING_INFO_KEY,
    track_fixture_users,
)


class FakeUser:
    def __init__(self, email: str) -> None:
        self.id = uuid4()
        self.email = email


class FakeSession:
    def __init__(self, tracking_id=None, new=None) -> None:
        self.info = {}
        if tracking_id is not None:
            self.info[TRACKING_INFO_KEY] = tracking_id
        self.new = new or []


def test_tracker_records_only_evaluator_users_from_tagged_sessions():
    run_id = uuid4()
    evaluator_user = FakeUser("eval+user@twiggy-genie.invalid")
    ordinary_user = FakeUser("user@example.com")
    session = FakeSession(run_id, [evaluator_user, ordinary_user])
    tracked_ids = set()

    track_fixture_users(
        session,
        None,
        run_id=run_id,
        user_type=FakeUser,
        tracked_user_ids=tracked_ids,
        lock=Lock(),
    )

    assert tracked_ids == {evaluator_user.id}


def test_tracker_ignores_evaluator_users_from_unrelated_sessions():
    run_id = uuid4()
    unrelated_user = FakeUser("eval+other@twiggy-genie.invalid")
    session = FakeSession(uuid4(), [unrelated_user])
    tracked_ids = set()

    track_fixture_users(
        session,
        None,
        run_id=run_id,
        user_type=FakeUser,
        tracked_user_ids=tracked_ids,
        lock=Lock(),
    )

    assert not tracked_ids


def test_tracker_records_signup_test_users_only_from_fixture_sessions():
    run_id = uuid4()
    signup_user = FakeUser("m1+account@example.com")
    unrelated_user = FakeUser("ordinary@example.com")
    session = FakeSession(run_id, [signup_user, unrelated_user])
    tracked_ids = set()

    track_fixture_users(
        session,
        None,
        run_id=run_id,
        user_type=FakeUser,
        tracked_user_ids=tracked_ids,
        lock=Lock(),
    )

    assert tracked_ids == {signup_user.id}
