from collections.abc import MutableSet
from threading import Lock
from typing import Any
from uuid import UUID

TRACKING_INFO_KEY = "twiggy_integration_user_tracking_id"


def track_fixture_users(
    session: Any,
    flush_context: Any,
    *,
    run_id: UUID,
    user_type: type,
    tracked_user_ids: MutableSet[UUID],
    lock: Lock,
) -> None:
    if session.info.get(TRACKING_INFO_KEY) != run_id:
        return

    for entity in session.new:
        if not isinstance(entity, user_type):
            continue
        email = entity.email.casefold()
        is_evaluator_user = email.endswith("@twiggy-genie.invalid")
        is_signup_test_user = email.startswith("m1+") and email.endswith("@example.com")
        if is_evaluator_user or is_signup_test_user:
            with lock:
                tracked_user_ids.add(entity.id)
