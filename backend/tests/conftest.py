import os

import pytest

_POSTGRES_INTEGRATION_FLAG = "TWIGGY_RUN_PG_INTEGRATION_TESTS"
_REDIS_INTEGRATION_FLAG = "TWIGGY_RUN_REDIS_INTEGRATION_TESTS"


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if (
            item.get_closest_marker("integration") is not None
            and os.getenv(_POSTGRES_INTEGRATION_FLAG) != "1"
        ):
            item.add_marker(
                pytest.mark.skip(
                    reason=f"Set {_POSTGRES_INTEGRATION_FLAG}=1 to opt into PostgreSQL integration tests."
                )
            )
        if (
            item.get_closest_marker("redis_integration") is not None
            and os.getenv(_REDIS_INTEGRATION_FLAG) != "1"
        ):
            item.add_marker(
                pytest.mark.skip(
                    reason=f"Set {_REDIS_INTEGRATION_FLAG}=1 to opt into isolated Redis integration tests."
                )
            )
