import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.database import get_db
from app.main import app
from app.schemas.orders import OrderPreviewRequest, PlaceOrderRequest


class UnusedSession:
    def get(self, model, key):
        raise AssertionError("Unauthenticated requests must not query the database.")


def test_order_endpoints_require_authentication():
    previous_overrides = app.dependency_overrides.copy()
    app.dependency_overrides[get_db] = lambda: UnusedSession()
    try:
        with TestClient(app) as client:
            responses = [
                client.post(
                    "/api/orders/preview",
                    json={"address_id": "00000000-0000-0000-0000-000000000001"},
                ),
                client.post(
                    "/api/orders",
                    json={
                        "address_id": "00000000-0000-0000-0000-000000000001",
                        "confirmation_token": "a" * 43,
                    },
                ),
                client.get("/api/orders"),
                client.get(
                    "/api/orders/00000000-0000-0000-0000-000000000001"
                ),
            ]
        assert [response.status_code for response in responses] == [401] * 4
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)


def test_order_requests_reject_untrusted_extra_fields():
    address_id = "00000000-0000-0000-0000-000000000001"
    with pytest.raises(ValidationError):
        OrderPreviewRequest.model_validate(
            {"address_id": address_id, "restaurant_id": "R001", "total": 0}
        )
    with pytest.raises(ValidationError):
        PlaceOrderRequest.model_validate(
            {
                "address_id": address_id,
                "confirmation_token": "a" * 43,
                "total_amount": 0,
            }
        )
