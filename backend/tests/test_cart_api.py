import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.database import get_db
from app.main import app
from app.schemas.cart import AddCartItemRequest, UpdateCartItemRequest


class UnusedSession:
    def get(self, model, key):
        raise AssertionError("Unauthenticated cart requests must not query the database.")


def test_cart_routes_require_authentication():
    previous_overrides = app.dependency_overrides.copy()
    app.dependency_overrides[get_db] = lambda: UnusedSession()
    try:
        with TestClient(app) as client:
            responses = [
                client.get("/api/cart"),
                client.post(
                    "/api/cart/items",
                    json={"dish_id": "D0001", "quantity": 1},
                ),
                client.patch(
                    "/api/cart/items/00000000-0000-0000-0000-000000000001",
                    json={"quantity": 1},
                ),
                client.delete(
                    "/api/cart/items/00000000-0000-0000-0000-000000000001"
                ),
            ]
        assert [response.status_code for response in responses] == [401] * 4
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)


@pytest.mark.parametrize("quantity", [0, 100, True])
def test_cart_request_schemas_reject_invalid_quantities(quantity):
    with pytest.raises(ValidationError):
        AddCartItemRequest.model_validate(
            {"dish_id": "D0001", "quantity": quantity}
        )
    with pytest.raises(ValidationError):
        UpdateCartItemRequest.model_validate({"quantity": quantity})


def test_cart_request_schemas_reject_user_ids_and_invalid_dish_ids():
    with pytest.raises(ValidationError):
        AddCartItemRequest.model_validate(
            {"dish_id": "D0001", "quantity": 1, "user_id": "another-user"}
        )
    with pytest.raises(ValidationError):
        AddCartItemRequest.model_validate({"dish_id": "dish", "quantity": 1})


def test_cart_router_registers_all_expected_paths():
    paths = app.openapi()["paths"]
    assert "get" in paths["/api/cart"]
    assert "post" in paths["/api/cart/items"]
    assert "patch" in paths["/api/cart/items/{item_id}"]
    assert "delete" in paths["/api/cart/items/{item_id}"]
