from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from uuid import UUID, uuid4

import pytest
from sqlalchemy import delete, select, update

pytestmark = pytest.mark.integration

_PASSWORD = "cart-integration-password"


def _new_restaurant_id() -> str:
    return f"T{uuid4().hex[:3].upper()}"


def _new_dish_id() -> str:
    return f"T{uuid4().hex[:4].upper()}"


def _signup(client) -> tuple[UUID, dict[str, str]]:
    email = f"m1+cart-{uuid4().hex}@example.com"
    response = client.post(
        "/api/auth/signup",
        json={
            "email": email,
            "password": _PASSWORD,
            "first_name": "Cart",
            "last_name": "Tester",
            "diet_type": "veg",
            "dietary_preferences": [],
            "allergens": [],
        },
    )
    assert response.status_code == 201
    login = client.post(
        "/api/auth/login",
        json={"email": email, "password": _PASSWORD},
    )
    assert login.status_code == 200
    return UUID(response.json()["id"]), {
        "Authorization": f"Bearer {login.json()['token']}"
    }


def _create_context(client, database, *, two_restaurants: bool = False) -> dict:
    from app.models import Dish, Restaurant

    user_id, headers = _signup(client)
    restaurant_ids = [_new_restaurant_id()]
    if two_restaurants:
        restaurant_ids.append(_new_restaurant_id())
    dish_ids = [_new_dish_id() for _ in restaurant_ids]

    with database.session_factory.begin() as session:
        for index, restaurant_id in enumerate(restaurant_ids):
            session.add(
                Restaurant(
                    id=restaurant_id,
                    name=f"Cart Restaurant {index + 1}",
                    description="Cart API integration test restaurant",
                    cuisine="Test",
                    address="1 Cart Integration Street",
                    city="Bengaluru",
                    lat=Decimal("12.971599"),
                    lng=Decimal("77.594566"),
                    rating=Decimal("4.50"),
                    open_hours="10:00-22:00",
                    is_open=True,
                    is_active=True,
                    price_band=2,
                )
            )
            session.add(
                Dish(
                    id=dish_ids[index],
                    restaurant_id=restaurant_id,
                    name=f"Cart Test Dish {index + 1}",
                    description="Cart API integration test dish",
                    category="Main",
                    price=Decimal("12.35") if index == 0 else Decimal("3.50"),
                    veg_type="veg",
                    jain_friendly=True,
                    spice_level=1,
                    allergens=[],
                    prep_minutes=10,
                    rating=Decimal("4.50"),
                    is_vegetarian=True,
                    is_available=True,
                )
            )

    return {
        "user_id": user_id,
        "headers": headers,
        "restaurant_ids": restaurant_ids,
        "dish_ids": dish_ids,
    }


def _cleanup(database, *, context: dict) -> None:
    from app.models import Cart, CartItem, Dish, Restaurant

    with database.session_factory.begin() as session:
        cart = session.scalar(
            select(Cart).where(Cart.user_id == context["user_id"])
        )
        if cart is not None:
            session.execute(delete(CartItem).where(CartItem.cart_id == cart.id))
            session.execute(
                update(Cart)
                .where(Cart.id == cart.id)
                .values(restaurant_id=None)
            )
            session.execute(delete(Cart).where(Cart.id == cart.id))
        session.execute(
            delete(Dish).where(Dish.id.in_(context["dish_ids"]))
        )
        session.execute(
            delete(Restaurant).where(
                Restaurant.id.in_(context["restaurant_ids"])
            )
        )


def _add(client, context, dish_id: str, quantity: int = 1):
    return client.post(
        "/api/cart/items",
        headers=context["headers"],
        json={"dish_id": dish_id, "quantity": quantity},
    )


def test_empty_cart_add_update_delete_and_decimal_totals(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Cart, CartItem

    client, database = evaluator_integration_client
    context = _create_context(client, database)
    try:
        empty = client.get("/api/cart", headers=context["headers"])
        assert empty.status_code == 200
        assert empty.json() == {
            "cart_id": None,
            "restaurant": None,
            "items": [],
            "subtotal": "0.00",
            "item_count": 0,
        }

        added = _add(client, context, context["dish_ids"][0], quantity=2)
        assert added.status_code == 201
        added_body = added.json()
        assert added_body["restaurant"]["id"] == context["restaurant_ids"][0]
        assert added_body["subtotal"] == "24.70"
        assert added_body["item_count"] == 2
        assert added_body["items"][0]["unit_price"] == "12.35"
        assert added_body["items"][0]["line_total"] == "24.70"
        item_id = added_body["items"][0]["item_id"]

        increased = _add(client, context, context["dish_ids"][0], quantity=3)
        assert increased.status_code == 201
        assert increased.json()["items"][0]["item_id"] == item_id
        assert increased.json()["items"][0]["quantity"] == 5
        assert increased.json()["subtotal"] == "61.75"
        assert increased.json()["item_count"] == 5

        updated = client.patch(
            f"/api/cart/items/{item_id}",
            headers=context["headers"],
            json={"quantity": 4},
        )
        assert updated.status_code == 200
        assert updated.json()["items"][0]["quantity"] == 4
        assert updated.json()["items"][0]["line_total"] == "49.40"
        assert updated.json()["subtotal"] == "49.40"

        deleted = client.delete(
            f"/api/cart/items/{item_id}",
            headers=context["headers"],
        )
        assert deleted.status_code == 200
        assert deleted.json()["items"] == []
        assert deleted.json()["restaurant"] is None
        assert deleted.json()["subtotal"] == "0.00"
        assert deleted.json()["item_count"] == 0
        with database.session_factory() as session:
            cart = session.scalar(
                select(Cart).where(Cart.user_id == context["user_id"])
            )
            assert cart is not None
            assert cart.restaurant_id is None
            assert session.scalar(
                select(CartItem.id).where(CartItem.cart_id == cart.id)
            ) is None
    finally:
        _cleanup(database, context=context)


@pytest.mark.parametrize("quantity", [0, 100])
def test_cart_rejects_out_of_range_quantities(
    evaluator_integration_client,
    postgres_test_database,
    quantity,
):
    client, database = evaluator_integration_client
    context = _create_context(client, database)
    try:
        assert _add(client, context, context["dish_ids"][0], quantity).status_code == 422
        assert client.get("/api/cart", headers=context["headers"]).json()["cart_id"] is None

        added = _add(client, context, context["dish_ids"][0], 99)
        assert added.status_code == 201
        item_id = added.json()["items"][0]["item_id"]
        overflow = _add(client, context, context["dish_ids"][0], 1)
        assert overflow.status_code == 422
        assert overflow.json()["detail"]

        for invalid_quantity in (0, 100):
            updated = client.patch(
                f"/api/cart/items/{item_id}",
                headers=context["headers"],
                json={"quantity": invalid_quantity},
            )
            assert updated.status_code == 422

        current = client.get("/api/cart", headers=context["headers"])
        assert current.json()["items"][0]["quantity"] == 99
        assert current.json()["item_count"] == 99
    finally:
        _cleanup(database, context=context)


def test_cart_revalidates_availability_restaurant_state_and_mixed_restaurants(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Dish, Restaurant

    client, database = evaluator_integration_client
    context = _create_context(client, database, two_restaurants=True)
    try:
        with database.session_factory.begin() as session:
            session.get(Dish, context["dish_ids"][0]).is_available = False
        assert _add(client, context, context["dish_ids"][0]).status_code == 409

        with database.session_factory.begin() as session:
            session.get(Dish, context["dish_ids"][0]).is_available = True
            session.get(Restaurant, context["restaurant_ids"][0]).is_open = False
        assert _add(client, context, context["dish_ids"][0]).status_code == 409

        with database.session_factory.begin() as session:
            restaurant = session.get(Restaurant, context["restaurant_ids"][0])
            restaurant.is_open = True
            restaurant.is_active = False
        assert _add(client, context, context["dish_ids"][0]).status_code == 409

        with database.session_factory.begin() as session:
            session.get(Restaurant, context["restaurant_ids"][0]).is_active = True
        first = _add(client, context, context["dish_ids"][0])
        assert first.status_code == 201
        item_id = first.json()["items"][0]["item_id"]

        with database.session_factory.begin() as session:
            session.get(Dish, context["dish_ids"][0]).is_available = False
        unavailable_update = client.patch(
            f"/api/cart/items/{item_id}",
            headers=context["headers"],
            json={"quantity": 2},
        )
        assert unavailable_update.status_code == 409
        with database.session_factory.begin() as session:
            session.get(Dish, context["dish_ids"][0]).is_available = True

        mixed = _add(client, context, context["dish_ids"][1])
        assert mixed.status_code == 409
        assert len(client.get("/api/cart", headers=context["headers"]).json()["items"]) == 1

        with database.session_factory.begin() as session:
            session.get(Restaurant, context["restaurant_ids"][0]).is_open = False
        updated_closed = client.patch(
            f"/api/cart/items/{item_id}",
            headers=context["headers"],
            json={"quantity": 2},
        )
        assert updated_closed.status_code == 409

        deleted_closed = client.delete(
            f"/api/cart/items/{item_id}",
            headers=context["headers"],
        )
        assert deleted_closed.status_code == 200
        assert deleted_closed.json()["restaurant"] is None
    finally:
        _cleanup(database, context=context)


def test_cart_user_isolation_and_foreign_item_access(
    evaluator_integration_client,
    postgres_test_database,
):
    client, database = evaluator_integration_client
    owner = _create_context(client, database)
    _, other_headers = _signup(client)
    try:
        added = _add(client, owner, owner["dish_ids"][0])
        assert added.status_code == 201
        item_id = added.json()["items"][0]["item_id"]

        other_cart = client.get("/api/cart", headers=other_headers)
        assert other_cart.status_code == 200
        assert other_cart.json()["cart_id"] is None
        assert other_cart.json()["items"] == []

        patch_foreign = client.patch(
            f"/api/cart/items/{item_id}",
            headers=other_headers,
            json={"quantity": 5},
        )
        delete_foreign = client.delete(
            f"/api/cart/items/{item_id}",
            headers=other_headers,
        )
        assert patch_foreign.status_code == 404
        assert delete_foreign.status_code == 404
        owner_cart = client.get("/api/cart", headers=owner["headers"])
        assert owner_cart.json()["items"][0]["quantity"] == 1
    finally:
        _cleanup(database, context=owner)


def test_failed_add_rolls_back_new_cart(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Cart, Dish

    client, database = evaluator_integration_client
    context = _create_context(client, database)
    try:
        with database.session_factory.begin() as session:
            session.get(Dish, context["dish_ids"][0]).is_available = False
        response = _add(client, context, context["dish_ids"][0])
        assert response.status_code == 409
        with database.session_factory() as session:
            assert session.scalar(
                select(Cart).where(Cart.user_id == context["user_id"])
            ) is None
    finally:
        _cleanup(database, context=context)


def test_concurrent_adds_from_different_restaurants_are_serialized(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Cart, CartItem

    client, database = evaluator_integration_client
    context = _create_context(client, database, two_restaurants=True)
    try:
        def add_one(dish_id):
            return _add(client, context, dish_id)

        with ThreadPoolExecutor(max_workers=2) as executor:
            responses = list(executor.map(add_one, context["dish_ids"]))

        assert sorted(response.status_code for response in responses) == [201, 409]
        cart_body = client.get("/api/cart", headers=context["headers"]).json()
        assert len(cart_body["items"]) == 1
        assert cart_body["restaurant"]["id"] in context["restaurant_ids"]
        with database.session_factory() as session:
            cart = session.scalar(
                select(Cart).where(Cart.user_id == context["user_id"])
            )
            items = session.scalars(
                select(CartItem).where(CartItem.cart_id == cart.id)
            ).all()
        assert len(items) == 1
        assert items[0].restaurant_id == cart.restaurant_id
    finally:
        _cleanup(database, context=context)
