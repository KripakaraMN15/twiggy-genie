import hashlib
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import UUID, uuid4

import pytest
from sqlalchemy import delete, event, select, update

pytestmark = pytest.mark.integration

_PASSWORD = "order-integration-password"
_ADDRESS = {
    "recipient_name": "Twiggy Order Tester",
    "phone": "+14155550123",
    "address_line_1": "1 Order Integration Street",
    "city": "Bengaluru",
    "state": "Karnataka",
    "postal_code": "560001",
    "country": "India",
    "latitude": 12.935200,
    "longitude": 77.624500,
}


def _new_restaurant_id() -> str:
    return f"T{uuid4().hex[:3].upper()}"


def _new_dish_id() -> str:
    return f"T{uuid4().hex[:4].upper()}"


def _signup_and_login(
    client,
    *,
    allergens: list[str] | None = None,
) -> tuple[UUID, dict[str, str]]:
    email = f"m1+orders-{uuid4().hex}@example.com"
    signup = client.post(
        "/api/auth/signup",
        json={
            "email": email,
            "password": _PASSWORD,
            "first_name": "Order",
            "last_name": "Tester",
            "diet_type": "veg",
            "dietary_preferences": [],
            "allergens": allergens or [],
        },
    )
    assert signup.status_code == 201
    login = client.post(
        "/api/auth/login",
        json={"email": email, "password": _PASSWORD},
    )
    assert login.status_code == 200
    return UUID(signup.json()["id"]), {
        "Authorization": f"Bearer {login.json()['token']}"
    }


def _create_address(client, headers, *, coordinates: bool = True) -> UUID:
    payload = dict(_ADDRESS)
    if not coordinates:
        payload.pop("latitude")
        payload.pop("longitude")
    response = client.post(
        "/api/users/me/addresses",
        headers=headers,
        json=payload,
    )
    assert response.status_code == 201
    return UUID(response.json()["id"])


def _create_context(
    client,
    database,
    *,
    dish_count: int = 1,
    cart_dish_count: int = 1,
    coordinates: bool = True,
    allergens: list[str] | None = None,
    dish_allergens: list[str] | None = None,
) -> dict:
    from app.models import Dish, Restaurant
    from app.services.cart import add_dish_to_cart

    user_id, headers = _signup_and_login(client, allergens=allergens)
    address_id = _create_address(client, headers, coordinates=coordinates)
    restaurant_id = _new_restaurant_id()
    dish_ids = [_new_dish_id() for _ in range(dish_count)]
    with database.session_factory.begin() as session:
        session.add(
            Restaurant(
                id=restaurant_id,
                name="Twiggy Test Restaurant",
                description="Order integration test restaurant",
                cuisine="Test",
                address="1 Restaurant Integration Street",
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
        for index, dish_id in enumerate(dish_ids):
            session.add(
                Dish(
                    id=dish_id,
                    restaurant_id=restaurant_id,
                    name=f"Order Snapshot Dish {index + 1}",
                    description="Order integration test dish",
                    category="Main",
                    price=Decimal(f"{100 + index * 25}.10"),
                    veg_type="veg",
                    jain_friendly=True,
                    spice_level=1,
                    allergens=list(dish_allergens or []),
                    prep_minutes=10 + index * 15,
                    rating=Decimal("4.50"),
                    is_vegetarian=True,
                    is_available=True,
                )
            )

    if cart_dish_count:
        with database.session_factory.begin() as session:
            for dish_id in dish_ids[:cart_dish_count]:
                add_dish_to_cart(
                    session,
                    user_id=user_id,
                    dish_id=dish_id,
                    quantity=1,
                )

    return {
        "user_id": user_id,
        "headers": headers,
        "address_id": address_id,
        "restaurant_id": restaurant_id,
        "dish_ids": dish_ids,
    }


def _cleanup(
    database,
    *,
    user_ids: list[UUID],
    restaurant_ids: list[str],
    dish_ids: list[str],
) -> None:
    from app.models import (
        Cart,
        CartItem,
        Dish,
        Order,
        OrderConfirmation,
        OrderItem,
        Restaurant,
    )

    with database.session_factory.begin() as session:
        if user_ids:
            order_ids = session.scalars(
                select(Order.id).where(Order.user_id.in_(user_ids))
            ).all()
            session.execute(
                delete(OrderConfirmation).where(
                    OrderConfirmation.user_id.in_(user_ids)
                )
            )
            if order_ids:
                session.execute(
                    delete(OrderItem).where(OrderItem.order_id.in_(order_ids))
                )
                session.execute(delete(Order).where(Order.id.in_(order_ids)))

            cart_ids = session.scalars(
                select(Cart.id).where(Cart.user_id.in_(user_ids))
            ).all()
            if cart_ids:
                session.execute(
                    delete(CartItem).where(CartItem.cart_id.in_(cart_ids))
                )
                session.execute(
                    update(Cart)
                    .where(Cart.id.in_(cart_ids))
                    .values(restaurant_id=None)
                )
                session.execute(delete(Cart).where(Cart.id.in_(cart_ids)))

        if dish_ids:
            session.execute(
                delete(CartItem).where(CartItem.dish_id.in_(dish_ids))
            )
            session.execute(delete(Dish).where(Dish.id.in_(dish_ids)))
        if restaurant_ids:
            session.execute(
                delete(Restaurant).where(Restaurant.id.in_(restaurant_ids))
            )


def _preview(client, context, *, notes: str | None = None):
    payload = {"address_id": str(context["address_id"])}
    if notes is not None:
        payload["notes"] = notes
    return client.post(
        "/api/orders/preview",
        headers=context["headers"],
        json=payload,
    )


def _checkout(client, context, token: str, *, notes: str | None = None):
    payload = {
        "address_id": str(context["address_id"]),
        "confirmation_token": token,
    }
    if notes is not None:
        payload["notes"] = notes
    return client.post("/api/orders", headers=context["headers"], json=payload)


def test_preview_rejects_empty_cart_foreign_address_and_missing_coordinates(
    evaluator_integration_client,
    postgres_test_database,
):
    client, database = evaluator_integration_client
    empty_context = _create_context(
        client,
        database,
        cart_dish_count=0,
    )
    no_coordinates = _create_context(
        client,
        database,
        coordinates=False,
    )
    foreign_user_id = None
    foreign_context = None
    try:
        assert _preview(client, empty_context).status_code == 409
        assert _preview(client, no_coordinates).status_code == 422

        foreign_user_id, foreign_headers = _signup_and_login(client)
        foreign_address_id = _create_address(client, foreign_headers)
        foreign_address_response = client.post(
            "/api/orders/preview",
            headers=empty_context["headers"],
            json={"address_id": str(foreign_address_id)},
        )
        assert foreign_address_response.status_code == 404
    finally:
        users = [empty_context["user_id"], no_coordinates["user_id"]]
        if foreign_user_id is not None:
            users.append(foreign_user_id)
        _cleanup(
            database,
            user_ids=users,
            restaurant_ids=[
                empty_context["restaurant_id"],
                no_coordinates["restaurant_id"],
            ],
            dish_ids=empty_context["dish_ids"] + no_coordinates["dish_ids"],
        )


def test_preview_revalidates_restaurant_and_dish_state(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Dish, Restaurant

    client, database = evaluator_integration_client
    context = _create_context(client, database)
    try:
        with database.session_factory.begin() as session:
            session.get(Dish, context["dish_ids"][0]).is_available = False
        unavailable = _preview(client, context)
        assert unavailable.status_code == 409

        with database.session_factory.begin() as session:
            session.get(Dish, context["dish_ids"][0]).is_available = True
            session.get(Restaurant, context["restaurant_id"]).is_open = False
        closed = _preview(client, context)
        assert closed.status_code == 409

        with database.session_factory.begin() as session:
            session.get(Restaurant, context["restaurant_id"]).is_open = True
            session.get(Restaurant, context["restaurant_id"]).is_active = False
        inactive = _preview(client, context)
        assert inactive.status_code == 409
    finally:
        _cleanup(
            database,
            user_ids=[context["user_id"]],
            restaurant_ids=[context["restaurant_id"]],
            dish_ids=context["dish_ids"],
        )


def test_preview_token_is_hashed_expires_and_is_user_scoped(
    evaluator_integration_client,
    postgres_test_database,
):
    client, database = evaluator_integration_client
    context = _create_context(client, database)
    other_context = None
    try:
        preview = _preview(client, context)
        assert preview.status_code == 200
        token = preview.json()["confirmation_token"]
        expires_at = datetime.fromisoformat(preview.json()["expires_at"])
        assert expires_at.tzinfo is not None
        assert datetime.now(timezone.utc) < expires_at
        assert expires_at <= datetime.now(timezone.utc) + timedelta(minutes=5)

        with database.session_factory() as session:
            from app.models import OrderConfirmation

            confirmation = session.scalar(
                select(OrderConfirmation).where(
                    OrderConfirmation.token_hash
                    == hashlib.sha256(token.encode()).hexdigest()
                )
            )
            assert confirmation is not None
            assert confirmation.token_hash != token
            assert len(confirmation.preview_fingerprint) == 64
            assert confirmation.address_id == context["address_id"]

        other_context = _create_context(
            client,
            database,
            cart_dish_count=0,
        )
        foreign_checkout = client.post(
            "/api/orders",
            headers=other_context["headers"],
            json={
                "address_id": str(other_context["address_id"]),
                "confirmation_token": token,
            },
        )
        assert foreign_checkout.status_code == 409

        with database.session_factory.begin() as session:
            from app.models import OrderConfirmation

            session.scalar(
                select(OrderConfirmation).where(
                    OrderConfirmation.token_hash
                    == hashlib.sha256(token.encode()).hexdigest()
                )
            ).expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        expired = _checkout(client, context, token)
        assert expired.status_code == 409
    finally:
        users = [context["user_id"]]
        restaurants = [context["restaurant_id"]]
        dishes = list(context["dish_ids"])
        if other_context is not None:
            users.append(other_context["user_id"])
            restaurants.append(other_context["restaurant_id"])
            dishes.extend(other_context["dish_ids"])
        _cleanup(
            database,
            user_ids=users,
            restaurant_ids=restaurants,
            dish_ids=dishes,
        )


@pytest.mark.parametrize("change", ["cart", "address", "price"])
def test_checkout_invalidates_confirmation_when_preview_state_changes(
    evaluator_integration_client,
    postgres_test_database,
    change,
):
    from app.models import Address, Dish
    from app.services.cart import add_dish_to_cart

    client, database = evaluator_integration_client
    context = _create_context(
        client,
        database,
        dish_count=2,
        cart_dish_count=1,
    )
    try:
        preview = _preview(client, context, notes="Leave at the door")
        assert preview.status_code == 200
        token = preview.json()["confirmation_token"]

        if change == "cart":
            with database.session_factory.begin() as session:
                add_dish_to_cart(
                    session,
                    user_id=context["user_id"],
                    dish_id=context["dish_ids"][1],
                )
        elif change == "address":
            updated = client.patch(
                f"/api/users/me/addresses/{context['address_id']}",
                headers=context["headers"],
                json={"city": "Pune"},
            )
            assert updated.status_code == 200
        else:
            with database.session_factory.begin() as session:
                dish = session.get(Dish, context["dish_ids"][0])
                dish.price = Decimal("999.99")

        checkout = _checkout(
            client,
            context,
            token,
            notes="Leave at the door",
        )
        assert checkout.status_code == 409

        with database.session_factory() as session:
            from app.models import Cart, CartItem, Order, OrderConfirmation

            confirmation = session.scalar(
                select(OrderConfirmation).where(
                    OrderConfirmation.token_hash
                    == hashlib.sha256(token.encode()).hexdigest()
                )
            )
            assert confirmation.used_at is not None
            assert session.scalar(
                select(Order).where(Order.user_id == context["user_id"])
            ) is None
            cart = session.scalar(
                select(Cart).where(Cart.user_id == context["user_id"])
            )
            assert cart is not None
            assert session.scalar(
                select(CartItem.id).where(CartItem.cart_id == cart.id)
            ) is not None
            if change == "address":
                assert session.get(Address, context["address_id"]).city == "Pune"
    finally:
        _cleanup(
            database,
            user_ids=[context["user_id"]],
            restaurant_ids=[context["restaurant_id"]],
            dish_ids=context["dish_ids"],
        )


def test_checkout_creates_order_snapshots_clears_cart_and_prevents_replay(
    evaluator_integration_client,
    postgres_test_database,
    monkeypatch,
):
    from app.models import (
        Address,
        Cart,
        CartItem,
        Dish,
        Order,
        OrderConfirmation,
        Restaurant,
    )

    client, database = evaluator_integration_client
    monkeypatch.setenv("DELIVERY_AVERAGE_SPEED_KMPH", "30")
    context = _create_context(
        client,
        database,
        dish_count=2,
        cart_dish_count=2,
    )
    try:
        preview = _preview(client, context, notes="Ring the bell")
        assert preview.status_code == 200
        preview_body = preview.json()
        assert preview_body["subtotal"] == "225.20"
        assert preview_body["total"] == "225.20"
        assert preview_body["preparation_minutes"] == 25

        restaurant_latitude = 12.971599
        restaurant_longitude = 77.594566
        address_latitude = 12.9352
        address_longitude = 77.6245
        lat_a, lon_a = map(math.radians, (restaurant_latitude, restaurant_longitude))
        lat_b, lon_b = map(math.radians, (address_latitude, address_longitude))
        delta_lat = lat_b - lat_a
        delta_lon = lon_b - lon_a
        haversine = (
            math.sin(delta_lat / 2) ** 2
            + math.cos(lat_a) * math.cos(lat_b) * math.sin(delta_lon / 2) ** 2
        )
        distance_km = 6371.0088 * 2 * math.asin(math.sqrt(haversine))
        expected_travel = math.ceil(distance_km / 30 * 60)
        assert preview_body["travel_minutes"] == expected_travel
        assert preview_body["eta_minutes"] == 25 + expected_travel
        assert {item["unit_price"] for item in preview_body["items"]} == {
            "100.10",
            "125.10",
        }

        placed = _checkout(
            client,
            context,
            preview_body["confirmation_token"],
            notes="Ring the bell",
        )
        assert placed.status_code == 201
        order_body = placed.json()
        assert order_body["status"] == "PLACED"
        assert order_body["total_amount"] == "225.20"
        assert order_body["eta_minutes"] == preview_body["eta_minutes"]
        assert order_body["delivery_address"]["city"] == "Bengaluru"
        assert len(order_body["items"]) == 2
        assert {item["unit_price"] for item in order_body["items"]} == {
            "100.10",
            "125.10",
        }
        order_id = UUID(order_body["id"])

        with database.session_factory() as session:
            cart = session.scalar(
                select(Cart).where(Cart.user_id == context["user_id"])
            )
            assert cart.restaurant_id is None
            assert session.scalar(
                select(CartItem.id).where(CartItem.cart_id == cart.id)
            ) is None
            confirmation = session.scalar(
                select(OrderConfirmation).where(
                    OrderConfirmation.order_id == order_id
                )
            )
            assert confirmation.used_at is not None
            assert confirmation.token_hash != preview_body["confirmation_token"]

        with database.session_factory.begin() as session:
            address = session.get(Address, context["address_id"])
            address.city = "Pune"
            for dish_id in context["dish_ids"]:
                dish = session.get(Dish, dish_id)
                dish.name = f"Changed {dish.name}"
                dish.price = Decimal("999.99")
            restaurant = session.get(Restaurant, context["restaurant_id"])
            restaurant.name = "Changed Restaurant"
            restaurant.description = "Changed description"
            restaurant.cuisine = "Changed cuisine"
            restaurant.address = "2 Changed Restaurant Street"
            restaurant.city = "Pune"
            restaurant.lat = Decimal("13.000000")
            restaurant.lng = Decimal("77.700000")
            restaurant.rating = Decimal("3.25")
            restaurant.open_hours = "11:00-21:00"
            restaurant.is_open = False
            restaurant.price_band = 4

        order_detail = client.get(
            f"/api/orders/{order_id}",
            headers=context["headers"],
        )
        assert order_detail.status_code == 200
        assert order_detail.json()["delivery_address"]["city"] == "Bengaluru"
        assert order_detail.json()["restaurant"] == preview_body["restaurant"]
        assert {item["unit_price"] for item in order_detail.json()["items"]} == {
            "100.10",
            "125.10",
        }
        assert {
            item["dish_name"] for item in order_detail.json()["items"]
        } == {"Order Snapshot Dish 1", "Order Snapshot Dish 2"}

        replay = _checkout(
            client,
            context,
            preview_body["confirmation_token"],
            notes="Ring the bell",
        )
        assert replay.status_code == 409
        order_list = client.get("/api/orders", headers=context["headers"])
        assert order_list.status_code == 200
        assert order_list.json()["total"] == 1
        assert order_list.json()["items"][0]["id"] == str(order_id)
        assert order_list.json()["items"][0]["restaurant"] == preview_body["restaurant"]

        other_user_id, other_headers = _signup_and_login(client)
        try:
            assert (
                client.get(
                    f"/api/orders/{order_id}",
                    headers=other_headers,
                ).status_code
                == 404
            )
            assert client.get("/api/orders", headers=other_headers).json()["total"] == 0
        finally:
            _cleanup(
                database,
                user_ids=[other_user_id],
                restaurant_ids=[],
                dish_ids=[],
            )
    finally:
        _cleanup(
            database,
            user_ids=[context["user_id"]],
            restaurant_ids=[context["restaurant_id"]],
            dish_ids=context["dish_ids"],
        )


def test_concurrent_checkout_consumes_confirmation_once(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Order

    client, database = evaluator_integration_client
    context = _create_context(client, database)
    try:
        preview = _preview(client, context)
        assert preview.status_code == 200
        token = preview.json()["confirmation_token"]

        def checkout_once():
            return _checkout(client, context, token)

        with ThreadPoolExecutor(max_workers=2) as executor:
            responses = list(executor.map(lambda _: checkout_once(), range(2)))

        assert sorted(response.status_code for response in responses) == [201, 409]
        with database.session_factory() as session:
            orders = session.scalars(
                select(Order).where(Order.user_id == context["user_id"])
            ).all()
            assert len(orders) == 1
    finally:
        _cleanup(
            database,
            user_ids=[context["user_id"]],
            restaurant_ids=[context["restaurant_id"]],
            dish_ids=context["dish_ids"],
        )


def test_failed_checkout_rolls_back_and_leaves_preview_retryable(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Cart, CartItem, Order, OrderConfirmation

    client, database = evaluator_integration_client
    context = _create_context(client, database)
    def fail_order_flush(session, flush_context, instances):
        if any(isinstance(item, Order) for item in session.new):
            raise RuntimeError("Injected order persistence failure.")

    session_class = database.session_factory.class_
    try:
        preview = _preview(client, context)
        assert preview.status_code == 200
        token = preview.json()["confirmation_token"]
        token_hash = hashlib.sha256(token.encode()).hexdigest()

        event.listen(session_class, "before_flush", fail_order_flush)
        try:
            failed_checkout = _checkout(client, context, token)
            assert failed_checkout.status_code == 500
        finally:
            event.remove(session_class, "before_flush", fail_order_flush)

        with database.session_factory() as session:
            confirmation = session.scalar(
                select(OrderConfirmation).where(
                    OrderConfirmation.token_hash == token_hash
                )
            )
            assert confirmation.used_at is None
            assert confirmation.order_id is None
            assert session.scalar(
                select(Order).where(Order.user_id == context["user_id"])
            ) is None
            cart = session.scalar(
                select(Cart).where(Cart.user_id == context["user_id"])
            )
            assert cart is not None
            assert session.scalar(
                select(CartItem.id).where(CartItem.cart_id == cart.id)
            ) is not None

        retry = _checkout(client, context, token)
        assert retry.status_code == 201
    finally:
        if event.contains(session_class, "before_flush", fail_order_flush):
            event.remove(session_class, "before_flush", fail_order_flush)
        _cleanup(
            database,
            user_ids=[context["user_id"]],
            restaurant_ids=[context["restaurant_id"]],
            dish_ids=context["dish_ids"],
        )


def test_order_lifecycle_transitions_timestamps_and_cancellation_policy(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Order, OrderStatus
    from app.services.orders import (
        InvalidOrderTransitionError,
        advance_order_status,
        cancel_order,
    )

    client, database = evaluator_integration_client
    context = _create_context(client, database)
    try:
        preview = _preview(client, context)
        first_order = _checkout(
            client,
            context,
            preview.json()["confirmation_token"],
        )
        assert first_order.status_code == 201
        first_order_id = UUID(first_order.json()["id"])

        with database.session_factory() as session:
            with pytest.raises(InvalidOrderTransitionError):
                with session.begin():
                    advance_order_status(
                        session,
                        order_id=first_order_id,
                        next_status=OrderStatus.PREPARING,
                    )

        with database.session_factory.begin() as session:
            cancelled = cancel_order(
                session,
                user_id=context["user_id"],
                order_id=first_order_id,
            )
            assert cancelled.status is OrderStatus.CANCELLED
            assert cancelled.cancelled_at is not None

        with database.session_factory.begin() as session:
            from app.services.cart import add_dish_to_cart

            add_dish_to_cart(
                session,
                user_id=context["user_id"],
                dish_id=context["dish_ids"][0],
            )
        second_preview = _preview(client, context)
        second_order = _checkout(
            client,
            context,
            second_preview.json()["confirmation_token"],
        )
        assert second_order.status_code == 201
        second_order_id = UUID(second_order.json()["id"])

        with database.session_factory.begin() as session:
            accepted = advance_order_status(
                session,
                order_id=second_order_id,
                next_status=OrderStatus.ACCEPTED,
            )
            assert accepted.accepted_at is not None

        with database.session_factory() as session:
            with pytest.raises(InvalidOrderTransitionError):
                with session.begin():
                    cancel_order(
                        session,
                        user_id=context["user_id"],
                        order_id=second_order_id,
                    )

        for status_value in (
            OrderStatus.PREPARING,
            OrderStatus.OUT_FOR_DELIVERY,
            OrderStatus.DELIVERED,
        ):
            with database.session_factory.begin() as session:
                advance_order_status(
                    session,
                    order_id=second_order_id,
                    next_status=status_value,
                )

        with database.session_factory() as session:
            first = session.get(Order, first_order_id)
            second = session.get(Order, second_order_id)
            assert first.status is OrderStatus.CANCELLED
            assert first.cancelled_at is not None
            assert second.status is OrderStatus.DELIVERED
            assert second.accepted_at is not None
            assert second.preparing_at is not None
            assert second.out_for_delivery_at is not None
            assert second.delivered_at is not None
            assert second.cancelled_at is None
            for timestamp in (
                second.accepted_at,
                second.preparing_at,
                second.out_for_delivery_at,
                second.delivered_at,
            ):
                assert timestamp.tzinfo is not None
    finally:
        _cleanup(
            database,
            user_ids=[context["user_id"]],
            restaurant_ids=[context["restaurant_id"]],
            dish_ids=context["dish_ids"],
        )


def test_preview_and_checkout_reject_cart_incompatible_with_user_diet(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Cart, CartItem, Dish, Order, OrderConfirmation

    client, database = evaluator_integration_client
    context = _create_context(client, database)
    try:
        # While the vegetarian cart is valid, a preview confirmation is issued.
        preview = _preview(client, context)
        assert preview.status_code == 200
        token = preview.json()["confirmation_token"]

        # The dish stops being Jain-friendly and the user switches to a Jain diet.
        with database.session_factory.begin() as session:
            session.get(Dish, context["dish_ids"][0]).jain_friendly = False
        patched = client.patch(
            "/api/users/me/profile",
            headers=context["headers"],
            json={"diet_type": "jain"},
        )
        assert patched.status_code == 200

        rejected_preview = _preview(client, context)
        assert rejected_preview.status_code == 409
        assert "dietary" in rejected_preview.json()["detail"].lower()

        # The stale confirmation cannot place an order anymore.
        checkout = _checkout(client, context, token)
        assert checkout.status_code == 409
        assert "stale" in checkout.json()["detail"].lower()

        with database.session_factory() as session:
            assert (
                session.scalar(
                    select(Order.id).where(Order.user_id == context["user_id"])
                )
                is None
            )
            confirmation = session.scalar(
                select(OrderConfirmation).where(
                    OrderConfirmation.user_id == context["user_id"]
                )
            )
            assert confirmation is not None
            assert confirmation.used_at is not None
            cart = session.scalar(
                select(Cart).where(Cart.user_id == context["user_id"])
            )
            assert cart is not None
            assert (
                session.scalar(
                    select(CartItem.id).where(CartItem.cart_id == cart.id)
                )
                is not None
            )
    finally:
        _cleanup(
            database,
            user_ids=[context["user_id"]],
            restaurant_ids=[context["restaurant_id"]],
            dish_ids=context["dish_ids"],
        )


def test_preview_and_checkout_reject_cart_incompatible_with_user_allergens(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Cart, CartItem, Order, OrderConfirmation

    client, database = evaluator_integration_client
    # The dish contains peanut, but the user has not declared any allergen yet.
    context = _create_context(client, database, dish_allergens=["peanut"])
    try:
        # While the cart is allergen-compatible, a preview confirmation exists.
        preview = _preview(client, context)
        assert preview.status_code == 200
        token = preview.json()["confirmation_token"]

        # Declaring the peanut allergen is respected immediately.
        patched = client.patch(
            "/api/users/me/profile",
            headers=context["headers"],
            json={"allergens": ["peanut"]},
        )
        assert patched.status_code == 200

        rejected_preview = _preview(client, context)
        assert rejected_preview.status_code == 409
        assert "allergen" in rejected_preview.json()["detail"].lower()

        # The stale confirmation cannot place an order anymore.
        checkout = _checkout(client, context, token)
        assert checkout.status_code == 409
        assert "stale" in checkout.json()["detail"].lower()

        with database.session_factory() as session:
            assert (
                session.scalar(
                    select(Order.id).where(Order.user_id == context["user_id"])
                )
                is None
            )
            confirmation = session.scalar(
                select(OrderConfirmation).where(
                    OrderConfirmation.user_id == context["user_id"]
                )
            )
            assert confirmation is not None
            assert confirmation.used_at is not None
            cart = session.scalar(
                select(Cart).where(Cart.user_id == context["user_id"])
            )
            assert cart is not None
            assert (
                session.scalar(
                    select(CartItem.id).where(CartItem.cart_id == cart.id)
                )
                is not None
            )
    finally:
        _cleanup(
            database,
            user_ids=[context["user_id"]],
            restaurant_ids=[context["restaurant_id"]],
            dish_ids=context["dish_ids"],
        )


def test_allergen_profile_change_invalidates_preview_fingerprint(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Order, OrderConfirmation

    client, database = evaluator_integration_client
    # The dish contains peanut, but the user has not declared any allergen yet.
    context = _create_context(client, database, dish_allergens=["peanut"])
    try:
        first_preview = _preview(client, context)
        assert first_preview.status_code == 200
        stale_token = first_preview.json()["confirmation_token"]

        # Declaring an unrelated allergen does not make the cart unsafe, but
        # it changes the user's safety state and must invalidate previews.
        patched = client.patch(
            "/api/users/me/profile",
            headers=context["headers"],
            json={"allergens": ["dairy"]},
        )
        assert patched.status_code == 200

        # A fresh preview reflects the new profile and is still orderable.
        second_preview = _preview(client, context)
        assert second_preview.status_code == 200
        fresh_token = second_preview.json()["confirmation_token"]
        assert fresh_token != stale_token

        # The old confirmation is stale through the fingerprint change alone.
        stale_checkout = _checkout(client, context, stale_token)
        assert stale_checkout.status_code == 409
        assert "stale" in stale_checkout.json()["detail"].lower()

        # The fresh confirmation places the order.
        fresh_checkout = _checkout(client, context, fresh_token)
        assert fresh_checkout.status_code == 201

        with database.session_factory() as session:
            orders = session.scalars(
                select(Order.id).where(Order.user_id == context["user_id"])
            ).all()
            assert len(orders) == 1
            confirmations = session.scalars(
                select(OrderConfirmation).where(
                    OrderConfirmation.user_id == context["user_id"]
                )
            ).all()
            assert len(confirmations) == 2
            assert all(
                confirmation.used_at is not None
                for confirmation in confirmations
            )
    finally:
        _cleanup(
            database,
            user_ids=[context["user_id"]],
            restaurant_ids=[context["restaurant_id"]],
            dish_ids=context["dish_ids"],
        )
