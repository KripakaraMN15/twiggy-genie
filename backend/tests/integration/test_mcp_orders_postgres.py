import asyncio
import hashlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import UUID, uuid4

import httpx2
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from sqlalchemy import delete, event, select, update

from app.mcp.server import MCPSettings, create_mcp_app

pytestmark = pytest.mark.integration

_PASSWORD = "mcp-order-integration-password"
_MCP_SETTINGS = MCPSettings(
    host="127.0.0.1",
    port=8001,
    public_url="http://127.0.0.1:8001/mcp",
    endpoint_path="/mcp",
    allowed_hosts=("127.0.0.1:8001",),
    allowed_origins=(),
)
_MCP_URL = _MCP_SETTINGS.public_url


def _new_restaurant_id() -> str:
    return f"T{uuid4().hex[:3].upper()}"


def _new_dish_id() -> str:
    return f"T{uuid4().hex[:4].upper()}"


def _call_tool(token: str, name: str, arguments: dict):
    app = create_mcp_app(_MCP_SETTINGS)

    async def call():
        async with app.router.lifespan_context(app):
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(
                transport=transport,
                base_url="http://127.0.0.1:8001",
                headers={
                    "Host": "127.0.0.1:8001",
                    "Authorization": f"Bearer {token}",
                },
            ) as http_client:
                async with streamable_http_client(
                    _MCP_URL,
                    http_client=http_client,
                ) as (read_stream, write_stream):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        return await session.call_tool(name, arguments)

    return asyncio.run(call())


def _signup(
    client,
    *,
    label: str,
    allergens: list[str] | None = None,
) -> tuple[UUID, str]:
    email = f"m1+{label}-{uuid4().hex}@example.com"
    signup = client.post(
        "/api/auth/signup",
        json={
            "email": email,
            "password": _PASSWORD,
            "first_name": "MCP",
            "last_name": "Order",
            "diet_type": "veg",
            "dietary_preferences": [],
            "allergens": allergens or [],
        },
    )
    assert signup.status_code == 201
    user_id = UUID(signup.json()["id"])
    login = client.post(
        "/api/auth/login",
        json={"email": email, "password": _PASSWORD},
    )
    assert login.status_code == 200
    return user_id, login.json()["token"]


def _create_address(
    client,
    token: str,
    *,
    coordinates: bool = True,
) -> UUID:
    payload = {
        "recipient_name": "MCP Order Tester",
        "phone": "+14155550123",
        "address_line_1": "1 MCP Order Street",
        "city": "Bengaluru",
        "state": "Karnataka",
        "postal_code": "560001",
        "country": "India",
    }
    if coordinates:
        payload["latitude"] = 12.9352
        payload["longitude"] = 77.6245
    response = client.post(
        "/api/users/me/addresses",
        headers={"Authorization": f"Bearer {token}"},
        json=payload,
    )
    assert response.status_code == 201
    return UUID(response.json()["id"])


def _create_context(
    client,
    database,
    *,
    label: str,
    coordinates: bool = True,
    add_to_cart: bool = True,
    dish_allergens: list[str] | None = None,
) -> dict:
    from app.models import Dish, Restaurant

    user_id, token = _signup(client, label=label)
    address_id = _create_address(client, token, coordinates=coordinates)
    restaurant_id = _new_restaurant_id()
    dish_id = _new_dish_id()
    with database.session_factory.begin() as session:
        session.add(
            Restaurant(
                id=restaurant_id,
                name="MCP Snapshot Restaurant",
                description="Untrusted restaurant description",
                cuisine="MCP Test",
                address="1 Restaurant Snapshot Road",
                city="Bengaluru",
                lat=Decimal("12.971599"),
                lng=Decimal("77.594566"),
                rating=Decimal("4.60"),
                open_hours="10:00-22:00",
                is_open=True,
                is_active=True,
                price_band=2,
            )
        )
        session.add(
            Dish(
                id=dish_id,
                restaurant_id=restaurant_id,
                name="MCP Snapshot Dish",
                description="Untrusted dish description",
                category="Main",
                price=Decimal("155.25"),
                veg_type="veg",
                jain_friendly=True,
                spice_level=1,
                allergens=list(dish_allergens or []),
                prep_minutes=18,
                rating=Decimal("4.80"),
                is_vegetarian=True,
                is_available=True,
            )
        )

    context = {
        "user_id": user_id,
        "token": token,
        "address_id": address_id,
        "restaurant_id": restaurant_id,
        "dish_id": dish_id,
    }
    if add_to_cart:
        result = _call_tool(
            token,
            "add_to_cart",
            {"dish_id": dish_id, "quantity": 2},
        )
        assert not result.is_error, result.content
    return context


def _cleanup(
    database,
    *,
    contexts: list[dict],
    extra_user_ids: list[UUID] | None = None,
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

    user_ids = [context["user_id"] for context in contexts] + (
        extra_user_ids or []
    )
    restaurant_ids = [context["restaurant_id"] for context in contexts]
    dish_ids = [context["dish_id"] for context in contexts]
    with database.session_factory.begin() as session:
        order_ids = session.scalars(
            select(Order.id).where(Order.user_id.in_(user_ids))
        ).all()
        session.execute(
            delete(OrderConfirmation).where(OrderConfirmation.user_id.in_(user_ids))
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
            session.execute(delete(CartItem).where(CartItem.cart_id.in_(cart_ids)))
            session.execute(
                update(Cart)
                .where(Cart.id.in_(cart_ids))
                .values(restaurant_id=None)
            )
            session.execute(delete(Cart).where(Cart.id.in_(cart_ids)))

        if dish_ids:
            session.execute(delete(CartItem).where(CartItem.dish_id.in_(dish_ids)))
            session.execute(delete(Dish).where(Dish.id.in_(dish_ids)))
        if restaurant_ids:
            session.execute(
                delete(Restaurant).where(Restaurant.id.in_(restaurant_ids))
            )


def _preview(context: dict, *, notes: str | None = None):
    arguments = {"address_id": str(context["address_id"])}
    if notes is not None:
        arguments["notes"] = notes
    return _call_tool(context["token"], "preview_order", arguments)


def _place(context: dict, token: str, *, notes: str | None = None):
    arguments = {
        "address_id": str(context["address_id"]),
        "confirmation_token": token,
    }
    if notes is not None:
        arguments["notes"] = notes
    return _call_tool(context["token"], "place_order", arguments)


def test_mcp_preview_validates_address_cart_coordinates_and_availability(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Address, Dish, Order, Restaurant

    client, database = evaluator_integration_client
    context = _create_context(
        client,
        database,
        label="preview-validation",
        add_to_cart=False,
    )
    foreign_user_id, foreign_token = _signup(client, label="foreign-address")
    foreign_address_id = _create_address(client, foreign_token)
    try:
        empty = _preview(context)
        assert empty.is_error
        assert "Cart is empty" in empty.content[0].text

        foreign_address = _call_tool(
            context["token"],
            "preview_order",
            {"address_id": str(foreign_address_id)},
        )
        assert foreign_address.is_error
        assert "Delivery address not found" in foreign_address.content[0].text

        added = _call_tool(
            context["token"],
            "add_to_cart",
            {"dish_id": context["dish_id"], "quantity": 1},
        )
        assert not added.is_error

        with database.session_factory.begin() as session:
            address = session.get(Address, context["address_id"])
            address.latitude = None
            address.longitude = None
        no_coordinates = _preview(context)
        assert no_coordinates.is_error
        assert "coordinates" in no_coordinates.content[0].text

        with database.session_factory.begin() as session:
            address = session.get(Address, context["address_id"])
            address.latitude = Decimal("12.935200")
            address.longitude = Decimal("77.624500")
            session.get(Dish, context["dish_id"]).is_available = False
        unavailable = _preview(context)
        assert unavailable.is_error
        assert "unavailable" in unavailable.content[0].text

        with database.session_factory.begin() as session:
            session.get(Dish, context["dish_id"]).is_available = True
            session.get(Restaurant, context["restaurant_id"]).is_open = False
        closed = _preview(context)
        assert closed.is_error
        assert "closed" in closed.content[0].text
        with database.session_factory.begin() as session:
            restaurant = session.get(Restaurant, context["restaurant_id"])
            restaurant.is_open = True
            restaurant.is_active = False
        inactive = _preview(context)
        assert inactive.is_error
        assert "inactive or closed" in inactive.content[0].text

        with database.session_factory() as session:
            assert session.scalar(
                select(Order).where(Order.user_id == context["user_id"])
            ) is None
    finally:
        _cleanup(
            database,
            contexts=[context],
            extra_user_ids=[foreign_user_id],
        )


@pytest.mark.parametrize(
    "change",
    [
        "address",
        "price",
        "prep_time",
        "restaurant_coordinates",
        "availability",
        "cart",
    ],
)
def test_mcp_place_order_invalidates_stale_previews(
    evaluator_integration_client,
    postgres_test_database,
    change,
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
    context = _create_context(client, database, label=f"stale-{change}")
    try:
        preview = _preview(context, notes="Leave at reception")
        assert not preview.is_error
        token = preview.structured_content["confirmation_token"]

        if change == "cart":
            updated_cart = _call_tool(
                context["token"],
                "add_to_cart",
                {"dish_id": context["dish_id"], "quantity": 1},
            )
            assert not updated_cart.is_error
        else:
            with database.session_factory.begin() as session:
                if change == "address":
                    session.get(Address, context["address_id"]).city = "Mysuru"
                elif change == "price":
                    session.get(Dish, context["dish_id"]).price = Decimal("999.99")
                elif change == "prep_time":
                    session.get(Dish, context["dish_id"]).prep_minutes += 1
                elif change == "restaurant_coordinates":
                    session.get(Restaurant, context["restaurant_id"]).lat = Decimal(
                        "13.000000"
                    )
                elif change == "availability":
                    session.get(Dish, context["dish_id"]).is_available = False

        stale = _place(context, token, notes="Leave at reception")
        assert stale.is_error
        assert "stale" in stale.content[0].text.casefold()
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        with database.session_factory() as session:
            confirmation = session.scalar(
                select(OrderConfirmation).where(
                    OrderConfirmation.token_hash == token_hash
                )
            )
            assert confirmation is not None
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
    finally:
        _cleanup(database, contexts=[context])


def test_mcp_order_checkout_snapshots_replay_ownership_and_cancellation(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import (
        Address,
        Cart,
        CartItem,
        Dish,
        Order,
        OrderConfirmation,
        OrderStatus,
        Restaurant,
    )
    from app.services.orders import advance_order_status

    client, database = evaluator_integration_client
    context = _create_context(client, database, label="snapshot-cancel")
    other_user_id, other_token = _signup(client, label="other-order-user")
    other_address_id = _create_address(client, other_token)
    try:
        first_preview = _preview(context, notes="Ring the bell")
        assert not first_preview.is_error
        preview_body = first_preview.structured_content
        token = preview_body["confirmation_token"]
        assert preview_body["subtotal"] == "310.50"
        assert preview_body["total"] == "310.50"
        assert preview_body["preparation_minutes"] == 18
        assert preview_body["eta_minutes"] == (
            preview_body["preparation_minutes"] + preview_body["travel_minutes"]
        )
        assert preview_body["restaurant"]["name"] == "MCP Snapshot Restaurant"
        assert preview_body["delivery_address"]["city"] == "Bengaluru"
        assert preview_body["items"][0]["dish_name"] == "MCP Snapshot Dish"
        assert datetime.fromisoformat(preview_body["expires_at"]).tzinfo is not None
        with database.session_factory() as session:
            assert session.scalar(
                select(Order).where(Order.user_id == context["user_id"])
            ) is None

        foreign_place = _call_tool(
            other_token,
            "place_order",
            {
                "address_id": str(other_address_id),
                "confirmation_token": token,
                "notes": "Ring the bell",
            },
        )
        assert foreign_place.is_error
        assert "confirmation" in foreign_place.content[0].text.casefold()

        expired_preview = _preview(context)
        assert not expired_preview.is_error
        expired_token = expired_preview.structured_content["confirmation_token"]
        expired_hash = hashlib.sha256(expired_token.encode("utf-8")).hexdigest()
        with database.session_factory.begin() as session:
            confirmation = session.scalar(
                select(OrderConfirmation).where(
                    OrderConfirmation.token_hash == expired_hash
                )
            )
            confirmation.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        expired = _place(context, expired_token)
        assert expired.is_error
        assert "expired" in expired.content[0].text.casefold()

        with database.session_factory.begin() as session:
            session.get(Address, context["address_id"]).city = "Mysuru"
        stale = _place(context, token, notes="Ring the bell")
        assert stale.is_error
        assert "stale" in stale.content[0].text.casefold()
        with database.session_factory.begin() as session:
            session.get(Address, context["address_id"]).city = "Bengaluru"
        with database.session_factory() as session:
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

        current_preview = _preview(context, notes="Ring the bell")
        assert not current_preview.is_error
        current_token = current_preview.structured_content["confirmation_token"]
        placed = _place(context, current_token, notes="Ring the bell")
        assert not placed.is_error
        order_body = placed.structured_content
        order_id = UUID(order_body["id"])
        assert order_body["status"] == "PLACED"
        assert order_body["total_amount"] == "310.50"
        assert order_body["delivery_address"]["city"] == "Bengaluru"
        assert order_body["restaurant"]["name"] == "MCP Snapshot Restaurant"
        assert order_body["items"][0]["dish_name"] == "MCP Snapshot Dish"
        assert order_body["items"][0]["unit_price"] == "155.25"
        assert order_body["accepted_at"] is None
        assert order_body["cancelled_at"] is None
        assert "user_id" not in order_body
        assert datetime.fromisoformat(order_body["created_at"]).tzinfo is not None

        replay = _place(context, current_token, notes="Ring the bell")
        assert replay.is_error
        assert "confirmation" in replay.content[0].text.casefold()

        foreign_track = _call_tool(
            other_token,
            "track_order",
            {"order_id": str(order_id)},
        )
        assert foreign_track.is_error
        assert "order not found" in foreign_track.content[0].text.casefold()
        foreign_cancel = _call_tool(
            other_token,
            "cancel_order",
            {"order_id": str(order_id)},
        )
        assert foreign_cancel.is_error
        assert "order not found" in foreign_cancel.content[0].text.casefold()

        with database.session_factory.begin() as session:
            address = session.get(Address, context["address_id"])
            address.city = "Pune"
            restaurant = session.get(Restaurant, context["restaurant_id"])
            restaurant.name = "Changed Restaurant"
            restaurant.lat = Decimal("13.000000")
            dish = session.get(Dish, context["dish_id"])
            dish.name = "Changed Dish"
            dish.price = Decimal("999.99")
        tracked = _call_tool(
            context["token"],
            "track_order",
            {"order_id": str(order_id)},
        )
        assert not tracked.is_error
        assert tracked.structured_content["delivery_address"]["city"] == "Bengaluru"
        assert tracked.structured_content["restaurant"]["name"] == (
            "MCP Snapshot Restaurant"
        )
        assert tracked.structured_content["items"][0]["dish_name"] == (
            "MCP Snapshot Dish"
        )
        assert tracked.structured_content["items"][0]["unit_price"] == "155.25"

        cancelled = _call_tool(
            context["token"],
            "cancel_order",
            {"order_id": str(order_id)},
        )
        assert not cancelled.is_error
        cancelled_body = cancelled.structured_content
        assert cancelled_body["status"] == "CANCELLED"
        cancelled_at = datetime.fromisoformat(cancelled_body["cancelled_at"])
        assert cancelled_at.tzinfo is not None
        assert cancelled_body["accepted_at"] is None

        repeated_cancel = _call_tool(
            context["token"],
            "cancel_order",
            {"order_id": str(order_id)},
        )
        assert repeated_cancel.is_error
        assert "only be cancelled" in repeated_cancel.content[0].text
        cancelled_track = _call_tool(
            context["token"],
            "track_order",
            {"order_id": str(order_id)},
        )
        assert cancelled_track.structured_content["status"] == "CANCELLED"
        assert cancelled_track.structured_content["cancelled_at"] == (
            cancelled_body["cancelled_at"]
        )

        with database.session_factory() as session:
            cart = session.scalar(
                select(Cart).where(Cart.user_id == context["user_id"])
            )
            assert cart.restaurant_id is None
            assert session.scalar(
                select(CartItem.id).where(CartItem.cart_id == cart.id)
            ) is None

        second_add = _call_tool(
            context["token"],
            "add_to_cart",
            {"dish_id": context["dish_id"], "quantity": 1},
        )
        assert not second_add.is_error
        second_preview = _preview(context)
        second_order_result = _place(
            context,
            second_preview.structured_content["confirmation_token"],
        )
        assert not second_order_result.is_error
        second_order_id = UUID(second_order_result.structured_content["id"])
        with database.session_factory.begin() as session:
            accepted = advance_order_status(
                session,
                order_id=second_order_id,
                next_status=OrderStatus.ACCEPTED,
            )
            assert accepted.accepted_at is not None
        rejected_cancel = _call_tool(
            context["token"],
            "cancel_order",
            {"order_id": str(second_order_id)},
        )
        assert rejected_cancel.is_error
        assert "only be cancelled" in rejected_cancel.content[0].text
        accepted_track = _call_tool(
            context["token"],
            "track_order",
            {"order_id": str(second_order_id)},
        )
        assert accepted_track.structured_content["status"] == "ACCEPTED"
        assert accepted_track.structured_content["accepted_at"] is not None
    finally:
        _cleanup(
            database,
            contexts=[context],
            extra_user_ids=[other_user_id],
        )


def test_mcp_concurrent_checkout_consumes_confirmation_once(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Cart, CartItem, Order

    client, database = evaluator_integration_client
    context = _create_context(client, database, label="concurrent-checkout")
    try:
        preview = _preview(context)
        assert not preview.is_error
        token = preview.structured_content["confirmation_token"]
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(
                executor.map(
                    lambda _: _place(context, token),
                    range(2),
                )
            )

        assert sorted(result.is_error for result in results) == [False, True]
        with database.session_factory() as session:
            orders = session.scalars(
                select(Order).where(Order.user_id == context["user_id"])
            ).all()
            assert len(orders) == 1
            cart = session.scalar(
                select(Cart).where(Cart.user_id == context["user_id"])
            )
            assert cart.restaurant_id is None
            assert session.scalar(
                select(CartItem.id).where(CartItem.cart_id == cart.id)
            ) is None
    finally:
        _cleanup(database, contexts=[context])


def test_mcp_failed_checkout_rolls_back_and_confirmation_is_retryable(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Cart, CartItem, Order, OrderConfirmation

    client, database = evaluator_integration_client
    context = _create_context(client, database, label="checkout-rollback")

    def fail_order_flush(session, _flush_context, _instances):
        if any(isinstance(instance, Order) for instance in session.new):
            raise RuntimeError("Injected order persistence failure.")

    session_class = database.session_factory.class_
    try:
        preview = _preview(context)
        assert not preview.is_error
        token = preview.structured_content["confirmation_token"]
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()

        event.listen(session_class, "before_flush", fail_order_flush)
        try:
            failed = _place(context, token)
            assert failed.is_error
            assert "Error executing tool place_order" in failed.content[0].text
        finally:
            event.remove(session_class, "before_flush", fail_order_flush)

        with database.session_factory() as session:
            confirmation = session.scalar(
                select(OrderConfirmation).where(
                    OrderConfirmation.token_hash == token_hash
                )
            )
            assert confirmation is not None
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

        retry = _place(context, token)
        assert not retry.is_error
        assert retry.structured_content["status"] == "PLACED"
    finally:
        if event.contains(session_class, "before_flush", fail_order_flush):
            event.remove(session_class, "before_flush", fail_order_flush)
        _cleanup(database, contexts=[context])


def test_mcp_preview_and_place_reject_cart_incompatible_with_user_diet(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Cart, CartItem, Dish, Order

    client, database = evaluator_integration_client
    context = _create_context(client, database, label="mcp-diet")
    try:
        preview = _preview(context)
        assert not preview.is_error, preview.content
        token = preview.structured_content["confirmation_token"]

        # The dish stops being Jain-friendly and the user switches to a Jain diet.
        with database.session_factory.begin() as session:
            session.get(Dish, context["dish_id"]).jain_friendly = False
        patched = client.patch(
            "/api/users/me/profile",
            headers={"Authorization": f"Bearer {context['token']}"},
            json={"diet_type": "jain"},
        )
        assert patched.status_code == 200

        rejected_preview = _preview(context)
        assert rejected_preview.is_error
        assert "dietary" in rejected_preview.content[0].text.lower()

        placed = _place(context, token)
        assert placed.is_error
        assert "stale" in placed.content[0].text.lower()

        with database.session_factory() as session:
            assert (
                session.scalar(
                    select(Order.id).where(Order.user_id == context["user_id"])
                )
                is None
            )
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
        _cleanup(database, contexts=[context])


def test_mcp_preview_and_place_reject_cart_incompatible_with_user_allergens(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Cart, CartItem, Order

    client, database = evaluator_integration_client
    # The dish contains peanut, but the user has not declared any allergen yet.
    context = _create_context(
        client,
        database,
        label="mcp-allergen",
        dish_allergens=["peanut"],
    )
    try:
        preview = _preview(context)
        assert not preview.is_error, preview.content
        token = preview.structured_content["confirmation_token"]

        # Declaring the peanut allergen is respected immediately.
        patched = client.patch(
            "/api/users/me/profile",
            headers={"Authorization": f"Bearer {context['token']}"},
            json={"allergens": ["peanut"]},
        )
        assert patched.status_code == 200

        rejected_preview = _preview(context)
        assert rejected_preview.is_error
        assert "allergen" in rejected_preview.content[0].text.lower()

        placed = _place(context, token)
        assert placed.is_error
        assert "stale" in placed.content[0].text.lower()

        with database.session_factory() as session:
            assert (
                session.scalar(
                    select(Order.id).where(Order.user_id == context["user_id"])
                )
                is None
            )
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
        _cleanup(database, contexts=[context])
