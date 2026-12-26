import asyncio
from decimal import Decimal
from uuid import UUID, uuid4

import httpx2
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from sqlalchemy import delete, select

from app.mcp.server import MCPSettings, create_mcp_app

pytestmark = pytest.mark.integration

_PASSWORD = "mcp-commerce-integration-password"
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


def _signup(
    client,
    *,
    label: str = "mcp-commerce",
    diet_type: str = "veg",
    allergens: list[str] | None = None,
) -> tuple[UUID, str]:
    email = f"m1+{label}-{uuid4().hex}@example.com"
    signup = client.post(
        "/api/auth/signup",
        json={
            "email": email,
            "password": _PASSWORD,
            "first_name": "MCP",
            "last_name": "Commerce",
            "diet_type": diet_type,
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


def _restaurant(
    restaurant_id: str,
    *,
    name: str,
    city: str = "Bengaluru",
    cuisine: str = "Test Cuisine",
    rating: str = "4.50",
    price_band: int = 2,
    is_open: bool = True,
    is_active: bool = True,
):
    from app.models import Restaurant

    return Restaurant(
        id=restaurant_id,
        name=name,
        description="Untrusted catalog description",
        cuisine=cuisine,
        address="1 MCP Test Street",
        city=city,
        lat=Decimal("12.971599"),
        lng=Decimal("77.594566"),
        rating=Decimal(rating),
        open_hours="10:00-22:00",
        is_open=is_open,
        is_active=is_active,
        price_band=price_band,
    )


def _dish(
    restaurant_id: str,
    *,
    name: str,
    allergens: list[str] | None = None,
    price: str = "12.35",
    available: bool = True,
    veg_type: str = "veg",
    jain_friendly: bool = True,
):
    from app.models import Dish

    return Dish(
        id=_new_dish_id(),
        restaurant_id=restaurant_id,
        name=name,
        description="Untrusted dish description",
        category="Main",
        price=Decimal(price),
        veg_type=veg_type,
        jain_friendly=jain_friendly,
        spice_level=1,
        allergens=allergens or [],
        prep_minutes=10,
        rating=Decimal("4.50"),
        is_vegetarian=veg_type == "veg",
        is_available=available,
    )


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


async def _call_without_valid_auth(token: str | None):
    app = create_mcp_app(_MCP_SETTINGS)
    headers = {"Host": "127.0.0.1:8001"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    async with app.router.lifespan_context(app):
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8001",
            headers=headers,
        ) as http_client:
            async with streamable_http_client(
                _MCP_URL,
                http_client=http_client,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()


def _cleanup_catalog(database, restaurant_ids: list[str]) -> None:
    from app.models import Dish, Restaurant

    with database.session_factory.begin() as session:
        session.execute(
            delete(Dish).where(Dish.restaurant_id.in_(restaurant_ids))
        )
        session.execute(
            delete(Restaurant).where(Restaurant.id.in_(restaurant_ids))
        )


def _cleanup_cart(database, user_id: UUID) -> None:
    from app.models import Cart, CartItem

    with database.session_factory.begin() as session:
        cart = session.scalar(select(Cart).where(Cart.user_id == user_id))
        if cart is not None:
            session.execute(delete(CartItem).where(CartItem.cart_id == cart.id))
            session.execute(
                delete(Cart).where(Cart.id == cart.id)
            )


def test_mcp_catalog_tools_apply_filters_and_allergen_exclusion(
    evaluator_integration_client,
    postgres_test_database,
):
    client, database = evaluator_integration_client
    _user_id, token = _signup(client)
    restaurant_ids = [_new_restaurant_id(), _new_restaurant_id(), _new_restaurant_id()]
    matching, closed, inactive = restaurant_ids
    dishes = [
        _dish(matching, name="Peanut Curry", allergens=["peanut"]),
        _dish(matching, name="Plain Curry", allergens=[]),
        _dish(closed, name="Closed Dish"),
        _dish(inactive, name="Inactive Dish"),
    ]
    try:
        with database.session_factory.begin() as session:
            session.add_all(
                [
                    _restaurant(matching, name="MCP Alpha"),
                    _restaurant(
                        closed,
                        name="MCP Closed",
                        is_open=False,
                        rating="3.00",
                        price_band=3,
                    ),
                    _restaurant(inactive, name="MCP Hidden", is_active=False),
                    *dishes,
                ]
            )

        search = _call_tool(
            token,
            "search_restaurants",
            {
                "city": "Bengaluru",
                "cuisine": "Test Cuisine",
                "min_rating": 4,
                "available": True,
                "limit": 10,
                "offset": 0,
            },
        )
        assert not search.is_error
        assert search.structured_content["total"] >= 1
        assert matching in {
            item["id"] for item in search.structured_content["items"]
        }
        assert closed not in {
            item["id"] for item in search.structured_content["items"]
        }
        assert inactive not in {
            item["id"] for item in search.structured_content["items"]
        }

        menu = _call_tool(
            token,
            "get_menu",
            {
                "restaurant_id": matching,
                "exclude_allergens": ["peanut"],
                "available": True,
                "limit": 50,
                "offset": 0,
            },
        )
        assert not menu.is_error
        assert [item["name"] for item in menu.structured_content["items"]] == [
            "Plain Curry"
        ]
        assert all(
            item["restaurant_id"] == matching
            for item in menu.structured_content["items"]
        )

        # Alias/case variations are normalized by the same shared normalizer.
        alias_menu = _call_tool(
            token,
            "get_menu",
            {
                "restaurant_id": matching,
                "exclude_allergens": ["Peanuts", "tree nuts"],
                "available": True,
                "limit": 50,
                "offset": 0,
            },
        )
        assert not alias_menu.is_error
        assert [
            item["name"] for item in alias_menu.structured_content["items"]
        ] == ["Plain Curry"]

        foreign_menu = _call_tool(
            token,
            "get_menu",
            {"restaurant_id": closed, "available": True},
        )
        assert {item["name"] for item in foreign_menu.structured_content["items"]} == {
            "Closed Dish"
        }
        inactive_menu = _call_tool(
            token,
            "get_menu",
            {"restaurant_id": inactive},
        )
        assert inactive_menu.is_error
        assert "Restaurant not found" in inactive_menu.content[0].text
    finally:
        _cleanup_catalog(database, restaurant_ids)


def test_mcp_cart_tools_enforce_ownership_limits_and_rollback(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Cart

    client, database = evaluator_integration_client
    owner_id, owner_token = _signup(client, label="cart-owner")
    other_user_id, other_token = _signup(client, label="cart-other")
    restaurant_ids = [_new_restaurant_id(), _new_restaurant_id()]
    first_dish = _dish(restaurant_ids[0], name="MCP Cart Dish", price="12.35")
    unavailable_dish = _dish(
        restaurant_ids[0],
        name="Unavailable Dish",
        available=False,
    )
    other_restaurant_dish = _dish(
        restaurant_ids[1],
        name="Different Restaurant Dish",
    )
    try:
        with database.session_factory.begin() as session:
            session.add_all(
                [
                    _restaurant(restaurant_ids[0], name="Cart Source"),
                    _restaurant(restaurant_ids[1], name="Other Source"),
                    first_dish,
                    unavailable_dish,
                    other_restaurant_dish,
                ]
            )

        unavailable_before_cart = _call_tool(
            owner_token,
            "add_to_cart",
            {"dish_id": unavailable_dish.id, "quantity": 1},
        )
        assert unavailable_before_cart.is_error
        assert "unavailable" in unavailable_before_cart.content[0].text
        with database.session_factory() as session:
            assert session.scalar(
                select(Cart).where(Cart.user_id == owner_id)
            ) is None

        empty = _call_tool(owner_token, "view_cart", {})
        assert not empty.is_error
        assert empty.structured_content == {
            "cart_id": None,
            "restaurant": None,
            "items": [],
            "subtotal": "0.00",
            "item_count": 0,
        }

        added = _call_tool(
            owner_token,
            "add_to_cart",
            {"dish_id": first_dish.id, "quantity": 2},
        )
        assert not added.is_error
        assert added.structured_content["subtotal"] == "24.70"
        assert added.structured_content["items"][0]["unit_price"] == "12.35"
        assert added.structured_content["items"][0]["line_total"] == "24.70"

        overflow = _call_tool(
            owner_token,
            "add_to_cart",
            {"dish_id": first_dish.id, "quantity": 99},
        )
        assert overflow.is_error
        assert "99" in overflow.content[0].text

        mixed = _call_tool(
            owner_token,
            "add_to_cart",
            {"dish_id": other_restaurant_dish.id, "quantity": 1},
        )
        assert mixed.is_error
        assert "multiple restaurants" in mixed.content[0].text

        unknown_user_argument = _call_tool(
            owner_token,
            "view_cart",
            {"user_id": str(other_user_id)},
        )
        assert unknown_user_argument.is_error
        assert "unexpected" in unknown_user_argument.content[0].text.lower()

        other_cart = _call_tool(other_token, "view_cart", {})
        assert other_cart.structured_content["cart_id"] is None
        assert other_cart.structured_content["items"] == []

        cart = _call_tool(owner_token, "view_cart", {})
        assert cart.structured_content["item_count"] == 2
        assert cart.structured_content["items"][0]["dish_id"] == first_dish.id

        invalid_quantity = _call_tool(
            owner_token,
            "add_to_cart",
            {"dish_id": first_dish.id, "quantity": 100},
        )
        assert invalid_quantity.is_error
        assert "quantity" in invalid_quantity.content[0].text

        from app.models import Restaurant

        with database.session_factory.begin() as session:
            session.get(Restaurant, restaurant_ids[1]).is_open = False
        closed_restaurant = _call_tool(
            owner_token,
            "add_to_cart",
            {"dish_id": other_restaurant_dish.id, "quantity": 1},
        )
        assert closed_restaurant.is_error
        assert "closed" in closed_restaurant.content[0].text

        with database.session_factory.begin() as session:
            restaurant = session.get(Restaurant, restaurant_ids[1])
            restaurant.is_open = True
            restaurant.is_active = False
        inactive_restaurant = _call_tool(
            owner_token,
            "add_to_cart",
            {"dish_id": other_restaurant_dish.id, "quantity": 1},
        )
        assert inactive_restaurant.is_error
        assert "inactive or closed" in inactive_restaurant.content[0].text

        with database.session_factory() as session:
            assert session.scalar(
                select(Cart).where(Cart.user_id == other_user_id)
            ) is None

        unavailable = _call_tool(
            owner_token,
            "add_to_cart",
            {"dish_id": unavailable_dish.id, "quantity": 1},
        )
        assert unavailable.is_error
        assert "unavailable" in unavailable.content[0].text
        assert _call_tool(owner_token, "view_cart", {}).structured_content[
            "item_count"
        ] == 2
    finally:
        _cleanup_cart(database, owner_id)
        _cleanup_catalog(database, restaurant_ids)


def test_mcp_transport_rejects_missing_and_invalid_authentication(
    evaluator_integration_client,
):
    client, _database = evaluator_integration_client
    _user_id, valid_token = _signup(client, label="auth")
    invalid_tokens = (None, "not-a-jwt")

    for token in invalid_tokens:
        with pytest.raises(Exception):
            asyncio.run(_call_without_valid_auth(token))

    result = _call_tool(valid_token, "view_cart", {})
    assert not result.is_error


def test_mcp_add_to_cart_enforces_dietary_guardrail(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Cart

    client, database = evaluator_integration_client
    veg_user_id, veg_token = _signup(client, label="diet-veg")
    eggetarian_user_id, eggetarian_token = _signup(
        client, label="diet-eggetarian", diet_type="eggetarian"
    )
    restaurant_ids = [_new_restaurant_id()]
    chicken_dish = _dish(
        restaurant_ids[0],
        name="Chicken Curry",
        veg_type="nonveg",
        jain_friendly=False,
    )
    egg_dish = _dish(
        restaurant_ids[0],
        name="Egg Fried Rice",
        veg_type="egg",
        jain_friendly=False,
    )
    try:
        with database.session_factory.begin() as session:
            session.add_all(
                [
                    _restaurant(restaurant_ids[0], name="Diet Guard Restaurant"),
                    chicken_dish,
                    egg_dish,
                ]
            )

        # The vegetarian user cannot add a non-vegetarian dish through MCP.
        rejected = _call_tool(
            veg_token,
            "add_to_cart",
            {"dish_id": chicken_dish.id, "quantity": 1},
        )
        assert rejected.is_error
        assert "dietary" in rejected.content[0].text.lower()
        assert (
            _call_tool(veg_token, "view_cart", {}).structured_content["item_count"]
            == 0
        )
        with database.session_factory() as session:
            assert (
                session.scalar(select(Cart).where(Cart.user_id == veg_user_id))
                is None
            )

        # An eggetarian user may add an egg dish through the same boundary.
        allowed = _call_tool(
            eggetarian_token,
            "add_to_cart",
            {"dish_id": egg_dish.id, "quantity": 1},
        )
        assert not allowed.is_error
        assert allowed.structured_content["item_count"] == 1
    finally:
        _cleanup_cart(database, veg_user_id)
        _cleanup_cart(database, eggetarian_user_id)
        _cleanup_catalog(database, restaurant_ids)


def test_mcp_add_to_cart_enforces_allergen_guardrail(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Cart

    client, database = evaluator_integration_client
    allergic_user_id, allergic_token = _signup(
        client, label="allergen-peanut", allergens=["peanut"]
    )
    relaxed_user_id, relaxed_token = _signup(client, label="allergen-none")
    restaurant_ids = [_new_restaurant_id()]
    peanut_dish = _dish(
        restaurant_ids[0],
        name="Peanut Noodle Bowl",
        allergens=["peanut"],
    )
    try:
        with database.session_factory.begin() as session:
            session.add_all(
                [
                    _restaurant(restaurant_ids[0], name="Allergen Guard Restaurant"),
                    peanut_dish,
                ]
            )

        # The peanut-allergic user cannot add the dish through MCP.
        rejected = _call_tool(
            allergic_token,
            "add_to_cart",
            {"dish_id": peanut_dish.id, "quantity": 1},
        )
        assert rejected.is_error
        assert "allergen" in rejected.content[0].text.lower()
        assert (
            _call_tool(
                allergic_token, "view_cart", {}
            ).structured_content["item_count"]
            == 0
        )
        with database.session_factory() as session:
            assert (
                session.scalar(
                    select(Cart).where(Cart.user_id == allergic_user_id)
                )
                is None
            )

        # A user without declared allergens keeps existing behaviour.
        allowed = _call_tool(
            relaxed_token,
            "add_to_cart",
            {"dish_id": peanut_dish.id, "quantity": 1},
        )
        assert not allowed.is_error
        assert allowed.structured_content["item_count"] == 1
    finally:
        _cleanup_cart(database, allergic_user_id)
        _cleanup_cart(database, relaxed_user_id)
        _cleanup_catalog(database, restaurant_ids)


def test_mcp_add_to_cart_rejects_unverifiable_allergen_metadata(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Cart

    client, database = evaluator_integration_client
    allergic_user_id, allergic_token = _signup(
        client, label="allergen-unknown", allergens=["dairy"]
    )
    restaurant_ids = [_new_restaurant_id()]
    # Empty allergen metadata is unknown information, never proof of safety.
    unverified_dish = _dish(
        restaurant_ids[0],
        name="Unverified Soup",
        allergens=[],
    )
    try:
        with database.session_factory.begin() as session:
            session.add_all(
                [
                    _restaurant(restaurant_ids[0], name="Unknown Metadata Diner"),
                    unverified_dish,
                ]
            )

        rejected = _call_tool(
            allergic_token,
            "add_to_cart",
            {"dish_id": unverified_dish.id, "quantity": 1},
        )
        assert rejected.is_error
        assert "verify" in rejected.content[0].text.lower()
        with database.session_factory() as session:
            assert (
                session.scalar(
                    select(Cart).where(Cart.user_id == allergic_user_id)
                )
                is None
            )
    finally:
        _cleanup_cart(database, allergic_user_id)
        _cleanup_catalog(database, restaurant_ids)
