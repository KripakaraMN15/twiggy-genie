import asyncio
from decimal import Decimal
from uuid import uuid4

import httpx2
import pytest
from fastapi.testclient import TestClient
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from pydantic import ValidationError

import app.mcp.auth as mcp_auth
import app.mcp.tools.commerce as commerce_tools
from app.mcp.server import MCPSettings, create_mcp_app, create_mcp_server
from app.schemas.cart import CartResponse
from app.schemas.mcp_tools import (
    AddToCartInput,
    CancelOrderInput,
    GetMenuInput,
    PlaceOrderInput,
    PreviewOrderInput,
    SearchRestaurantsInput,
    TrackOrderInput,
)


def test_mcp_registers_eight_tools_with_typed_schemas():
    async def list_tools():
        return await create_mcp_server().list_tools()

    tools = {tool.name: tool for tool in asyncio.run(list_tools())}

    assert set(tools) == {
        "search_restaurants",
        "get_menu",
        "add_to_cart",
        "view_cart",
        "preview_order",
        "place_order",
        "track_order",
        "cancel_order",
    }
    assert tools["search_restaurants"].input_schema["properties"]["limit"] == {
        "default": 10,
        "maximum": 50,
        "minimum": 1,
        "type": "integer",
    }
    assert tools["get_menu"].input_schema["properties"]["available"]["default"] is True
    assert tools["add_to_cart"].input_schema["properties"]["quantity"][
        "maximum"
    ] == 99
    assert "user_id" not in tools["view_cart"].input_schema["properties"]
    assert tools["view_cart"].output_schema is not None
    assert tools["preview_order"].input_schema["required"] == ["address_id"]
    assert "confirmation_token" in tools["place_order"].input_schema["required"]
    assert set(tools["track_order"].input_schema["properties"]) == {"order_id"}
    assert set(tools["cancel_order"].input_schema["properties"]) == {"order_id"}
    assert "confirmation_token" in tools["preview_order"].output_schema["properties"]
    assert all(
        tools[name].output_schema is not None
        for name in ("place_order", "track_order", "cancel_order")
    )


def test_mcp_input_schemas_enforce_ranges_and_order_identity_inputs():
    with pytest.raises(ValidationError):
        SearchRestaurantsInput(limit=51)

    with pytest.raises(ValidationError):
        GetMenuInput(restaurant_id="R001", exclude_allergens=[""])

    with pytest.raises(ValidationError):
        AddToCartInput(dish_id="D0001", quantity=100)

    with pytest.raises(ValidationError):
        PreviewOrderInput(address_id="not-a-uuid", user_id=str(uuid4()))

    address_id = uuid4()
    with pytest.raises(ValidationError):
        PlaceOrderInput(
            address_id=address_id,
            confirmation_token="x" * 40,
            user_id=str(uuid4()),
        )

    with pytest.raises(ValidationError):
        PlaceOrderInput(address_id=address_id, confirmation_token="invalid")

    with pytest.raises(ValidationError):
        TrackOrderInput(order_id=uuid4(), user_id=str(uuid4()))

    with pytest.raises(ValidationError):
        CancelOrderInput(order_id=uuid4(), user_id=str(uuid4()))


def test_mcp_cors_allows_configured_origin_and_handles_preflight(monkeypatch):
    user_id = uuid4()
    monkeypatch.setattr(
        "app.mcp.auth._validate_user",
        lambda _token: user_id,
    )
    settings = MCPSettings(
        host="127.0.0.1",
        port=8001,
        public_url="http://127.0.0.1:8001/mcp",
        endpoint_path="/mcp",
        allowed_hosts=("127.0.0.1:8001",),
        allowed_origins=("https://trusted.example",),
    )

    with TestClient(create_mcp_app(settings)) as client:
        preflight = client.options(
            "/mcp",
            headers={
                "Host": "127.0.0.1:8001",
                "Origin": "https://trusted.example",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": (
                    "authorization,content-type,accept,mcp-protocol-version"
                ),
            },
        )
        response = client.post(
            "/mcp",
            headers={
                "Host": "127.0.0.1:8001",
                "Origin": "https://trusted.example",
                "Authorization": "Bearer test-token",
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
            },
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": {"name": "cors-test-client", "version": "1.0.0"},
                },
            },
        )

    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == (
        "https://trusted.example"
    )
    assert "authorization" in preflight.headers[
        "access-control-allow-headers"
    ].lower()
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == (
        "https://trusted.example"
    )


def test_mcp_cors_rejects_unconfigured_preflight_origin():
    settings = MCPSettings(
        host="127.0.0.1",
        port=8001,
        public_url="http://127.0.0.1:8001/mcp",
        endpoint_path="/mcp",
        allowed_hosts=("127.0.0.1:8001",),
        allowed_origins=("https://trusted.example",),
    )

    with TestClient(create_mcp_app(settings)) as client:
        response = client.options(
            "/mcp",
            headers={
                "Host": "127.0.0.1:8001",
                "Origin": "https://attacker.example",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization",
            },
        )

    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


def test_mcp_rejects_unexpected_arguments_and_preserves_valid_calls(monkeypatch):
    authenticated_user_id = uuid4()
    supplied_user_id = uuid4()
    called_with = []
    monkeypatch.setattr(
        mcp_auth,
        "_validate_user",
        lambda _token: authenticated_user_id,
    )

    def add_to_cart(user_id, dish_id, quantity):
        called_with.append((user_id, dish_id, quantity))
        return CartResponse(
            cart_id=uuid4(),
            restaurant=None,
            items=[],
            subtotal=Decimal("0.00"),
            item_count=0,
        )

    monkeypatch.setattr(commerce_tools, "_add_to_cart", add_to_cart)
    settings = MCPSettings(
        host="127.0.0.1",
        port=8001,
        public_url="http://127.0.0.1:8001/mcp",
        endpoint_path="/mcp",
        allowed_hosts=("127.0.0.1:8001",),
        allowed_origins=(),
    )
    app = create_mcp_app(settings)

    async def call_tools():
        async with app.router.lifespan_context(app):
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(
                transport=transport,
                base_url="http://127.0.0.1:8001",
                headers={
                    "Host": "127.0.0.1:8001",
                    "Authorization": "Bearer test-token",
                },
            ) as http_client:
                async with streamable_http_client(
                    settings.public_url,
                    http_client=http_client,
                ) as (read_stream, write_stream):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        listed_tools = await session.list_tools()
                        add_tool = next(
                            tool
                            for tool in listed_tools.tools
                            if tool.name == "add_to_cart"
                        )
                        rejected = await session.call_tool(
                            "add_to_cart",
                            {
                                "dish_id": "D0001",
                                "quantity": 2,
                                "user_id": str(supplied_user_id),
                            },
                        )
                        accepted = await session.call_tool(
                            "add_to_cart",
                            {"dish_id": "D0001", "quantity": 2},
                        )
                        return add_tool, rejected, accepted

    add_tool, rejected, accepted = asyncio.run(call_tools())

    assert add_tool.input_schema["additionalProperties"] is False
    assert rejected.is_error
    assert "unexpected" in rejected.content[0].text.lower()
    assert not accepted.is_error
    assert called_with == [(authenticated_user_id, "D0001", 2)]


@pytest.mark.parametrize(
    "host_entry",
    ("*:*", "*.example.com:*", "api*.example.com:*"),
)
def test_mcp_settings_reject_hostname_wildcards(monkeypatch, host_entry):
    monkeypatch.setenv("MCP_ALLOWED_HOSTS", host_entry)

    with pytest.raises(RuntimeError, match="wildcards are not allowed"):
        MCPSettings.from_environment()
